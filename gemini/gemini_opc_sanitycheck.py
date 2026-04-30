#!/usr/bin/env python3
"""
Gemini sanity-check baseline on OPC (opc_eval.csv)

- Uses Gemini Developer API (AI Studio) via REST.
- Does NOT enable googleSearch / urlContext tools -> no web browsing/grounding.
- Reads OPC CSV, selects a subset of rows, calls Gemini to (a) predict properties from SMILES (forward)
  or (b) propose SMILES given target properties (inverse).
- Saves per-sample outputs + a small metric summary (only where labels exist).

Usage example:
  export GEMINI_API_KEY="..."
  python gemini_opc_sanitycheck.py --mode forward --num_samples 30 --min_labeled_props 1 \
    --opc_csv /ocean/projects/cis260099p/smin1/opc_leakage_outputs_5m/opc_eval.csv \
    --out_dir gemini_sanity_out

  If env vars are unset, the script also tries (in order) --api_key_file, then
  gemini/.gemini_api_key next to this script (first non-comment line, or KEY=value).

Notes:
- Free-tier rate limits are low (RPM/RPD). Use --sleep_s to throttle.
- This is meant as a *sanity-check* baseline, not a strong numeric predictor.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


DEFAULT_OPC_CSV = "/ocean/projects/cis260099p/smin1/opc_leakage_outputs_5m/opc_eval.csv"
DEFAULT_MODEL = "gemini-2.5-flash"
API_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


# ---------- helpers ----------

def _to_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "na", "none", "null"}:
        return None
    try:
        return float(s)
    except Exception:
        return None


def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _read_csv_rows(path: str) -> Tuple[List[Dict[str, str]], List[str]]:
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"No header found in CSV: {path}")
        rows = [r for r in reader]
        return rows, list(reader.fieldnames)


def _detect_smiles_col(fieldnames: List[str]) -> str:
    for c in ["SMILES", "smiles", "Smiles", "PSMILES", "psmiles"]:
        if c in fieldnames:
            return c
    raise ValueError(f"Could not find a SMILES column in: {fieldnames}")


def _detect_id_col(fieldnames: List[str]) -> Optional[str]:
    for c in ["id", "ID", "Id"]:
        if c in fieldnames:
            return c
    return None


def _metric_mae(y_true: List[float], y_pred: List[float]) -> float:
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / max(1, len(y_true))


def _metric_rmse(y_true: List[float], y_pred: List[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / max(1, len(y_true)))


def _metric_r2(y_true: List[float], y_pred: List[float]) -> Optional[float]:
    if len(y_true) < 2:
        return None
    mean = sum(y_true) / len(y_true)
    ss_tot = sum((a - mean) ** 2 for a in y_true)
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    if ss_tot == 0:
        return None
    return 1.0 - (ss_res / ss_tot)


# ---------- Gemini REST client ----------

@dataclass
class GeminiClient:
    api_key: str
    model: str = DEFAULT_MODEL
    timeout_s: int = 120
    max_retries: int = 6
    retry_backoff_s: float = 2.0
    jitter_s: float = 0.5

    def generate_json(
        self,
        user_text: str,
        system_text: Optional[str] = None,
        temperature: float = 0.0,
        max_output_tokens: int = 256,
    ) -> Tuple[Optional[dict], dict]:
        """
        Returns (parsed_json_or_none, raw_response_json).

        Uses responseMimeType=application/json but still defensively parses the returned text.
        """
        url = API_URL_TEMPLATE.format(model=self.model)
        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
                "responseMimeType": "application/json",
            },
            # IMPORTANT: no "tools" field -> no googleSearch/urlContext, i.e., no browsing.
        }
        if system_text:
            payload["system_instruction"] = {"parts": [{"text": system_text}]}

        data = json.dumps(payload).encode("utf-8")

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                req = urllib.request.Request(
                    url,
                    data=data,
                    method="POST",
                    headers={
                        "Content-Type": "application/json",
                        "x-goog-api-key": self.api_key,
                    },
                )
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = resp.read().decode("utf-8")
                raw_json = json.loads(raw)

                # Extract candidate text (which should be JSON because responseMimeType is set).
                text = ""
                try:
                    text = raw_json["candidates"][0]["content"]["parts"][0].get("text", "")
                except Exception:
                    # Some failure modes don't return the usual structure.
                    pass

                parsed: Optional[dict] = None
                if isinstance(text, str) and text.strip():
                    try:
                        parsed = json.loads(text)
                    except Exception:
                        # Sometimes the model returns JSON with trailing text; try a crude fallback.
                        t = text.strip()
                        # If it looks like JSON object/array, try to slice to the last closing brace/bracket.
                        if t.startswith("{") and "}" in t:
                            t2 = t[: t.rfind("}") + 1]
                            try:
                                parsed = json.loads(t2)
                            except Exception:
                                parsed = None
                        elif t.startswith("[") and "]" in t:
                            t2 = t[: t.rfind("]") + 1]
                            try:
                                parsed = json.loads(t2)
                            except Exception:
                                parsed = None

                return parsed, raw_json

            except urllib.error.HTTPError as e:
                # Read body for debugging.
                body = ""
                try:
                    body = e.read().decode("utf-8", errors="ignore")
                except Exception:
                    pass
                last_err = RuntimeError(f"HTTPError {e.code}: {body[:500]}")
                # Retry on rate limit and transient server errors.
                if e.code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                    sleep_s = self.retry_backoff_s * (2 ** attempt) + random.random() * self.jitter_s
                    time.sleep(sleep_s)
                    continue
                break
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    sleep_s = self.retry_backoff_s * (2 ** attempt) + random.random() * self.jitter_s
                    time.sleep(sleep_s)
                    continue
                break

        return None, {"error": str(last_err) if last_err else "unknown error"}


# ---------- prompt builders ----------

def build_forward_prompt(smiles: str, props: List[str]) -> str:
    props_str = ", ".join(props)
    return (
        "You are a polymer property estimation assistant. "
        "Do NOT browse the web, do NOT use external databases, and do NOT claim you looked anything up. "
        "Given a polymer repeat-unit SMILES, estimate the requested properties. "
        "Return ONLY valid JSON.\n\n"
        f"SMILES: {smiles}\n\n"
        f"Requested properties: {props_str}\n\n"
        "Output format (JSON only):\n"
        "{\n"
        '  "Tg": number_or_null,\n'
        '  "FFV": number_or_null,\n'
        '  "Tc": number_or_null,\n'
        '  "Density": number_or_null,\n'
        '  "Rg": number_or_null\n'
        "}\n\n"
        "Rules:\n"
        "- Use null if you cannot reasonably estimate.\n"
        "- Do not add any extra keys.\n"
    )


def build_inverse_prompt(targets: Dict[str, float], num_return: int = 3) -> str:
    # Keep it short and force JSON.
    targets_lines = "\n".join([f"- {k}: {v}" for k, v in targets.items()])
    return (
        "You are a polymer design assistant. "
        "Do NOT browse the web, do NOT use external databases, and do NOT claim you looked anything up.\n\n"
        "Task: Propose polymer repeat-unit SMILES strings that could plausibly match the target properties.\n"
        "Targets:\n"
        f"{targets_lines}\n\n"
        f"Return ONLY JSON with exactly this format:\n"
        "{\n"
        f'  "candidates": ["SMILES_1", "SMILES_2", "... up to {num_return}"]\n'
        "}\n"
        "Rules:\n"
        f"- Output exactly {num_return} candidates.\n"
        "- Candidates should be plain SMILES (no markdown), one repeat-unit each.\n"
    )


# ---------- main pipeline ----------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--opc_csv", default=DEFAULT_OPC_CSV, help="Path to opc_eval.csv")
    ap.add_argument("--out_dir", default="gemini_opc_sanity_out", help="Output directory")
    ap.add_argument("--mode", choices=["forward", "inverse"], default="forward")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Gemini model name, e.g. gemini-2.5-flash")
    ap.add_argument("--num_samples", type=int, default=30, help="How many OPC rows to query (sanity-check)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_labeled_props", type=int, default=1,
                    help="Only keep rows with at least this many non-missing labeled properties in the OPC CSV "
                         "(among the chosen --props). For inverse, set >=2.")
    ap.add_argument("--props", default="Tg,FFV,Tc,Density,Rg",
                    help="Comma-separated property columns to use from OPC (if present).")
    ap.add_argument("--sleep_s", type=float, default=6.5,
                    help="Sleep between requests (helps respect free-tier RPM limits).")
    ap.add_argument("--max_retries", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_output_tokens", type=int, default=256)
    ap.add_argument("--resume", action="store_true",
                    help="If set and outputs exist, skip ids that already have non-empty gemini_json "
                    "(failed/empty rows are not skipped and will be re-run).")
    ap.add_argument("--num_return", type=int, default=3,
                    help="(inverse only) number of SMILES to ask Gemini to return.")
    ap.add_argument(
        "--api_key_file",
        default="",
        help="Optional path to API key (first non-comment line, or GEMINI_API_KEY=...). "
        "Used only if GEMINI_API_KEY / GOOGLE_API_KEY are unset; if empty, tries "
        "gemini/.gemini_api_key next to this script.",
    )
    args = ap.parse_args()

    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        key_paths: List[Path] = []
        if args.api_key_file.strip():
            key_paths.append(Path(args.api_key_file).expanduser())
        key_paths.append(Path(__file__).resolve().parent / ".gemini_api_key")
        for kp in key_paths:
            if not kp.is_file():
                continue
            for line in kp.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                key_name = s.split("=", 1)[0].strip().upper() if "=" in s else ""
                if key_name in {"GEMINI_API_KEY", "GOOGLE_API_KEY"}:
                    api_key = s.split("=", 1)[1].strip().strip('"').strip("'")
                else:
                    api_key = s
                break
            if api_key:
                break
    if not api_key:
        print(
            "ERROR: Set GEMINI_API_KEY (or GOOGLE_API_KEY), or use --api_key_file, "
            "or create gemini/.gemini_api_key (see script docstring).",
            file=sys.stderr,
        )
        return 2

    out_dir = Path(args.out_dir)
    _safe_mkdir(out_dir)
    out_csv = out_dir / "results.csv"
    out_jsonl = out_dir / "raw_responses.jsonl"
    summary_path = out_dir / "summary.json"

    rows, fieldnames = _read_csv_rows(args.opc_csv)
    smiles_col = _detect_smiles_col(fieldnames)
    id_col = _detect_id_col(fieldnames)

    props = [p.strip() for p in args.props.split(",") if p.strip()]
    # Keep only props that are in the file header.
    props_in_file = [p for p in props if p in fieldnames]
    if not props_in_file:
        print(f"ERROR: None of requested props are present in CSV header. Requested={props}, header={fieldnames}",
              file=sys.stderr)
        return 2

    # Filter rows by min labeled props.
    filtered: List[Dict[str, str]] = []
    for r in rows:
        smiles = (r.get(smiles_col) or "").strip()
        if not smiles:
            continue
        labeled = 0
        for p in props_in_file:
            if _to_float(r.get(p)) is not None:
                labeled += 1
        if labeled >= args.min_labeled_props:
            filtered.append(r)

    rng = random.Random(args.seed)
    rng.shuffle(filtered)

    selected = filtered[: args.num_samples]
    if len(selected) < args.num_samples:
        print(f"WARNING: only {len(selected)} rows satisfy min_labeled_props={args.min_labeled_props} "
              f"(requested {args.num_samples}).", file=sys.stderr)

    # Resume support: load processed ids.
    done_ids: set = set()
    if args.resume and out_csv.exists():
        with open(out_csv, newline="") as f:
            reader = csv.DictReader(f)
            for rr in reader:
                if "id" in rr and rr["id"]:
                    # Only skip rows that actually have model output (429/empty rows can be retried).
                    if (rr.get("gemini_json") or "").strip():
                        done_ids.add(rr["id"])

    client = GeminiClient(
        api_key=api_key,
        model=args.model,
        max_retries=args.max_retries,
    )

    # Prepare writers.
    write_header = not out_csv.exists()
    with open(out_csv, "a", newline="") as f_csv, open(out_jsonl, "a") as f_jsonl:
        writer = csv.DictWriter(
            f_csv,
            fieldnames=[
                "id",
                "smiles",
                "mode",
                "requested_props",
                "labeled_props",
                "gemini_json",
                "gemini_text_fallback",
            ] + [f"true_{p}" for p in props_in_file] + [f"pred_{p}" for p in props_in_file],
        )
        if write_header:
            writer.writeheader()

        n_calls = 0
        for idx, r in enumerate(selected):
            sid = (r.get(id_col) if id_col else None) or f"row_{idx}"
            sid = str(sid)

            if args.resume and sid in done_ids:
                continue

            smiles = (r.get(smiles_col) or "").strip()

            # Label map for evaluation.
            true_map: Dict[str, Optional[float]] = {p: _to_float(r.get(p)) for p in props_in_file}
            labeled_props = [p for p, v in true_map.items() if v is not None]

            if args.mode == "forward":
                prompt = build_forward_prompt(smiles, props_in_file)
            else:
                # Inverse: use labeled targets only.
                targets = {p: float(true_map[p]) for p in labeled_props if true_map[p] is not None}
                prompt = build_inverse_prompt(targets, num_return=args.num_return)

            parsed, raw = client.generate_json(
                user_text=prompt,
                system_text=None,  # prompt already contains constraints; keep it simple.
                temperature=args.temperature,
                max_output_tokens=args.max_output_tokens,
            )
            # Record raw response for debugging.
            f_jsonl.write(json.dumps({"id": sid, "raw": raw}, ensure_ascii=False) + "\n")
            f_jsonl.flush()

            # Extract predictions (forward) if possible.
            pred_map: Dict[str, Optional[float]] = {p: None for p in props_in_file}
            gemini_text_fallback = ""
            gemini_json_str = ""

            if parsed is not None:
                gemini_json_str = json.dumps(parsed, ensure_ascii=False)
                if args.mode == "forward" and isinstance(parsed, dict):
                    for p in props_in_file:
                        if p in parsed:
                            pred_map[p] = _to_float(parsed[p])
                # inverse mode: keep as-is
            else:
                # attempt to extract any text for debugging
                try:
                    gemini_text_fallback = raw["candidates"][0]["content"]["parts"][0].get("text", "")
                except Exception:
                    gemini_text_fallback = ""

            row_out: Dict[str, Any] = {
                "id": sid,
                "smiles": smiles,
                "mode": args.mode,
                "requested_props": ",".join(props_in_file),
                "labeled_props": ",".join(labeled_props),
                "gemini_json": gemini_json_str,
                "gemini_text_fallback": gemini_text_fallback,
            }
            for p in props_in_file:
                row_out[f"true_{p}"] = "" if true_map[p] is None else true_map[p]
                row_out[f"pred_{p}"] = "" if pred_map[p] is None else pred_map[p]

            writer.writerow(row_out)
            f_csv.flush()

            n_calls += 1
            # Throttle to respect free-tier RPM.
            if args.sleep_s > 0 and idx < len(selected) - 1:
                time.sleep(args.sleep_s)

    # Summarize metrics for forward mode only.
    summary: Dict[str, Any] = {
        "opc_csv": args.opc_csv,
        "mode": args.mode,
        "model": args.model,
        "num_samples_requested": args.num_samples,
        "num_samples_selected": len(selected),
        "props_in_file": props_in_file,
        "min_labeled_props": args.min_labeled_props,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    if args.mode == "forward":
        # Load results and compute per-property metrics on rows where both true and pred are present.
        y_true_by_p: Dict[str, List[float]] = {p: [] for p in props_in_file}
        y_pred_by_p: Dict[str, List[float]] = {p: [] for p in props_in_file}

        with open(out_csv, newline="") as f:
            reader = csv.DictReader(f)
            for rr in reader:
                if rr.get("mode") != "forward":
                    continue
                for p in props_in_file:
                    t = _to_float(rr.get(f"true_{p}"))
                    pr = _to_float(rr.get(f"pred_{p}"))
                    if t is None or pr is None:
                        continue
                    y_true_by_p[p].append(t)
                    y_pred_by_p[p].append(pr)

        metrics: Dict[str, Any] = {}
        for p in props_in_file:
            y_t = y_true_by_p[p]
            y_p = y_pred_by_p[p]
            if len(y_t) == 0:
                metrics[p] = {"n": 0, "mae": None, "rmse": None, "r2": None}
            else:
                metrics[p] = {
                    "n": len(y_t),
                    "mae": _metric_mae(y_t, y_p),
                    "rmse": _metric_rmse(y_t, y_p),
                    "r2": _metric_r2(y_t, y_p),
                }
        summary["metrics"] = metrics

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[done] results: {out_csv}")
    print(f"[done] raw: {out_jsonl}")
    print(f"[done] summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
