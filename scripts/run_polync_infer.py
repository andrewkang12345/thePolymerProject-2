#!/usr/bin/env python3
"""
PolyNC batch inference on a CSV with a SMILES column (default: opc_eval.csv).
Runs all four tasks from polyNC/train.py custom_tokens; writes a new CSV (does not modify input).

Uses single-GPU-safe generate (avoids DataParallel .module bug in upstream T5Model.predict).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(Path(os.environ["HF_HOME"]) / "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.environ["HUGGINGFACE_HUB_CACHE"])

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, T5ForConditionalGeneration

TASKS: dict[str, str] = {
    "Tg": "Predict the Tg of the following SMILES:",
    "heat_resistance_class": "Predict the heat resistance class of the following SMILES:",
    "bandgap_crystal": "Predict the bandgap crystal of the following SMILES:",
    "atomization_energy": "Predict the atomization energy of the following SMILES:",
}


def build_prompts(smiles_list: list[str], prefix: str) -> list[str]:
    return [f"{prefix} {s.strip()}" for s in smiles_list]


@torch.inference_mode()
def generate_batch(
    model: T5ForConditionalGeneration,
    tokenizer,
    prompts: list[str],
    device: torch.device,
    max_input_length: int = 256,
    max_new_tokens: int = 32,
    batch_size: int = 8,
) -> list[str]:
    out_texts: list[str] = []
    model.eval()
    for i in tqdm(range(0, len(prompts), batch_size), desc="PolyNC batches"):
        chunk = prompts[i : i + batch_size]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_length,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
        )
        for seq in gen:
            out_texts.append(
                tokenizer.decode(seq, skip_special_tokens=True).strip()
            )
    return out_texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input",
        type=Path,
        default=_ROOT / "opc_leakage_outputs_5m" / "opc_eval.csv",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=_ROOT / "opc_leakage_outputs_5m" / "opc_eval_polync_predictions.csv",
    )
    ap.add_argument("--model", default="hkqiu/PolyNC")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--filter-nonnull-col",
        default=None,
        help="If set, only rows where this column is non-null are used for inference/output.",
    )
    ap.add_argument(
        "--keep-original-rows",
        action="store_true",
        help="Keep full input row count in output (default: output only filtered rows).",
    )
    ap.add_argument(
        "--tasks",
        nargs="*",
        default=list(TASKS.keys()),
        choices=list(TASKS.keys()),
        help="Subset of tasks to run (default: all four)",
    )
    args = ap.parse_args()

    device = torch.device(
        args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    )
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA not available; using CPU")
        device = torch.device("cpu")

    df = pd.read_csv(args.input)
    if "SMILES" not in df.columns:
        raise SystemExit("input CSV must contain a SMILES column")
    if args.filter_nonnull_col is not None and args.filter_nonnull_col not in df.columns:
        raise SystemExit(f"filter column not found: {args.filter_nonnull_col}")

    if args.filter_nonnull_col is not None:
        filter_mask = df[args.filter_nonnull_col].notna()
        print(
            f"[INFO] filter {args.filter_nonnull_col}: {int(filter_mask.sum())}/{len(df)} rows"
        )
    else:
        filter_mask = pd.Series(True, index=df.index)

    print(f"[INFO] loading {args.model} on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = T5ForConditionalGeneration.from_pretrained(args.model)
    model = model.to(device)

    smiles = df["SMILES"].fillna("").astype(str)
    valid_mask = smiles.str.len() > 0
    infer_mask = filter_mask & valid_mask
    idx_valid = df.index[infer_mask].tolist()
    sm_list = smiles.loc[valid_mask].tolist()
    sm_list = smiles.loc[infer_mask].tolist()

    for task in args.tasks:
        prefix = TASKS[task]
        col = f"polync_pred_{task}"
        prompts = build_prompts(sm_list, prefix)
        preds = [""] * len(df)
        if prompts:
            generated = generate_batch(
                model,
                tokenizer,
                prompts,
                device,
                batch_size=args.batch_size,
            )
            for j, row_i in enumerate(idx_valid):
                preds[row_i] = generated[j]
        df[col] = preds

    out_df = df if args.keep_original_rows else df.loc[filter_mask].copy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(f"[OK] wrote {args.output}")


if __name__ == "__main__":
    main()
