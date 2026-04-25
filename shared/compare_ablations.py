#!/usr/bin/env python3
"""Compare cross-task ablation results and generate a markdown report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


ABLATION_DESCRIPTIONS = {
    "A": "Baseline (supervised multitask only)",
    "B": "Baseline + gen2pred (generator -> predictor consistency)",
    "C": "Baseline + pred2gen (predictor -> generator, positive-only)",
    "D": "Baseline + gen2pred + pred2gen",
    "E": "Baseline + gen2pred + pred2gen + validity constraints",
}


def _load_best_metrics(ablation_dir: Path) -> dict[str, float] | None:
    best_path = ablation_dir / "best.pt"
    if not best_path.exists():
        return None
    try:
        payload = torch.load(best_path, map_location="cpu", weights_only=False)
    except Exception:
        return None
    metrics = payload.get("metrics", {})
    return metrics if isinstance(metrics, dict) else None


def _load_config(ablation_dir: Path) -> dict | None:
    config_path = ablation_dir / "config.json"
    if not config_path.exists():
        return None
    return json.loads(config_path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("shared/outputs/ablation_crosstask"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    results: dict[str, dict] = {}
    for ablation in ABLATION_DESCRIPTIONS:
        ablation_dir = args.results_dir / ablation
        if not ablation_dir.exists():
            continue
        metrics = _load_best_metrics(ablation_dir)
        config = _load_config(ablation_dir)
        if metrics is not None:
            results[ablation] = {"metrics": metrics, "config": config}

    if not results:
        print("No results found.")
        return

    # Collect all metric keys across ablations
    all_metric_keys: set[str] = set()
    for data in results.values():
        all_metric_keys.update(data["metrics"].keys())
    # Sort, prioritizing important ones
    priority = ["val/loss", "val/property_loss", "val/prop_to_struct_loss",
                 "val/prop_to_struct_token_accuracy"]
    sorted_keys = [k for k in priority if k in all_metric_keys]
    sorted_keys += sorted(k for k in all_metric_keys if k not in priority and k != "step")

    lines: list[str] = []
    lines.append("# Cross-Task Consistency Ablation Results")
    lines.append("")
    lines.append("## Ablation Matrix")
    lines.append("")
    lines.append("| ID | Description | gen2pred | pred2gen | validity |")
    lines.append("|----|-------------|----------|----------|----------|")
    for abl, desc in ABLATION_DESCRIPTIONS.items():
        g = "yes" if abl in ("B", "D", "E") else "no"
        p = "yes" if abl in ("C", "D", "E") else "no"
        v = "yes" if abl == "E" else "no"
        lines.append(f"| {abl} | {desc} | {g} | {p} | {v} |")
    lines.append("")

    lines.append("## Results (best validation checkpoint)")
    lines.append("")

    # Build table
    header = "| Metric |"
    separator = "|--------|"
    for abl in ABLATION_DESCRIPTIONS:
        if abl in results:
            header += f" {abl} |"
            separator += "------|"
    lines.append(header)
    lines.append(separator)

    for key in sorted_keys:
        row = f"| `{key}` |"
        best_val = None
        best_abl = None
        # Find best (lowest for losses, highest for accuracy)
        is_accuracy = "accuracy" in key
        for abl in ABLATION_DESCRIPTIONS:
            if abl not in results:
                continue
            val = results[abl]["metrics"].get(key)
            if val is not None:
                if best_val is None:
                    best_val = val
                    best_abl = abl
                elif is_accuracy and val > best_val:
                    best_val = val
                    best_abl = abl
                elif not is_accuracy and val < best_val:
                    best_val = val
                    best_abl = abl

        for abl in ABLATION_DESCRIPTIONS:
            if abl not in results:
                continue
            val = results[abl]["metrics"].get(key)
            if val is None:
                row += " - |"
            else:
                formatted = f"{val:.4f}"
                if abl == best_abl and len(results) > 1:
                    formatted = f"**{formatted}**"
                row += f" {formatted} |"
        lines.append(row)

    lines.append("")

    # Interpretation
    lines.append("## Interpretation")
    lines.append("")
    if "A" in results and len(results) > 1:
        baseline_loss = results["A"]["metrics"].get("val/loss")
        if baseline_loss is not None:
            lines.append(f"Baseline (A) val/loss: {baseline_loss:.4f}")
            lines.append("")
            for abl in ("B", "C", "D", "E"):
                if abl in results:
                    abl_loss = results[abl]["metrics"].get("val/loss")
                    if abl_loss is not None:
                        delta = abl_loss - baseline_loss
                        pct = (delta / baseline_loss) * 100 if baseline_loss != 0 else 0
                        direction = "improvement" if delta < 0 else "regression"
                        lines.append(
                            f"- **{abl}** ({ABLATION_DESCRIPTIONS[abl]}): "
                            f"val/loss={abl_loss:.4f} ({delta:+.4f}, {pct:+.1f}% {direction})"
                        )
            lines.append("")

    lines.append("## Training Configuration")
    lines.append("")
    # Show config from first available ablation
    first_config = next(
        (data["config"] for data in results.values() if data["config"]), None
    )
    if first_config:
        lines.append("```json")
        # Show relevant subset
        show_keys = [
            "batch_size", "steps", "learning_rate", "gen2pred_weight",
            "pred2gen_weight", "consistency_every_n_steps", "consistency_subsample",
            "struct_to_prop_fraction", "prop_to_struct_fraction",
            "partial_to_struct_fraction",
        ]
        subset = {k: first_config[k] for k in show_keys if k in first_config}
        lines.append(json.dumps(subset, indent=2))
        lines.append("```")
        lines.append("")

    report = "\n".join(lines)
    print(report)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"\nReport saved to {args.output}")


if __name__ == "__main__":
    main()
