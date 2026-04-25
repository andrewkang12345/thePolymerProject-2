#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from poly_any2any.data.loaders.polyone import POLYONE_PROPERTY_UNITS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "shared" / "outputs" / "figures" / "data_composition")
    parser.add_argument("--polyone-root", type=Path, default=ROOT / "data" / "raw" / "polyone_100m")
    parser.add_argument("--pi1m-root", type=Path, default=ROOT / "data" / "raw" / "pi1m")
    parser.add_argument("--openpoly-root", type=Path, default=ROOT / "data" / "raw" / "openpoly")
    parser.add_argument("--polyone-max-records", type=int, default=500_000)
    parser.add_argument("--max-top-properties", type=int, default=12)
    return parser.parse_args()


def _empty_summary(name: str) -> dict[str, Any]:
    return {
        "name": name,
        "records": 0,
        "full_records": None,
        "with_psmiles": 0,
        "with_pselfies": 0,
        "with_properties": 0,
        "with_process": 0,
        "with_text": 0,
        "with_year": 0,
        "with_architecture": 0,
        "property_slots": 0,
        "psmiles_lengths": [],
        "property_count_per_record": [],
        "architecture_counter": Counter(),
        "property_counter": Counter(),
        "year_counter": Counter(),
    }


def _update_summary(summary: dict[str, Any], example: Any) -> None:
    summary["records"] += 1
    psmiles = getattr(example.structure, "psmiles", None)
    pselfies = getattr(example.structure, "pselfies", None)
    if psmiles:
        summary["with_psmiles"] += 1
        summary["psmiles_lengths"].append(len(psmiles))
    if pselfies:
        summary["with_pselfies"] += 1
    properties = list(getattr(example, "properties", []))
    if properties:
        summary["with_properties"] += 1
        summary["property_slots"] += len(properties)
        summary["property_count_per_record"].append(len(properties))
        summary["property_counter"].update(slot.property_name for slot in properties)
    process = getattr(example, "process", None)
    if process is not None and any(value not in (None, "", [], {}) for value in process.model_dump(mode="json").values()):
        summary["with_process"] += 1
    text = getattr(example, "text", None)
    if text is not None and any(value not in (None, "", [], {}) for value in text.model_dump(mode="json").values()):
        summary["with_text"] += 1
    provenance = getattr(example, "provenance", None)
    if provenance is not None and provenance.publication_year is not None:
        summary["with_year"] += 1
        summary["year_counter"][int(provenance.publication_year)] += 1
    architecture = getattr(example.structure, "architecture_type", None)
    architecture_value = architecture.value if hasattr(architecture, "value") else str(architecture or "unknown")
    if architecture_value and architecture_value != "unknown":
        summary["with_architecture"] += 1
    summary["architecture_counter"][architecture_value or "unknown"] += 1


def _is_present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() != ""
    if isinstance(value, float) and pd.isna(value):
        return False
    return True


def _load_polyone_summary(raw_dir: Path, max_records: int) -> dict[str, Any]:
    summary = _empty_summary("PolyOne")
    parquet_dir = raw_dir / "original"
    property_columns = list(POLYONE_PROPERTY_UNITS)
    if parquet_dir.exists():
        parquet_paths = sorted(parquet_dir.glob("polyOne_*.parquet"))
        summary["full_records"] = sum(pq.ParquetFile(parquet_path).metadata.num_rows for parquet_path in parquet_paths)
        records_remaining = max_records
        for parquet_path in parquet_paths:
            if records_remaining <= 0:
                break
            frame = pd.read_parquet(parquet_path, columns=["smiles", *property_columns])
            if len(frame) > records_remaining:
                frame = frame.iloc[:records_remaining].copy()
            num_rows = len(frame)
            records_remaining -= num_rows
            summary["records"] += num_rows
            summary["with_psmiles"] += int(frame["smiles"].notna().sum())
            summary["with_text"] += num_rows
            summary["psmiles_lengths"].extend(frame["smiles"].fillna("").astype(str).str.len().tolist())
            present_mask = frame[property_columns].notna()
            property_counts = present_mask.sum(axis=1)
            summary["with_properties"] += int((property_counts > 0).sum())
            summary["property_slots"] += int(property_counts.sum())
            summary["property_count_per_record"].extend(property_counts.astype(int).tolist())
            for column in property_columns:
                count = int(present_mask[column].sum())
                if count:
                    summary["property_counter"][column] += count
            del frame
    return summary


def _load_pi1m_summary(raw_dir: Path) -> dict[str, Any]:
    summary = _empty_summary("PI1M")
    manifest_path = raw_dir / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("record_count") is not None:
                summary["full_records"] = int(manifest["record_count"])
        except Exception:
            pass
    jsonl_path = raw_dir / "pi1m.jsonl"
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            summary["records"] += 1
            if _is_present(record.get("SMILES")):
                summary["with_psmiles"] += 1
                summary["psmiles_lengths"].append(len(str(record["SMILES"])))
            if _is_present(record.get("SA Score")):
                summary["with_properties"] += 1
                summary["property_slots"] += 1
                summary["property_count_per_record"].append(1)
                summary["property_counter"]["sa_score"] += 1
            else:
                summary["property_count_per_record"].append(0)
    if summary["full_records"] is None:
        summary["full_records"] = summary["records"]
    return summary


def _load_openpoly_summary(raw_dir: Path) -> dict[str, Any]:
    summary = _empty_summary("OpenPoly")
    manifest_path = raw_dir / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("record_count") is not None:
                summary["full_records"] = int(manifest["record_count"])
        except Exception:
            pass
    jsonl_path = raw_dir / "openpoly.jsonl"
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            summary["records"] += 1
            if _is_present(record.get("PSMILES")):
                summary["with_psmiles"] += 1
                summary["psmiles_lengths"].append(len(str(record["PSMILES"])))
            if _is_present(record.get("Reference")) or _is_present(record.get("Name")):
                summary["with_text"] += 1
            property_count = 0
            for key, value in record.items():
                if key in {"id", "Name", "PSMILES", "Reference"}:
                    continue
                if _is_present(value):
                    property_count += 1
                    summary["property_counter"][key] += 1
            if property_count:
                summary["with_properties"] += 1
            summary["property_slots"] += property_count
            summary["property_count_per_record"].append(property_count)
    if summary["full_records"] is None:
        summary["full_records"] = summary["records"]
    return summary


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _fraction(summary: dict[str, Any], key: str) -> float:
    records = max(summary["records"], 1)
    return float(summary[key]) / float(records)


def _record_total(summary: dict[str, Any]) -> int:
    total = summary.get("full_records")
    return int(total) if total is not None else int(summary["records"])


def _property_fraction(summary: dict[str, Any], property_name: str) -> float:
    records = max(summary["records"], 1)
    return float(summary["property_counter"].get(property_name, 0)) / float(records)


def _mean_property_slots(summary: dict[str, Any]) -> float:
    records = max(summary["records"], 1)
    return float(summary["property_slots"]) / float(records)


def _unique_property_count(summary: dict[str, Any]) -> int:
    return len(summary["property_counter"])


def plot_polyone_property_coverage(summary: dict[str, Any], output_dir: Path, top_n: int) -> None:
    items = summary["property_counter"].most_common(top_n)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar([name for name, _count in items], [count for _name, count in items], color="#145a7a")
    ax.set_title("PolyOne Property Coverage")
    ax.set_ylabel("Record Count")
    ax.tick_params(axis="x", rotation=45)
    _save(fig, output_dir / "polyone_property_coverage_top.png")


def plot_polyone_structure_lengths(summary: dict[str, Any], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(summary["psmiles_lengths"], bins=40, color="#b55d3d", edgecolor="white")
    ax.set_title("PolyOne pSMILES Length Distribution")
    ax.set_xlabel("pSMILES length")
    ax.set_ylabel("Record Count")
    _save(fig, output_dir / "polyone_psmiles_length_hist.png")


def plot_polyone_properties_per_record(summary: dict[str, Any], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(summary["property_count_per_record"], bins=range(1, 40), color="#5e8c61", edgecolor="white")
    ax.set_title("PolyOne Properties Per Record")
    ax.set_xlabel("Number of recorded properties")
    ax.set_ylabel("Record Count")
    _save(fig, output_dir / "polyone_properties_per_record_hist.png")


def plot_dataset_record_counts(summaries: list[dict[str, Any]], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar([item["name"] for item in summaries], [_record_total(item) for item in summaries], color=["#145a7a", "#8b5f9e", "#3a7d44"])
    ax.set_title("Dataset Record Counts")
    ax.set_ylabel("Records")
    _save(fig, output_dir / "dataset_record_counts.png")


def plot_dataset_record_counts_log(summaries: list[dict[str, Any]], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    counts = [_record_total(item) for item in summaries]
    ax.bar([item["name"] for item in summaries], counts, color=["#145a7a", "#8b5f9e", "#3a7d44"])
    ax.set_yscale("log")
    ax.set_title("Dataset Record Counts (Log Scale)")
    ax.set_ylabel("Records")
    _save(fig, output_dir / "dataset_record_counts_log.png")


def plot_dataset_property_density(summaries: list[dict[str, Any]], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(
        [item["name"] for item in summaries],
        [_mean_property_slots(item) for item in summaries],
        color=["#145a7a", "#8b5f9e", "#3a7d44"],
    )
    ax.set_title("Average Property Slots Per Record")
    ax.set_ylabel("Average property slots")
    _save(fig, output_dir / "dataset_property_density.png")


def plot_dataset_property_diversity(summaries: list[dict[str, Any]], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(
        [item["name"] for item in summaries],
        [_unique_property_count(item) for item in summaries],
        color=["#145a7a", "#8b5f9e", "#3a7d44"],
    )
    ax.set_title("Unique Property Types Recorded")
    ax.set_ylabel("Unique property names")
    _save(fig, output_dir / "dataset_property_diversity.png")


def plot_dataset_top_property_overlap(summaries: list[dict[str, Any]], output_dir: Path, top_n: int) -> None:
    property_names: list[str] = []
    for summary in summaries:
        property_names.extend(name for name, _count in summary["property_counter"].most_common(top_n))
    ordered_names = []
    for name in property_names:
        if name not in ordered_names:
            ordered_names.append(name)
    fig, ax = plt.subplots(figsize=(14, 7))
    x = range(len(ordered_names))
    width = 0.24
    for index, summary in enumerate(summaries):
        offsets = [value + (index - 1) * width for value in x]
        fractions = [_property_fraction(summary, name) for name in ordered_names]
        ax.bar(offsets, fractions, width=width, label=summary["name"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(ordered_names, rotation=45, ha="right")
    ax.set_ylabel("Fraction of records with property")
    ax.set_title("Top Recorded Properties Across Datasets")
    ax.legend()
    _save(fig, output_dir / "dataset_top_property_overlap.png")


def plot_dataset_top_property_heatmap(summaries: list[dict[str, Any]], output_dir: Path, top_n: int) -> None:
    property_names: list[str] = []
    for summary in summaries:
        property_names.extend(name for name, _count in summary["property_counter"].most_common(top_n))
    ordered_names: list[str] = []
    for name in property_names:
        if name not in ordered_names:
            ordered_names.append(name)
    matrix = [
        [_property_fraction(summary, name) for name in ordered_names]
        for summary in summaries
    ]
    fig, ax = plt.subplots(figsize=(max(10, len(ordered_names) * 0.65), 4.8))
    image = ax.imshow(matrix, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax.set_xticks(list(range(len(ordered_names))))
    ax.set_xticklabels(ordered_names, rotation=45, ha="right")
    ax.set_yticks(list(range(len(summaries))))
    ax.set_yticklabels([summary["name"] for summary in summaries])
    ax.set_title("Property Presence Fraction Heatmap")
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Fraction of records with property")
    _save(fig, output_dir / "dataset_property_presence_heatmap.png")


def write_summary_json(summaries: list[dict[str, Any]], output_dir: Path) -> None:
    serializable: list[dict[str, Any]] = []
    for summary in summaries:
        serializable.append(
            {
                "name": summary["name"],
                "records_processed": summary["records"],
                "full_records": summary.get("full_records"),
                "average_property_slots_per_record": _mean_property_slots(summary),
                "unique_property_count": _unique_property_count(summary),
                "with_psmiles_fraction": _fraction(summary, "with_psmiles"),
                "with_pselfies_fraction": _fraction(summary, "with_pselfies"),
                "with_properties_fraction": _fraction(summary, "with_properties"),
                "with_process_fraction": _fraction(summary, "with_process"),
                "with_text_fraction": _fraction(summary, "with_text"),
                "with_year_fraction": _fraction(summary, "with_year"),
                "with_architecture_fraction": _fraction(summary, "with_architecture"),
                "top_properties": summary["property_counter"].most_common(20),
            }
        )
    (output_dir / "dataset_summary.json").write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    polyone = _load_polyone_summary(args.polyone_root, args.polyone_max_records)
    pi1m = _load_pi1m_summary(args.pi1m_root)
    openpoly = _load_openpoly_summary(args.openpoly_root)
    summaries = [polyone, pi1m, openpoly]

    plot_polyone_property_coverage(polyone, args.output_dir, args.max_top_properties)
    plot_polyone_structure_lengths(polyone, args.output_dir)
    plot_polyone_properties_per_record(polyone, args.output_dir)
    plot_dataset_record_counts(summaries, args.output_dir)
    plot_dataset_record_counts_log(summaries, args.output_dir)
    plot_dataset_property_density(summaries, args.output_dir)
    plot_dataset_property_diversity(summaries, args.output_dir)
    plot_dataset_top_property_overlap(summaries, args.output_dir, args.max_top_properties)
    plot_dataset_top_property_heatmap(summaries, args.output_dir, args.max_top_properties)
    write_summary_json(summaries, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
