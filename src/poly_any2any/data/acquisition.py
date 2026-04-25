"""Public dataset acquisition helpers."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class DownloadedFile:
    path: str
    url: str
    size_bytes: int
    sha256: str


@dataclass
class AcquisitionResult:
    source_name: str
    status: str
    fetched_at_utc: str
    files: list[DownloadedFile] = field(default_factory=list)
    normalized_record_path: str | None = None
    record_count: int | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["files"] = [asdict(item) for item in self.files]
        return payload


def _download_file(
    url: str,
    destination: Path,
    *,
    verify: bool = True,
    chunk_size: int = 1 << 20,
) -> DownloadedFile:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        with requests.get(url, timeout=180, stream=True, verify=verify) as response:
            response.raise_for_status()
            with destination.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        handle.write(chunk)
    return DownloadedFile(
        path=str(destination),
        url=url,
        size_bytes=destination.stat().st_size,
        sha256=file_sha256(destination),
    )


def _jsonl_writer(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True))
            handle.write("\n")
            count += 1
    return count


def _safe_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (list, dict)):
        return value
    if isinstance(value, float) and math.isnan(value):
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        return value
    return value


def _normalize_row_dict(record: dict[str, Any]) -> dict[str, Any]:
    return {str(key): _safe_value(value) for key, value in record.items()}


def _write_manifest(source_dir: Path, result: AcquisitionResult) -> None:
    manifest_path = source_dir / "manifest.json"
    manifest_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")


def _fetch_openpoly_endpoint(endpoint: str, output_path: Path, page_size: int = 1000) -> int:
    page = 1
    count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        while True:
            url = f"https://cleanenergymaterials.cn/polymer/api/public/{endpoint}/?page={page}&page_size={page_size}"
            response = requests.get(url, timeout=180)
            response.raise_for_status()
            payload = response.json()
            records = payload.get("data", [])
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=True))
                handle.write("\n")
                count += 1
            if not payload.get("pagination", {}).get("has_next"):
                break
            page += 1
    return count


def _clone_repo(repo_url: str, destination: Path) -> DownloadedFile:
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(destination)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    revision = subprocess.check_output(
        ["git", "-C", str(destination), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    return DownloadedFile(
        path=str(destination),
        url=repo_url,
        size_bytes=0,
        sha256=revision,
    )


def fetch_pi1m(source_dir: Path) -> AcquisitionResult:
    original_dir = source_dir / "original"
    files = [
        _download_file("https://raw.githubusercontent.com/RUIMINMA1996/PI1M/master/PI1M.csv", original_dir / "PI1M.csv"),
        _download_file("https://raw.githubusercontent.com/RUIMINMA1996/PI1M/master/PI1M_v2.csv", original_dir / "PI1M_v2.csv"),
        _download_file("https://raw.githubusercontent.com/RUIMINMA1996/PI1M/master/README.md", original_dir / "README.md"),
        _download_file("https://raw.githubusercontent.com/RUIMINMA1996/PI1M/master/LICENSE", original_dir / "LICENSE"),
    ]
    jsonl_path = source_dir / "pi1m.jsonl"

    def records() -> Iterable[dict[str, Any]]:
        for chunk in pd.read_csv(original_dir / "PI1M_v2.csv", chunksize=100_000):
            for index, row in chunk.iterrows():
                record = _normalize_row_dict(row.to_dict())
                record["id"] = int(index) + 1
                yield record

    count = _jsonl_writer(jsonl_path, records())
    result = AcquisitionResult(
        source_name="pi1m",
        status="fetched",
        fetched_at_utc=utc_now_iso(),
        files=files,
        normalized_record_path=str(jsonl_path),
        record_count=count,
        notes=["Using PI1M_v2.csv as the canonical raw table because it contains the original SMILES plus SA Score."],
    )
    _write_manifest(source_dir, result)
    return result


def fetch_polymetrix(source_dir: Path) -> AcquisitionResult:
    original_dir = source_dir / "original"
    csv_file = _download_file(
        "https://zenodo.org/api/records/14980914/files/LAMALAB_CURATED_Tg_structured.csv/content",
        original_dir / "LAMALAB_CURATED_Tg_structured.csv",
    )
    jsonl_path = source_dir / "polymetrix.jsonl"
    frame = pd.read_csv(original_dir / "LAMALAB_CURATED_Tg_structured.csv")
    count = _jsonl_writer(
        jsonl_path,
        (
            {"id": int(index) + 1, **_normalize_row_dict(row)}
            for index, row in enumerate(frame.to_dict(orient="records"))
        ),
    )
    result = AcquisitionResult(
        source_name="polymetrix",
        status="fetched",
        fetched_at_utc=utc_now_iso(),
        files=[csv_file],
        normalized_record_path=str(jsonl_path),
        record_count=count,
        notes=["Stored the structured Tg table as JSONL records for the existing PolyMetriX loader."],
    )
    _write_manifest(source_dir, result)
    return result


def fetch_toporg(source_dir: Path) -> AcquisitionResult:
    original_dir = source_dir / "original"
    files = [
        _download_file("https://zenodo.org/api/records/10672434/files/rg2_SMILES.csv/content", original_dir / "rg2_SMILES.csv"),
        _download_file("https://zenodo.org/api/records/10672434/files/rg2.pickle/content", original_dir / "rg2.pickle"),
    ]
    jsonl_path = source_dir / "toporg.jsonl"
    frame = pd.read_csv(original_dir / "rg2_SMILES.csv")
    count = _jsonl_writer(
        jsonl_path,
        (
            {"id": int(index) + 1, **_normalize_row_dict(row)}
            for index, row in enumerate(frame.to_dict(orient="records"))
        ),
    )
    result = AcquisitionResult(
        source_name="toporg",
        status="fetched",
        fetched_at_utc=utc_now_iso(),
        files=files,
        normalized_record_path=str(jsonl_path),
        record_count=count,
        notes=["The CSV is used for loader-facing records; the pickle is preserved as the original simulation artifact."],
    )
    _write_manifest(source_dir, result)
    return result


def fetch_bigsmiles_conversion(source_dir: Path) -> AcquisitionResult:
    original_dir = source_dir / "original"
    original_dir.mkdir(parents=True, exist_ok=True)
    with_tg = _download_file("https://ndownloader.figshare.com/files/42507037", original_dir / "with_Tg.zip")
    without_tg = _download_file("https://ndownloader.figshare.com/files/42507043", original_dir / "without_Tg.zip")
    collection_metadata = requests.get("https://api.figshare.com/v2/collections/6858337", timeout=180).json()
    (original_dir / "collection_metadata.json").write_text(json.dumps(collection_metadata, indent=2), encoding="utf-8")

    def iter_records() -> Iterable[dict[str, Any]]:
        with zipfile.ZipFile(original_dir / "with_Tg.zip") as archive:
            for name in archive.namelist():
                raw = archive.read(name)
                for encoding in ("utf-8", "latin-1", "cp949"):
                    try:
                        text = raw.decode(encoding)
                        frame = pd.read_csv(StringIO(text))
                        break
                    except Exception:
                        frame = None
                if frame is None:
                    continue
                for index, row in enumerate(frame.to_dict(orient="records")):
                    yield {"id": f"{name}:{index}", **_normalize_row_dict(row)}

    jsonl_path = source_dir / "bigsmiles_conversion.jsonl"
    count = _jsonl_writer(jsonl_path, iter_records())
    result = AcquisitionResult(
        source_name="bigsmiles_conversion",
        status="fetched_partial",
        fetched_at_utc=utc_now_iso(),
        files=[with_tg, without_tg],
        normalized_record_path=str(jsonl_path),
        record_count=count,
        notes=[
            "The loader-facing JSONL is built from the verified with-Tg archive because it contains paired SMILES and BigSMILES columns.",
            "The 4.9M-record without-Tg archive is preserved raw but not expanded into JSONL to avoid an unnecessary 50-file blowup in the repo data directory.",
        ],
    )
    _write_manifest(source_dir, result)
    return result


def fetch_openpoly(source_dir: Path) -> AcquisitionResult:
    original_dir = source_dir / "original"
    experiment_count = _fetch_openpoly_endpoint("experiment-polymer-data", original_dir / "experiment_polymer_data.jsonl")
    calculated_polymer_count = _fetch_openpoly_endpoint(
        "calculated-polymer-data",
        original_dir / "calculated_polymer_data.jsonl",
    )
    calculated_monomer_count = _fetch_openpoly_endpoint(
        "calculated-monomer-data",
        original_dir / "calculated_monomer_data.jsonl",
    )
    loader_path = source_dir / "openpoly.jsonl"
    shutil.copyfile(original_dir / "experiment_polymer_data.jsonl", loader_path)
    files = [
        DownloadedFile(
            path=str(original_dir / "experiment_polymer_data.jsonl"),
            url="https://cleanenergymaterials.cn/polymer/api/public/experiment-polymer-data/",
            size_bytes=(original_dir / "experiment_polymer_data.jsonl").stat().st_size,
            sha256=file_sha256(original_dir / "experiment_polymer_data.jsonl"),
        ),
        DownloadedFile(
            path=str(original_dir / "calculated_polymer_data.jsonl"),
            url="https://cleanenergymaterials.cn/polymer/api/public/calculated-polymer-data/",
            size_bytes=(original_dir / "calculated_polymer_data.jsonl").stat().st_size,
            sha256=file_sha256(original_dir / "calculated_polymer_data.jsonl"),
        ),
        DownloadedFile(
            path=str(original_dir / "calculated_monomer_data.jsonl"),
            url="https://cleanenergymaterials.cn/polymer/api/public/calculated-monomer-data/",
            size_bytes=(original_dir / "calculated_monomer_data.jsonl").stat().st_size,
            sha256=file_sha256(original_dir / "calculated_monomer_data.jsonl"),
        ),
    ]
    result = AcquisitionResult(
        source_name="openpoly",
        status="fetched",
        fetched_at_utc=utc_now_iso(),
        files=files,
        normalized_record_path=str(loader_path),
        record_count=experiment_count,
        notes=[
            f"Stored {experiment_count} experimental polymer records for the current OpenPoly loader.",
            f"Also preserved {calculated_polymer_count} calculated polymer records and {calculated_monomer_count} calculated monomer records as raw JSONL snapshots.",
        ],
    )
    _write_manifest(source_dir, result)
    return result


def fetch_omg(source_dir: Path) -> AcquisitionResult:
    original_dir = source_dir / "original"
    original_dir.mkdir(parents=True, exist_ok=True)
    record_metadata = requests.get("https://zenodo.org/api/records/7556992", timeout=180).json()
    (original_dir / "zenodo_record.json").write_text(json.dumps(record_metadata, indent=2), encoding="utf-8")
    files = [
        _download_file("https://zenodo.org/api/records/7556992/files/OMG_monomers_CRU.zip/content", original_dir / "OMG_monomers_CRU.zip"),
        _download_file(
            "https://zenodo.org/api/records/7556992/files/TheJacksonLab/OpenMacromolecularGenome-v1.0b.zip/content",
            original_dir / "OpenMacromolecularGenome-v1.0b.zip",
        ),
    ]
    result = AcquisitionResult(
        source_name="omg",
        status="fetched_raw_only",
        fetched_at_utc=utc_now_iso(),
        files=files,
        notes=[
            "The public Zenodo archives were downloaded intact.",
            "A loader-facing JSONL is not generated yet because the archive contains multiple corpus slices that still need a deterministic schema adapter.",
        ],
    )
    _write_manifest(source_dir, result)
    return result


def fetch_khazana(source_dir: Path) -> AcquisitionResult:
    original_dir = source_dir / "original"
    file_info = _download_file(
        "https://khazana.gatech.edu/download/2016_SD_Huan/PLMDB_03102016.zip",
        original_dir / "PLMDB_03102016.zip",
        verify=False,
    )
    result = AcquisitionResult(
        source_name="khazana",
        status="fetched_raw_only",
        fetched_at_utc=utc_now_iso(),
        files=[file_info],
        notes=[
            "Fetched the public PLMDB archive from Khazana with TLS verification disabled because the site certificate chain fails in this environment.",
            "The downloaded archive is primarily a CIF bundle, so no loader-facing JSONL is generated yet.",
        ],
    )
    _write_manifest(source_dir, result)
    return result


def fetch_htp_md(source_dir: Path) -> AcquisitionResult:
    result = AcquisitionResult(
        source_name="htp_md",
        status="blocked_auth",
        fetched_at_utc=utc_now_iso(),
        notes=["The HTP-MD site currently advertises mandatory sign-in through Cognito/Amplify; no public bulk dataset URL was identified."],
    )
    _write_manifest(source_dir, result)
    return result


def fetch_radonpy(source_dir: Path) -> AcquisitionResult:
    original_dir = source_dir / "original"
    file_info = _download_file(
        "https://raw.githubusercontent.com/RadonPy/RadonPy/develop/data/PI1070.csv",
        original_dir / "PI1070.csv",
    )
    frame = pd.read_csv(original_dir / "PI1070.csv")
    jsonl_path = source_dir / "radonpy.jsonl"
    count = _jsonl_writer(
        jsonl_path,
        (_normalize_row_dict(row) for row in frame.to_dict(orient="records")),
    )
    result = AcquisitionResult(
        source_name="radonpy",
        status="fetched",
        fetched_at_utc=utc_now_iso(),
        files=[file_info],
        normalized_record_path=str(jsonl_path),
        record_count=count,
        notes=["Using the public `PI1070.csv` benchmark table from the RadonPy repository."],
    )
    _write_manifest(source_dir, result)
    return result


def fetch_polyone(source_dir: Path) -> AcquisitionResult:
    original_dir = source_dir / "original"
    file_info = _download_file(
        "https://zenodo.org/records/7124188/files/polyOne_cu.parquet?download=1",
        original_dir / "polyOne_cu.parquet",
    )
    jsonl_path = source_dir / "polyone.jsonl"

    def records() -> Iterable[dict[str, Any]]:
        frame = pd.read_parquet(original_dir / "polyOne_cu.parquet")
        for index, row in enumerate(frame.to_dict(orient="records")):
            yield {"id": int(index) + 1, **_normalize_row_dict(row)}

    count = _jsonl_writer(jsonl_path, records())
    result = AcquisitionResult(
        source_name="polyone",
        status="fetched",
        fetched_at_utc=utc_now_iso(),
        files=[file_info],
        normalized_record_path=str(jsonl_path),
        record_count=count,
        notes=["The public Zenodo parquet is expanded to loader-facing JSONL for direct normalization."],
    )
    _write_manifest(source_dir, result)
    return result


def fetch_polyone_100m(source_dir: Path) -> AcquisitionResult:
    record_url = "https://zenodo.org/api/records/7766806"
    response = requests.get(record_url, timeout=180)
    response.raise_for_status()
    payload = response.json()
    original_dir = source_dir / "original"
    files: list[DownloadedFile] = []
    for item in payload["files"]:
        files.append(_download_file(item["links"]["self"], original_dir / item["key"]))
    result = AcquisitionResult(
        source_name="polyone_100m",
        status="fetched",
        fetched_at_utc=utc_now_iso(),
        files=files,
        normalized_record_path=None,
        record_count=100_000_000,
        notes=[
            "Fetched Zenodo record 7766806: polyOne Data Set - 100 million hypothetical polymers including 29 properties.",
            "The loader reads the polyOne_*.parquet shards directly; no intermediate JSONL is generated for this release.",
        ],
    )
    _write_manifest(source_dir, result)
    return result


def fetch_polyverse(source_dir: Path) -> AcquisitionResult:
    repo_dir = source_dir / "repo"
    file_info = _clone_repo("https://github.com/Ramprasad-Group/polyVERSE", repo_dir)
    result = AcquisitionResult(
        source_name="polyverse",
        status="fetched_raw_only",
        fetched_at_utc=utc_now_iso(),
        files=[file_info],
        notes=["Cloned the public polyVERSE repository as the raw dataset source. A unified schema adapter is still pending because the repo bundles multiple distinct sub-datasets."],
    )
    _write_manifest(source_dir, result)
    return result


def fetch_polyinfo(source_dir: Path) -> AcquisitionResult:
    result = AcquisitionResult(
        source_name="polyinfo",
        status="manual_compliance",
        fetched_at_utc=utc_now_iso(),
        notes=["PoLyInfo remains manual-only in this repo to avoid prohibited scraping workflows."],
    )
    _write_manifest(source_dir, result)
    return result


def fetch_polymer_gas_separation_membrane_db(source_dir: Path) -> AcquisitionResult:
    result = AcquisitionResult(
        source_name="polymer_gas_separation_membrane_db",
        status="manual_access",
        fetched_at_utc=utc_now_iso(),
        notes=[
            "A stable public bulk download endpoint for the named membrane database was not identified.",
            "Best public landing page found: https://research.csiro.au/virtualscreening/membrane-database-polymer-gas-separation-membranes/",
            "Bulk-downloadable alternative identified but not substituted automatically: https://data.caltech.edu/records/hend5-jzt61",
        ],
    )
    _write_manifest(source_dir, result)
    return result


def fetch_big_external_corpus(source_dir: Path, *, source_name: str, note: str) -> AcquisitionResult:
    result = AcquisitionResult(
        source_name=source_name,
        status="skipped_huge_external_corpus",
        fetched_at_utc=utc_now_iso(),
        notes=[note],
    )
    _write_manifest(source_dir, result)
    return result


FETCHERS = {
    "pi1m": fetch_pi1m,
    "polymetrix": fetch_polymetrix,
    "toporg": fetch_toporg,
    "bigsmiles_conversion": fetch_bigsmiles_conversion,
    "openpoly": fetch_openpoly,
    "omg": fetch_omg,
    "khazana": fetch_khazana,
    "htp_md": fetch_htp_md,
    "radonpy": fetch_radonpy,
    "polyone": fetch_polyone,
    "polyone_100m": fetch_polyone_100m,
    "polyverse": fetch_polyverse,
    "polyinfo": fetch_polyinfo,
    "polymer_gas_separation_membrane_db": fetch_polymer_gas_separation_membrane_db,
    "pubchem": lambda source_dir: fetch_big_external_corpus(
        source_dir,
        source_name="pubchem",
        note="PubChem is intentionally not mirrored wholesale by this command; use the official FTP/API for scoped monomer grounding jobs.",
    ),
    "openalex": lambda source_dir: fetch_big_external_corpus(
        source_dir,
        source_name="openalex",
        note="OpenAlex is a very large corpus. Use the official snapshot/API for scoped literature linkage jobs instead of mirroring it here by default.",
    ),
    "uspto_bulk": lambda source_dir: fetch_big_external_corpus(
        source_dir,
        source_name="uspto_bulk",
        note="USPTO bulk is very large and versioned independently. This command records the source but does not mirror the full corpus by default.",
    ),
    "uspto_llm": lambda source_dir: fetch_big_external_corpus(
        source_dir,
        source_name="uspto_llm",
        note="USPTO-LLM requires a separate acquisition path and is not mirrored automatically by this command.",
    ),
}


def fetch_sources(data_root: Path, source_names: list[str]) -> dict[str, dict[str, Any]]:
    raw_root = data_root / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, Any]] = {}
    for source_name in source_names:
        source_dir = raw_root / source_name
        fetcher = FETCHERS.get(source_name)
        if fetcher is None:
            result = AcquisitionResult(
                source_name=source_name,
                status="unsupported",
                fetched_at_utc=utc_now_iso(),
                notes=["No acquisition handler is defined for this source."],
            )
            source_dir.mkdir(parents=True, exist_ok=True)
            _write_manifest(source_dir, result)
        else:
            source_dir.mkdir(parents=True, exist_ok=True)
            result = fetcher(source_dir)
        summary[source_name] = result.to_dict()
    summary_path = raw_root / "acquisition_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
