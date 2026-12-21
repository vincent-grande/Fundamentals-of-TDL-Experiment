from __future__ import annotations

import hashlib
import shutil
import tarfile
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

FLAT_FILE_GLOBS = {
    "exprMat": "*exprMat_file.csv*",
    "metadata": "*metadata_file.csv*",
    "fov_positions": "*fov_positions_file.csv*",
}


@dataclass(frozen=True)
class DownloadSample:
    sample_id: str
    patient_id: str
    url: str
    archive_path: Path
    extract_dir: Path
    sha256: str | None = None
    expected_globs: dict[str, str] | None = None


def sha256_file(path: str | Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def extract_archive(archive_path: Path, extract_dir: Path) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    if archive_path.name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:gz") as archive:
            archive.extractall(extract_dir, filter="data")
        return
    raise ValueError(f"Unsupported CosMx archive format: {archive_path}")


def download_file(url: str, destination: Path, *, force: bool = False) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        return {
            "url": url,
            "path": str(destination),
            "downloaded": False,
            "size_bytes": int(destination.stat().st_size),
        }
    with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                shutil.copyfileobj(response, handle)
                length = response.headers.get("Content-Length")
                if length is not None and handle.tell() != int(length):
                    raise OSError(f"Incomplete download of {url}.")
            handle.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return {
        "url": url,
        "path": str(destination),
        "downloaded": True,
        "size_bytes": int(destination.stat().st_size),
    }


def _resolve_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = base_dir / path
    return path


def samples_from_config(config: dict[str, Any], config_path: Path) -> list[DownloadSample]:
    base_dir = config_path.resolve().parent
    raw_root = _resolve_path(
        config.get("paths", {}).get("raw_root", "data/cosmx_nsclc/raw"),
        base_dir,
    )
    archive_root = _resolve_path(
        config.get("paths", {}).get("archive_root", raw_root / "archives"),
        base_dir,
    )
    extract_root = _resolve_path(
        config.get("paths", {}).get("extract_root", raw_root / "extracted"),
        base_dir,
    )
    samples = []
    for row in config.get("samples", []):
        sample_id = str(row["sample_id"])
        archive_path = _resolve_path(
            row.get("archive_path", archive_root / f"{sample_id}.tar.gz"),
            base_dir,
        )
        extract_dir = _resolve_path(
            row.get("extract_dir", extract_root / sample_id),
            base_dir,
        )
        samples.append(
            DownloadSample(
                sample_id=sample_id,
                patient_id=str(row.get("patient_id") or sample_id.split("_Rep")[0]),
                url=str(row["url"]),
                archive_path=archive_path,
                extract_dir=extract_dir,
                sha256=row.get("sha256"),
                expected_globs=row.get("expected_globs"),
            )
        )
    if not samples:
        raise ValueError(f"No samples defined in {config_path}.")
    return samples


def _glob_one(root: Path, pattern: str) -> list[str]:
    return sorted(str(path) for path in root.rglob(pattern))


def process_download_sample(
    sample: DownloadSample,
    *,
    force: bool = False,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "sample_id": sample.sample_id,
        "patient_id": sample.patient_id,
        "url": sample.url,
        "archive_path": str(sample.archive_path),
        "extract_dir": str(sample.extract_dir),
        "status": "ok",
        "errors": [],
    }
    try:
        record["download"] = download_file(sample.url, sample.archive_path, force=force)
        digest = sha256_file(sample.archive_path)
        record["sha256"] = digest
        if sample.sha256 and digest.lower() != sample.sha256.lower():
            raise RuntimeError(
                f"sha256 mismatch for {sample.sample_id}: expected {sample.sha256}, got {digest}"
            )
        extract_archive(sample.archive_path, sample.extract_dir)
        expected = {**FLAT_FILE_GLOBS, **(sample.expected_globs or {})}
        record["expected_files"] = {
            key: _glob_one(sample.extract_dir, pattern) for key, pattern in expected.items()
        }
        missing = [key for key, matches in record["expected_files"].items() if not matches]
        if missing:
            raise RuntimeError(f"Missing expected file groups after extraction: {missing}")
    except Exception as exc:
        record["status"] = "error"
        record["errors"].append(str(exc))
    return record


def run_download_manifest(
    config: dict[str, Any],
    config_path: Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    manifest_samples = samples_from_config(config, config_path)
    records = [
        process_download_sample(sample, force=force)
        for sample in manifest_samples
    ]
    return {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "config": str(config_path),
        "n_samples": len(records),
        "n_ok": sum(record["status"] == "ok" for record in records),
        "n_error": sum(record["status"] != "ok" for record in records),
        "samples": records,
    }
