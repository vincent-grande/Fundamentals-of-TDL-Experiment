from __future__ import annotations

from pathlib import Path


def test_data_source_is_explicitly_acknowledged() -> None:
    root = Path(__file__).resolve().parents[1]
    acknowledgment = (root / "DATA_SOURCE_AND_ACKNOWLEDGMENT.md").read_text(encoding="utf-8")
    required = [
        "CosMx SMI NSCLC FFPE Dataset",
        "NanoString Technologies",
        "Bruker Spatial Biology",
        "10.1038/s41587-022-01483-z",
        "configs/download_all8.yaml",
    ]
    for text in required:
        assert text in acknowledgment
