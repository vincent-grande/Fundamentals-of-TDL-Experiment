#!/usr/bin/env python3
"""Download the public flat files and prepare patches and interface targets."""

import argparse
from pathlib import Path

from cosmx_nsclc_ccnn.conversion import prepare_no_leakage_patches, prepared_samples_from_config
from cosmx_nsclc_ccnn.download import run_download_manifest
from cosmx_nsclc_ccnn.interface_topology import build_interface_topology_manifest
from cosmx_nsclc_ccnn.utils import load_yaml, write_json

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/cosmx_nsclc/processed/spatial_full"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/download_all8.yaml")
    parser.add_argument("--output-dir", type=Path, default=PROCESSED)
    parser.add_argument("--workers", type=int, default=2, help="Parallel sample workers")
    parser.add_argument("--max-per-sample", type=int, default=2048)
    parser.add_argument("--skip-download", action="store_true", help="Use extracted flat files")
    args = parser.parse_args()
    if args.workers < 1 or args.max_per_sample < 1:
        parser.error("--workers and --max-per-sample must be positive")

    config_path = args.config.resolve()
    config = load_yaml(config_path)
    output_dir = args.output_dir.resolve()
    if not args.skip_download:
        audit = run_download_manifest(config, config_path)
        audit_path = output_dir / "download_audit.json"
        write_json(audit_path, audit)
        if audit["n_error"]:
            raise SystemExit(f"Download or extraction failed. See {audit_path}")

    samples = prepared_samples_from_config(config, config_path)
    patch_manifest = output_dir / "no_leakage_manifest_all8_sample.csv"
    targets = output_dir / "no_leakage_manifest_all8_interface_topology.csv"

    prepare_no_leakage_patches(
        samples,
        output_dir=output_dir / "no_leakage_patches_all8_sample",
        manifest_path=patch_manifest,
        split_mode="sample",
        max_per_sample=args.max_per_sample,
        num_workers=args.workers,
    )
    summary = build_interface_topology_manifest(
        manifest_path=patch_manifest,
        summary_path=patch_manifest.with_suffix(".summary.json"),
        output_manifest_path=targets,
        residualizer_path=targets.with_suffix(".residualizer.json"),
        output_summary_path=targets.with_suffix(".summary.json"),
    )
    print(f"Wrote {summary['n_patches']} patch records to {targets}")


if __name__ == "__main__":
    main()
