#!/usr/bin/env python3
"""Write a spatial-block rotation and report cell overlap across its splits."""

import argparse
import json
from pathlib import Path

from cosmx_nsclc_ccnn.spatial_split import write_spatial_fold_manifest
from cosmx_nsclc_ccnn.utils import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--rotation", type=int, help="Override the spatial-block rotation")
    parser.add_argument("--output-manifest", type=Path)
    parser.add_argument("--diagnostics", type=Path)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_yaml(config_path)
    split = config["split"]
    if split["protocol"] != "spatial_block_kfold":
        parser.error("config split.protocol must be spatial_block_kfold")
    if args.rotation is not None:
        split["rotation"] = args.rotation
    rotation = split.get("rotation", 0)

    paths = config["paths"]
    source = config_path.parent / paths["manifest"]
    output = args.output_manifest or (
        config_path.parent / paths["output_manifest"].replace("{rotation}", str(rotation))
    )
    diagnostics = args.diagnostics or output.with_suffix(".split_protocol.json")
    summary = write_spatial_fold_manifest(
        source_manifest_path=source.resolve(),
        output_manifest_path=output.resolve(),
        diagnostics_path=diagnostics.resolve(),
        config=split,
    )
    print(json.dumps(summary["post_guard_audit"], indent=2))


if __name__ == "__main__":
    main()
