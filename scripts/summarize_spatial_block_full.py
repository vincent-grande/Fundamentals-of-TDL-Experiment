#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = {
    "ccnn": "Cell-region CCNN",
    "spatial_gat": "Spatial GAT",
    "deepset": "DeepSet",
}
MODEL_KINDS = {
    "ccnn": "cosmx_topo_patch_residual_rank2",
    "spatial_gat": "spatial_gat",
    "deepset": "deepset",
}
METRICS = {
    "primary_test_r2": "primary_interface_vector_r2_mean",
    "primary_test_mae": "primary_interface_vector_mae",
    "interface_contact_test_r2": "target_vector_interface_contact_resid_r2",
    "radial_gradient_test_r2": "target_vector_radial_gradient_resid_r2",
    "sector_asymmetry_test_r2": "target_vector_sector_asymmetry_resid_r2",
}
PRIMARY_TARGETS = ["interface_contact_resid", "sector_asymmetry_resid"]


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required source artifact is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return payload


def finite_float(value: object, *, field: str, path: Path) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} is not finite in {path}: {value!r}")
    return number


def load_records(results_root: Path) -> tuple[list[dict[str, object]], dict[str, object]]:
    records: list[dict[str, object]] = []
    common_scope: dict[str, object] | None = None

    for rotation in range(5):
        for family, family_label in FAMILIES.items():
            run_dir = results_root / f"rotation{rotation}" / f"{family}_seed42"
            result_path = run_dir / "result.json"
            checkpoint_path = run_dir / "checkpoint_summary.json"
            result = read_json(result_path)
            checkpoint = read_json(checkpoint_path)
            test = result.get("test")
            if not isinstance(test, dict):
                raise TypeError(f"Expected test metrics in {result_path}")

            if result.get("model_kind") != MODEL_KINDS[family]:
                raise ValueError(f"Unexpected model family in {result_path}")
            if int(result["split"]["rotation"]) != rotation:
                raise ValueError(f"Unexpected rotation in {result_path}")
            if int(checkpoint["epoch"]) < 1:
                raise ValueError(f"Invalid selected epoch in {checkpoint_path}")

            scope = {
                "n_patches": int(result["manifest_summary"]["n_patches"]),
                "n_samples": int(result["manifest_summary"]["n_samples"]),
                "n_patients": int(result["manifest_summary"]["n_patients"]),
                "n_fovs": int(result["manifest_summary"]["n_fovs"]),
                "protocol": str(result["split"]["protocol"]),
                "evaluation_scope": str(result["split"]["evaluation_scope"]),
                "tissue_key": str(result["split"]["tissue_key"]),
                "primary_targets": list(result["primary_target_vector_columns"]),
                "target_vector_columns": list(result["target_vector_columns"]),
            }
            if common_scope is None:
                common_scope = scope
            elif scope != common_scope:
                raise ValueError(
                    f"Data/protocol scope differs in {result_path}: {scope} != {common_scope}"
                )

            record: dict[str, object] = {
                "family": family,
                "family_label": family_label,
                "rotation": rotation,
                "selected_epoch": int(checkpoint["epoch"]),
            }
            for output_name, source_name in METRICS.items():
                record[output_name] = finite_float(
                    test[source_name], field=source_name, path=result_path
                )

            expected_primary_r2 = statistics.fmean(
                [
                    float(record["interface_contact_test_r2"]),
                    float(record["sector_asymmetry_test_r2"]),
                ]
            )
            if not math.isclose(
                float(record["primary_test_r2"]),
                expected_primary_r2,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError(f"Primary R2 is inconsistent with its two targets in {result_path}")
            records.append(record)

    if common_scope is None:
        raise RuntimeError(f"No records found under {results_root}")
    if common_scope["primary_targets"] != PRIMARY_TARGETS:
        raise ValueError(f"Unexpected primary targets: {common_scope['primary_targets']}")
    if common_scope["n_patches"] != 16384 or common_scope["n_samples"] != 8:
        raise ValueError(f"Unexpected full-confirmation scope: {common_scope}")
    return records, common_scope


def summarize(records: list[dict[str, object]]) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    for family, family_label in FAMILIES.items():
        selected = [row for row in records if row["family"] == family]
        rotations = sorted(int(row["rotation"]) for row in selected)
        if rotations != list(range(5)):
            raise ValueError(f"Expected rotations 0-4 for {family}; found {rotations}")
        summary: dict[str, object] = {
            "family": family,
            "family_label": family_label,
            "rotations": 5,
            "population_sd_ddof": 0,
        }
        for metric in METRICS:
            values = [float(row[metric]) for row in selected]
            summary[f"{metric}_mean"] = statistics.fmean(values)
            summary[f"{metric}_population_sd"] = statistics.pstdev(values)
        summaries.append(summary)
    return summaries


def load_audits(audit_root: Path, results_root: Path) -> list[dict[str, object]]:
    audits: list[dict[str, object]] = []
    expected_pairs = {"train_test": 0, "train_val": 0, "val_test": 0}

    for rotation in range(5):
        audit_path = audit_root / f"rotation{rotation}.split_protocol.json"
        audit = read_json(audit_path)
        shared_counts = dict(audit["post_guard_audit"]["shared_cell_id_counts"])
        if audit["protocol"] != "spatial_block_kfold" or int(audit["rotation"]) != rotation:
            raise ValueError(f"Unexpected protocol/rotation in {audit_path}")
        if audit["overlap_guard_requested"] != "exact_cell_ids":
            raise ValueError(f"Exact cell-ID guard was not requested in {audit_path}")
        if audit["overlap_guards_used"] != ["exact_cell_ids"]:
            raise ValueError(f"Exact cell-ID guard was not used exclusively in {audit_path}")
        if audit["post_guard_audit"]["passed"] is not True or shared_counts != expected_pairs:
            raise ValueError(f"Non-zero post-guard overlap in {audit_path}: {shared_counts}")

        for family in FAMILIES:
            run_audit_path = (
                results_root
                / f"rotation{rotation}"
                / f"{family}_seed42"
                / "split_protocol.json"
            )
            run_audit = read_json(run_audit_path)
            for field in ("protocol", "rotation", "final_counts", "dropped_counts"):
                if run_audit[field] != audit[field]:
                    raise ValueError(
                        f"Run audit disagrees with standalone audit for {field}: {run_audit_path}"
                    )
            if run_audit["post_guard_audit"] != audit["post_guard_audit"]:
                raise ValueError(f"Post-guard audit differs in {run_audit_path}")

        audits.append(
            {
                "rotation": rotation,
                "guard": "exact_cell_ids",
                "initial_counts": dict(audit["initial_counts"]),
                "dropped_counts": dict(audit["dropped_counts"]),
                "final_counts": dict(audit["final_counts"]),
                "shared_cell_id_counts": shared_counts,
                "passed": True,
            }
        )
    return audits


def pm(mean: object, sd: object) -> str:
    return f"{float(mean):+.4f} ± {float(sd):.4f}"


def render_markdown(payload: dict[str, object]) -> str:
    records = payload["records"]
    summaries = payload["summary"]
    audits = payload["overlap_audits"]
    assert isinstance(records, list) and isinstance(summaries, list) and isinstance(audits, list)

    lines = [
        "# CosMx spatial-block results",
        "",
        "These results use 16,384 patches across eight NSCLC samples and five spatial-block "
        "rotations at model seed 42. The primary metrics average interface contact and sector "
        "asymmetry on standardized residuals. Values are mean ± population standard deviation.",
        "",
        "## Per-rotation test results",
        "",
        "| Family | Rotation | Selected epoch | Primary R² | Primary MAE | Interface R² | Radial R² | Sector R² |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in records:
        lines.append(
            f"| {row['family_label']} | {row['rotation']} | {row['selected_epoch']} | "
            f"{float(row['primary_test_r2']):+.4f} | {float(row['primary_test_mae']):.4f} | "
            f"{float(row['interface_contact_test_r2']):+.4f} | "
            f"{float(row['radial_gradient_test_r2']):+.4f} | "
            f"{float(row['sector_asymmetry_test_r2']):+.4f} |"
        )

    lines.append("")
    return "\n".join(lines)


def build_payload(results_root: Path, audit_root: Path) -> dict[str, object]:
    records, scope = load_records(results_root)
    audits = load_audits(audit_root, results_root)
    return {
        "schema_version": 1,
        "title": "CosMx spatial-block results",
        "data_acknowledgment": "See DATA_SOURCE_AND_ACKNOWLEDGMENT.md.",
        "data_citation": "He et al. (2022), https://doi.org/10.1038/s41587-022-01483-z",
        "scope": scope,
        "statistics": {"rotations": 5, "standard_deviation": "population", "ddof": 0},
        "records": records,
        "summary": summarize(records),
        "overlap_audits": audits,
    }


def validate_payload(payload: dict[str, object]) -> None:
    """Recompute the statistics and verify the complete full-confirmation matrix."""
    if payload.get("schema_version") != 1:
        raise ValueError(f"Unsupported schema version: {payload.get('schema_version')}")
    records = payload.get("records")
    audits = payload.get("overlap_audits")
    if not isinstance(records, list) or len(records) != 15:
        raise ValueError("The full-confirmation report must contain 15 run records.")
    if not isinstance(audits, list) or len(audits) != 5:
        raise ValueError("The full-confirmation report must contain five overlap audits.")

    observed = {(str(row["family"]), int(row["rotation"])) for row in records}
    expected = {(family, rotation) for family in FAMILIES for rotation in range(5)}
    if observed != expected:
        raise ValueError(f"Incomplete family/rotation matrix: {sorted(observed)}")

    recomputed = summarize(records)
    if recomputed != payload.get("summary"):
        raise ValueError("The full-confirmation summary does not match the per-rotation records.")

    expected_pairs = {"train_test": 0, "train_val": 0, "val_test": 0}
    if sorted(int(row["rotation"]) for row in audits) != list(range(5)):
        raise ValueError("The full-confirmation overlap audits do not cover rotations 0-4.")
    for row in audits:
        if row.get("guard") != "exact_cell_ids" or row.get("passed") is not True:
            raise ValueError(f"Rotation {row.get('rotation')} did not pass the exact-ID guard.")
        if row.get("shared_cell_id_counts") != expected_pairs:
            raise ValueError(f"Rotation {row.get('rotation')} has cross-split shared cells.")

    scope = payload.get("scope")
    if not isinstance(scope, dict):
        raise TypeError("The full-confirmation report has no scope metadata.")
    if scope.get("n_patches") != 16384 or scope.get("n_samples") != 8:
        raise ValueError(f"Unexpected full-confirmation data scope: {scope}")
    if scope.get("protocol") != "spatial_block_kfold":
        raise ValueError(f"Unexpected full-confirmation split protocol: {scope.get('protocol')}")
    if scope.get("evaluation_scope") != "within_tissue_spatial_block":
        raise ValueError(f"Unexpected evaluation scope: {scope.get('evaluation_scope')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize the five spatial-block rotations.")
    reference = ROOT / "results/spatial_block_full/five_rotation_full_confirmation"
    output = ROOT / "outputs/spatial_block_full/summary"
    parser.add_argument(
        "--results-root", type=Path, default=ROOT / "outputs" / "spatial_block_full"
    )
    parser.add_argument(
        "--audit-root",
        type=Path,
        default=ROOT / "data" / "cosmx_nsclc" / "processed" / "spatial_full" / "folds",
    )
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate packaged statistics, audits, and rendered Markdown without live outputs.",
    )
    args = parser.parse_args()

    base = reference if args.check else output
    json_path = args.json or base.with_suffix(".json")
    markdown_path = args.markdown or base.with_suffix(".md")

    if args.check:
        payload = read_json(json_path)
        validate_payload(payload)
        markdown = render_markdown(payload)
        json_text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        expected = {markdown_path: markdown, json_path: json_text}
        for path, content in expected.items():
            if not path.is_file():
                raise FileNotFoundError(f"Packaged artifact is missing: {path}")
            if path.read_text(encoding="utf-8") != content:
                raise RuntimeError(f"Packaged artifact is stale: {path}")
        print("Full-data spatial-block confirmation artifacts are internally consistent and current.")
        return

    payload = build_payload(args.results_root.resolve(), args.audit_root.resolve())
    validate_payload(payload)
    markdown = render_markdown(payload)
    json_text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(markdown, encoding="utf-8")
    json_path.write_text(json_text, encoding="utf-8")
    print(f"Wrote {markdown_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
