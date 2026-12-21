from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from cosmx_nsclc_ccnn.interface_topology import (
    RAW_TARGET_COLUMNS,
    RESIDUAL_TARGET_COLUMNS,
    compute_patch_targets,
)

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_TARGETS = [
    "interface_contact_resid",
    "radial_gradient_resid",
    "sector_asymmetry_resid",
]
EXPECTED_PRIMARY = [
    "interface_contact_resid",
    "sector_asymmetry_resid",
]
EXPECTED_WEIGHTS = {
    "interface_contact_resid": 1.0,
    "radial_gradient_resid": 0.25,
    "sector_asymmetry_resid": 1.0,
}


def test_target_preparation_defines_exactly_three_descriptors() -> None:
    assert list(RAW_TARGET_COLUMNS) == [
        "interface_contact_raw",
        "radial_gradient_raw",
        "sector_asymmetry_raw",
    ]
    assert list(RESIDUAL_TARGET_COLUMNS) == EXPECTED_TARGETS


def test_patch_target_builder_emits_only_three_descriptors(tmp_path: Path) -> None:
    patch_path = tmp_path / "patch.npz"
    cell_count = 12
    marker_names = np.asarray(["Mean.PanCK", "Mean.CD45", "Mean.CD3"], dtype=np.str_)
    marker_values = np.zeros((cell_count, 3), dtype=np.float32)
    marker_values[:4, 0] = 2.0
    marker_values[4:8, 1:] = 2.0
    angles = np.linspace(0.0, 2.0 * np.pi, cell_count, endpoint=False)
    coords = np.column_stack([np.cos(angles), np.sin(angles)]).astype(np.float32)
    np.savez_compressed(
        patch_path,
        cover_marker_names=marker_names,
        cover_marker_values=marker_values,
        cell_coords=coords,
        mask=np.ones(cell_count, dtype=bool),
    )

    targets = compute_patch_targets(
        patch_path,
        sample_id="sample",
        thresholds={"sample": {"tumor": 1.0, "immune": 1.0}},
        k_neighbors=3,
        sector_count=4,
    )
    assert set(targets) == {
        "interface_contact_raw",
        "radial_gradient_raw",
        "sector_asymmetry_raw",
        "patch_tumor_fraction",
        "patch_immune_fraction",
    }
    assert all(np.isfinite(value) for value in targets.values())


def test_spatial_block_full_publication_matrix_and_summary() -> None:
    config_root = ROOT / "configs" / "spatial_block_full"
    folds = yaml.safe_load((config_root / "folds.yaml").read_text(encoding="utf-8"))
    assert folds["split"]["k_folds"] == 5
    assert folds["split"]["overlap_guard"] == "exact_cell_ids"
    assert "{rotation}" in folds["paths"]["output_manifest"]

    models = {
        "ccnn": "cosmx_topo_patch_residual_rank2",
        "spatial_gat": "spatial_gat",
        "deepset": "deepset",
    }
    for family, kind in models.items():
        raw = yaml.safe_load((config_root / f"{family}.yaml").read_text(encoding="utf-8"))
        assert raw["model"]["kind"] == kind
        assert raw["split"] == folds["split"]
        assert raw["paths"]["manifest"] == folds["paths"]["manifest"]
        assert raw["paths"]["output_dir"].endswith(f"rotation{{rotation}}/{family}_seed42")

        assert raw["experiment"]["seed"] == 42
        assert raw["paths"]["manifest"].endswith(
            "spatial_full/no_leakage_manifest_all8_interface_topology.csv"
        )
        assert raw["split"]["protocol"] == "spatial_block_kfold"
        assert raw["split"]["overlap_guard"] == "exact_cell_ids"
        assert raw["target_vector"]["columns"] == EXPECTED_TARGETS
        assert raw["target_vector"]["raw_columns"] == [
            "interface_contact_raw",
            "radial_gradient_raw",
            "sector_asymmetry_raw",
        ]
        assert raw["target_vector"]["residual_columns"] == EXPECTED_TARGETS
        assert raw["target_vector"]["primary_columns"] == EXPECTED_PRIMARY
        assert raw["target_vector"]["loss_weights"] == EXPECTED_WEIGHTS
        assert raw["target_vector"]["refit_residualizer_per_split"] is True
        assert raw["training"]["target_vector_loss"] == "mse"
        assert raw["training"]["selection_metric"] == "primary_interface_vector_r2_mean"
        assert raw["training"]["selection_direction"] == "maximize"

    report = json.loads(
        (ROOT / "results" / "spatial_block_full" / "five_rotation_full_confirmation.json")
        .read_text(encoding="utf-8")
    )
    assert report["scope"]["n_patches"] == 16_384
    assert report["scope"]["n_samples"] == 8
    assert report["scope"]["target_vector_columns"] == EXPECTED_TARGETS
    assert report["scope"]["primary_targets"] == EXPECTED_PRIMARY
    assert len(report["records"]) == 15
    assert len(report["overlap_audits"]) == 5
    for audit in report["overlap_audits"]:
        assert audit["passed"] is True
        assert audit["shared_cell_id_counts"] == {
            "train_test": 0,
            "train_val": 0,
            "val_test": 0,
        }

    by_family = {row["family"]: row for row in report["summary"]}
    expected = {
        "ccnn": (0.38951622285195436, 0.1834003867288974, 0.5920273318716974),
        "spatial_gat": (0.2552688102575954, 0.08459273021457202, 0.6801422527748038),
        "deepset": (0.27670099761233535, 0.08712706668728129, 0.6711302221490316),
    }
    for family, (r2_mean, r2_sd, mae_mean) in expected.items():
        observed = by_family[family]
        assert observed["rotations"] == 5
        assert observed["primary_test_r2_mean"] == pytest.approx(r2_mean)
        assert observed["primary_test_r2_population_sd"] == pytest.approx(r2_sd)
        assert observed["primary_test_mae_mean"] == pytest.approx(mae_mean)


def test_notebook_contains_executed_examples() -> None:
    notebook_path = ROOT / "notebooks" / "01_cosmx_interface_topology.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_cells = [
        cell for cell in notebook.get("cells", []) if cell.get("cell_type") == "code"
    ]
    assert all(cell.get("execution_count") is not None for cell in code_cells)
    assert not [
        output
        for cell in code_cells
        for output in cell.get("outputs", [])
        if output.get("output_type") == "error"
    ]

    serialized = notebook_path.read_text(encoding="utf-8").lower()
    assert "the three geometric descriptors" in serialized
    assert "five_rotation_full_confirmation.json" in serialized
    assert str(Path.home()).lower() not in serialized
