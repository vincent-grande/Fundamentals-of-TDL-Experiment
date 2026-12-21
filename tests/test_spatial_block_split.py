from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cosmx_nsclc_ccnn.conversion import _cell_keys_for_npz
from cosmx_nsclc_ccnn.data import CosmxManifestRow
from cosmx_nsclc_ccnn.spatial_split import (
    SPATIAL_BLOCK_FOLD_COLUMN,
    assign_spatial_blocks,
    make_spatial_block_kfold_split,
    write_spatial_fold_manifest,
)
from cosmx_nsclc_ccnn.training import (
    SplitRows,
    _result_split_metadata,
    split_rows_from_config,
)


def _row(
    tmp_path: Path,
    *,
    tissue: str,
    index: int,
    x: float,
    y: float = 0.0,
    radius: float = 1.0,
    cell_keys: tuple[str, ...] | None = None,
) -> CosmxManifestRow:
    patch_id = f"{tissue}_{index:03d}"
    path = tmp_path / f"{patch_id}.npz"
    payload: dict[str, np.ndarray] = {
        "cell_coords": np.asarray([[0.0, 0.0], [radius, 0.0]], dtype=np.float32),
        "mask": np.ones(2, dtype=bool),
    }
    if cell_keys is not None:
        payload["cell_keys"] = np.asarray(cell_keys)
    np.savez(path, **payload)
    return CosmxManifestRow(
        patch_path=path,
        patch_id=patch_id,
        sample_id=tissue,
        patient_id=tissue,
        fov_id="1",
        target="0",
        target_name="low",
        task_name="test",
        center_cell_key=f"{tissue}::{index}",
        center_x_global_px=x,
        center_y_global_px=y,
        split_group=tissue,
    )


def _fold(row: CosmxManifestRow) -> int:
    return int(row.extra_values[SPATIAL_BLOCK_FOLD_COLUMN])


def test_five_spatial_blocks_are_contiguous_and_input_order_independent(tmp_path: Path) -> None:
    rows = [
        _row(tmp_path, tissue=tissue, index=i, x=float(i * 10), cell_keys=(f"{tissue}:{i}",))
        for tissue in ("tissue_a", "tissue_b")
        for i in range(25)
    ]
    first, counts = assign_spatial_blocks(rows, k_folds=5, tissue_key="sample_id")
    second, _ = assign_spatial_blocks(list(reversed(rows)), k_folds=5, tissue_key="sample_id")

    assert counts == {
        "tissue_a": {str(fold): 5 for fold in range(5)},
        "tissue_b": {str(fold): 5 for fold in range(5)},
    }
    assert {row.patch_id: _fold(row) for row in first} == {
        row.patch_id: _fold(row) for row in second
    }
    for tissue in ("tissue_a", "tissue_b"):
        for fold in range(5):
            indices = sorted(
                int(row.patch_id.rsplit("_", 1)[1])
                for row in first
                if row.sample_id == tissue and _fold(row) == fold
            )
            assert indices == list(range(indices[0], indices[-1] + 1))


def test_rotation_uses_three_train_one_validation_and_one_test_fold(tmp_path: Path) -> None:
    rows = [
        _row(tmp_path, tissue="tissue", index=i, x=float(i * 10), cell_keys=(f"cell:{i}",))
        for i in range(25)
    ]
    (train, val, test), metadata = make_spatial_block_kfold_split(
        rows,
        {
            "k_folds": 5,
            "rotation": 2,
            "tissue_key": "sample_id",
            "overlap_guard": "exact_cell_ids",
        },
    )

    assert {_fold(row) for row in train} == {0, 1, 4}
    assert {_fold(row) for row in val} == {3}
    assert {_fold(row) for row in test} == {2}
    assert (len(train), len(val), len(test)) == (15, 5, 5)
    assert metadata["train_folds"] == [0, 1, 4]
    assert metadata["val_fold"] == 3
    assert metadata["test_fold"] == 2
    assert metadata["partition_before_split_assignment"] is True


def test_exact_cell_guard_removes_lower_priority_overlap(tmp_path: Path) -> None:
    rows = []
    for i in range(10):
        keys = (f"cell:{i}",)
        # Fold 1 is validation when rotation=0. Its first row shares a cell with test fold 0.
        if i == 2:
            keys = ("cell:1", "cell:2")
        rows.append(_row(tmp_path, tissue="tissue", index=i, x=float(i * 100), cell_keys=keys))

    (train, val, test), metadata = make_spatial_block_kfold_split(
        rows,
        {"k_folds": 5, "rotation": 0, "overlap_guard": "auto"},
    )

    assert "tissue_002" not in {row.patch_id for row in val}
    assert metadata["overlap_guards_used"] == ["exact_cell_ids"]
    assert metadata["dropped_counts"] == {"train": 0, "val": 1, "test": 0}
    assert train and val and test


def test_missing_cell_ids_fall_back_to_conservative_center_distance(tmp_path: Path) -> None:
    rows = [
        _row(tmp_path, tissue="tissue", index=i, x=float(i * 10), radius=6.0)
        for i in range(25)
    ]
    (train, val, test), metadata = make_spatial_block_kfold_split(
        rows,
        {"k_folds": 5, "rotation": 0, "overlap_guard": "auto"},
    )

    assert metadata["overlap_guards_used"] == ["center_distance_patch_extent"]
    assert metadata["dropped_counts"]["train"] > 0
    assert metadata["dropped_counts"]["val"] > 0
    protected = [*val, *test]
    for train_row in train:
        for held_out_row in protected:
            assert abs(train_row.center_x_global_px - held_out_row.center_x_global_px) > 12.0
    for val_row in val:
        for test_row in test:
            assert abs(val_row.center_x_global_px - test_row.center_x_global_px) > 12.0


def test_spatial_split_requires_global_patch_centers(tmp_path: Path) -> None:
    rows = [
        replace(
            _row(tmp_path, tissue="tissue", index=i, x=float(i)),
            center_x_global_px=None,
            center_y_global_px=None,
        )
        for i in range(5)
    ]
    with pytest.raises(ValueError, match="missing finite center_x_global_px"):
        assign_spatial_blocks(rows, k_folds=5)


def test_existing_group_held_out_protocol_remains_group_disjoint(tmp_path: Path) -> None:
    rows = [
        _row(tmp_path, tissue=f"tissue_{i}", index=i, x=float(i)) for i in range(6)
    ]
    split = split_rows_from_config(
        rows,
        {
            "protocol": "group_held_out",
            "use_manifest_splits": False,
            "seed": 41,
            "val_fraction": 0.2,
            "test_fraction": 0.2,
        },
    )

    train_groups = {row.group_id for row in split.train}
    val_groups = {row.group_id for row in split.val}
    test_groups = {row.group_id for row in split.test}
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)


def test_fold_manifest_writer_preserves_research_columns_and_writes_audit(
    tmp_path: Path,
) -> None:
    rows = [
        _row(
            tmp_path,
            tissue="tissue",
            index=i,
            x=float(i * 10),
            cell_keys=(f"cell:{i}",),
        )
        for i in range(25)
    ]
    source = tmp_path / "source.csv"
    fieldnames = [
        "patch_path",
        "patch_id",
        "sample_id",
        "patient_id",
        "fov_id",
        "target",
        "target_name",
        "task_name",
        "center_cell_key",
        "center_x_global_px",
        "center_y_global_px",
        "split_group",
        "research_target",
    ]
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow(
                {
                    "patch_path": row.patch_path.name,
                    "patch_id": row.patch_id,
                    "sample_id": row.sample_id,
                    "patient_id": row.patient_id,
                    "fov_id": row.fov_id,
                    "target": row.target,
                    "target_name": row.target_name,
                    "task_name": row.task_name,
                    "center_cell_key": row.center_cell_key,
                    "center_x_global_px": row.center_x_global_px,
                    "center_y_global_px": row.center_y_global_px,
                    "split_group": row.split_group,
                    "research_target": f"{i / 10:.1f}",
                }
            )

    output = tmp_path / "folds" / "rotation0.csv"
    diagnostics = tmp_path / "folds" / "rotation0.json"
    summary = write_spatial_fold_manifest(
        source_manifest_path=source,
        output_manifest_path=output,
        diagnostics_path=diagnostics,
        config={
            "protocol": "spatial_block_kfold",
            "k_folds": 5,
            "rotation": 0,
            "tissue_key": "sample_id",
            "overlap_guard": "auto",
        },
    )

    with output.open("r", encoding="utf-8", newline="") as handle:
        written = list(csv.DictReader(handle))
    assert len(written) == 25
    assert {row["split"] for row in written} == {"train", "val", "test"}
    assert {int(row[SPATIAL_BLOCK_FOLD_COLUMN]) for row in written} == set(range(5))
    assert written[7]["research_target"] == "0.7"
    assert (output.parent / written[0]["patch_path"]).resolve() == rows[0].patch_path.resolve()

    payload = json.loads(diagnostics.read_text(encoding="utf-8"))
    assert payload == summary
    assert payload["post_guard_audit"]["passed"] is True
    assert payload["post_guard_audit"]["shared_cell_id_counts"] == {
        "train_test": 0,
        "train_val": 0,
        "val_test": 0,
    }
    assert payload["output_rows"] == 25


def test_generated_audit_cell_keys_load_without_pickle(tmp_path: Path) -> None:
    table = pd.DataFrame(
        {"cell_key": ["sample::1::10", "sample::1::20", "sample::2::300"]}
    )
    generated = _cell_keys_for_npz(table, np.asarray([2, 0], dtype=np.int64))

    assert generated.dtype.kind == "U"
    path = tmp_path / "generated_patch.npz"
    np.savez_compressed(path, cell_keys=generated)
    with np.load(path, allow_pickle=False) as payload:
        loaded = payload["cell_keys"]

    assert loaded.dtype.kind == "U"
    assert loaded.tolist() == ["sample::2::300", "sample::1::10"]


def test_spatial_result_metadata_reports_within_tissue_scope_and_overlap_audit(
    tmp_path: Path,
) -> None:
    split = SplitRows(
        train=[_row(tmp_path, tissue="tissue", index=0, x=0.0)],
        val=[_row(tmp_path, tissue="tissue", index=1, x=10.0)],
        test=[_row(tmp_path, tissue="tissue", index=2, x=20.0)],
    )
    metadata = _result_split_metadata(
        split,
        {
            "protocol": "spatial_block_kfold",
            "tissue_key": "sample_id",
            "rotation": 1,
            "train_folds": [0, 3, 4],
            "val_fold": 2,
            "test_fold": 1,
            "overlap_guards_used": ["exact_cell_ids"],
            "buffer_distance_px": 0.0,
            "post_guard_audit": {
                "passed": True,
                "shared_cell_id_counts": {
                    "train_val": 0,
                    "train_test": 0,
                    "val_test": 0,
                },
            },
        },
    )

    assert metadata["evaluation_scope"] == "within_tissue_spatial_block"
    assert metadata["group_disjoint"] is False
    assert metadata["protocol"] == "spatial_block_kfold"
    assert metadata["tissue_key"] == "sample_id"
    assert metadata["rotation"] == 1
    assert metadata["overlap_audit"] == {
        "passed": True,
        "guards_used": ["exact_cell_ids"],
        "buffer_distance_px": 0.0,
        "shared_cell_id_counts": {
            "train_val": 0,
            "train_test": 0,
            "val_test": 0,
        },
    }


def test_group_held_out_result_metadata_remains_group_disjoint(tmp_path: Path) -> None:
    split = SplitRows(
        train=[_row(tmp_path, tissue="train", index=0, x=0.0)],
        val=[_row(tmp_path, tissue="val", index=1, x=10.0)],
        test=[_row(tmp_path, tissue="test", index=2, x=20.0)],
    )
    metadata = _result_split_metadata(
        split,
        {"protocol": "group_held_out", "seed": 41},
    )

    assert metadata == {
        "train": 1,
        "val": 1,
        "test": 1,
        "protocol": "group_held_out",
        "evaluation_scope": "biological_group_held_out",
        "group_disjoint": True,
    }
