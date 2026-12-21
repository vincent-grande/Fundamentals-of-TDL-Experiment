from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cosmx_nsclc_ccnn.data import CosmxManifestRow
from cosmx_nsclc_ccnn.training import SplitRows, refit_target_vectors_for_split


def _row(
    patch_id: str,
    group: str,
    *,
    nuisance: float,
    residual: float,
) -> CosmxManifestRow:
    return CosmxManifestRow(
        patch_path=Path(f"{patch_id}.npz"),
        patch_id=patch_id,
        sample_id=group,
        patient_id=group,
        fov_id="1",
        target="0",
        target_name="low",
        task_name="test",
        target_value=nuisance,
        split_group=group,
        extra_values={
            "example_raw": 2.0 + 3.0 * nuisance + residual,
            "example_resid": 999.0,
        },
    )


def test_split_target_transform_fits_only_actual_training_rows() -> None:
    split = SplitRows(
        train=[
            _row("train_1", "train_a", nuisance=0.0, residual=-1.0),
            _row("train_2", "train_a", nuisance=1.0, residual=-1.0),
            _row("train_3", "train_b", nuisance=0.0, residual=1.0),
            _row("train_4", "train_b", nuisance=1.0, residual=1.0),
        ],
        val=[_row("val", "validation", nuisance=2.0, residual=3.0)],
        test=[_row("test", "held_out", nuisance=-1.0, residual=-3.0)],
    )
    transformed, payload = refit_target_vectors_for_split(
        split,
        {
            "refit_residualizer_per_split": True,
            "raw_columns": ["example_raw"],
            "residual_columns": ["example_resid"],
            "control_columns": ["target_value"],
            "ridge_alpha": 0.0,
        },
    )

    train_values = np.asarray(
        [row.extra_values["example_resid"] for row in transformed.train]
    )
    assert train_values.mean() == pytest.approx(0.0, abs=1e-12)
    assert train_values.std() == pytest.approx(1.0, abs=1e-12)
    assert transformed.val[0].extra_values["example_resid"] == pytest.approx(3.0)
    assert transformed.test[0].extra_values["example_resid"] == pytest.approx(-3.0)

    assert split.val[0].extra_values["example_resid"] == 999.0
    assert split.test[0].extra_values["example_resid"] == 999.0
    assert payload is not None
    assert payload["train_groups"] == ["train_a", "train_b"]
    assert payload["val_groups"] == ["validation"]
    assert payload["test_groups"] == ["held_out"]


def test_split_target_transform_is_opt_in() -> None:
    split = SplitRows(
        train=[_row("train", "train", nuisance=0.0, residual=0.0)],
        val=[_row("val", "val", nuisance=0.0, residual=0.0)],
        test=[_row("test", "test", nuisance=0.0, residual=0.0)],
    )
    transformed, payload = refit_target_vectors_for_split(split, {})
    assert transformed is split
    assert payload is None
