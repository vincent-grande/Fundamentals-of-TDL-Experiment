from __future__ import annotations

import csv
import gc
import json
import os
import time
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .complex import (
    CosmxComplex,
    CoverConfig,
    CoverSpec,
    _knn_graph_and_density,
    _normalize_expression,
    _rank1_features,
    build_complex,
    fit_cover_spec,
    region_type_feature_dim,
)
from .metrics import classification_metrics
from .utils import set_seed, write_json

from .data import CosmxManifestRow, load_patch
from .interface_topology import (
    CONTROL_COLUMNS,
    RAW_TARGET_COLUMNS,
    RESIDUAL_TARGET_COLUMNS,
    fit_residualizer,
)
from .models import build_model
from .spatial_split import SPATIAL_BLOCK_FOLD_COLUMN, make_spatial_block_kfold_split

PRIMARY_INPUT_KEYS = frozenset(
    {
        "x0",
        "coords",
        "rank1_edge_index",
        "rank1_features",
        "membership",
        "rank2_edge_index",
        "rank2_features",
        "region_stats",
        "region_type_features",
        "center_neighbor_region_mask",
        "center_neighbor_pair_region_mask",
        "target",
        "target_value",
        "target_vector",
    }
)
RANK2_BATCH_KEYS = (
    "x0",
    "coords",
    "rank1_edge_index",
    "rank1_features",
    "membership",
    "rank2_edge_index",
    "rank2_features",
    "region_stats",
    "region_type_features",
    "center_neighbor_region_mask",
    "center_neighbor_pair_region_mask",
    "target",
    "target_value",
    "target_vector",
)
EXPRESSION_BATCH_KEYS = ("x0", "coords", "target", "target_value", "target_vector")
RANK1_BATCH_KEYS = (
    "x0",
    "coords",
    "rank1_edge_index",
    "rank1_features",
    "target",
    "target_value",
    "target_vector",
)
CACHE_MODE_KEYS = {
    "expression": EXPRESSION_BATCH_KEYS,
    "rank1": RANK1_BATCH_KEYS,
    "rank2": RANK2_BATCH_KEYS,
}


@dataclass(frozen=True)
class SplitRows:
    train: list[CosmxManifestRow]
    val: list[CosmxManifestRow]
    test: list[CosmxManifestRow]


@dataclass(frozen=True)
class SplitBatches:
    train: list[dict[str, Tensor]]
    val: list[dict[str, Tensor]]
    test: list[dict[str, Tensor]]


def _row_label(row: CosmxManifestRow) -> int:
    if row.target == "":
        raise ValueError(f"Manifest row {row.patch_id} has no target label.")
    return int(row.target)


def _row_target_value(row: CosmxManifestRow) -> float:
    return float("nan") if row.target_value is None else float(row.target_value)


def _row_target_vector(row: CosmxManifestRow, columns: tuple[str, ...]) -> np.ndarray:
    return np.asarray(
        [float(row.extra_values.get(column, float("nan"))) for column in columns],
        dtype=np.float32,
    )


def validate_group_disjoint(split_rows: SplitRows) -> None:
    group_sets = {
        "train": {row.group_id for row in split_rows.train},
        "val": {row.group_id for row in split_rows.val},
        "test": {row.group_id for row in split_rows.test},
    }
    if not split_rows.train or not split_rows.val or not split_rows.test:
        counts = {name: len(rows) for name, rows in split_rows.__dict__.items()}
        raise ValueError(f"All splits must be non-empty, got {counts}.")
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = group_sets[left] & group_sets[right]
        if overlap:
            raise ValueError(f"Group leakage between {left} and {right}: {sorted(overlap)[:5]}")


def rows_from_manifest_splits(rows: list[CosmxManifestRow]) -> SplitRows | None:
    if not all(row.split for row in rows):
        return None
    buckets: dict[str, list[CosmxManifestRow]] = {
        "train": [],
        "val": [],
        "validation": [],
        "test": [],
    }
    for row in rows:
        split = str(row.split).lower()
        if split not in buckets:
            raise ValueError(f"Unsupported manifest split {row.split!r}; expected train/val/test.")
        buckets[split].append(row)
    split_rows = SplitRows(
        train=buckets["train"],
        val=buckets["val"] + buckets["validation"],
        test=buckets["test"],
    )
    validate_group_disjoint(split_rows)
    return split_rows


def make_grouped_split(
    rows: list[CosmxManifestRow],
    *,
    seed: int,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> SplitRows:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1).")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1).")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction must be less than 1.")
    groups = sorted({row.group_id for row in rows})
    if len(groups) < 3:
        raise ValueError("Need at least three split groups for grouped train/val/test split.")
    rng = np.random.default_rng(seed)
    shuffled = list(groups)
    rng.shuffle(shuffled)
    n_test = max(1, round(len(shuffled) * test_fraction))
    n_val = max(1, round(len(shuffled) * val_fraction))
    if n_test + n_val >= len(shuffled):
        n_test = 1
        n_val = 1
    test_groups = set(shuffled[:n_test])
    val_groups = set(shuffled[n_test : n_test + n_val])
    train_groups = set(shuffled[n_test + n_val :])
    split_rows = SplitRows(
        train=[row for row in rows if row.group_id in train_groups],
        val=[row for row in rows if row.group_id in val_groups],
        test=[row for row in rows if row.group_id in test_groups],
    )
    validate_group_disjoint(split_rows)
    return split_rows


def split_rows_with_metadata_from_config(
    rows: list[CosmxManifestRow], config: Mapping[str, Any]
) -> tuple[SplitRows, dict[str, Any]]:
    protocol = config.get("protocol")
    if protocol == "spatial_block_kfold":
        (train, val, test), metadata = make_spatial_block_kfold_split(rows, config)
        return SplitRows(train=train, val=val, test=test), metadata
    if protocol not in {None, "group_held_out"}:
        raise ValueError(
            "split.protocol must be 'group_held_out' or 'spatial_block_kfold'; "
            f"got {protocol!r}."
        )
    manifest_split = rows_from_manifest_splits(rows)
    if manifest_split is not None and bool(config.get("use_manifest_splits", True)):
        return manifest_split, {"protocol": "manifest_group_held_out"}
    split_rows = make_grouped_split(
        rows,
        seed=int(config.get("seed", 41)),
        val_fraction=float(config.get("val_fraction", 0.15)),
        test_fraction=float(config.get("test_fraction", 0.15)),
    )
    return split_rows, {
        "protocol": "group_held_out",
        "seed": int(config.get("seed", 41)),
        "val_fraction": float(config.get("val_fraction", 0.15)),
        "test_fraction": float(config.get("test_fraction", 0.15)),
    }


def split_rows_from_config(rows: list[CosmxManifestRow], config: Mapping[str, Any]) -> SplitRows:
    split_rows, _metadata = split_rows_with_metadata_from_config(rows, config)
    return split_rows


def _result_split_metadata(
    split_rows: SplitRows,
    split_protocol: Mapping[str, Any],
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "train": len(split_rows.train),
        "val": len(split_rows.val),
        "test": len(split_rows.test),
        "protocol": str(split_protocol.get("protocol", "group_held_out")),
    }
    if split_protocol.get("protocol") == "spatial_block_kfold":
        post_guard = dict(split_protocol.get("post_guard_audit", {}) or {})
        metadata.update(
            {
                "evaluation_scope": "within_tissue_spatial_block",
                "group_disjoint": False,
                "tissue_key": split_protocol.get("tissue_key"),
                "rotation": split_protocol.get("rotation"),
                "train_folds": split_protocol.get("train_folds"),
                "val_fold": split_protocol.get("val_fold"),
                "test_fold": split_protocol.get("test_fold"),
                "overlap_audit": {
                    "passed": bool(post_guard.get("passed", False)),
                    "guards_used": list(split_protocol.get("overlap_guards_used", [])),
                    "buffer_distance_px": split_protocol.get("buffer_distance_px"),
                    **post_guard,
                },
            }
        )
    else:
        metadata.update(
            {
                "evaluation_scope": "biological_group_held_out",
                "group_disjoint": True,
            }
        )
    return metadata


def _target_control_value(row: CosmxManifestRow, column: str) -> float:
    if column == "target_value":
        if row.target_value is None:
            raise ValueError(f"Row {row.patch_id} is missing target_value.")
        return float(row.target_value)
    if column not in row.extra_values:
        raise KeyError(f"Row {row.patch_id} is missing target control {column!r}.")
    return float(row.extra_values[column])


def refit_target_vectors_for_split(
    split_rows: SplitRows,
    target_vector_config: Mapping[str, Any],
) -> tuple[SplitRows, dict[str, Any] | None]:
    # Raw geometric targets are computed once during data preparation. This
    # optional transform refits nuisance regression and z-scoring on the actual
    # model-training groups, then freezes that transform for validation and test.
    if not bool(target_vector_config.get("refit_residualizer_per_split", False)):
        return split_rows, None

    raw_columns = tuple(
        str(value)
        for value in target_vector_config.get("raw_columns", RAW_TARGET_COLUMNS)
    )
    residual_columns = tuple(
        str(value)
        for value in target_vector_config.get(
            "residual_columns",
            RESIDUAL_TARGET_COLUMNS,
        )
    )
    control_columns = tuple(
        str(value)
        for value in target_vector_config.get("control_columns", CONTROL_COLUMNS)
    )
    if not raw_columns:
        raise ValueError("Split-specific residualization requires at least one raw target.")
    if len(raw_columns) != len(residual_columns):
        raise ValueError(
            "target_vector.raw_columns and residual_columns must have equal length, "
            f"got {len(raw_columns)} and {len(residual_columns)}."
        )
    if not control_columns:
        raise ValueError("Split-specific residualization requires at least one control.")

    all_rows = list(split_rows.train) + list(split_rows.val) + list(split_rows.test)
    raw_targets = np.asarray(
        [
            [float(row.extra_values.get(column, float("nan"))) for column in raw_columns]
            for row in all_rows
        ],
        dtype=np.float64,
    )
    controls = np.asarray(
        [
            [_target_control_value(row, column) for column in control_columns]
            for row in all_rows
        ],
        dtype=np.float64,
    )
    if not bool(np.isfinite(raw_targets).all()):
        raise ValueError(
            "Split-specific residualization found missing or non-finite raw targets."
        )
    if not bool(np.isfinite(controls).all()):
        raise ValueError(
            "Split-specific residualization found missing or non-finite controls."
        )

    train_count = len(split_rows.train)
    train_mask = np.zeros(len(all_rows), dtype=bool)
    train_mask[:train_count] = True
    fitted = fit_residualizer(
        raw_targets,
        controls,
        train_mask,
        ridge_alpha=float(target_vector_config.get("ridge_alpha", 1e-3)),
    )

    transformed_rows: list[CosmxManifestRow] = []
    for index, row in enumerate(all_rows):
        extra_values = dict(row.extra_values)
        for dim, column in enumerate(residual_columns):
            extra_values[column] = float(fitted.residualized[index, dim])
        transformed_rows.append(replace(row, extra_values=extra_values))

    val_end = train_count + len(split_rows.val)
    transformed = SplitRows(
        train=transformed_rows[:train_count],
        val=transformed_rows[train_count:val_end],
        test=transformed_rows[val_end:],
    )
    split_slices = {
        "train": slice(0, train_count),
        "val": slice(train_count, val_end),
        "test": slice(val_end, len(all_rows)),
    }
    payload = {
        "mode": "split_train_residualize_and_standardize",
        "raw_columns": list(raw_columns),
        "residual_columns": list(residual_columns),
        "control_columns": list(control_columns),
        "ridge_alpha": float(target_vector_config.get("ridge_alpha", 1e-3)),
        "train_groups": sorted({row.group_id for row in transformed.train}),
        "val_groups": sorted({row.group_id for row in transformed.val}),
        "test_groups": sorted({row.group_id for row in transformed.test}),
        "coefficients": fitted.coefficients.tolist(),
        "residual_mean_train": fitted.residual_mean.tolist(),
        "residual_std_train": fitted.residual_std.tolist(),
        "split_target_stats": {
            split_name: {
                "mean": np.mean(fitted.residualized[split_slice], axis=0).tolist(),
                "std": np.std(fitted.residualized[split_slice], axis=0).tolist(),
            }
            for split_name, split_slice in split_slices.items()
        },
    }
    return transformed, payload


def write_split_csv(split_rows: SplitRows, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "split",
                "patch_id",
                "patch_path",
                "target",
                "target_name",
                "target_value",
                "sample_id",
                "patient_id",
                "fov_id",
                "center_cell_key",
                "center_x_global_px",
                "center_y_global_px",
                SPATIAL_BLOCK_FOLD_COLUMN,
                "split_group",
            ],
        )
        writer.writeheader()
        for split, rows in (
            ("train", split_rows.train),
            ("val", split_rows.val),
            ("test", split_rows.test),
        ):
            for row in rows:
                writer.writerow(
                    {
                        "split": split,
                        "patch_id": row.patch_id,
                        "patch_path": str(row.patch_path),
                        "target": row.target,
                        "target_name": row.target_name,
                        "target_value": row.target_value if row.target_value is not None else "",
                        "sample_id": row.sample_id,
                        "patient_id": row.patient_id,
                        "fov_id": row.fov_id,
                        "center_cell_key": row.center_cell_key,
                        "center_x_global_px": row.center_x_global_px,
                        "center_y_global_px": row.center_y_global_px,
                        SPATIAL_BLOCK_FOLD_COLUMN: row.extra_values.get(
                            SPATIAL_BLOCK_FOLD_COLUMN, ""
                        ),
                        "split_group": row.split_group,
                    }
                )


def log_progress(output_dir: Path, event: str, payload: Mapping[str, Any]) -> None:
    row = {"event": event, **dict(payload)}
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "progress.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps(row, sort_keys=True), flush=True)


def manifest_summary(rows: list[CosmxManifestRow]) -> dict[str, Any]:
    split_counts: dict[str, int] = {}
    label_counts: dict[str, int] = {}
    for row in rows:
        split_key = row.split or "unspecified"
        label_key = row.target_name or row.target
        split_counts[split_key] = split_counts.get(split_key, 0) + 1
        label_counts[label_key] = label_counts.get(label_key, 0) + 1
    return {
        "n_patches": len(rows),
        "n_groups": len({row.group_id for row in rows}),
        "n_samples": len({row.sample_id for row in rows}),
        "n_patients": len({row.patient_id for row in rows}),
        "n_fovs": len({(row.sample_id, row.fov_id) for row in rows}),
        "labels": sorted({_row_label(row) for row in rows}),
        "label_counts": dict(sorted(label_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "task_names": sorted({row.task_name for row in rows}),
    }


def load_patch_set(rows: list[CosmxManifestRow]):
    return [load_patch(row) for row in rows]


def infer_dimensions(rows: list[CosmxManifestRow]) -> tuple[int, int]:
    labels = sorted({_row_label(row) for row in rows})
    first = load_patch(rows[0])
    return int(first.gexp.shape[1]), int(max(labels) + 1)


def complex_to_tensors(
    complex_data: CosmxComplex,
    *,
    label: int,
    target_value: float,
    target_vector: np.ndarray | None = None,
    device: torch.device | None = None,
) -> dict[str, Tensor]:
    def tensor(data: Any, *, dtype: torch.dtype) -> Tensor:
        if device is None:
            return torch.as_tensor(data, dtype=dtype)
        return torch.as_tensor(data, dtype=dtype, device=device)

    tensors = {
        "x0": tensor(complex_data.x0, dtype=torch.float32),
        "coords": tensor(complex_data.coords, dtype=torch.float32),
        "rank1_edge_index": tensor(
            complex_data.rank1_edge_index,
            dtype=torch.long,
        ),
        "rank1_features": tensor(
            complex_data.rank1_features,
            dtype=torch.float32,
        ),
        "membership": tensor(complex_data.membership, dtype=torch.long),
        "rank2_edge_index": tensor(
            complex_data.rank2_edge_index,
            dtype=torch.long,
        ),
        "rank2_features": tensor(
            complex_data.rank2_features,
            dtype=torch.float32,
        ),
        "region_stats": tensor(
            complex_data.region_stats,
            dtype=torch.float32,
        ),
        "region_type_features": tensor(
            complex_data.region_type_features,
            dtype=torch.float32,
        ),
        "center_neighbor_region_mask": tensor(
            complex_data.center_neighbor_region_mask,
            dtype=torch.bool,
        ),
        "center_neighbor_pair_region_mask": tensor(
            complex_data.center_neighbor_pair_region_mask,
            dtype=torch.bool,
        ),
        "target": tensor(label, dtype=torch.long),
        "target_value": tensor(target_value, dtype=torch.float32),
        "target_vector": tensor(
            np.asarray([] if target_vector is None else target_vector, dtype=np.float32),
            dtype=torch.float32,
        ),
    }
    assert set(tensors) <= PRIMARY_INPUT_KEYS
    return tensors


def _lightweight_patch_tensors(
    row: CosmxManifestRow,
    *,
    cover_config: CoverConfig,
    cache_mode: str,
    target_vector_columns: tuple[str, ...] = (),
) -> dict[str, Tensor]:
    patch = load_patch(row)
    gexp, coords = patch.valid_arrays()
    if gexp.shape[0] == 0:
        raise ValueError(f"Patch {patch.patch_id} has no valid cells after masking.")
    x = _normalize_expression(gexp)
    tensors = {
        "x0": torch.as_tensor(x, dtype=torch.float32),
        "coords": torch.as_tensor(coords.astype(np.float32, copy=False), dtype=torch.float32),
        "target": torch.as_tensor(_row_label(row), dtype=torch.long),
        "target_value": torch.as_tensor(_row_target_value(row), dtype=torch.float32),
        "target_vector": torch.as_tensor(
            _row_target_vector(row, target_vector_columns),
            dtype=torch.float32,
        ),
    }
    if cache_mode == "rank1":
        edge_index, _ = _knn_graph_and_density(
            coords,
            int(cover_config.k_neighbors),
            cover_config.radius,
        )
        tensors["rank1_edge_index"] = torch.as_tensor(edge_index, dtype=torch.long)
        tensors["rank1_features"] = torch.as_tensor(
            _rank1_features(coords, x, edge_index),
            dtype=torch.float32,
        )
    return tensors


def patch_to_cpu_tensors(
    row: CosmxManifestRow,
    cover_spec: CoverSpec | None,
    *,
    cover_config: CoverConfig,
    cache_mode: str,
    target_vector_columns: tuple[str, ...] = (),
) -> dict[str, Tensor]:
    if cache_mode in {"expression", "rank1"}:
        return _lightweight_patch_tensors(
            row,
            cover_config=cover_config,
            cache_mode=cache_mode,
            target_vector_columns=target_vector_columns,
        )
    if cover_spec is None:
        raise ValueError("cache_mode='rank2' requires a fitted CoverSpec.")
    return complex_to_tensors(
        build_complex(load_patch(row), cover_spec),
        label=_row_label(row),
        target_value=_row_target_value(row),
        target_vector=_row_target_vector(row, target_vector_columns),
        device=None,
    )


def batch_to_device(
    batch: Mapping[str, Tensor],
    device: torch.device,
    *,
    keys: tuple[str, ...] | None = None,
) -> dict[str, Tensor]:
    selected_keys = tuple(batch) if keys is None else keys
    tensors = {
        key: batch[key].to(device=device, non_blocking=True)
        for key in selected_keys
    }
    return tensors


def _batch_nbytes(batch: Mapping[str, Tensor]) -> int:
    return int(sum(value.numel() * value.element_size() for value in batch.values()))


def _batches_nbytes(batches: list[dict[str, Tensor]]) -> int:
    return int(sum(_batch_nbytes(batch) for batch in batches))


def split_cache_summary(split_batches: SplitBatches) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    total_nbytes = 0
    for split_name, batches in (
        ("train", split_batches.train),
        ("val", split_batches.val),
        ("test", split_batches.test),
    ):
        nbytes = _batches_nbytes(batches)
        total_nbytes += nbytes
        summary[split_name] = {
            "n_batches": len(batches),
            "cache_mib": round(nbytes / 1024**2, 2),
        }
    summary["total_cache_mib"] = round(total_nbytes / 1024**2, 2)
    return summary


def cache_rows(
    rows: list[CosmxManifestRow],
    cover_spec: CoverSpec | None,
    *,
    cover_config: CoverConfig,
    cache_mode: str,
    split_name: str,
    output_dir: Path,
    num_workers: int,
    log_every_patches: int,
    target_vector_columns: tuple[str, ...] = (),
) -> list[dict[str, Tensor]]:
    started = time.perf_counter()
    workers = max(1, min(num_workers, len(rows)))
    log_every = max(1, log_every_patches)
    log_progress(
        output_dir,
        "complex_cache_start",
        {"split": split_name, "n_rows": len(rows), "num_workers": workers},
    )
    load_batch = partial(
        patch_to_cpu_tensors,
        cover_spec=cover_spec,
        cover_config=cover_config,
        cache_mode=cache_mode,
        target_vector_columns=target_vector_columns,
    )
    batches = []
    total_nbytes = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for processed, batch in enumerate(executor.map(load_batch, rows), start=1):
            batches.append(batch)
            total_nbytes += _batch_nbytes(batch)
            if processed % log_every == 0 or processed == len(rows):
                log_progress(
                    output_dir,
                    "complex_cache_progress",
                    {
                        "split": split_name,
                        "processed": processed,
                        "total": len(rows),
                        "cache_mib": round(total_nbytes / 1024**2, 2),
                        "elapsed_sec": round(time.perf_counter() - started, 2),
                    },
                )
    log_progress(
        output_dir,
        "complex_cache_end",
        {
            "split": split_name,
            "n_rows": len(batches),
            "cache_mib": round(total_nbytes / 1024**2, 2),
            "elapsed_sec": round(time.perf_counter() - started, 2),
        },
    )
    return batches


def cache_split_complexes(
    split_rows: SplitRows,
    cover_spec: CoverSpec | None,
    *,
    cover_config: CoverConfig,
    cache_mode: str,
    output_dir: Path,
    num_workers: int,
    log_every_patches: int,
    cache_test: bool = True,
    target_vector_columns: tuple[str, ...] = (),
) -> SplitBatches:
    train = cache_rows(
        split_rows.train,
        cover_spec,
        cover_config=cover_config,
        cache_mode=cache_mode,
        split_name="train",
        output_dir=output_dir,
        num_workers=num_workers,
        log_every_patches=log_every_patches,
        target_vector_columns=target_vector_columns,
    )
    val = cache_rows(
        split_rows.val,
        cover_spec,
        cover_config=cover_config,
        cache_mode=cache_mode,
        split_name="val",
        output_dir=output_dir,
        num_workers=num_workers,
        log_every_patches=log_every_patches,
        target_vector_columns=target_vector_columns,
    )
    if cache_test:
        test = cache_rows(
            split_rows.test,
            cover_spec,
            cover_config=cover_config,
            cache_mode=cache_mode,
            split_name="test",
            output_dir=output_dir,
            num_workers=num_workers,
            log_every_patches=log_every_patches,
            target_vector_columns=target_vector_columns,
        )
    else:
        test = []
        log_progress(
            output_dir,
            "complex_cache_skipped",
            {"split": "test", "reason": "evaluation.evaluate_test=false"},
        )
    return SplitBatches(train=train, val=val, test=test)


def class_weights(rows: list[CosmxManifestRow], n_classes: int, device: torch.device) -> Tensor:
    counts = torch.zeros(n_classes, dtype=torch.float32, device=device)
    for row in rows:
        counts[_row_label(row)] += 1.0
    weights = counts.sum() / counts.clamp_min(1.0)
    weights[counts == 0] = 0.0
    return weights / weights[weights > 0].mean().clamp_min(1e-6)


def _class_value_lookup(train_rows: list[CosmxManifestRow]) -> dict[int, float]:
    values: dict[int, list[float]] = defaultdict(list)
    for row in train_rows:
        if row.target_value is not None:
            values[_row_label(row)].append(float(row.target_value))
    return {label: float(np.mean(items)) for label, items in values.items() if items}


def _continuous_target_metrics(
    rows: list[CosmxManifestRow],
    y_pred: list[int],
    class_values: dict[int, float],
) -> dict[str, float]:
    if not class_values:
        return {}
    true_values = []
    pred_values = []
    for row, pred in zip(rows, y_pred, strict=False):
        if row.target_value is None or pred not in class_values:
            continue
        true_values.append(float(row.target_value))
        pred_values.append(class_values[int(pred)])
    if not true_values:
        return {}
    true_arr = np.asarray(true_values, dtype=float)
    pred_arr = np.asarray(pred_values, dtype=float)
    return {
        "target_value_mae_to_train_class_mean": float(np.mean(np.abs(true_arr - pred_arr))),
        "target_value_rmse_to_train_class_mean": float(
            np.sqrt(np.mean(np.square(true_arr - pred_arr)))
        ),
    }


def _direct_target_value_metrics(
    rows: list[CosmxManifestRow],
    y_value_pred: list[float],
) -> dict[str, float]:
    true_values = []
    pred_values = []
    for row, pred in zip(rows, y_value_pred, strict=False):
        if row.target_value is None or not np.isfinite(pred):
            continue
        true_values.append(float(row.target_value))
        pred_values.append(float(pred))
    if not true_values:
        return {}
    true_arr = np.asarray(true_values, dtype=float)
    pred_arr = np.asarray(pred_values, dtype=float)
    return {
        "target_value_mae_pred": float(np.mean(np.abs(true_arr - pred_arr))),
        "target_value_rmse_pred": float(np.sqrt(np.mean(np.square(true_arr - pred_arr)))),
    }


def _safe_metric_name(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(name)).strip("_")


def _r2_score_np(true_arr: np.ndarray, pred_arr: np.ndarray) -> float:
    denom = float(np.sum(np.square(true_arr - np.mean(true_arr))))
    if denom <= 1e-12:
        return float("nan")
    return float(1.0 - np.sum(np.square(true_arr - pred_arr)) / denom)


def _corr_np(left: np.ndarray, right: np.ndarray) -> float:
    if left.size < 2 or right.size < 2:
        return float("nan")
    if float(np.std(left)) <= 1e-12 or float(np.std(right)) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def _target_subset_metrics(
    true_arr: np.ndarray,
    pred_arr: np.ndarray,
    finite: np.ndarray,
    target_vector_columns: tuple[str, ...],
    selected_columns: tuple[str, ...],
    *,
    prefix: str,
) -> dict[str, float]:
    if not selected_columns:
        return {}
    missing = [column for column in selected_columns if column not in target_vector_columns]
    if missing:
        raise ValueError(
            f"Selected target columns are not present in target_vector.columns: {missing}."
        )
    indices = [target_vector_columns.index(column) for column in selected_columns]
    selected_true = true_arr[:, indices]
    selected_pred = pred_arr[:, indices]
    selected_finite = finite[:, indices]
    if not bool(selected_finite.any()):
        return {}
    selected_diff = selected_pred - selected_true
    per_dim_r2 = []
    for dim in range(len(indices)):
        dim_mask = selected_finite[:, dim]
        if bool(dim_mask.any()):
            r2 = _r2_score_np(selected_true[dim_mask, dim], selected_pred[dim_mask, dim])
            if np.isfinite(r2):
                per_dim_r2.append(float(r2))
    metrics = {
        f"{prefix}_mae": float(np.mean(np.abs(selected_diff[selected_finite]))),
        f"{prefix}_rmse": float(
            np.sqrt(np.mean(np.square(selected_diff[selected_finite])))
        ),
    }
    if per_dim_r2:
        metrics[f"{prefix}_r2_mean"] = float(np.mean(per_dim_r2))
    return metrics


def _target_vector_metrics(
    rows: list[CosmxManifestRow],
    y_vector_pred: list[list[float]],
    target_vector_columns: tuple[str, ...],
    primary_target_vector_columns: tuple[str, ...] = (),
) -> dict[str, float]:
    if not target_vector_columns or len(y_vector_pred) != len(rows):
        return {}
    true_arr = np.asarray(
        [
            [float(row.extra_values.get(column, float("nan"))) for column in target_vector_columns]
            for row in rows
        ],
        dtype=float,
    )
    pred_arr = np.asarray(y_vector_pred, dtype=float)
    if pred_arr.shape != true_arr.shape:
        return {}
    finite = np.isfinite(true_arr) & np.isfinite(pred_arr)
    if not bool(finite.any()):
        return {}
    diff = pred_arr - true_arr
    metrics: dict[str, float] = {
        "interface_vector_mae": float(np.mean(np.abs(diff[finite]))),
        "interface_vector_rmse": float(np.sqrt(np.mean(np.square(diff[finite])))),
    }
    per_dim_r2: list[float] = []
    target_values = np.asarray(
        [float("nan") if row.target_value is None else float(row.target_value) for row in rows],
        dtype=float,
    )
    for dim, column in enumerate(target_vector_columns):
        dim_mask = finite[:, dim]
        key = _safe_metric_name(column)
        if not bool(dim_mask.any()):
            continue
        dim_true = true_arr[dim_mask, dim]
        dim_pred = pred_arr[dim_mask, dim]
        dim_diff = dim_pred - dim_true
        metrics[f"target_vector_{key}_mae"] = float(np.mean(np.abs(dim_diff)))
        metrics[f"target_vector_{key}_rmse"] = float(np.sqrt(np.mean(np.square(dim_diff))))
        metrics[f"target_vector_{key}_true_mean"] = float(np.mean(dim_true))
        metrics[f"target_vector_{key}_true_std"] = float(np.std(dim_true))
        metrics[f"target_vector_{key}_pred_mean"] = float(np.mean(dim_pred))
        metrics[f"target_vector_{key}_pred_std"] = float(np.std(dim_pred))
        metrics[f"target_vector_{key}_corr_true"] = _corr_np(dim_true, dim_pred)
        r2 = _r2_score_np(dim_true, dim_pred)
        metrics[f"target_vector_{key}_r2"] = r2
        if np.isfinite(r2):
            per_dim_r2.append(float(r2))
        corr_mask = dim_mask & np.isfinite(target_values)
        metrics[f"target_vector_{key}_corr_target_value"] = _corr_np(
            true_arr[corr_mask, dim],
            target_values[corr_mask],
        )
    if per_dim_r2:
        metrics["interface_vector_r2_mean"] = float(np.mean(per_dim_r2))
    metrics.update(
        _target_subset_metrics(
            true_arr,
            pred_arr,
            finite,
            target_vector_columns,
            primary_target_vector_columns,
            prefix="primary_interface_vector",
        )
    )
    return metrics


def _prefix_metric_names(metrics: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def _target_value_pred_class_metrics(
    rows: list[CosmxManifestRow],
    y_value_pred: list[float],
    train_class_values: dict[int, float],
) -> dict[str, Any]:
    if not train_class_values:
        return {}
    ordered = sorted(train_class_values.items(), key=lambda item: item[1])
    labels = [int(label) for label, _ in ordered]
    centers = [float(value) for _, value in ordered]
    if len(labels) < 2 or len(y_value_pred) != len(rows):
        return {}
    thresholds = [
        (left + right) / 2.0 for left, right in zip(centers, centers[1:], strict=False)
    ]
    y_true: list[int] = []
    y_pred: list[int] = []
    for row, pred in zip(rows, y_value_pred, strict=True):
        if not np.isfinite(pred):
            continue
        bin_idx = int(np.searchsorted(thresholds, float(pred), side="right"))
        y_true.append(_row_label(row))
        y_pred.append(labels[min(bin_idx, len(labels) - 1)])
    if not y_true:
        return {}
    return {
        f"target_value_pred_binned_{key}": value
        for key, value in classification_metrics(y_true, y_pred).items()
    }


def evaluate_model(
    model: nn.Module,
    rows: list[CosmxManifestRow],
    batches: list[dict[str, Tensor]],
    *,
    device: torch.device,
    classifier_keys: tuple[str, ...],
    train_class_values: dict[int, float] | None = None,
    evaluate_target_value_pred: bool = False,
    evaluate_target_vector_pred: bool = False,
    target_vector_columns: tuple[str, ...] = (),
    primary_target_vector_columns: tuple[str, ...] = (),
) -> dict[str, Any]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    y_value_pred: list[float] = []
    y_base_value_pred: list[float] = []
    y_vector_pred: list[list[float]] = []
    with torch.no_grad():
        for row, cached_batch in zip(rows, batches, strict=True):
            batch = batch_to_device(cached_batch, device, keys=classifier_keys)
            output = model(batch)
            y_true.append(_row_label(row))
            y_pred.append(int(output["logits"].argmax().item()))
            if evaluate_target_value_pred and "target_value_pred" in output:
                y_value_pred.append(float(output["target_value_pred"].detach().item()))
            if evaluate_target_value_pred and "base_target_value_pred" in output:
                y_base_value_pred.append(float(output["base_target_value_pred"].detach().item()))
            if evaluate_target_vector_pred and "target_vector_pred" in output:
                vector = output["target_vector_pred"].detach().view(-1).cpu().tolist()
                y_vector_pred.append([float(value) for value in vector])
    metrics = classification_metrics(y_true, y_pred)
    metrics.update(_continuous_target_metrics(rows, y_pred, train_class_values or {}))
    if y_value_pred:
        metrics.update(_direct_target_value_metrics(rows, y_value_pred))
        metrics.update(
            _target_value_pred_class_metrics(
                rows,
                y_value_pred,
                train_class_values or {},
            )
        )
    if y_base_value_pred:
        metrics.update(
            _prefix_metric_names(
                _direct_target_value_metrics(rows, y_base_value_pred),
                "base",
            )
        )
        metrics.update(
            _prefix_metric_names(
                _target_value_pred_class_metrics(
                    rows,
                    y_base_value_pred,
                    train_class_values or {},
                ),
                "base",
            )
        )
    if y_vector_pred:
        metrics.update(
            _target_vector_metrics(
                rows,
                y_vector_pred,
                target_vector_columns,
                primary_target_vector_columns,
            )
        )
    return metrics



def target_value_loss(
    output: Mapping[str, Tensor],
    batch: Mapping[str, Tensor],
    *,
    mode: str,
) -> Tensor:
    if "target_value_pred" not in output:
        raise ValueError(
            "target_value_loss_weight > 0 requires a model with target_value_pred output."
        )
    target = batch["target_value"].view(1)
    mask = torch.isfinite(target)
    if not bool(mask.item()):
        return output["logits"].sum() * 0.0
    pred = output["target_value_pred"].view(1).clamp(1e-6, 1.0 - 1e-6)
    if mode == "huber":
        return F.smooth_l1_loss(pred[mask], target[mask])
    if mode == "mse":
        return F.mse_loss(pred[mask], target[mask])
    if mode in {"bce", "binary_cross_entropy"}:
        return F.binary_cross_entropy(pred[mask], target[mask])
    if mode == "binomial":
        denominator = batch.get("target_denominator")
        if denominator is None:
            denominator_t = pred.new_tensor([100.0])
        else:
            denominator_t = denominator.view(1).to(device=pred.device, dtype=pred.dtype)
        bce = F.binary_cross_entropy(pred[mask], target[mask], reduction="none")
        return (denominator_t[mask] * bce).mean()
    raise ValueError(f"Unsupported target value loss {mode!r}.")


def target_vector_loss(
    output: Mapping[str, Tensor],
    batch: Mapping[str, Tensor],
    *,
    mode: str,
    weights: tuple[float, ...] = (),
) -> Tensor:
    if "target_vector_pred" not in output:
        raise ValueError(
            "target_vector_loss_weight > 0 requires a model with target_vector_pred output."
        )
    target = batch["target_vector"].view(-1)
    pred = output["target_vector_pred"].view(-1)
    if target.numel() == 0:
        return output["logits"].sum() * 0.0
    if pred.numel() != target.numel():
        raise ValueError(
            f"target_vector_pred has {pred.numel()} entries but target_vector has {target.numel()}."
        )
    mask = torch.isfinite(target)
    if not bool(mask.any().item()):
        return output["logits"].sum() * 0.0
    if weights:
        if len(weights) != target.numel():
            raise ValueError(
                f"target-vector loss has {target.numel()} entries but {len(weights)} weights."
            )
        weight = target.new_tensor(weights)
        if not bool(torch.isfinite(weight).all().item()) or bool((weight < 0).any().item()):
            raise ValueError("target-vector loss weights must be finite and non-negative.")
        selected_weight = weight[mask]
        if not bool((selected_weight > 0).any().item()):
            raise ValueError("At least one finite target-vector entry must have positive weight.")
    else:
        selected_weight = torch.ones_like(target[mask])
    if mode == "huber":
        per_target = F.smooth_l1_loss(pred[mask], target[mask], reduction="none")
    elif mode == "mse":
        per_target = F.mse_loss(pred[mask], target[mask], reduction="none")
    elif mode == "mae":
        per_target = F.l1_loss(pred[mask], target[mask], reduction="none")
    else:
        raise ValueError(f"Unsupported target vector loss {mode!r}.")
    return torch.sum(selected_weight * per_target) / torch.sum(selected_weight)



def _selection_direction(selection_metric: str, requested: str = "auto") -> str:
    direction = str(requested).lower()
    if direction in {"max", "maximize", "higher", "higher_is_better"}:
        return "maximize"
    if direction in {"min", "minimize", "lower", "lower_is_better"}:
        return "minimize"
    if direction != "auto":
        raise ValueError(
            "selection_direction must be one of auto/maximize/minimize, "
            f"got {requested!r}."
        )
    metric = selection_metric.removeprefix("val_")
    lower_is_better_suffixes = ("mae", "mae_pred", "rmse", "rmse_pred", "loss")
    if (
        metric.endswith(lower_is_better_suffixes)
        or "_mae" in metric
        or "_rmse" in metric
        or metric.endswith("_loss")
    ):
        return "minimize"
    return "maximize"


def _initial_selection_value(direction: str) -> float:
    return float("inf") if direction == "minimize" else -float("inf")


def _is_selection_improved(value: float, best: float, direction: str) -> bool:
    if not np.isfinite(value):
        return False
    if direction == "minimize":
        return value < best
    return value > best


def _training_epoch_order(
    n_rows: int,
    *,
    epoch: int,
    shuffle_seed: int,
    shuffle_training: bool,
) -> np.ndarray:
    order = np.arange(int(n_rows), dtype=np.int64)
    if shuffle_training:
        epoch_rng = np.random.default_rng(
            np.random.SeedSequence([int(shuffle_seed), int(epoch)])
        )
        epoch_rng.shuffle(order)
    return order


def _gradient_accumulation_window_size(
    step: int,
    n_steps: int,
    gradient_accumulation_steps: int,
) -> int:
    accumulation = max(1, int(gradient_accumulation_steps))
    window_start = ((int(step) - 1) // accumulation) * accumulation + 1
    return min(accumulation, int(n_steps) - window_start + 1)


def _optimizer_step_due(
    step: int,
    n_steps: int,
    gradient_accumulation_steps: int,
) -> bool:
    accumulation = max(1, int(gradient_accumulation_steps))
    return int(step) % accumulation == 0 or int(step) == int(n_steps)


def train_classifier(
    model: nn.Module,
    split_rows: SplitRows,
    split_batches: SplitBatches,
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    epochs: int,
    label_smoothing: float,
    classification_loss_weight: float,
    target_value_loss_weight: float,
    target_value_loss_mode: str,
    target_vector_loss_weight: float,
    target_vector_loss_mode: str,
    target_vector_loss_weights: tuple[float, ...],
    target_vector_columns: tuple[str, ...],
    primary_target_vector_columns: tuple[str, ...],
    patience: int,
    output_dir: Path,
    log_every_patches: int,
    classifier_keys: tuple[str, ...],
    shuffle_training: bool = True,
    shuffle_seed: int = 0,
    gradient_accumulation_steps: int = 1,
    selection_metric: str = "macro_f1",
    selection_direction: str = "auto",
    evaluate_test: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if selection_metric.startswith("val_"):
        selection_metric = selection_metric.removeprefix("val_")
    selection_direction = _selection_direction(selection_metric, selection_direction)
    if (
        (
            selection_metric.startswith("target_value_pred_binned_")
            or selection_metric in {"target_value_mae_pred", "target_value_rmse_pred"}
        )
        and target_value_loss_weight <= 0.0
    ):
        raise ValueError(
            f"selection_metric={selection_metric!r} requires target_value_loss_weight > 0."
        )
    if (
        (
            selection_metric in {
                "interface_vector_mae",
                "interface_vector_rmse",
                "interface_vector_r2_mean",
                "primary_interface_vector_mae",
                "primary_interface_vector_rmse",
                "primary_interface_vector_r2_mean",
            }
            or selection_metric.startswith("target_vector_")
        )
        and target_vector_loss_weight <= 0.0
    ):
        raise ValueError(
            f"selection_metric={selection_metric!r} requires target_vector_loss_weight > 0."
        )
    if (
        classification_loss_weight <= 0.0
        and target_value_loss_weight <= 0.0
        and target_vector_loss_weight <= 0.0
    ):
        raise ValueError(
            "At least one supervised loss must be enabled: set classification_loss_weight, "
            "target_value_loss_weight, or target_vector_loss_weight > 0."
        )
    n_classes = int(
        max(_row_label(row) for row in split_rows.train + split_rows.val + split_rows.test) + 1
    )
    weights = class_weights(split_rows.train, n_classes, device)
    train_class_values = _class_value_lookup(split_rows.train)
    history = []
    best_macro_f1 = -1.0
    best_selection_value = _initial_selection_value(selection_direction)
    stale_epochs = 0
    best_path = output_dir / "best_model.pt"
    checkpoint_summary_path = output_dir / "checkpoint_summary.json"
    log_every = max(1, int(log_every_patches))
    gradient_accumulation_steps = max(1, int(gradient_accumulation_steps))
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        losses = []
        ce_losses = []
        value_losses = []
        vector_losses = []
        log_progress(
            output_dir,
            "train_epoch_start",
            {
                "epoch": epoch,
                "epochs": epochs,
                "n_train": len(split_rows.train),
                "best_macro_f1": best_macro_f1,
                "selection_metric": selection_metric,
                "selection_direction": selection_direction,
                "best_selection_value": best_selection_value,
                "stale_epochs": stale_epochs,
                "gradient_accumulation_steps": gradient_accumulation_steps,
            },
        )
        train_order = _training_epoch_order(
            len(split_batches.train),
            epoch=epoch,
            shuffle_seed=shuffle_seed,
            shuffle_training=shuffle_training,
        )
        log_progress(
            output_dir,
            "train_epoch_order",
            {
                "epoch": epoch,
                "shuffle_training": bool(shuffle_training),
                "shuffle_seed": int(shuffle_seed),
                "first_indices": train_order[: min(10, train_order.size)].tolist(),
            },
        )
        optimizer.zero_grad(set_to_none=True)
        for step, batch_idx in enumerate(train_order, start=1):
            cached_batch = split_batches.train[int(batch_idx)]
            batch = batch_to_device(cached_batch, device, keys=classifier_keys)
            output = model(batch)
            ce_loss = F.cross_entropy(
                output["logits"].view(1, -1),
                batch["target"].view(1),
                weight=weights,
                label_smoothing=label_smoothing,
            )
            loss = float(classification_loss_weight) * ce_loss
            if target_value_loss_weight > 0.0:
                value_loss = target_value_loss(
                    output,
                    batch,
                    mode=target_value_loss_mode,
                )
                loss = loss + float(target_value_loss_weight) * value_loss
                value_losses.append(float(value_loss.detach().item()))
            if target_vector_loss_weight > 0.0:
                vector_loss = target_vector_loss(
                    output,
                    batch,
                    mode=target_vector_loss_mode,
                    weights=target_vector_loss_weights,
                )
                loss = loss + float(target_vector_loss_weight) * vector_loss
                vector_losses.append(float(vector_loss.detach().item()))
            accumulation_window = _gradient_accumulation_window_size(
                step,
                len(train_order),
                gradient_accumulation_steps,
            )
            (loss / float(accumulation_window)).backward()
            if _optimizer_step_due(
                step,
                len(train_order),
                gradient_accumulation_steps,
            ):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach().item()))
            ce_losses.append(float(ce_loss.detach().item()))
            if step % log_every == 0 or step == len(split_rows.train):
                progress_payload = {
                    "epoch": epoch,
                    "processed": step,
                    "total": len(split_rows.train),
                    "loss_mean_so_far": float(np.mean(losses)),
                    "ce_loss_mean_so_far": float(np.mean(ce_losses)),
                    "elapsed_sec": round(time.perf_counter() - started, 2),
                }
                if value_losses:
                    progress_payload["target_value_loss_mean_so_far"] = float(
                        np.mean(value_losses)
                    )
                if vector_losses:
                    progress_payload["target_vector_loss_mean_so_far"] = float(
                        np.mean(vector_losses)
                    )
                log_progress(output_dir, "train_epoch_progress", progress_payload)
        val_metrics = evaluate_model(
            model,
            split_rows.val,
            split_batches.val,
            device=device,
            classifier_keys=classifier_keys,
            train_class_values=train_class_values,
            evaluate_target_value_pred=target_value_loss_weight > 0.0,
            evaluate_target_vector_pred=target_vector_loss_weight > 0.0,
            target_vector_columns=target_vector_columns,
            primary_target_vector_columns=primary_target_vector_columns,
        )
        if selection_metric not in val_metrics:
            raise KeyError(
                f"selection_metric {selection_metric!r} not found in validation metrics. "
                f"Available metrics: {sorted(val_metrics)}"
            )
        selection_value = float(val_metrics[selection_metric])
        best_macro_f1 = max(best_macro_f1, float(val_metrics["macro_f1"]))
        row_metrics = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "train_ce_loss": float(np.mean(ce_losses)),
            "val_macro_f1": val_metrics["macro_f1"],
            "val_accuracy": val_metrics["accuracy"],
            "selection_metric": selection_metric,
            "selection_direction": selection_direction,
            "selection_value": selection_value,
            "elapsed_sec": round(time.perf_counter() - started, 2),
        }
        if value_losses:
            row_metrics["train_target_value_loss"] = float(np.mean(value_losses))
        if vector_losses:
            row_metrics["train_target_vector_loss"] = float(np.mean(vector_losses))
        if "interface_vector_mae" in val_metrics:
            row_metrics["val_interface_vector_mae"] = val_metrics["interface_vector_mae"]
        if "interface_vector_rmse" in val_metrics:
            row_metrics["val_interface_vector_rmse"] = val_metrics["interface_vector_rmse"]
        if "interface_vector_r2_mean" in val_metrics:
            row_metrics["val_interface_vector_r2_mean"] = val_metrics["interface_vector_r2_mean"]
        if "target_value_mae_to_train_class_mean" in val_metrics:
            row_metrics["val_target_value_mae"] = val_metrics[
                "target_value_mae_to_train_class_mean"
            ]
        if "target_value_mae_pred" in val_metrics:
            row_metrics["val_target_value_mae_pred"] = val_metrics[
                "target_value_mae_pred"
            ]
        if "target_value_pred_binned_macro_f1" in val_metrics:
            row_metrics["val_target_value_pred_binned_macro_f1"] = val_metrics[
                "target_value_pred_binned_macro_f1"
            ]
        if "target_value_pred_binned_accuracy" in val_metrics:
            row_metrics["val_target_value_pred_binned_accuracy"] = val_metrics[
                "target_value_pred_binned_accuracy"
            ]
        history.append(row_metrics)
        if _is_selection_improved(selection_value, best_selection_value, selection_direction):
            best_selection_value = selection_value
            stale_epochs = 0
            checkpoint_summary = {
                "checkpoint": str(best_path),
                "epoch": epoch,
                "train_loss": row_metrics["train_loss"],
                "val_metrics": val_metrics,
                "selection_metric": selection_metric,
                "selection_direction": selection_direction,
                "selection_value": selection_value,
                "best_selection_value": best_selection_value,
                "best_macro_f1": best_macro_f1,
                "checkpoint_val_macro_f1": float(val_metrics["macro_f1"]),
            }
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "train_loss": row_metrics["train_loss"],
                    "val_metrics": val_metrics,
                    "selection_metric": selection_metric,
                    "selection_direction": selection_direction,
                    "selection_value": selection_value,
                    "best_selection_value": best_selection_value,
                    "best_macro_f1": best_macro_f1,
                    "checkpoint_val_macro_f1": float(val_metrics["macro_f1"]),
                },
                best_path,
            )
            write_json(checkpoint_summary_path, checkpoint_summary)
            log_progress(output_dir, "checkpoint_saved", checkpoint_summary)
        else:
            stale_epochs += 1
        row_metrics["best_macro_f1"] = best_macro_f1
        row_metrics["best_selection_value"] = best_selection_value
        row_metrics["stale_epochs"] = stale_epochs
        log_progress(output_dir, "train_epoch_end", row_metrics)
        if patience > 0 and stale_epochs >= patience:
            log_progress(
                output_dir,
                "early_stop",
                {
                    "epoch": epoch,
                    "patience": patience,
                    "best_macro_f1": best_macro_f1,
                    "selection_metric": selection_metric,
                    "selection_direction": selection_direction,
                    "best_selection_value": best_selection_value,
                },
            )
            break
    if not evaluate_test:
        log_progress(
            output_dir,
            "test_skipped",
            {"reason": "evaluation.evaluate_test=false"},
        )
        return history, {}
    if not np.isfinite(best_selection_value):
        raise RuntimeError(f"No checkpoint had a finite validation {selection_metric}.")
    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = evaluate_model(
        model,
        split_rows.test,
        split_batches.test,
        device=device,
        classifier_keys=classifier_keys,
        train_class_values=train_class_values,
        evaluate_target_value_pred=target_value_loss_weight > 0.0,
        evaluate_target_vector_pred=target_vector_loss_weight > 0.0,
        target_vector_columns=target_vector_columns,
        primary_target_vector_columns=primary_target_vector_columns,
    )
    log_progress(
        output_dir,
        "test_evaluated",
        {
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "selection_metric": checkpoint.get("selection_metric", selection_metric),
            "selection_direction": checkpoint.get(
                "selection_direction",
                selection_direction,
            ),
            "checkpoint_selection_value": checkpoint.get("selection_value"),
            "test_metrics": test_metrics,
        },
    )
    return history, test_metrics



def default_cache_mode(model_kind: str) -> str:
    return {"deepset": "expression", "spatial_gat": "rank1"}.get(model_kind, "rank2")


def _resolve_target_vector_loss_weights(
    target_vector_cfg: Mapping[str, Any],
    target_vector_columns: tuple[str, ...],
) -> tuple[float, ...]:
    raw_weights = target_vector_cfg.get("loss_weights")
    if raw_weights is None:
        return tuple(1.0 for _ in target_vector_columns)
    if isinstance(raw_weights, Mapping):
        unknown = sorted(set(str(key) for key in raw_weights) - set(target_vector_columns))
        missing = [column for column in target_vector_columns if column not in raw_weights]
        if unknown or missing:
            raise ValueError(
                "target_vector.loss_weights mapping must name every target column exactly; "
                f"missing={missing}, unknown={unknown}."
            )
        weights = tuple(float(raw_weights[column]) for column in target_vector_columns)
    else:
        weights = tuple(float(value) for value in raw_weights)
        if len(weights) != len(target_vector_columns):
            raise ValueError(
                "target_vector.loss_weights must have one value per target column; "
                f"got {len(weights)} weights for {len(target_vector_columns)} columns."
            )
    if not all(np.isfinite(weight) and weight >= 0.0 for weight in weights):
        raise ValueError("target_vector.loss_weights must be finite and non-negative.")
    if weights and not any(weight > 0.0 for weight in weights):
        raise ValueError("At least one target_vector.loss_weights entry must be positive.")
    return weights


def train_from_config(config: Mapping[str, Any], *, device: torch.device) -> dict[str, Any]:
    rows = config["rows"]
    if not isinstance(rows, list):
        raise TypeError("config['rows'] must be a loaded list of CosmxManifestRow instances.")
    seed = int(config.get("seed", 41))
    set_seed(seed)
    output_dir = Path(config.get("output_dir", "outputs/cosmx_nsclc_ccnn"))
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "progress.jsonl"
    progress_path.unlink(missing_ok=True)
    split_cfg = config.get("split", {})
    target_vector_cfg = config.get("target_vector", {}) or {}
    target_vector_columns = tuple(
        str(column)
        for column in (
            config.get("target_vector_columns")
            or target_vector_cfg.get("columns")
            or []
        )
    )
    primary_target_vector_columns = tuple(
        str(column)
        for column in (target_vector_cfg.get("primary_columns") or target_vector_columns)
    )
    target_vector_loss_weights = _resolve_target_vector_loss_weights(
        target_vector_cfg,
        target_vector_columns,
    )
    missing_primary_columns = [
        column
        for column in primary_target_vector_columns
        if column not in target_vector_columns
    ]
    if missing_primary_columns:
        raise ValueError(
            "target_vector.primary_columns must be a subset of target_vector.columns; "
            f"missing: {missing_primary_columns}."
        )
    split_rows, split_protocol = split_rows_with_metadata_from_config(rows, split_cfg)
    split_rows, target_transform = refit_target_vectors_for_split(
        split_rows,
        target_vector_cfg,
    )
    if target_transform is not None:
        write_json(output_dir / "target_transform.json", target_transform)
    write_json(output_dir / "split_protocol.json", split_protocol)
    write_split_csv(split_rows, output_dir / "split.csv")
    log_progress(
        output_dir,
        "run_start",
        {
            "seed": seed,
            "output_dir": str(output_dir),
            "manifest_summary": manifest_summary(rows),
            "split": {
                "train": len(split_rows.train),
                "val": len(split_rows.val),
                "test": len(split_rows.test),
            },
            "split_protocol": split_protocol,
            "target_vector_columns": list(target_vector_columns),
            "primary_target_vector_columns": list(primary_target_vector_columns),
            "target_vector_loss_weights": list(target_vector_loss_weights),
        },
    )
    log_every_patches = int(config.get("log_every_patches", 500))
    cover_cfg = CoverConfig(**config.get("cover", {}))
    gene_dim, n_classes = infer_dimensions(rows)
    model_cfg = dict(config.get("model", {}))
    model_kind = str(model_cfg.get("kind", "cosmx_topo_patch_residual_rank2"))
    raw_cache_mode = config.get("cache_mode")
    requested_cache_mode = (
        str(raw_cache_mode) if raw_cache_mode else default_cache_mode(model_kind)
    )
    if requested_cache_mode not in CACHE_MODE_KEYS:
        raise ValueError(
            f"Unsupported cache_mode {requested_cache_mode!r}; "
            f"expected one of {sorted(CACHE_MODE_KEYS)}."
        )
    cache_keys = CACHE_MODE_KEYS[requested_cache_mode]
    cover_spec: CoverSpec | None = None
    if requested_cache_mode == "rank2":
        train_patches = load_patch_set(split_rows.train)
        cover_spec = fit_cover_spec(train_patches, cover_cfg, seed=seed)
        del train_patches
        gc.collect()
        cover_payload = {
            "cache_mode": requested_cache_mode,
            "cover_scalars": cover_spec.scalar_names,
            "cover_scalar_modes": cover_spec.scalar_cover_modes,
            "cover_signature_genes": cover_spec.signature_present_genes,
        }
    else:
        gc.collect()
        cover_payload = {
            "cache_mode": requested_cache_mode,
            "cover_scalars": [],
            "cover_scalar_modes": [],
            "cover_signature_genes": {},
            "rank1_k_neighbors": int(cover_cfg.k_neighbors),
            "rank1_radius": cover_cfg.radius,
        }
    log_progress(output_dir, "cover_fit_complete", cover_payload)
    if target_vector_columns:
        model_cfg["target_vector_dim"] = len(target_vector_columns)
    if bool(model_cfg.get("use_region_type_encoder", False)):
        if cover_spec is None:
            raise ValueError("use_region_type_encoder=True requires rank2 cover_spec/cache mode.")
        model_cfg["region_type_dim"] = region_type_feature_dim(cover_spec)
    if model_kind == "cosmx_topo_patch_residual_rank2" and cover_cfg.rank2_edge_features == "topology":
        model_cfg.setdefault("rank2_edge_dim", 5)
    complex_cache_workers = int(config.get("complex_cache_workers", 8))
    evaluate_test = bool(config.get("evaluate_test", True))
    split_batches = cache_split_complexes(
        split_rows,
        cover_spec,
        cover_config=cover_cfg,
        cache_mode=requested_cache_mode,
        output_dir=output_dir,
        num_workers=complex_cache_workers,
        log_every_patches=log_every_patches,
        cache_test=evaluate_test,
        target_vector_columns=target_vector_columns,
    )
    cache_summary = split_cache_summary(split_batches)
    log_progress(
        output_dir,
        "complex_cache_summary",
        {
            "complex_cache_workers": complex_cache_workers,
            "cache_mode": requested_cache_mode,
            "batch_keys": list(cache_keys),
            "cache": cache_summary,
        },
    )
    model = build_model(
        model_kind,
        gene_dim=gene_dim,
        n_classes=n_classes,
        config=model_cfg,
    ).to(device)
    log_progress(
        output_dir,
        "model_initialized",
        {
            "model_kind": model_kind,
            "gene_dim": gene_dim,
            "n_classes": n_classes,
            "n_parameters": int(sum(param.numel() for param in model.parameters())),
            "cache_mode": requested_cache_mode,
            "batch_keys": list(cache_keys),
        },
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.get("learning_rate", 1e-3)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    train_history, test_metrics = train_classifier(
        model,
        split_rows,
        split_batches,
        optimizer,
        device=device,
        epochs=int(config.get("epochs", 100)),
        label_smoothing=float(config.get("label_smoothing", 0.05)),
        classification_loss_weight=float(config.get("classification_loss_weight", 1.0)),
        target_value_loss_weight=float(config.get("target_value_loss_weight", 0.0)),
        target_value_loss_mode=str(config.get("target_value_loss", "huber")),
        target_vector_loss_weight=float(config.get("target_vector_loss_weight", 0.0)),
        target_vector_loss_mode=str(config.get("target_vector_loss", "huber")),
        target_vector_loss_weights=target_vector_loss_weights,
        target_vector_columns=target_vector_columns,
        primary_target_vector_columns=primary_target_vector_columns,
        patience=int(config.get("patience", 15)),
        output_dir=output_dir,
        log_every_patches=log_every_patches,
        classifier_keys=cache_keys,
        shuffle_training=bool(config.get("shuffle_training", True)),
        shuffle_seed=int(config.get("shuffle_seed", seed)),
        gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 1)),
        selection_metric=str(config.get("selection_metric", "macro_f1")),
        selection_direction=str(config.get("selection_direction", "auto")),
        evaluate_test=evaluate_test,
    )
    cover_config_payload = asdict(cover_cfg)
    if cover_cfg.signature_gene_names:
        cover_config_payload["signature_gene_names"] = {
            "n_genes": len(cover_cfg.signature_gene_names),
            "source": cover_cfg.resolved_gene_names_path or "inline_config",
        }
    result = {
        "model_kind": model_kind,
        "seed": seed,
        "runtime": config.get("runtime", {}),
        "manifest_summary": manifest_summary(rows),
        "split": _result_split_metadata(split_rows, split_protocol),
        "target_vector_columns": list(target_vector_columns),
        "primary_target_vector_columns": list(primary_target_vector_columns),
        "target_vector": target_vector_cfg,
        "target_transform": target_transform,
        "leakage_policy": {
            "primary_inputs": sorted(PRIMARY_INPUT_KEYS),
            "annotation_usage": "target_only_manifest",
            "tumor_fraction_usage": "target_only_manifest",
            "cell_type_usage": "target_construction_only_not_npz_input",
            "precomputed_gene_embedding_usage": "forbidden_primary",
            "image_embedding_usage": "not_this_run",
            "signature_cover_usage": "predeclared_rna_programs_from_primary_expression"
            if cover_cfg.include_signature_covers
            else "not_this_run",
            "rna_interface_cover_usage": (
                "predeclared_rna_program_interfaces_from_primary_expression"
                if cover_cfg.include_rna_interface_covers
                else "not_this_run"
            ),
            "interface_topology_usage": "target_only_manifest"
            if target_vector_columns
            else "not_this_run",
        },
        "cover_config": cover_config_payload,
        "cache_mode": requested_cache_mode,
        "cover_scalars": cover_payload["cover_scalars"],
        "cover_scalar_modes": cover_payload["cover_scalar_modes"],
        "cover_signature_genes": cover_payload["cover_signature_genes"],
        "performance": {
            "complex_cache_workers": complex_cache_workers,
            "cache_mode": requested_cache_mode,
            "cache": cache_summary,
        },
        "selection_metric": str(config.get("selection_metric", "macro_f1")),
        "selection_direction": str(config.get("selection_direction", "auto")),
        "training_regimen": {
            "learning_rate": float(config.get("learning_rate", 1e-3)),
            "weight_decay": float(config.get("weight_decay", 1e-4)),
            "target_vector_loss_weights": list(target_vector_loss_weights),
            "deterministic_algorithms": bool(
                torch.are_deterministic_algorithms_enabled()
            ),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "gradient_accumulation_steps": int(
                config.get("gradient_accumulation_steps", 1)
            ),
            "shuffle_training": bool(config.get("shuffle_training", True)),
            "shuffle_seed": int(config.get("shuffle_seed", seed)),
        },
        "train_history": train_history,
        "test": test_metrics,
    }
    write_json(output_dir / "result.json", result)
    log_progress(
        output_dir,
        "run_complete",
        {
            "result_path": str(output_dir / "result.json"),
            "checkpoint_summary_path": str(output_dir / "checkpoint_summary.json"),
            "test": test_metrics,
        },
    )
    return result
