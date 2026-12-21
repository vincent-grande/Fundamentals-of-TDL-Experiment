from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .data import CosmxManifestRow, load_cosmx_manifest


SPATIAL_BLOCK_FOLD_COLUMN = "spatial_block_fold"


def _tissue_id(row: CosmxManifestRow, tissue_key: str) -> str:
    if tissue_key == "group_id":
        return row.group_id
    if tissue_key not in {"sample_id", "patient_id", "fov_id", "split_group"}:
        raise ValueError(
            "split.tissue_key must be sample_id, patient_id, fov_id, split_group, "
            f"or group_id; got {tissue_key!r}."
        )
    value = str(getattr(row, tissue_key))
    if not value:
        raise ValueError(f"Row {row.patch_id} has an empty {tissue_key} tissue identifier.")
    return value


def _center(row: CosmxManifestRow) -> np.ndarray:
    values = np.asarray(
        [row.center_x_global_px, row.center_y_global_px],
        dtype=np.float64,
    )
    if not bool(np.isfinite(values).all()):
        raise ValueError(
            f"Row {row.patch_id} is missing finite center_x_global_px/"
            "center_y_global_px coordinates. Rebuild the patch manifest with the "
            "included preparation script before using split.protocol="
            "'spatial_block_kfold'. Local patch coordinates cannot recover a global "
            "patch center because every patch is centered at (0, 0)."
        )
    return values


def _recursive_axis_median_blocks(coords: np.ndarray, k_folds: int) -> np.ndarray:
    """Partition points into deterministic, spatially contiguous axis-aligned blocks."""
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"coords must have shape (n, 2), got {coords.shape}.")
    if coords.shape[0] < k_folds:
        raise ValueError(
            f"Each tissue needs at least k_folds={k_folds} patches; got {coords.shape[0]}."
        )
    assignments = np.full(coords.shape[0], -1, dtype=np.int64)
    next_fold = 0

    def partition(indices: np.ndarray, n_blocks: int) -> None:
        nonlocal next_fold
        if n_blocks == 1:
            assignments[indices] = next_fold
            next_fold += 1
            return
        extent = np.ptp(coords[indices], axis=0)
        axis = int(np.argmax(extent))
        other_axis = 1 - axis
        # Coordinate tie-breakers and original position make the result independent
        # of input row order whenever patch centers or IDs are unique.
        order = np.lexsort((indices, coords[indices, other_axis], coords[indices, axis]))
        ordered = indices[order]
        left_blocks = n_blocks // 2
        left_size = int(round(ordered.size * left_blocks / n_blocks))
        left_size = min(max(left_blocks, left_size), ordered.size - (n_blocks - left_blocks))
        partition(ordered[:left_size], left_blocks)
        partition(ordered[left_size:], n_blocks - left_blocks)

    partition(np.arange(coords.shape[0], dtype=np.int64), k_folds)
    if next_fold != k_folds or bool(np.any(assignments < 0)):
        raise RuntimeError("Internal spatial partitioning error: not all folds were assigned.")
    return assignments


def assign_spatial_blocks(
    rows: Sequence[CosmxManifestRow],
    *,
    k_folds: int = 5,
    tissue_key: str = "sample_id",
) -> tuple[list[CosmxManifestRow], dict[str, Any]]:
    if k_folds < 3:
        raise ValueError("split.k_folds must be at least 3 for train/val/test splitting.")
    by_tissue: dict[str, list[CosmxManifestRow]] = defaultdict(list)
    for row in rows:
        by_tissue[_tissue_id(row, tissue_key)].append(row)
    if not by_tissue:
        raise ValueError("Cannot spatially split an empty manifest.")

    annotated: list[CosmxManifestRow] = []
    tissue_counts: dict[str, dict[str, int]] = {}
    for tissue_id in sorted(by_tissue):
        # Stable patch-ID ordering makes median ties reproducible even if CSV row order changes.
        tissue_rows = sorted(by_tissue[tissue_id], key=lambda row: row.patch_id)
        coords = np.stack([_center(row) for row in tissue_rows])
        folds = _recursive_axis_median_blocks(coords, k_folds)
        fold_counts = Counter(int(fold) for fold in folds)
        tissue_counts[tissue_id] = {
            str(fold): int(fold_counts.get(fold, 0)) for fold in range(k_folds)
        }
        for row, fold in zip(tissue_rows, folds, strict=True):
            extra_values = dict(row.extra_values)
            extra_values[SPATIAL_BLOCK_FOLD_COLUMN] = float(fold)
            annotated.append(replace(row, extra_values=extra_values))
    return annotated, tissue_counts


def _fold(row: CosmxManifestRow) -> int:
    value = row.extra_values.get(SPATIAL_BLOCK_FOLD_COLUMN)
    if value is None or not np.isfinite(value):
        raise ValueError(f"Row {row.patch_id} has no assigned spatial block fold.")
    return int(value)


def _normalized_cell_ids(values: np.ndarray) -> frozenset[str]:
    flat = np.asarray(values).reshape(-1)
    normalized: set[str] = set()
    for value in flat:
        if isinstance(value, bytes):
            text = value.decode("utf-8")
        else:
            text = str(value)
        if text:
            normalized.add(text)
    return frozenset(normalized)


def _read_neighborhood_cell_ids(
    row: CosmxManifestRow,
    key: str,
) -> frozenset[str] | None:
    with np.load(row.patch_path, allow_pickle=False) as payload:
        if key not in payload.files:
            return None
        values = _normalized_cell_ids(payload[key])
    return values or None


def _read_patch_radius(row: CosmxManifestRow) -> float:
    with np.load(row.patch_path, allow_pickle=False) as payload:
        if "cell_coords" not in payload.files:
            raise ValueError(f"{row.patch_path} has no cell_coords for the spatial guard.")
        coords = np.asarray(payload["cell_coords"], dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 2 or coords.shape[0] == 0:
            raise ValueError(
                f"{row.patch_path}: cell_coords must have non-empty shape (n, 2), "
                f"got {coords.shape}."
            )
        mask = (
            np.asarray(payload["mask"], dtype=bool)
            if "mask" in payload.files
            else np.ones(coords.shape[0], dtype=bool)
        )
    if mask.shape != (coords.shape[0],) or not bool(mask.any()):
        raise ValueError(f"{row.patch_path}: no valid cells are available for radius estimation.")
    center = coords[0]
    return float(np.linalg.norm(coords[mask] - center[None, :], axis=1).max(initial=0.0))


def _filter_exact_cell_overlap(
    candidates: Sequence[CosmxManifestRow],
    protected: Sequence[CosmxManifestRow],
    cell_ids: Mapping[str, frozenset[str]],
) -> tuple[list[CosmxManifestRow], list[CosmxManifestRow]]:
    protected_ids: set[str] = set()
    for row in protected:
        protected_ids.update(cell_ids[row.patch_id])
    kept, dropped = [], []
    for row in candidates:
        (dropped if protected_ids.intersection(cell_ids[row.patch_id]) else kept).append(row)
    return kept, dropped


def _filter_center_distance(
    candidates: Sequence[CosmxManifestRow],
    protected: Sequence[CosmxManifestRow],
    radii: Mapping[str, float],
    *,
    tissue_key: str,
    buffer_distance_px: float,
) -> tuple[list[CosmxManifestRow], list[CosmxManifestRow]]:
    protected_by_tissue: dict[str, list[CosmxManifestRow]] = defaultdict(list)
    for row in protected:
        protected_by_tissue[_tissue_id(row, tissue_key)].append(row)
    kept, dropped = [], []
    for tissue_id, tissue_candidates_iter in _group_rows(candidates, tissue_key).items():
        tissue_candidates = list(tissue_candidates_iter)
        tissue_protected = protected_by_tissue.get(tissue_id, [])
        if not tissue_protected:
            kept.extend(tissue_candidates)
            continue
        protected_coords = np.stack([_center(row) for row in tissue_protected])
        protected_radii = np.asarray(
            [radii[row.patch_id] for row in tissue_protected], dtype=np.float64
        )
        tree = cKDTree(protected_coords)
        maximum_protected_radius = float(protected_radii.max(initial=0.0))
        for row in tissue_candidates:
            center = _center(row)
            radius = float(radii[row.patch_id])
            query_radius = radius + maximum_protected_radius + buffer_distance_px
            neighbors = tree.query_ball_point(center, query_radius)
            conflict = any(
                np.linalg.norm(center - protected_coords[index])
                <= radius + protected_radii[index] + buffer_distance_px
                for index in neighbors
            )
            (dropped if conflict else kept).append(row)
    return kept, dropped


def _group_rows(
    rows: Sequence[CosmxManifestRow], tissue_key: str
) -> dict[str, list[CosmxManifestRow]]:
    grouped: dict[str, list[CosmxManifestRow]] = defaultdict(list)
    for row in rows:
        grouped[_tissue_id(row, tissue_key)].append(row)
    return grouped


def _counts(rows: Sequence[CosmxManifestRow]) -> dict[str, int]:
    return dict(sorted(Counter(row.sample_id for row in rows).items()))


def make_spatial_block_kfold_split(
    rows: Sequence[CosmxManifestRow],
    config: Mapping[str, Any],
) -> tuple[
    tuple[list[CosmxManifestRow], list[CosmxManifestRow], list[CosmxManifestRow]],
    dict[str, Any],
]:
    """Create a within-tissue block split, then remove cross-split patch overlap."""
    k_folds = int(config.get("k_folds", 5))
    if k_folds < 3:
        raise ValueError("split.k_folds must be at least 3 for train/val/test splitting.")
    rotation = int(config.get("rotation", 0)) % k_folds
    tissue_key = str(config.get("tissue_key", "sample_id"))
    requested_guard = str(config.get("overlap_guard", "auto"))
    if requested_guard not in {"auto", "exact_cell_ids", "center_distance"}:
        raise ValueError(
            "split.overlap_guard must be auto, exact_cell_ids, or center_distance; "
            f"got {requested_guard!r}."
        )
    buffer_distance_px = float(config.get("buffer_distance_px", 0.0))
    if not np.isfinite(buffer_distance_px) or buffer_distance_px < 0.0:
        raise ValueError("split.buffer_distance_px must be finite and non-negative.")
    neighborhood_key = str(config.get("neighborhood_cell_ids_key", "cell_keys"))
    patch_ids = [row.patch_id for row in rows]
    duplicate_patch_ids = sorted(
        patch_id for patch_id, count in Counter(patch_ids).items() if count > 1
    )
    if duplicate_patch_ids:
        raise ValueError(
            "Spatial overlap auditing requires unique patch_id values; duplicates include "
            f"{duplicate_patch_ids[:5]}."
        )

    annotated, tissue_fold_counts = assign_spatial_blocks(
        rows,
        k_folds=k_folds,
        tissue_key=tissue_key,
    )
    test_fold = rotation
    val_fold = (rotation + 1) % k_folds
    train_folds = [fold for fold in range(k_folds) if fold not in {test_fold, val_fold}]
    test = [row for row in annotated if _fold(row) == test_fold]
    val = [row for row in annotated if _fold(row) == val_fold]
    train = [row for row in annotated if _fold(row) in train_folds]
    initial = {"train": list(train), "val": list(val), "test": list(test)}

    cell_ids: dict[str, frozenset[str]] = {}
    exact_available = requested_guard != "center_distance"
    if exact_available:
        for row in annotated:
            identifiers = _read_neighborhood_cell_ids(row, neighborhood_key)
            if identifiers is None:
                exact_available = False
                cell_ids.clear()
                break
            cell_ids[row.patch_id] = identifiers
    if requested_guard == "exact_cell_ids" and not exact_available:
        raise ValueError(
            "split.overlap_guard='exact_cell_ids' requires every patch NPZ to contain "
            f"{neighborhood_key!r}. Rebuild the data or use overlap_guard='auto' for "
            "the conservative center-distance fallback."
        )

    dropped: dict[str, list[CosmxManifestRow]] = {"train": [], "val": [], "test": []}
    used_guards: list[str] = []
    if exact_available:
        used_guards.append("exact_cell_ids")
        val, dropped["val"] = _filter_exact_cell_overlap(val, test, cell_ids)
        train, dropped["train"] = _filter_exact_cell_overlap(train, [*test, *val], cell_ids)

    # A positive halo is additive even when exact identifiers are present. If exact
    # identifiers are unavailable, patch bounding-circle separation is mandatory.
    use_distance = not exact_available or buffer_distance_px > 0.0
    radii: dict[str, float] | None = None
    if use_distance:
        used_guards.append("center_distance_patch_extent")
        radii = {row.patch_id: _read_patch_radius(row) for row in annotated}
        val, distance_dropped_val = _filter_center_distance(
            val,
            test,
            radii,
            tissue_key=tissue_key,
            buffer_distance_px=buffer_distance_px,
        )
        train, distance_dropped_train = _filter_center_distance(
            train,
            [*test, *val],
            radii,
            tissue_key=tissue_key,
            buffer_distance_px=buffer_distance_px,
        )
        dropped["val"].extend(distance_dropped_val)
        dropped["train"].extend(distance_dropped_train)

    final = {"train": train, "val": val, "test": test}
    if any(not split_rows for split_rows in final.values()):
        counts = {name: len(split_rows) for name, split_rows in final.items()}
        raise ValueError(
            "The spatial overlap guard emptied at least one split. Reduce the buffer, "
            f"increase patches per tissue, or inspect patch scale; final counts={counts}."
        )
    final_tissue_split_counts = {
        tissue_id: {
            split_name: sum(
                _tissue_id(row, tissue_key) == tissue_id for row in split_rows
            )
            for split_name, split_rows in final.items()
        }
        for tissue_id in tissue_fold_counts
    }
    missing_tissue_splits = {
        tissue_id: counts
        for tissue_id, counts in final_tissue_split_counts.items()
        if any(count == 0 for count in counts.values())
    }
    if missing_tissue_splits:
        raise ValueError(
            "The overlap guard removed an entire train, validation, or test portion from "
            "at least one tissue. Adjust the buffer or patch density; affected tissues="
            f"{missing_tissue_splits}."
        )
    post_guard_audit: dict[str, Any] = {"passed": True}
    if exact_available:
        split_cell_ids = {
            split_name: set().union(*(cell_ids[row.patch_id] for row in split_rows))
            for split_name, split_rows in final.items()
        }
        shared_counts = {
            f"{left}_{right}": len(split_cell_ids[left] & split_cell_ids[right])
            for left, right in (("train", "val"), ("train", "test"), ("val", "test"))
        }
        if any(shared_counts.values()):
            raise RuntimeError(f"Exact cell-overlap audit failed after filtering: {shared_counts}.")
        post_guard_audit["shared_cell_id_counts"] = shared_counts
    if use_distance:
        assert radii is not None
        _, val_violations = _filter_center_distance(
            val,
            test,
            radii,
            tissue_key=tissue_key,
            buffer_distance_px=buffer_distance_px,
        )
        _, train_violations = _filter_center_distance(
            train,
            [*test, *val],
            radii,
            tissue_key=tissue_key,
            buffer_distance_px=buffer_distance_px,
        )
        distance_violations = len(val_violations) + len(train_violations)
        if distance_violations:
            raise RuntimeError(
                "Center-distance overlap audit failed after filtering: "
                f"{distance_violations} violations."
            )
        post_guard_audit.update(
            {
                "center_distance_violation_count": distance_violations,
                "required_clearance": (
                    "center_distance > candidate_radius + protected_radius + "
                    "buffer_distance_px"
                ),
            }
        )
    metadata = {
        "protocol": "spatial_block_kfold",
        "partitioner": "recursive_longest_axis_median",
        "partition_before_split_assignment": True,
        "k_folds": k_folds,
        "rotation": rotation,
        "test_fold": test_fold,
        "val_fold": val_fold,
        "train_folds": train_folds,
        "tissue_key": tissue_key,
        "coordinate_columns": ["center_x_global_px", "center_y_global_px"],
        "overlap_guard_requested": requested_guard,
        "overlap_guards_used": used_guards,
        "neighborhood_cell_ids_key": neighborhood_key,
        "buffer_distance_px": buffer_distance_px,
        "initial_counts": {name: len(values) for name, values in initial.items()},
        "final_counts": {name: len(values) for name, values in final.items()},
        "dropped_counts": {name: len(values) for name, values in dropped.items()},
        "dropped_patch_ids": {
            name: sorted(row.patch_id for row in values) for name, values in dropped.items()
        },
        "post_guard_audit": post_guard_audit,
        "initial_sample_counts": {name: _counts(values) for name, values in initial.items()},
        "final_sample_counts": {name: _counts(values) for name, values in final.items()},
        "tissue_fold_counts": tissue_fold_counts,
        "final_tissue_split_counts": final_tissue_split_counts,
        "guard_note": (
            "Exact patch-neighborhood cell identifiers were compared across splits."
            if exact_available
            else "Exact patch-neighborhood cell identifiers were unavailable. The fallback "
            "removes lower-priority patches unless their center distance is greater than "
            "the sum of both observed patch radii plus buffer_distance_px. Patch radii "
            "are conservative bounding circles computed from local cell coordinates."
        ),
    }
    return (train, val, test), metadata


def write_spatial_fold_manifest(
    *,
    source_manifest_path: str | Path,
    output_manifest_path: str | Path,
    config: Mapping[str, Any],
    diagnostics_path: str | Path | None = None,
) -> dict[str, Any]:
    """Write one rotation while preserving every source-manifest research column."""
    source = Path(source_manifest_path)
    output = Path(output_manifest_path)
    diagnostics = (
        Path(diagnostics_path)
        if diagnostics_path is not None
        else output.with_suffix(".split_protocol.json")
    )
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        raw_rows = [dict(row) for row in reader]
        fieldnames = list(reader.fieldnames or [])
    if not raw_rows or not fieldnames:
        raise ValueError(f"Source manifest {source} is empty.")
    if "patch_id" not in fieldnames or "patch_path" not in fieldnames:
        raise ValueError("Source manifest must contain patch_id and patch_path columns.")

    rows = load_cosmx_manifest(source)
    (train, val, test), metadata = make_spatial_block_kfold_split(rows, config)
    assignments: dict[str, tuple[str, CosmxManifestRow]] = {
        row.patch_id: (split_name, row)
        for split_name, split_rows in (("train", train), ("val", val), ("test", test))
        for row in split_rows
    }
    output_fields = list(fieldnames)
    for column in ("split", SPATIAL_BLOCK_FOLD_COLUMN):
        if column not in output_fields:
            output_fields.append(column)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fields)
        writer.writeheader()
        for raw_row in raw_rows:
            patch_id = str(raw_row.get("patch_id", ""))
            assignment = assignments.get(patch_id)
            if assignment is None:
                continue
            split_name, row = assignment
            out = dict(raw_row)
            out["patch_path"] = os.path.relpath(row.patch_path, start=output.parent)
            out["split"] = split_name
            out[SPATIAL_BLOCK_FOLD_COLUMN] = str(_fold(row))
            writer.writerow(out)

    metadata = {
        **metadata,
        "source_manifest": str(source),
        "output_manifest": str(output),
        "diagnostics_path": str(diagnostics),
        "output_rows": len(assignments),
        "source_rows": len(rows),
        "source_columns_preserved": fieldnames,
    }
    diagnostics.parent.mkdir(parents=True, exist_ok=True)
    diagnostics.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata
