"""Build immune-centered patches and record the covariates for target construction."""

from __future__ import annotations

import csv
import re
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .download import FLAT_FILE_GLOBS, samples_from_config
from .utils import write_json

GENE_EXCLUDE_RE = re.compile(r"^(fov|FOV|cell_ID|cell_id|cellid)$")
CONTROL_RE = re.compile(r"^(NegPrb|Negative|SystemControl)", re.IGNORECASE)
IMMUNE_MARKERS_DEFAULT = ("Mean.CD45", "Mean.CD3")
TUMOR_MARKERS_DEFAULT = ("Mean.PanCK",)
COVER_MARKERS_DEFAULT = ("Mean.PanCK", "Mean.CD45", "Mean.CD3")


@dataclass(frozen=True)
class PreparedSample:
    sample_id: str
    patient_id: str
    exprmat_file: Path
    metadata_file: Path


@dataclass(frozen=True)
class CandidateCenter:
    sample_id: str
    patient_id: str
    fov_id: str
    center_cell_key: str
    center_x_global_px: float
    center_y_global_px: float
    target_value: float
    source_index: int
    split_group: str


def _find_one(root: Path, pattern: str) -> Path:
    matches = sorted(root.rglob(pattern))
    if not matches:
        raise FileNotFoundError(f"No file matching {pattern!r} under {root}")
    return matches[0]


def _parallel_map[T, U](
    fn: Callable[[T], U],
    values: list[T],
    *,
    num_workers: int,
) -> list[U]:
    workers = max(1, min(int(num_workers), len(values) if values else 1))
    if workers <= 1 or len(values) <= 1:
        return [fn(value) for value in values]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(fn, values))


def prepared_samples_from_config(config: dict[str, Any], config_path: Path) -> list[PreparedSample]:
    samples = []
    for sample in samples_from_config(config, config_path):
        expected = {**FLAT_FILE_GLOBS, **(sample.expected_globs or {})}
        samples.append(
            PreparedSample(
                sample_id=sample.sample_id,
                patient_id=sample.patient_id,
                exprmat_file=_find_one(sample.extract_dir, expected["exprMat"]),
                metadata_file=_find_one(sample.extract_dir, expected["metadata"]),
            )
        )
    return samples


def gene_columns(columns: list[str]) -> list[str]:
    return [
        col
        for col in columns
        if not GENE_EXCLUDE_RE.match(str(col)) and not CONTROL_RE.match(str(col))
    ]


def _required_columns(frame: pd.DataFrame, columns: list[str], path: Path) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def load_sample_table(sample: PreparedSample) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    expr = pd.read_csv(sample.exprmat_file)
    meta = pd.read_csv(sample.metadata_file)
    _required_columns(expr, ["fov", "cell_ID"], sample.exprmat_file)
    _required_columns(meta, ["fov", "cell_ID"], sample.metadata_file)
    coord_cols = ["CenterX_global_px", "CenterY_global_px"]
    _required_columns(meta, coord_cols, sample.metadata_file)
    expr = expr[expr["cell_ID"].astype(int) != 0].copy()
    genes = gene_columns([str(col) for col in expr.columns])
    merged = expr[["fov", "cell_ID", *genes]].merge(
        meta,
        on=["fov", "cell_ID"],
        how="inner",
        validate="one_to_one",
    )
    if merged.empty:
        raise ValueError(f"No cells joined for sample {sample.sample_id}.")
    merged["sample_id"] = sample.sample_id
    merged["patient_id"] = sample.patient_id
    merged["cell_key"] = (
        sample.sample_id
        + "::"
        + merged["fov"].astype(str)
        + "::"
        + merged["cell_ID"].astype(str)
    )
    gexp = merged[genes].to_numpy(dtype=np.float32, copy=True)
    return merged, gexp, genes


def _split_groups(
    candidates: list[CandidateCenter],
    *,
    seed: int,
    val_fraction: float,
    test_fraction: float,
) -> dict[str, str]:
    groups = sorted({candidate.split_group for candidate in candidates})
    if len(groups) < 3:
        raise ValueError(
            "Need at least three split groups for train/val/test. Use split_mode='fov' "
            "for smoke runs when patient/sample groups are too few."
        )
    rng = np.random.default_rng(seed)
    shuffled = list(groups)
    rng.shuffle(shuffled)
    n_test = max(1, round(len(groups) * test_fraction))
    n_val = max(1, round(len(groups) * val_fraction))
    if n_test + n_val >= len(groups):
        n_test = 1
        n_val = 1
    test = set(shuffled[:n_test])
    val = set(shuffled[n_test : n_test + n_val])
    return {
        group: "test" if group in test else "val" if group in val else "train"
        for group in groups
    }


def _target_bins(
    candidates: list[CandidateCenter],
    split_lookup: dict[str, str],
) -> tuple[np.ndarray, dict[str, int]]:
    train_values = np.asarray(
        [
            candidate.target_value
            for candidate in candidates
            if split_lookup[candidate.split_group] == "train"
        ],
        dtype=float,
    )
    if train_values.size == 0:
        raise ValueError("Cannot fit target bins without train candidates.")
    thresholds = np.quantile(train_values, [1 / 3, 2 / 3])
    counts = {"low": 0, "medium": 0, "high": 0}
    for value in train_values:
        if value <= thresholds[0]:
            counts["low"] += 1
        elif value <= thresholds[1]:
            counts["medium"] += 1
        else:
            counts["high"] += 1
    return thresholds.astype(float), counts


def _assign_bin(value: float, thresholds: np.ndarray) -> tuple[int, str]:
    if value <= thresholds[0]:
        return 0, "low"
    if value <= thresholds[1]:
        return 1, "medium"
    return 2, "high"


def _choose_split_mode(
    sample_tables: list[pd.DataFrame],
    requested: str,
) -> str:
    if requested != "auto":
        return requested
    patients = {str(table["patient_id"].iloc[0]) for table in sample_tables}
    samples = {str(table["sample_id"].iloc[0]) for table in sample_tables}
    fovs = {
        f"{table['sample_id'].iloc[0]}::fov_{fov}"
        for table in sample_tables
        for fov in table["fov"].astype(str).unique()
    }
    if len(patients) >= 3:
        return "patient"
    if len(samples) >= 3:
        return "sample"
    if len(fovs) >= 3:
        return "fov"
    raise ValueError("Could not find at least three patient, sample, or FOV groups.")


def _split_group(row: pd.Series, mode: str) -> str:
    if mode == "patient":
        return str(row["patient_id"])
    if mode == "sample":
        return str(row["sample_id"])
    if mode == "fov":
        return f"{row['sample_id']}::fov_{row['fov']}"
    raise ValueError(f"Unsupported split mode {mode!r}.")


def _scaled_marker_values(
    table: pd.DataFrame, markers: tuple[str, ...]
) -> tuple[np.ndarray, list[str]]:
    present = [marker for marker in markers if marker in table.columns]
    if not present:
        raise ValueError(f"None of the requested marker columns are present: {list(markers)}")
    values = (
        table[present]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float32, copy=True)
    )
    values = np.log1p(np.maximum(values, 0.0))
    median = np.median(values, axis=0, keepdims=True)
    q75 = np.quantile(values, 0.75, axis=0, keepdims=True)
    q25 = np.quantile(values, 0.25, axis=0, keepdims=True)
    scale = np.maximum(q75 - q25, 1e-3)
    return (values - median) / scale, present


def _marker_mask(
    table: pd.DataFrame,
    markers: tuple[str, ...],
    *,
    quantile: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not 0.0 < quantile < 1.0:
        raise ValueError("marker quantile must be in (0, 1).")
    values, present = _scaled_marker_values(table, markers)
    score = values.mean(axis=1)
    threshold = float(np.quantile(score, quantile))
    mask = score >= threshold
    return mask, {
        "mode": "marker_quantile",
        "markers": present,
        "quantile": float(quantile),
        "threshold": threshold,
        "positive_fraction": float(mask.mean()) if mask.size else 0.0,
    }


def _sample_candidates(
    table: pd.DataFrame,
    *,
    target_neighbors: int,
    center_markers: tuple[str, ...],
    target_markers: tuple[str, ...],
    center_marker_quantile: float,
    target_marker_quantile: float,
    split_mode: str,
    max_per_sample: int,
    seed: int,
) -> tuple[list[CandidateCenter], dict[str, Any]]:
    coords = table[["CenterX_global_px", "CenterY_global_px"]].to_numpy(dtype=np.float32)
    tumor, target_diagnostics = _marker_mask(table, target_markers, quantile=target_marker_quantile)
    immune, center_diagnostics = _marker_mask(table, center_markers, quantile=center_marker_quantile)
    diagnostics = {"target": target_diagnostics, "center": center_diagnostics}
    center_indices = np.flatnonzero(immune)
    if center_indices.size == 0:
        return [], diagnostics
    n_neighbors = min(max(2, target_neighbors + 1), coords.shape[0])
    nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(coords)
    _, indices = nbrs.kneighbors(coords[center_indices])
    candidates = []
    for row_index, neigh in zip(center_indices, indices, strict=False):
        neigh = neigh[neigh != row_index][:target_neighbors]
        if neigh.size == 0:
            continue
        target_value = float(tumor[neigh].mean())
        row = table.iloc[int(row_index)]
        candidates.append(
            CandidateCenter(
                sample_id=str(row["sample_id"]),
                patient_id=str(row["patient_id"]),
                fov_id=str(row["fov"]),
                center_cell_key=str(row["cell_key"]),
                center_x_global_px=float(row["CenterX_global_px"]),
                center_y_global_px=float(row["CenterY_global_px"]),
                target_value=target_value,
                source_index=int(row_index),
                split_group=_split_group(row, split_mode),
            )
        )
    if max_per_sample > 0 and len(candidates) > max_per_sample:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(candidates), size=max_per_sample, replace=False))
        candidates = [candidates[int(i)] for i in idx]
    return candidates, diagnostics


def _batched_patch_indices(
    coords: np.ndarray,
    center_indices: np.ndarray,
    *,
    patch_cells: int,
) -> list[np.ndarray]:
    if center_indices.size == 0:
        return []
    n_cells = min(max(1, patch_cells), coords.shape[0])
    nbrs = NearestNeighbors(n_neighbors=n_cells).fit(coords)
    _, indices = nbrs.kneighbors(coords[center_indices])
    patches = []
    for center_index, ordered in zip(center_indices, indices, strict=False):
        ordered = ordered[ordered != center_index][: max(0, n_cells - 1)]
        patches.append(
            np.concatenate([np.asarray([center_index], dtype=np.int64), ordered]).astype(np.int64)
        )
    return patches


def _cell_keys_for_npz(table: pd.DataFrame, patch_idx: np.ndarray) -> np.ndarray:
    """Return audit identifiers in an allow_pickle=False-safe Unicode array."""
    values = table.iloc[patch_idx]["cell_key"].astype(str).tolist()
    return np.asarray(values, dtype=np.str_)


def write_manifest(rows: list[dict[str, Any]], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "patch_path",
        "patch_id",
        "sample_id",
        "patient_id",
        "fov_id",
        "target",
        "target_name",
        "target_value",
        "center_cell_key",
        "center_x_global_px",
        "center_y_global_px",
        "task_name",
        "split",
        "split_group",
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def prepare_no_leakage_patches(
    samples: list[PreparedSample],
    *,
    output_dir: Path,
    manifest_path: Path,
    task_name: str = "tumor_neighbor_fraction_3bin",
    center_markers: tuple[str, ...] = IMMUNE_MARKERS_DEFAULT,
    target_markers: tuple[str, ...] = TUMOR_MARKERS_DEFAULT,
    cover_markers: tuple[str, ...] = COVER_MARKERS_DEFAULT,
    center_marker_quantile: float = 0.75,
    target_marker_quantile: float = 0.67,
    target_neighbors: int = 100,
    patch_cells: int = 128,
    max_per_sample: int = 0,
    split_mode: str = "auto",
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 41,
    num_workers: int = 1,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, int(num_workers))
    loaded = _parallel_map(load_sample_table, samples, num_workers=workers)
    genes = loaded[0][2]
    for sample, (_table, _gexp, sample_genes) in zip(samples, loaded, strict=False):
        if list(sample_genes) != list(genes):
            raise ValueError(
                f"Sample {sample.sample_id} gene columns differ from the first sample. "
                "A shared patch gene order is required for training and biology-signature covers."
            )
    tables = [item[0] for item in loaded]
    chosen_split_mode = _choose_split_mode(tables, split_mode)
    all_candidates = []
    phenotype_diagnostics = {}
    sample_payloads = list(zip(samples, loaded, strict=False))

    def candidate_job(
        payload: tuple[PreparedSample, tuple[pd.DataFrame, np.ndarray, list[str]]],
    ) -> tuple[str, list[CandidateCenter], dict[str, Any]]:
        sample, (table, _gexp, _genes) = payload
        sample_candidates, sample_diagnostics = _sample_candidates(
            table,
            target_neighbors=target_neighbors,
            center_markers=center_markers,
            target_markers=target_markers,
            center_marker_quantile=center_marker_quantile,
            target_marker_quantile=target_marker_quantile,
            split_mode=chosen_split_mode,
            max_per_sample=max_per_sample,
            seed=seed,
        )
        return sample.sample_id, sample_candidates, sample_diagnostics

    for sample_id, sample_candidates, sample_diagnostics in _parallel_map(
        candidate_job,
        sample_payloads,
        num_workers=workers,
    ):
        phenotype_diagnostics[sample_id] = sample_diagnostics
        all_candidates.extend(sample_candidates)
    if not all_candidates:
        raise RuntimeError("No immune-centered candidates were found.")
    split_lookup = _split_groups(
        all_candidates,
        seed=seed,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
    )
    thresholds, train_bin_counts = _target_bins(all_candidates, split_lookup)
    by_sample = {
        sample.sample_id: (table, gexp, genes)
        for sample, (table, gexp, genes) in zip(samples, loaded, strict=False)
    }
    marker_by_sample = {
        sample.sample_id: _scaled_marker_values(table, cover_markers)
        for sample, (table, _gexp, _genes) in sample_payloads
    }
    rows = []
    sample_counts: Counter[str] = Counter()
    candidates_by_sample: dict[str, list[CandidateCenter]] = {
        sample.sample_id: [] for sample in samples
    }
    for candidate in all_candidates:
        candidates_by_sample[candidate.sample_id].append(candidate)

    def write_sample_patches(sample: PreparedSample) -> tuple[str, list[dict[str, Any]], int]:
        candidates = candidates_by_sample[sample.sample_id]
        if not candidates:
            return sample.sample_id, [], 0
        table, gexp, _genes = by_sample[sample.sample_id]
        coords = table[["CenterX_global_px", "CenterY_global_px"]].to_numpy(dtype=np.float32)
        center_indices = np.asarray(
            [candidate.source_index for candidate in candidates],
            dtype=np.int64,
        )
        patch_indices = _batched_patch_indices(
            coords,
            center_indices,
            patch_cells=patch_cells,
        )
        sample_rows = []
        for local_count, (candidate, patch_idx) in enumerate(
            zip(candidates, patch_indices, strict=False),
            start=1,
        ):
            patch_gexp = gexp[patch_idx].astype(np.float32, copy=False)
            patch_coords = coords[patch_idx].astype(np.float32, copy=True)
            patch_coords -= patch_coords[0:1]
            mask = np.ones(patch_idx.shape[0], dtype=bool)
            target, target_name = _assign_bin(candidate.target_value, thresholds)
            patch_id = f"{candidate.sample_id}_fov{candidate.fov_id}_{local_count:07d}"
            patch_path = output_dir / f"{patch_id}.npz"
            patch_payload: dict[str, Any] = {
                "gexp": patch_gexp,
                "cell_coords": patch_coords,
                "mask": mask,
                # Identifier-only audit metadata. This array is never passed to a model;
                # it permits exact cross-split patch-overlap checks.
                "cell_keys": _cell_keys_for_npz(table, patch_idx),
            }
            marker_values, marker_names = marker_by_sample[candidate.sample_id]
            patch_payload["cover_marker_values"] = marker_values[patch_idx].astype(np.float32)
            patch_payload["cover_marker_names"] = np.asarray(marker_names)
            np.savez_compressed(patch_path, **patch_payload)
            try:
                manifest_patch_path = patch_path.relative_to(manifest_path.parent)
            except ValueError:
                manifest_patch_path = patch_path
            sample_rows.append(
                {
                    "patch_path": str(manifest_patch_path),
                    "patch_id": patch_id,
                    "sample_id": candidate.sample_id,
                    "patient_id": candidate.patient_id,
                    "fov_id": candidate.fov_id,
                    "target": target,
                    "target_name": target_name,
                    "target_value": f"{candidate.target_value:.8f}",
                    "center_cell_key": candidate.center_cell_key,
                    "center_x_global_px": f"{candidate.center_x_global_px:.8f}",
                    "center_y_global_px": f"{candidate.center_y_global_px:.8f}",
                    "task_name": task_name,
                    "split": split_lookup[candidate.split_group],
                    "split_group": candidate.split_group,
                }
            )
        return sample.sample_id, sample_rows, len(sample_rows)

    for sample_id, sample_rows, count in _parallel_map(
        write_sample_patches,
        samples,
        num_workers=workers,
    ):
        sample_counts[sample_id] = count
        rows.extend(sample_rows)
    write_manifest(rows, manifest_path)
    gene_names_path = manifest_path.with_suffix(".gene_names.json")
    write_json(gene_names_path, {"gene_names": genes})
    summary = {
        "task_name": task_name,
        "manifest": str(manifest_path),
        "patch_dir": str(output_dir),
        "gene_names_path": str(gene_names_path),
        "n_genes": len(genes),
        "n_patches": len(rows),
        "sample_counts": dict(sorted(sample_counts.items())),
        "split_counts": dict(sorted(Counter(row["split"] for row in rows).items())),
        "target_counts": dict(sorted(Counter(row["target_name"] for row in rows).items())),
        "train_bin_thresholds": thresholds.tolist(),
        "train_bin_counts": train_bin_counts,
        "split_mode": chosen_split_mode,
        "target_neighbors": target_neighbors,
        "patch_cells": patch_cells,
        "num_workers": workers,
        "cover_marker_names": list(marker_by_sample[samples[0].sample_id][1]),
        "phenotype_diagnostics": phenotype_diagnostics,
        "no_leakage_npz_arrays": ["gexp", "cell_coords", "mask", "cell_keys"],
        "model_input_npz_arrays": ["gexp", "cell_coords", "mask"],
        "overlap_audit_npz_arrays": ["cell_keys"],
        "diagnostic_auxiliary_npz_arrays": [
            "cover_marker_values",
            "cover_marker_names",
        ],
    }
    write_json(manifest_path.with_suffix(".summary.json"), summary)
    return summary
