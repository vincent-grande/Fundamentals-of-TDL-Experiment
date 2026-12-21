from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.neighbors import NearestNeighbors

RAW_TARGET_COLUMNS = (
    "interface_contact_raw",
    "radial_gradient_raw",
    "sector_asymmetry_raw",
)
RESIDUAL_TARGET_COLUMNS = (
    "interface_contact_resid",
    "radial_gradient_resid",
    "sector_asymmetry_resid",
)
CONTROL_COLUMNS = ("target_value", "patch_tumor_fraction", "patch_immune_fraction")
MARKER_COLUMNS = ("Mean.PanCK", "Mean.CD45", "Mean.CD3")


@dataclass(frozen=True)
class ResidualizerResult:
    residualized: np.ndarray
    coefficients: np.ndarray
    residual_mean: np.ndarray
    residual_std: np.ndarray


def _finite_stats(values: np.ndarray) -> dict[str, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
    }


def _corr(left: np.ndarray, right: np.ndarray) -> float:
    mask = np.isfinite(left) & np.isfinite(right)
    if int(mask.sum()) < 2:
        return float("nan")
    x = left[mask]
    y = right[mask]
    if float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def marker_thresholds(summary: dict[str, Any]) -> dict[str, dict[str, float]]:
    diagnostics = summary.get("phenotype_diagnostics") or {}
    out: dict[str, dict[str, float]] = {}
    for sample, payload in diagnostics.items():
        target = payload.get("target", {})
        center = payload.get("center", {})
        out[str(sample)] = {
            "tumor": float(target["threshold"]),
            "immune": float(center["threshold"]),
        }
    if not out:
        raise ValueError("Summary JSON does not contain phenotype_diagnostics thresholds.")
    return out


def _marker_index(names: tuple[str, ...], marker: str) -> int:
    try:
        return names.index(marker)
    except ValueError as exc:
        raise ValueError(f"Required marker {marker!r} missing from cover_marker_names={names}.") from exc


def _patch_marker_payload(path: Path) -> tuple[np.ndarray, tuple[str, ...], np.ndarray, np.ndarray]:
    payload = np.load(path, allow_pickle=False)
    required = {"cover_marker_values", "cover_marker_names", "cell_coords", "mask"}
    missing = required - set(payload.files)
    if missing:
        raise ValueError(f"{path} is missing arrays required for interface targets: {sorted(missing)}")
    marker_values = np.asarray(payload["cover_marker_values"], dtype=np.float64)
    marker_names = tuple(str(name) for name in np.asarray(payload["cover_marker_names"]))
    coords = np.asarray(payload["cell_coords"], dtype=np.float64)
    mask = np.asarray(payload["mask"], dtype=bool)
    if marker_values.shape[0] != coords.shape[0] or mask.shape != (coords.shape[0],):
        raise ValueError(f"{path} has inconsistent marker/coordinate/mask shapes.")
    return marker_values[mask], marker_names, coords[mask], mask


def knn_edges(coords: np.ndarray, k_neighbors: int) -> np.ndarray:
    n_cells = int(coords.shape[0])
    if n_cells < 2:
        return np.zeros((0, 2), dtype=np.int64)
    k = max(1, min(int(k_neighbors), n_cells - 1))
    neigh = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    _, indices = neigh.kneighbors(coords)
    edge_set: set[tuple[int, int]] = set()
    for src, row in enumerate(indices):
        for dst in row[1:]:
            a, b = sorted((int(src), int(dst)))
            if a != b:
                edge_set.add((a, b))
    if not edge_set:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(sorted(edge_set), dtype=np.int64)


def weighted_edge_fraction(coords: np.ndarray, edges: np.ndarray, indicator: np.ndarray) -> float:
    if edges.size == 0:
        return 0.0
    distances = np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1)
    weights = 1.0 / np.maximum(distances, 1e-6)
    return float(np.sum(weights * indicator.astype(np.float64)) / np.sum(weights))


def sector_asymmetry(
    coords: np.ndarray,
    tumor_mask: np.ndarray,
    sector_count: int = 4,
) -> float:
    if coords.shape[0] == 0:
        return 0.0
    center = coords[0]
    deltas = coords - center
    angles = np.mod(np.arctan2(deltas[:, 1], deltas[:, 0]), 2.0 * np.pi)
    sectors = np.floor(angles / (2.0 * np.pi / int(sector_count))).astype(int)
    sectors = np.clip(sectors, 0, int(sector_count) - 1)
    fractions = []
    for sector in range(int(sector_count)):
        mask = sectors == sector
        fractions.append(float(np.mean(tumor_mask[mask])) if bool(mask.any()) else 0.0)
    return float(np.max(fractions) - np.min(fractions))


def radial_gradient(coords: np.ndarray, tumor_mask: np.ndarray, inner_k: int = 25, outer_start: int = 50) -> float:
    if coords.shape[0] == 0:
        return 0.0
    distances = np.linalg.norm(coords - coords[0], axis=1)
    order = np.argsort(distances)
    inner = order[: min(int(inner_k), order.size)]
    if order.size > int(outer_start):
        outer = order[int(outer_start) :]
    else:
        outer = order[min(int(inner_k), order.size) :]
    if inner.size == 0 or outer.size == 0:
        return 0.0
    return float(np.mean(tumor_mask[inner]) - np.mean(tumor_mask[outer]))


def compute_patch_targets(
    patch_path: Path,
    *,
    sample_id: str,
    thresholds: dict[str, dict[str, float]],
    k_neighbors: int = 8,
    sector_count: int = 4,
) -> dict[str, float]:
    if sample_id not in thresholds:
        raise ValueError(f"No marker thresholds found for sample_id={sample_id!r}.")
    markers, names, coords, _mask = _patch_marker_payload(patch_path)
    panck = markers[:, _marker_index(names, "Mean.PanCK")]
    cd45 = markers[:, _marker_index(names, "Mean.CD45")]
    cd3 = markers[:, _marker_index(names, "Mean.CD3")]
    immune_score = np.nanmean(np.stack([cd45, cd3], axis=1), axis=1)
    tumor = panck >= thresholds[sample_id]["tumor"]
    immune = immune_score >= thresholds[sample_id]["immune"]
    edges = knn_edges(coords, k_neighbors)
    if edges.size == 0:
        interface_contact = 0.0
    else:
        interface_indicator = (tumor[edges[:, 0]] & immune[edges[:, 1]]) | (
            immune[edges[:, 0]] & tumor[edges[:, 1]]
        )
        interface_contact = weighted_edge_fraction(coords, edges, interface_indicator)
    return {
        "interface_contact_raw": interface_contact,
        "radial_gradient_raw": radial_gradient(coords, tumor),
        "sector_asymmetry_raw": sector_asymmetry(
            coords,
            tumor,
            sector_count=sector_count,
        ),
        "patch_tumor_fraction": float(np.mean(tumor)) if tumor.size else 0.0,
        "patch_immune_fraction": float(np.mean(immune)) if immune.size else 0.0,
    }


def fit_residualizer(
    raw_targets: np.ndarray,
    controls: np.ndarray,
    train_mask: np.ndarray,
    *,
    ridge_alpha: float = 1e-3,
) -> ResidualizerResult:
    raw = np.asarray(raw_targets, dtype=np.float64)
    controls = np.asarray(controls, dtype=np.float64)
    train_mask = np.asarray(train_mask, dtype=bool)
    if raw.ndim != 2:
        raise ValueError("raw_targets must be a 2D array.")
    if controls.shape[0] != raw.shape[0]:
        raise ValueError("controls and raw_targets must have the same row count.")
    design = np.column_stack([np.ones(controls.shape[0], dtype=np.float64), controls])
    train_design = design[train_mask]
    train_raw = raw[train_mask]
    penalty = np.eye(train_design.shape[1], dtype=np.float64) * float(ridge_alpha)
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(train_design.T @ train_design + penalty, train_design.T @ train_raw)
    residual = raw - design @ coefficients
    train_resid = residual[train_mask]
    residual_mean = np.mean(train_resid, axis=0)
    residual_std = np.std(train_resid, axis=0)
    residual_std = np.where(residual_std <= 1e-12, 1.0, residual_std)
    residualized = (residual - residual_mean) / residual_std
    return ResidualizerResult(
        residualized=residualized.astype(np.float64, copy=False),
        coefficients=coefficients.astype(np.float64, copy=False),
        residual_mean=residual_mean.astype(np.float64, copy=False),
        residual_std=residual_std.astype(np.float64, copy=False),
    )


def _read_manifest(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader]
        fieldnames = list(reader.fieldnames or [])
    if not rows:
        raise ValueError(f"Manifest {path} is empty.")
    return rows, fieldnames


def _resolve_patch_path(manifest_path: Path, value: str) -> Path:
    patch_path = Path(value)
    if not patch_path.is_absolute():
        patch_path = manifest_path.parent / patch_path
    return patch_path


def build_interface_topology_manifest(
    *,
    manifest_path: Path,
    summary_path: Path,
    output_manifest_path: Path,
    residualizer_path: Path,
    output_summary_path: Path,
    k_neighbors: int = 8,
    sector_count: int = 4,
    ridge_alpha: float = 1e-3,
) -> dict[str, Any]:
    manifest_rows, fieldnames = _read_manifest(manifest_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    thresholds = marker_thresholds(summary)
    computed_rows: list[dict[str, float]] = []
    for row in manifest_rows:
        computed_rows.append(
            compute_patch_targets(
                _resolve_patch_path(manifest_path, row["patch_path"]),
                sample_id=row["sample_id"],
                thresholds=thresholds,
                k_neighbors=k_neighbors,
                sector_count=sector_count,
            )
        )
    raw = np.asarray([[row[column] for column in RAW_TARGET_COLUMNS] for row in computed_rows])
    controls = np.asarray(
        [
            [
                float(manifest_row.get("target_value", "nan")),
                float(computed_row["patch_tumor_fraction"]),
                float(computed_row["patch_immune_fraction"]),
            ]
            for manifest_row, computed_row in zip(manifest_rows, computed_rows, strict=True)
        ],
        dtype=np.float64,
    )
    train_mask = np.asarray([str(row.get("split", "")).lower() == "train" for row in manifest_rows])
    if not bool(train_mask.any()):
        raise ValueError("Manifest must contain train split rows for train-only residualization.")
    residualizer = fit_residualizer(raw, controls, train_mask, ridge_alpha=ridge_alpha)
    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    extra_columns = list(RAW_TARGET_COLUMNS) + ["patch_tumor_fraction", "patch_immune_fraction"] + list(RESIDUAL_TARGET_COLUMNS)
    output_fieldnames = list(fieldnames)
    for column in extra_columns:
        if column not in output_fieldnames:
            output_fieldnames.append(column)
    with output_manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fieldnames)
        writer.writeheader()
        for idx, row in enumerate(manifest_rows):
            out = dict(row)
            for column in RAW_TARGET_COLUMNS:
                out[column] = f"{computed_rows[idx][column]:.10g}"
            out["patch_tumor_fraction"] = f"{computed_rows[idx]['patch_tumor_fraction']:.10g}"
            out["patch_immune_fraction"] = f"{computed_rows[idx]['patch_immune_fraction']:.10g}"
            for dim, column in enumerate(RESIDUAL_TARGET_COLUMNS):
                out[column] = f"{residualizer.residualized[idx, dim]:.10g}"
            writer.writerow(out)
    residualizer_payload = {
        "raw_target_columns": list(RAW_TARGET_COLUMNS),
        "residual_target_columns": list(RESIDUAL_TARGET_COLUMNS),
        "control_columns": list(CONTROL_COLUMNS),
        "ridge_alpha": float(ridge_alpha),
        "coefficients": residualizer.coefficients.tolist(),
        "residual_mean_train": residualizer.residual_mean.tolist(),
        "residual_std_train": residualizer.residual_std.tolist(),
        "k_neighbors": int(k_neighbors),
        "sector_count": int(sector_count),
        "marker_thresholds": thresholds,
        "target_construction_policy": "diagnostic marker arrays are used only to write manifest-side targets; model inputs remain gexp, cell_coords, mask",
    }
    residualizer_path.parent.mkdir(parents=True, exist_ok=True)
    residualizer_path.write_text(json.dumps(residualizer_payload, indent=2, sort_keys=True), encoding="utf-8")
    target_value = controls[:, 0]
    summary_payload: dict[str, Any] = {
        "source_manifest": str(manifest_path),
        "output_manifest": str(output_manifest_path),
        "residualizer": str(residualizer_path),
        "n_patches": len(manifest_rows),
        "split_counts": {},
        "raw_target_columns": list(RAW_TARGET_COLUMNS),
        "residual_target_columns": list(RESIDUAL_TARGET_COLUMNS),
        "control_columns": list(CONTROL_COLUMNS),
        "raw_stats": {},
        "residual_stats": {},
        "raw_corr_target_value": {},
        "residual_corr_target_value": {},
        "control_stats": {},
    }
    for row in manifest_rows:
        split = str(row.get("split", "unspecified") or "unspecified")
        summary_payload["split_counts"][split] = summary_payload["split_counts"].get(split, 0) + 1
    for dim, column in enumerate(RAW_TARGET_COLUMNS):
        summary_payload["raw_stats"][column] = _finite_stats(raw[:, dim])
        summary_payload["raw_corr_target_value"][column] = _corr(raw[:, dim], target_value)
    for dim, column in enumerate(RESIDUAL_TARGET_COLUMNS):
        summary_payload["residual_stats"][column] = _finite_stats(residualizer.residualized[:, dim])
        summary_payload["residual_corr_target_value"][column] = _corr(residualizer.residualized[:, dim], target_value)
    for dim, column in enumerate(CONTROL_COLUMNS):
        summary_payload["control_stats"][column] = _finite_stats(controls[:, dim])
    output_summary_path.parent.mkdir(parents=True, exist_ok=True)
    output_summary_path.write_text(json.dumps(summary_payload, indent=2, sort_keys=True), encoding="utf-8")
    return summary_payload
