"""Load patch manifests and model inputs for the CosMx experiment."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FORBIDDEN_INPUT_KEYS = frozenset(
    {
        "gexp_embed",
        "scvi_pool",
        "nicheformer_pool",
        "scgpt_pool",
        "ctranspath_embed",
        "uni_embed",
        "conch_embed",
        "annotation",
        "cell_type",
        "celltype",
        "cell_type_label",
        "cell_type_ratio",
        "domain",
        "label",
        "ligand_receptor_enrichment",
        "niche",
        "neighborhood",
        "target",
        "tumor_indicator",
        "y",
    }
)


@dataclass
class CosmxPatch:
    patch_id: str
    gexp: np.ndarray
    coords: np.ndarray
    mask: np.ndarray

    def valid_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        valid = self.mask.astype(bool, copy=False)
        return self.gexp[valid].astype(np.float32, copy=False), self.coords[valid].astype(
            np.float32, copy=False
        )

@dataclass(frozen=True)
class CosmxManifestRow:
    patch_path: Path
    patch_id: str
    sample_id: str
    patient_id: str
    fov_id: str
    target: str
    target_name: str
    task_name: str
    target_value: float | None = None
    center_cell_key: str = ""
    center_x_global_px: float | None = None
    center_y_global_px: float | None = None
    split_group: str = ""
    split: str | None = None
    extra_values: dict[str, float] = field(default_factory=dict)

    @property
    def group_id(self) -> str:
        return self.split_group or self.patient_id or self.sample_id or self.fov_id


def _value(row: dict[str, str], *keys: str, default: str = "") -> str:
    for key in keys:
        value = row.get(key, "")
        if value != "":
            return value
    return default


def _float_or_none(value: str) -> float | None:
    return float(value) if value != "" else None


def load_cosmx_manifest(path: str | Path) -> list[CosmxManifestRow]:
    manifest_path = Path(path)
    base_dir = manifest_path.parent
    rows = []
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        standard_columns = {
            "patch_path",
            "patch_id",
            "sample_id",
            "patient_id",
            "fov_id",
            "target",
            "label",
            "target_name",
            "label_name",
            "task_name",
            "target_value",
            "center_cell_key",
            "center_x_global_px",
            "center_y_global_px",
            "CenterX_global_px",
            "CenterY_global_px",
            "split_group",
            "split",
        }
        for idx, row in enumerate(reader):
            patch_path = Path(_value(row, "patch_path"))
            if not patch_path.is_absolute():
                patch_path = base_dir / patch_path
            extra_values = {}
            for key, value in row.items():
                if key in standard_columns or value in {"", None}:
                    continue
                try:
                    extra_values[str(key)] = float(value)
                except (TypeError, ValueError):
                    continue
            rows.append(
                CosmxManifestRow(
                    patch_path=patch_path,
                    patch_id=_value(row, "patch_id", default=f"patch_{idx:06d}"),
                    sample_id=_value(row, "sample_id", default="unknown_sample"),
                    patient_id=_value(row, "patient_id", default=_value(row, "sample_id")),
                    fov_id=_value(row, "fov_id", default="unknown_fov"),
                    target=_value(row, "target", "label", default=""),
                    target_name=_value(row, "target_name", "label_name", default=""),
                    task_name=_value(row, "task_name", default="unknown_task"),
                    target_value=_float_or_none(_value(row, "target_value", default="")),
                    center_cell_key=_value(row, "center_cell_key", default=""),
                    center_x_global_px=_float_or_none(
                        _value(row, "center_x_global_px", "CenterX_global_px", default="")
                    ),
                    center_y_global_px=_float_or_none(
                        _value(row, "center_y_global_px", "CenterY_global_px", default="")
                    ),
                    split_group=_value(row, "split_group", default=""),
                    split=_value(row, "split", default="") or None,
                    extra_values=extra_values,
                )
            )
    if not rows:
        raise ValueError(f"Manifest {manifest_path} did not contain any rows.")
    return rows


def load_patch(row: CosmxManifestRow) -> CosmxPatch:
    """Load expression and geometry. Marker arrays and cell IDs stay in the archive."""
    with np.load(row.patch_path, allow_pickle=False) as patch:
        keys = set(patch.files)
        forbidden = sorted(keys & FORBIDDEN_INPUT_KEYS)
        if forbidden:
            raise ValueError(f"{row.patch_path} contains forbidden model inputs: {forbidden}")
        missing = {"gexp", "cell_coords", "mask"} - keys
        if missing:
            raise ValueError(f"{row.patch_path} is missing required arrays: {sorted(missing)}")
        gexp = np.asarray(patch["gexp"], dtype=np.float32)
        coords = np.asarray(patch["cell_coords"], dtype=np.float32)
        mask = np.asarray(patch["mask"], dtype=bool)

    if gexp.ndim != 2 or coords.shape != (gexp.shape[0], 2) or mask.shape != (gexp.shape[0],):
        raise ValueError(
            f"{row.patch_path} has inconsistent expression, coordinate, or mask shapes."
        )
    return CosmxPatch(patch_id=row.patch_id, gexp=gexp, coords=coords, mask=mask)
