from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from .data import CosmxPatch

DEFAULT_TME_SIGNATURES: dict[str, tuple[str, ...]] = {
    "tumor_epithelial": (
        "EPCAM",
        "TACSTD2",
        "CDH1",
        "KRT7",
        "KRT8",
        "KRT18",
        "KRT19",
        "KRT17",
        "CEACAM6",
        "AGR2",
        "CLDN4",
    ),
    "t_lymphoid": (
        "PTPRC",
        "CD3D",
        "CD3E",
        "CD3G",
        "CD2",
        "CD4",
        "CD8A",
        "CD8B",
        "GZMA",
        "GZMB",
        "GZMK",
        "NKG7",
        "PDCD1",
        "LAG3",
        "TIGIT",
    ),
    "myeloid_tam_spp1": (
        "CD68",
        "CD163",
        "LYZ",
        "C1QA",
        "C1QB",
        "C1QC",
        "MRC1",
        "MARCO",
        "SPP1",
        "TYROBP",
        "FCGR3A",
        "FCER1G",
    ),
    "stromal_caf_ecm": (
        "COL1A1",
        "COL1A2",
        "COL3A1",
        "COL6A1",
        "COL6A2",
        "COL6A3",
        "DCN",
        "LUM",
        "FN1",
        "ACTA2",
        "TAGLN",
        "VIM",
        "THBS1",
        "THBS2",
    ),
    "endothelial_perivascular": ("PECAM1", "VWF", "KDR", "FLT1", "CDH5", "ENG", "ESAM"),
    "proliferation_stress": ("MKI67", "TOP2A", "PCNA", "TYMS", "BIRC5", "HIF1A", "VEGFA"),
    "interferon_inflammation": (
        "IFIT1",
        "IFIT2",
        "IFIT3",
        "ISG15",
        "MX1",
        "OAS1",
        "STAT1",
        "IRF7",
        "CXCL9",
        "CXCL10",
    ),
}


@dataclass(frozen=True)
class CoverConfig:
    k_neighbors: int = 8
    radius: float | None = None
    n_pca_components: int = 4
    n_bins: int = 4
    overlap: float = 0.20
    min_region_size: int = 3
    max_fit_cells: int = 20000
    include_coordinate_covers: bool = True
    include_count_cover: bool = True
    include_density_cover: bool = True
    include_signature_covers: bool = False
    signature_gene_names: tuple[str, ...] = ()
    resolved_gene_names_path: str = ""
    signature_sets: dict[str, tuple[str, ...]] = field(default_factory=dict)
    signature_min_genes: int = 2
    signature_cover_include: tuple[str, ...] = ()
    signature_cover_mode: str = "upper"
    signature_high_quantile: float = 0.75
    signature_high_quantiles: tuple[float, ...] = ()
    include_rna_interface_covers: bool = False
    rna_interface_scalar_include: tuple[str, ...] = ()
    rna_interface_k_neighbors: int = 16
    rna_interface_high_quantile: float = 0.70
    rna_interface_high_quantiles: tuple[float, ...] = ()
    include_center_neighbor_regions: bool = False
    center_neighbor_region_k: int = 100
    center_neighbor_region_sizes: tuple[int, ...] = ()
    center_neighbor_sector_count: int = 0
    include_center_neighbor_pair_regions: bool = False
    center_neighbor_pair_region_k: int = 100
    rank2_edge_features: str = "constant"
    deduplicate_regions: bool = False
    include_region_type_features: bool = False


@dataclass
class CoverSpec:
    config: CoverConfig
    gene_mean: np.ndarray
    gene_center: np.ndarray
    gene_scale: np.ndarray
    pca_components: np.ndarray
    scalar_thresholds: list[np.ndarray]
    scalar_names: list[str]
    scalar_cover_modes: list[str]
    signature_indices: dict[str, np.ndarray] = field(default_factory=dict)
    signature_present_genes: dict[str, list[str]] = field(default_factory=dict)

    @property
    def n_scalars(self) -> int:
        return len(self.scalar_names)


@dataclass
class CosmxComplex:
    x0: np.ndarray
    coords: np.ndarray
    rank1_edge_index: np.ndarray
    rank1_features: np.ndarray
    membership: np.ndarray
    n_regions: int
    rank2_edge_index: np.ndarray
    rank2_features: np.ndarray
    region_stats: np.ndarray
    region_type_features: np.ndarray
    center_neighbor_region_mask: np.ndarray
    center_neighbor_pair_region_mask: np.ndarray
    metadata: dict[str, float | int]


REGION_TYPE_FAMILIES = (
    "pca",
    "coord",
    "count",
    "density",
    "signature",
    "rna_interface",
    "auxiliary",  # Reserved to preserve the published feature layout.
    "fallback_singleton",
    "center_ball",
    "center_sector",
    "center_pair",
)
REGION_TYPE_MODES = ("bins", "upper", "fallback", "special")
REGION_TYPE_NUMERIC_DIM = 4


def region_type_feature_dim(spec: CoverSpec) -> int:
    if not bool(spec.config.include_region_type_features):
        return 0
    return len(REGION_TYPE_FAMILIES) + int(spec.n_scalars) + len(REGION_TYPE_MODES) + REGION_TYPE_NUMERIC_DIM


def _empty_region_type_features(n_regions: int, spec: CoverSpec) -> np.ndarray:
    return np.zeros((int(n_regions), region_type_feature_dim(spec)), dtype=np.float32)


def _scalar_family(name: str) -> str:
    if name.startswith("pca_"):
        return "pca"
    if name.startswith("coord_"):
        return "coord"
    if name == "total_expression":
        return "count"
    if name == "local_density":
        return "density"
    if name.startswith("sig_"):
        return "signature"
    if name.startswith("rna_"):
        return "rna_interface"
    if name.startswith("aux_"):
        return "auxiliary"
    return "fallback_singleton"


def _region_type_feature(
    spec: CoverSpec,
    *,
    family: str,
    mode: str,
    scalar_idx: int | None = None,
    interval_position: float = 0.0,
    center_size_fraction: float = 0.0,
    sector_sin: float = 0.0,
    sector_cos: float = 0.0,
) -> np.ndarray:
    dim = region_type_feature_dim(spec)
    feature = np.zeros(dim, dtype=np.float32)
    if dim == 0:
        return feature
    try:
        family_idx = REGION_TYPE_FAMILIES.index(str(family))
    except ValueError:
        family_idx = REGION_TYPE_FAMILIES.index("fallback_singleton")
    feature[family_idx] = 1.0
    scalar_offset = len(REGION_TYPE_FAMILIES)
    if scalar_idx is not None and 0 <= int(scalar_idx) < int(spec.n_scalars):
        feature[scalar_offset + int(scalar_idx)] = 1.0
    mode_offset = scalar_offset + int(spec.n_scalars)
    try:
        mode_idx = REGION_TYPE_MODES.index(str(mode))
    except ValueError:
        mode_idx = REGION_TYPE_MODES.index("fallback")
    feature[mode_offset + mode_idx] = 1.0
    numeric_offset = mode_offset + len(REGION_TYPE_MODES)
    feature[numeric_offset : numeric_offset + REGION_TYPE_NUMERIC_DIM] = np.asarray(
        [
            float(interval_position),
            float(center_size_fraction),
            float(sector_sin),
            float(sector_cos),
        ],
        dtype=np.float32,
    )
    return feature


def _merge_region_type_feature(
    existing: np.ndarray,
    incoming: np.ndarray,
    *,
    existing_count: int,
    spec: CoverSpec,
) -> np.ndarray:
    if existing.size == 0:
        return existing
    merged = existing.copy()
    numeric_offset = len(REGION_TYPE_FAMILIES) + int(spec.n_scalars) + len(REGION_TYPE_MODES)
    merged[:numeric_offset] = np.maximum(existing[:numeric_offset], incoming[:numeric_offset])
    merged[numeric_offset:] = (
        existing[numeric_offset:] * float(existing_count) + incoming[numeric_offset:]
    ) / float(existing_count + 1)
    return merged


def _stack_region_type_features(features: list[np.ndarray], spec: CoverSpec) -> np.ndarray:
    dim = region_type_feature_dim(spec)
    if dim == 0:
        return np.zeros((len(features), 0), dtype=np.float32)
    if not features:
        return np.zeros((0, dim), dtype=np.float32)
    return np.stack(features, axis=0).astype(np.float32, copy=False)


def _normalize_expression(gexp: np.ndarray) -> np.ndarray:
    totals = gexp.sum(axis=1, keepdims=True)
    scale = (1e4 / np.maximum(totals, 1.0)).astype(np.float32)
    return np.log1p(gexp * scale).astype(np.float32)


def _normalise_gene_name(name: str) -> str:
    return str(name).strip().upper()


def _normalise_signature_sets(
    raw: dict[str, tuple[str, ...]] | dict[str, list[str]],
) -> dict[str, tuple[str, ...]]:
    source = raw or DEFAULT_TME_SIGNATURES
    return {
        str(name): tuple(_normalise_gene_name(gene) for gene in genes)
        for name, genes in source.items()
    }


def _signature_indices(config: CoverConfig) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    if not (config.include_signature_covers or config.include_rna_interface_covers):
        return {}, {}
    gene_names = [_normalise_gene_name(gene) for gene in config.signature_gene_names]
    if not gene_names:
        raise ValueError(
            "include_signature_covers=True requires cover.signature_gene_names or "
            "cover.gene_names_path in the training config."
        )
    lookup = {gene: idx for idx, gene in enumerate(gene_names)}
    indices: dict[str, np.ndarray] = {}
    present: dict[str, list[str]] = {}
    for signature, genes in _normalise_signature_sets(config.signature_sets).items():
        idx = [lookup[gene] for gene in genes if gene in lookup]
        if len(idx) >= max(1, int(config.signature_min_genes)):
            indices[signature] = np.asarray(idx, dtype=np.int64)
            present[signature] = [gene_names[i] for i in idx]
    if not indices:
        raise ValueError(
            "No configured biology signatures had enough genes in the patch gene list. "
            f"Minimum required per signature: {config.signature_min_genes}."
        )
    return indices, present


def _validate_cover_mode(mode: str, *, field_name: str) -> str:
    value = str(mode)
    if value not in {"bins", "upper"}:
        raise ValueError(f"{field_name} must be 'bins' or 'upper', got {mode!r}.")
    return value


def _upper_quantiles(
    primary: float,
    extra: tuple[float, ...] | list[float],
    *,
    field_name: str,
) -> tuple[float, ...]:
    raw = tuple(float(item) for item in extra) if extra else (float(primary),)
    if not raw:
        raise ValueError(f"{field_name} must contain at least one quantile.")
    for q in raw:
        if not 0.0 < q < 1.0:
            raise ValueError(f"{field_name} values must be in (0, 1), got {q}.")
    return tuple(dict.fromkeys(raw))


def _select_names(
    available: list[str],
    requested: tuple[str, ...] | list[str],
    *,
    field_name: str,
) -> list[str]:
    if not requested:
        return list(available)
    requested_names = [str(name) for name in requested]
    missing = [name for name in requested_names if name not in available]
    if missing:
        raise ValueError(
            f"{field_name} contains names that are not available: {missing}. "
            f"Available names: {available}."
        )
    return requested_names


def _signature_cover_names(spec: CoverSpec) -> list[str]:
    if not (spec.config.include_signature_covers and spec.signature_indices):
        return []
    return _select_names(
        list(spec.signature_indices.keys()),
        spec.config.signature_cover_include,
        field_name="signature_cover_include",
    )


def _signature_scores(
    x: np.ndarray,
    spec: CoverSpec,
) -> list[np.ndarray]:
    selected = _signature_cover_names(spec)
    if not selected:
        return []
    z = (x - spec.gene_center[None, :]) / np.maximum(spec.gene_scale[None, :], 1e-6)
    return [
        z[:, spec.signature_indices[name]].mean(axis=1).astype(np.float32)
        for name in selected
    ]


def _all_signature_scores(x: np.ndarray, spec: CoverSpec) -> dict[str, np.ndarray]:
    if not spec.signature_indices:
        return {}
    z = (x - spec.gene_center[None, :]) / np.maximum(spec.gene_scale[None, :], 1e-6)
    return {
        name: z[:, idx].mean(axis=1).astype(np.float32)
        for name, idx in spec.signature_indices.items()
    }


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -12.0, 12.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)


def _local_mean(values: np.ndarray, coords: np.ndarray, k: int) -> np.ndarray:
    if values.size == 0:
        return values.astype(np.float32, copy=False)
    _distances, indices = _knn_distances_indices(coords, max(1, int(k)))
    if indices.shape[1] == 0:
        return values.astype(np.float32, copy=False)
    return values[indices].mean(axis=1).astype(np.float32)


def _rna_interface_scores(
    x: np.ndarray,
    coords: np.ndarray,
    spec: CoverSpec,
) -> dict[str, np.ndarray]:
    if not spec.config.include_rna_interface_covers:
        return {}
    scores = _all_signature_scores(x, spec)
    required = ("tumor_epithelial", "t_lymphoid", "myeloid_tam_spp1", "stromal_caf_ecm")
    missing = [name for name in required if name not in scores]
    if missing:
        raise ValueError(
            "RNA-interface covers require these signatures to be present in the gene panel: "
            f"{missing}."
        )
    tumor = _sigmoid(scores["tumor_epithelial"])
    tcell = _sigmoid(scores["t_lymphoid"])
    myeloid = _sigmoid(scores["myeloid_tam_spp1"])
    immune = np.maximum(tcell, myeloid).astype(np.float32)
    stroma = _sigmoid(scores["stromal_caf_ecm"])
    k = int(spec.config.rna_interface_k_neighbors)
    local_tumor = _local_mean(tumor, coords, k)
    local_immune = _local_mean(immune, coords, k)
    local_stroma = _local_mean(stroma, coords, k)
    interface_mix = np.sqrt(np.maximum(local_tumor * local_immune, 0.0)).astype(np.float32)
    tumor_immune_contrast = (local_tumor - local_immune).astype(np.float32)
    tumor_stroma_contrast = (local_tumor - local_stroma).astype(np.float32)
    return {
        "rna_tumor_high": tumor,
        "rna_immune_high": immune,
        "rna_tcell_high": tcell,
        "rna_myeloid_high": myeloid,
        "rna_stroma_high": stroma,
        "rna_local_tumor": local_tumor,
        "rna_local_immune": local_immune,
        "rna_local_stroma": local_stroma,
        "rna_interface_mix": interface_mix,
        "rna_tumor_immune_contrast": tumor_immune_contrast,
        "rna_tumor_stroma_contrast": tumor_stroma_contrast,
    }


def _rna_interface_scalar_metadata(
    config: CoverConfig,
) -> tuple[list[str], list[str], list[tuple[float, ...]]]:
    if not config.include_rna_interface_covers:
        return [], [], []
    q = float(config.rna_interface_high_quantile)
    high_quantiles = _upper_quantiles(
        q,
        config.rna_interface_high_quantiles,
        field_name="rna_interface_high_quantiles",
    )
    names = [
        "rna_tumor_high",
        "rna_immune_high",
        "rna_tcell_high",
        "rna_myeloid_high",
        "rna_stroma_high",
        "rna_local_tumor",
        "rna_local_immune",
        "rna_local_stroma",
        "rna_interface_mix",
        "rna_tumor_immune_contrast",
        "rna_tumor_stroma_contrast",
    ]
    modes = [
        "upper",
        "upper",
        "upper",
        "upper",
        "upper",
        "bins",
        "bins",
        "bins",
        "upper",
        "bins",
        "bins",
    ]
    base_high = (0.75,)
    no_upper = ()
    quantiles = [
        base_high,
        base_high,
        base_high,
        base_high,
        base_high,
        no_upper,
        no_upper,
        no_upper,
        high_quantiles,
        no_upper,
        no_upper,
    ]
    selected = _select_names(
        names,
        config.rna_interface_scalar_include,
        field_name="rna_interface_scalar_include",
    )
    indices = [names.index(name) for name in selected]
    return (
        [names[idx] for idx in indices],
        [modes[idx] for idx in indices],
        [quantiles[idx] for idx in indices],
    )


def _knn_distances_indices(coords: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    n_cells = coords.shape[0]
    if n_cells <= 1:
        return (
            np.empty((n_cells, 0), dtype=np.float32),
            np.empty((n_cells, 0), dtype=np.int64),
        )
    k_eff = min(max(1, k), n_cells - 1)
    nbrs = NearestNeighbors(n_neighbors=k_eff + 1).fit(coords)
    distances, indices = nbrs.kneighbors(coords)
    return distances.astype(np.float32, copy=False), indices.astype(np.int64, copy=False)


def _density_from_knn_distances(distances: np.ndarray) -> np.ndarray:
    if distances.shape[0] <= 1 or distances.shape[1] == 0:
        return np.ones(distances.shape[0], dtype=np.float32)
    kth = distances[:, -1]
    density = 1.0 / np.maximum(kth, 1e-3)
    return (density / np.median(density)).astype(np.float32)


def _local_density(coords: np.ndarray, k: int) -> np.ndarray:
    distances, _indices = _knn_distances_indices(coords, k)
    return _density_from_knn_distances(distances)


def _patch_scalars(
    x: np.ndarray,
    coords: np.ndarray,
    spec: CoverSpec,
    *,
    density: np.ndarray | None = None,
) -> np.ndarray:
    scalars = []
    if spec.config.n_pca_components > 0 and spec.pca_components.size:
        centered = x - spec.gene_mean[None, :]
        pca_scores = centered @ spec.pca_components.T
        scalars.extend([pca_scores[:, i] for i in range(pca_scores.shape[1])])
    if spec.config.include_coordinate_covers:
        denom = np.maximum(coords.max(axis=0) - coords.min(axis=0), 1e-6)
        coords01 = (coords - coords.min(axis=0)) / denom
        scalars.extend([coords01[:, 0], coords01[:, 1]])
    if spec.config.include_count_cover:
        scalars.append(x.sum(axis=1))
    if spec.config.include_density_cover:
        scalars.append(
            density
            if density is not None
            else _local_density(coords, spec.config.k_neighbors)
        )
    scalars.extend(_signature_scores(x, spec))
    rna_scores = _rna_interface_scores(x, coords, spec)
    rna_names, _rna_modes, _rna_quantiles = _rna_interface_scalar_metadata(spec.config)
    scalars.extend([rna_scores[name] for name in rna_names])
    if not scalars:
        scalars.append(np.arange(x.shape[0], dtype=np.float32))
    return np.stack(scalars, axis=1).astype(np.float32)


def fit_cover_spec(
    patches: list[CosmxPatch],
    config: CoverConfig,
    *,
    seed: int,
) -> CoverSpec:
    rng = np.random.default_rng(seed)
    cells = []
    for patch in patches:
        gexp, _ = patch.valid_arrays()
        if gexp.size:
            cells.append(_normalize_expression(gexp))
    if not cells:
        raise ValueError("Cannot fit cover spec without valid training cells.")
    x = np.concatenate(cells, axis=0)
    if x.shape[0] > config.max_fit_cells:
        idx = rng.choice(x.shape[0], size=config.max_fit_cells, replace=False)
        x_fit = x[idx]
    else:
        x_fit = x
    gene_mean = x_fit.mean(axis=0).astype(np.float32)
    gene_center = np.median(x_fit, axis=0).astype(np.float32)
    q75 = np.quantile(x_fit, 0.75, axis=0)
    q25 = np.quantile(x_fit, 0.25, axis=0)
    gene_scale = np.maximum(q75 - q25, 1e-3).astype(np.float32)
    n_components = min(config.n_pca_components, x_fit.shape[0] - 1, x_fit.shape[1])
    if n_components > 0:
        pca = PCA(n_components=n_components, random_state=seed)
        pca.fit(x_fit)
        components = pca.components_.astype(np.float32)
    else:
        components = np.empty((0, x_fit.shape[1]), dtype=np.float32)
    signature_idx, signature_present = _signature_indices(config)
    dummy_spec = CoverSpec(
        config=config,
        gene_mean=gene_mean,
        gene_center=gene_center,
        gene_scale=gene_scale,
        pca_components=components,
        scalar_thresholds=[],
        scalar_names=[],
        scalar_cover_modes=[],
        signature_indices=signature_idx,
        signature_present_genes=signature_present,
    )
    scalar_chunks = []
    for patch in patches:
        gexp, coords = patch.valid_arrays()
        if gexp.size:
            scalar_chunks.append(
                _patch_scalars(
                    _normalize_expression(gexp),
                    coords,
                    dummy_spec,
                )
            )
    scalars = np.concatenate(scalar_chunks, axis=0)
    scalar_names = [f"pca_{i}" for i in range(components.shape[0])]
    scalar_modes = ["bins"] * len(scalar_names)
    scalar_upper_quantiles: list[tuple[float, ...]] = [()] * len(scalar_names)
    if config.include_coordinate_covers:
        scalar_names.extend(["coord_x", "coord_y"])
        scalar_modes.extend(["bins", "bins"])
        scalar_upper_quantiles.extend([(), ()])
    if config.include_count_cover:
        scalar_names.append("total_expression")
        scalar_modes.append("bins")
        scalar_upper_quantiles.append(())
    if config.include_density_cover:
        scalar_names.append("local_density")
        scalar_modes.append("bins")
        scalar_upper_quantiles.append(())
    signature_mode = _validate_cover_mode(
        config.signature_cover_mode,
        field_name="signature_cover_mode",
    )
    selected_signatures = _signature_cover_names(dummy_spec)
    signature_high_quantiles = _upper_quantiles(
        float(config.signature_high_quantile),
        config.signature_high_quantiles,
        field_name="signature_high_quantiles",
    )
    for signature in selected_signatures:
        scalar_names.append(f"sig_{signature}")
        scalar_modes.append(signature_mode)
        scalar_upper_quantiles.append(signature_high_quantiles)
    names, modes, quantiles = _rna_interface_scalar_metadata(config)
    scalar_names.extend(names)
    scalar_modes.extend(modes)
    scalar_upper_quantiles.extend(quantiles)
    if not scalar_names:
        scalar_names.append("cell_index")
        scalar_modes.append("bins")
        scalar_upper_quantiles.append(())
    if (
        len(scalar_names) != scalars.shape[1]
        or len(scalar_modes) != scalars.shape[1]
        or len(scalar_upper_quantiles) != scalars.shape[1]
    ):
        raise RuntimeError(
            "Internal cover scalar bookkeeping mismatch: "
            f"{len(scalar_names)} names, {len(scalar_modes)} modes, {scalars.shape[1]} columns."
        )
    thresholds = []
    for col, mode, upper_quantile in zip(
        scalars.T,
        scalar_modes,
        scalar_upper_quantiles,
        strict=True,
    ):
        if mode == "upper":
            if not upper_quantile:
                raise ValueError("Upper cover scalar requires at least one quantile.")
            thresholds.append(
                np.asarray([np.quantile(col, q) for q in upper_quantile], dtype=np.float32)
            )
        else:
            thresholds.append(
                np.quantile(col, np.linspace(0.0, 1.0, config.n_bins + 1)).astype(np.float32)
            )
    return CoverSpec(
        config=config,
        gene_mean=gene_mean,
        gene_center=gene_center,
        gene_scale=gene_scale,
        pca_components=components,
        scalar_thresholds=thresholds,
        scalar_names=scalar_names,
        scalar_cover_modes=scalar_modes,
        signature_indices=signature_idx,
        signature_present_genes=signature_present,
    )


def _edges_from_knn(
    distances: np.ndarray,
    indices: np.ndarray,
    radius: float | None,
) -> np.ndarray:
    if indices.shape[0] <= 1 or indices.shape[1] <= 1:
        return np.empty((2, 0), dtype=np.int64)
    edges: set[tuple[int, int]] = set()
    for src in range(indices.shape[0]):
        for distance, dst in zip(distances[src, 1:], indices[src, 1:], strict=False):
            if radius is None or float(distance) <= radius:
                edge = (int(src), int(dst))
                edges.add(edge)
                edges.add((edge[1], edge[0]))
    if not edges:
        return np.empty((2, 0), dtype=np.int64)
    return np.asarray(sorted(edges), dtype=np.int64).T


def _knn_graph_and_density(
    coords: np.ndarray,
    k: int,
    radius: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    distances, indices = _knn_distances_indices(coords, k)
    return _edges_from_knn(distances, indices, radius), _density_from_knn_distances(distances)


def _rank1_features(coords: np.ndarray, x: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    if edge_index.shape[1] == 0:
        return np.empty((0, 5), dtype=np.float32)
    src, dst = edge_index
    delta = coords[dst] - coords[src]
    distance = np.linalg.norm(delta, axis=1)
    median_distance = float(np.median(distance[distance > 0])) if np.any(distance > 0) else 1.0
    unit = delta / np.maximum(distance[:, None], 1e-6)
    src_x = x[src]
    dst_x = x[dst]
    numerator = np.sum(src_x * dst_x, axis=1)
    denom = np.linalg.norm(src_x, axis=1) * np.linalg.norm(dst_x, axis=1)
    cosine = numerator / np.maximum(denom, 1e-6)
    return np.column_stack(
        [
            distance / median_distance,
            np.exp(-distance / median_distance),
            unit[:, 0],
            unit[:, 1],
            cosine,
        ]
    ).astype(np.float32)


def _rank1_adjacency(n_nodes: int, edge_index: np.ndarray) -> sp.csr_matrix:
    if edge_index.shape[1] == 0:
        return sp.csr_matrix((n_nodes, n_nodes), dtype=np.float32)
    data = np.ones(edge_index.shape[1], dtype=np.float32)
    return sp.coo_matrix((data, (edge_index[0], edge_index[1])), shape=(n_nodes, n_nodes)).tocsr()


def _components_for_mask(adjacency: sp.csr_matrix, mask: np.ndarray) -> list[np.ndarray]:
    nodes = np.flatnonzero(mask)
    if nodes.size == 0:
        return []
    graph = adjacency[nodes][:, nodes]
    n_components, labels = connected_components(graph, directed=False)
    return [nodes[labels == idx].astype(np.int64) for idx in range(n_components)]


def _cover_regions(
    x: np.ndarray,
    coords: np.ndarray,
    adjacency: sp.csr_matrix,
    spec: CoverSpec,
    *,
    density: np.ndarray | None = None,
) -> tuple[list[np.ndarray], np.ndarray]:
    scalars = _patch_scalars(
        x,
        coords,
        spec,
        density=density,
    )
    regions: list[np.ndarray] = []
    region_type_features: list[np.ndarray] = []
    region_type_counts: list[int] = []
    seen_regions: dict[tuple[int, ...], int] = {}
    min_size = max(1, spec.config.min_region_size)
    deduplicate_regions = bool(spec.config.deduplicate_regions)

    def add_region(
        cells: np.ndarray,
        *,
        type_feature: np.ndarray,
        enforce_min_size: bool = True,
    ) -> None:
        if enforce_min_size and cells.size < min_size:
            return
        if cells.size == 0:
            return
        cells = cells.astype(np.int64, copy=False)
        if deduplicate_regions:
            key = tuple(int(cell) for cell in cells)
            if key in seen_regions:
                idx = seen_regions[key]
                region_type_features[idx] = _merge_region_type_feature(
                    region_type_features[idx],
                    type_feature,
                    existing_count=region_type_counts[idx],
                    spec=spec,
                )
                region_type_counts[idx] += 1
                return
            seen_regions[key] = len(regions)
        regions.append(cells)
        region_type_features.append(type_feature)
        region_type_counts.append(1)

    for scalar_idx, values in enumerate(scalars.T):
        thresholds = spec.scalar_thresholds[scalar_idx]
        mode = spec.scalar_cover_modes[scalar_idx] if spec.scalar_cover_modes else "bins"
        scalar_name = spec.scalar_names[scalar_idx] if scalar_idx < len(spec.scalar_names) else "cell_index"
        family = _scalar_family(scalar_name)
        if mode == "upper":
            if thresholds.size < 1:
                raise ValueError("Upper cover scalar requires at least one threshold.")
            unique_thresholds = np.unique(thresholds)
            denom = max(1, unique_thresholds.size - 1)
            for threshold_idx, threshold in enumerate(unique_thresholds):
                mask = values >= threshold
                type_feature = _region_type_feature(
                    spec,
                    family=family,
                    mode="upper",
                    scalar_idx=scalar_idx,
                    interval_position=float(threshold_idx) / float(denom),
                )
                for comp in _components_for_mask(adjacency, mask):
                    add_region(comp, type_feature=type_feature)
            continue
        if np.unique(thresholds).size <= 1:
            continue
        width = np.diff(thresholds)
        denom = max(1, len(thresholds) - 2)
        for bin_idx in range(len(thresholds) - 1):
            left = thresholds[bin_idx] - spec.config.overlap * width[max(bin_idx - 1, 0)]
            right = thresholds[bin_idx + 1] + spec.config.overlap * width[bin_idx]
            if bin_idx == len(thresholds) - 2:
                mask = (values >= left) & (values <= right)
            else:
                mask = (values >= left) & (values < right)
            type_feature = _region_type_feature(
                spec,
                family=family,
                mode="bins",
                scalar_idx=scalar_idx,
                interval_position=float(bin_idx) / float(denom),
            )
            for comp in _components_for_mask(adjacency, mask):
                add_region(comp, type_feature=type_feature)
    covered = np.zeros(x.shape[0], dtype=bool)
    for region in regions:
        covered[region] = True
    fallback_feature = _region_type_feature(
        spec,
        family="fallback_singleton",
        mode="fallback",
    )
    for cell in np.flatnonzero(~covered):
        add_region(
            np.asarray([cell], dtype=np.int64),
            type_feature=fallback_feature,
            enforce_min_size=False,
        )
    if not regions:
        add_region(
            np.arange(x.shape[0], dtype=np.int64),
            type_feature=fallback_feature,
            enforce_min_size=False,
        )
    return regions, _stack_region_type_features(region_type_features, spec)

def _region_membership(regions: list[np.ndarray]) -> np.ndarray:
    rows = []
    cols = []
    for region_idx, cells in enumerate(regions):
        rows.extend(cells.tolist())
        cols.extend([region_idx] * len(cells))
    return np.asarray([rows, cols], dtype=np.int64)


def _region_stats(regions: list[np.ndarray], coords: np.ndarray, density: np.ndarray) -> np.ndarray:
    stats = []
    patch_span = np.maximum(coords.max(axis=0) - coords.min(axis=0), 1e-6)
    coords01 = (coords - coords.min(axis=0)) / patch_span
    for cells in regions:
        region_coords = coords01[cells]
        centroid = region_coords.mean(axis=0)
        if cells.size > 1:
            diameter = float(np.linalg.norm(region_coords.max(axis=0) - region_coords.min(axis=0)))
        else:
            diameter = 0.0
        stats.append(
            [
                cells.size / max(1, coords.shape[0]),
                centroid[0],
                centroid[1],
                diameter,
                float(density[cells].mean()),
                float(density[cells].std()) if cells.size > 1 else 0.0,
            ]
        )
    return np.asarray(stats, dtype=np.float32)


def _center_neighbor_regions(
    coords: np.ndarray,
    spec: CoverSpec,
) -> tuple[list[np.ndarray], list[bool], list[bool], np.ndarray]:
    config = spec.config
    if (
        not config.include_center_neighbor_regions
        and not config.include_center_neighbor_pair_regions
    ):
        return [], [], [], _empty_region_type_features(0, spec)
    n_cells = int(coords.shape[0])
    if n_cells <= 1:
        return [], [], [], _empty_region_type_features(0, spec)
    center = coords[0]
    distances = np.linalg.norm(coords - center[None, :], axis=1)
    order = np.argsort(distances, kind="mergesort")
    order = order[order != 0]
    regions: list[np.ndarray] = []
    center_masks: list[bool] = []
    pair_masks: list[bool] = []
    type_features: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()

    def add(
        cells: np.ndarray,
        *,
        center_region: bool,
        pair_region: bool,
        type_feature: np.ndarray,
    ) -> None:
        cells = np.asarray(cells, dtype=np.int64)
        cells = np.unique(cells)
        if cells.size == 0:
            return
        key = tuple(int(cell) for cell in cells)
        if key in seen:
            return
        seen.add(key)
        regions.append(cells)
        center_masks.append(center_region)
        pair_masks.append(pair_region)
        type_features.append(type_feature)

    if config.include_center_neighbor_regions:
        raw_sizes = config.center_neighbor_region_sizes or (config.center_neighbor_region_k,)
        denom_k = max(1, int(config.center_neighbor_region_k))
        for size in raw_sizes:
            k = min(max(1, int(size)), order.size)
            add(
                order[:k],
                center_region=True,
                pair_region=False,
                type_feature=_region_type_feature(
                    spec,
                    family="center_ball",
                    mode="special",
                    center_size_fraction=float(k) / float(denom_k),
                ),
            )
        sector_count = max(0, int(config.center_neighbor_sector_count))
        if sector_count > 1 and order.size:
            k = min(max(1, int(config.center_neighbor_region_k)), order.size)
            neighborhood = order[:k]
            delta = coords[neighborhood] - center[None, :]
            angles = np.arctan2(delta[:, 1], delta[:, 0])
            bins = np.linspace(-np.pi, np.pi, sector_count + 1)
            sector_ids = np.clip(
                np.searchsorted(bins, angles, side="right") - 1,
                0,
                sector_count - 1,
            )
            for sector_idx in range(sector_count):
                angle = -np.pi + (float(sector_idx) + 0.5) * (2.0 * np.pi / float(sector_count))
                add(
                    neighborhood[sector_ids == sector_idx],
                    center_region=True,
                    pair_region=False,
                    type_feature=_region_type_feature(
                        spec,
                        family="center_sector",
                        mode="special",
                        center_size_fraction=float(k) / float(denom_k),
                        sector_sin=float(np.sin(angle)),
                        sector_cos=float(np.cos(angle)),
                    ),
                )

    if config.include_center_neighbor_pair_regions:
        k = min(max(1, int(config.center_neighbor_pair_region_k)), order.size)
        neighborhood = order[:k]
        denom_k = max(1, int(config.center_neighbor_pair_region_k))
        for cell in neighborhood:
            add(
                np.asarray([0, int(cell)], dtype=np.int64),
                center_region=False,
                pair_region=True,
                type_feature=_region_type_feature(
                    spec,
                    family="center_pair",
                    mode="special",
                    center_size_fraction=1.0 / float(denom_k),
                ),
            )
    return regions, center_masks, pair_masks, _stack_region_type_features(type_features, spec)

def _special_isolated_rank2_edges_and_features(
    base_regions: list[np.ndarray],
    special_regions: list[np.ndarray],
    rank1_edge_index: np.ndarray,
    *,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    base_edge_index, base_features = _rank2_edges_and_features(
        base_regions,
        rank1_edge_index,
        mode=mode,
    )
    n_base = len(base_regions)
    n_special = len(special_regions)
    if n_special == 0:
        return base_edge_index, base_features
    special_edges = np.asarray(
        [[n_base + idx, n_base + idx] for idx in range(n_special)],
        dtype=np.int64,
    ).T
    if str(mode) == "constant":
        special_features = np.ones((n_special, 1), dtype=np.float32)
    else:
        special_features = np.tile(
            np.asarray([[1.0, 1.0, 1.0, 0.0, 0.0]], dtype=np.float32),
            (n_special, 1),
        )
    if base_edge_index.size == 0:
        return special_edges, special_features
    return (
        np.concatenate([base_edge_index, special_edges], axis=1),
        np.concatenate([base_features, special_features], axis=0),
    )


def _rank2_edges(regions: list[np.ndarray], rank1_edge_index: np.ndarray) -> np.ndarray:
    edge_index, _features = _rank2_edges_and_features(
        regions,
        rank1_edge_index,
        mode="constant",
    )
    return edge_index


def _rank2_edges_and_features(
    regions: list[np.ndarray],
    rank1_edge_index: np.ndarray,
    *,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    feature_mode = str(mode)
    if feature_mode not in {"constant", "topology"}:
        raise ValueError(
            "cover.rank2_edge_features must be 'constant' or 'topology', "
            f"got {mode!r}."
        )
    cell_to_regions: dict[int, list[int]] = {}
    for region_idx, cells in enumerate(regions):
        for cell in cells:
            cell_to_regions.setdefault(int(cell), []).append(region_idx)
    bridge_counts: dict[tuple[int, int], int] = {}
    for src, dst in rank1_edge_index.T:
        for left in cell_to_regions.get(int(src), []):
            for right in cell_to_regions.get(int(dst), []):
                if left != right:
                    edge = (left, right)
                    bridge_counts[edge] = bridge_counts.get(edge, 0) + 1
    edges: set[tuple[int, int]] = set(bridge_counts)
    for idx in range(len(regions)):
        edges.add((idx, idx))
    sorted_edges = sorted(edges)
    if not sorted_edges:
        return (
            np.empty((2, 0), dtype=np.int64),
            np.empty((0, 1 if feature_mode == "constant" else 5), dtype=np.float32),
        )
    edge_index = np.asarray(sorted_edges, dtype=np.int64).T
    if feature_mode == "constant":
        return edge_index, np.ones((len(sorted_edges), 1), dtype=np.float32)
    region_sets = [set(int(cell) for cell in cells) for cells in regions]
    region_sizes = np.asarray([max(1, len(cells)) for cells in regions], dtype=np.float32)
    features = []
    for left, right in sorted_edges:
        left_set = region_sets[left]
        right_set = region_sets[right]
        intersection = len(left_set & right_set)
        union = max(1, len(left_set | right_set))
        left_size = float(region_sizes[left])
        right_size = float(region_sizes[right])
        bridge_strength = float(bridge_counts.get((left, right), 0)) / float(
            np.sqrt(left_size * right_size)
        )
        features.append(
            [
                float(left == right),
                float(intersection / union),
                float(intersection / max(left_size, 1.0)),
                bridge_strength,
                float(np.log((right_size + 1.0) / (left_size + 1.0))),
            ]
        )
    return edge_index, np.asarray(features, dtype=np.float32)


def build_complex(patch: CosmxPatch, spec: CoverSpec) -> CosmxComplex:
    gexp, coords = patch.valid_arrays()
    if gexp.shape[0] == 0:
        raise ValueError(f"Patch {patch.patch_id} has no valid cells after masking.")
    x = _normalize_expression(gexp)
    edge_index, density = _knn_graph_and_density(
        coords,
        spec.config.k_neighbors,
        spec.config.radius,
    )
    edge_features = _rank1_features(coords, x, edge_index)
    adjacency = _rank1_adjacency(x.shape[0], edge_index)
    base_regions, base_region_type_features = _cover_regions(
        x,
        coords,
        adjacency,
        spec,
        density=density,
    )
    special_regions, center_masks, pair_masks, special_region_type_features = _center_neighbor_regions(coords, spec)
    regions = base_regions + special_regions
    if region_type_feature_dim(spec) == 0:
        region_type_features = _empty_region_type_features(len(regions), spec)
    else:
        region_type_features = np.concatenate(
            [base_region_type_features, special_region_type_features],
            axis=0,
        ).astype(np.float32, copy=False)
    center_neighbor_region_mask = np.asarray(
        [False] * len(base_regions) + center_masks,
        dtype=bool,
    )
    center_neighbor_pair_region_mask = np.asarray(
        [False] * len(base_regions) + pair_masks,
        dtype=bool,
    )
    membership = _region_membership(regions)
    region_stats = _region_stats(regions, coords, density)
    edge_index2, rank2_features = _special_isolated_rank2_edges_and_features(
        base_regions,
        special_regions,
        edge_index,
        mode=spec.config.rank2_edge_features,
    )
    return CosmxComplex(
        x0=x,
        coords=coords.astype(np.float32, copy=False),
        rank1_edge_index=edge_index,
        rank1_features=edge_features,
        membership=membership,
        n_regions=len(regions),
        rank2_edge_index=edge_index2,
        rank2_features=rank2_features,
        region_stats=region_stats,
        region_type_features=region_type_features,
        center_neighbor_region_mask=center_neighbor_region_mask,
        center_neighbor_pair_region_mask=center_neighbor_pair_region_mask,
        metadata={
            "n_cells": int(x.shape[0]),
            "n_rank1_edges": int(edge_index.shape[1]),
            "n_regions": int(len(regions)),
            "n_base_regions": int(len(base_regions)),
            "n_center_neighbor_regions": int(center_neighbor_region_mask.sum()),
            "n_center_neighbor_pair_regions": int(center_neighbor_pair_region_mask.sum()),
            "n_memberships": int(membership.shape[1]),
            "n_rank2_edges": int(edge_index2.shape[1]),
            "n_cover_scalars": int(spec.n_scalars),
            "n_region_type_features": int(region_type_features.shape[1]),
        },
    )
