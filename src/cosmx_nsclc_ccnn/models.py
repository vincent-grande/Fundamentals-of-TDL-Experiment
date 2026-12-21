"""Model architectures for the CosMx experiment.

The auxiliary classifier and scalar heads retain the original seeded initialization
and forward pass. The book configs optimize the three-coordinate residual head.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn

from .layers import (
    AttentionReadout,
    EdgeAttentionBlock,
    attention_pool,
    grouped_softmax,
    mlp,
    normalized_coords,
)


class DeepSetClassifier(nn.Module):
    def __init__(
        self,
        gene_dim: int,
        n_classes: int,
        *,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        center_readout: bool = False,
        target_vector_zero_init: bool = False,
        target_vector_dim: int = 0,
    ) -> None:
        super().__init__()
        self.center_readout = bool(center_readout)
        self.cell_encoder = mlp(gene_dim + 2, hidden_dim, hidden_dim, layers=3, dropout=dropout)
        self.readout = AttentionReadout(hidden_dim)
        head_dim = hidden_dim * (2 if self.center_readout else 1)
        self.classifier = mlp(head_dim, hidden_dim, n_classes, layers=2, dropout=dropout)
        self.decoder = nn.Linear(hidden_dim, gene_dim)
        self.target_value_head = nn.Linear(head_dim, 1)
        self.target_vector_head = (
            nn.Linear(head_dim, int(target_vector_dim)) if int(target_vector_dim) > 0 else None
        )
        if target_vector_zero_init and self.target_vector_head is not None:
            nn.init.zeros_(self.target_vector_head.weight)
            if self.target_vector_head.bias is not None:
                nn.init.zeros_(self.target_vector_head.bias)

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        cell = self.cell_encoder(
            torch.cat([batch["x0"], normalized_coords(batch["coords"])], dim=1)
        )
        patch = self.readout(cell)
        head = torch.cat([cell[0], patch], dim=0) if self.center_readout else patch
        output = {
            "logits": self.classifier(head),
            "target_value_pred": torch.sigmoid(self.target_value_head(head)).squeeze(-1),
            "gene_reconstruction": self.decoder(cell),
            "cell_embedding": cell,
            "patch_embedding": head,
        }
        if self.target_vector_head is not None:
            output["target_vector_pred"] = self.target_vector_head(head)
        return output


class SpatialGATClassifier(nn.Module):
    def __init__(
        self,
        gene_dim: int,
        n_classes: int,
        *,
        hidden_dim: int = 128,
        edge_dim: int = 5,
        n_layers: int = 2,
        dropout: float = 0.1,
        center_readout: bool = False,
        target_vector_zero_init: bool = False,
        target_vector_dim: int = 0,
    ) -> None:
        super().__init__()
        self.center_readout = bool(center_readout)
        self.cell_encoder = mlp(gene_dim + 2, hidden_dim, hidden_dim, layers=3, dropout=dropout)
        self.layers = nn.ModuleList(
            [EdgeAttentionBlock(hidden_dim, edge_dim, dropout=dropout) for _ in range(n_layers)]
        )
        self.readout = AttentionReadout(hidden_dim)
        head_dim = hidden_dim * (2 if self.center_readout else 1)
        self.classifier = mlp(head_dim, hidden_dim, n_classes, layers=2, dropout=dropout)
        self.decoder = nn.Linear(hidden_dim, gene_dim)
        self.target_value_head = nn.Linear(head_dim, 1)
        self.target_vector_head = (
            nn.Linear(head_dim, int(target_vector_dim)) if int(target_vector_dim) > 0 else None
        )
        if target_vector_zero_init and self.target_vector_head is not None:
            nn.init.zeros_(self.target_vector_head.weight)
            if self.target_vector_head.bias is not None:
                nn.init.zeros_(self.target_vector_head.bias)

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        cell = self.cell_encoder(
            torch.cat([batch["x0"], normalized_coords(batch["coords"])], dim=1)
        )
        for layer in self.layers:
            cell = layer(cell, batch["rank1_edge_index"], batch["rank1_features"])
        patch = self.readout(cell)
        head = torch.cat([cell[0], patch], dim=0) if self.center_readout else patch
        output = {
            "logits": self.classifier(head),
            "target_value_pred": torch.sigmoid(self.target_value_head(head)).squeeze(-1),
            "gene_reconstruction": self.decoder(cell),
            "cell_embedding": cell,
            "patch_embedding": head,
        }
        if self.target_vector_head is not None:
            output["target_vector_pred"] = self.target_vector_head(head)
        return output


class CosmxTopoCCNN(nn.Module):
    def __init__(
        self,
        gene_dim: int,
        n_classes: int,
        *,
        hidden_dim: int = 128,
        rank1_edge_dim: int = 5,
        rank2_edge_dim: int = 1,
        region_stat_dim: int = 6,
        region_type_dim: int = 0,
        region_type_encoder_mode: str = "add",
        n_rank1_layers: int = 2,
        n_rank2_layers: int = 1,
        dropout: float = 0.1,
        center_readout: bool = True,
        target_vector_dim: int = 0,
    ) -> None:
        super().__init__()
        self.center_readout = bool(center_readout)
        self.region_type_encoder_mode = str(region_type_encoder_mode)
        if self.region_type_encoder_mode not in {"add", "gated", "special_only"}:
            raise ValueError(
                "region_type_encoder_mode must be 'add', 'gated', or 'special_only', "
                f"got {region_type_encoder_mode!r}."
            )
        self.cell_encoder = mlp(gene_dim + 2, hidden_dim, hidden_dim, layers=3, dropout=dropout)
        self.rank1_layers = nn.ModuleList(
            [
                EdgeAttentionBlock(hidden_dim, rank1_edge_dim, dropout=dropout)
                for _ in range(n_rank1_layers)
            ]
        )
        self.cell_to_region_score = mlp(hidden_dim, hidden_dim, 1, layers=2, dropout=dropout)
        self.region_stat_encoder = mlp(
            region_stat_dim,
            hidden_dim,
            hidden_dim,
            layers=2,
            dropout=dropout,
        )
        self.region_type_encoder = (
            mlp(int(region_type_dim), hidden_dim, hidden_dim, layers=2, dropout=dropout)
            if int(region_type_dim) > 0
            else None
        )
        self.region_type_gate = (
            nn.Sequential(
                mlp(int(region_type_dim), hidden_dim, hidden_dim, layers=2, dropout=dropout),
                nn.Sigmoid(),
            )
            if int(region_type_dim) > 0 and self.region_type_encoder_mode == "gated"
            else None
        )
        self.rank2_layers = nn.ModuleList(
            [
                EdgeAttentionBlock(hidden_dim, rank2_edge_dim, dropout=dropout)
                for _ in range(n_rank2_layers)
            ]
        )
        self.region_to_cell_score = mlp(2 * hidden_dim, hidden_dim, 1, layers=2, dropout=dropout)
        self.region_feedback = mlp(
            2 * hidden_dim,
            hidden_dim,
            hidden_dim,
            layers=2,
            dropout=dropout,
        )
        self.region_gate = nn.Sequential(
            mlp(2 * hidden_dim, hidden_dim, hidden_dim, layers=2, dropout=dropout),
            nn.Sigmoid(),
        )
        self.cell_norm = nn.LayerNorm(hidden_dim)
        self.cell_readout = AttentionReadout(hidden_dim)
        self.region_readout = AttentionReadout(hidden_dim)
        head_dim = hidden_dim * (3 if self.center_readout else 2)
        self.classifier = mlp(head_dim, hidden_dim, n_classes, layers=2, dropout=dropout)
        self.decoder = nn.Linear(hidden_dim, gene_dim)
        self.target_value_head = nn.Linear(head_dim, 1)
        self.target_vector_head = (
            nn.Linear(head_dim, int(target_vector_dim)) if int(target_vector_dim) > 0 else None
        )

    def _region_to_cell(self, cell: Tensor, region: Tensor, membership: Tensor) -> Tensor:
        cell_idx = membership[0].long()
        region_idx = membership[1].long()
        if cell_idx.numel() == 0:
            return torch.zeros_like(cell)
        pair = torch.cat([cell[cell_idx], region[region_idx]], dim=1)
        scores = self.region_to_cell_score(pair).squeeze(-1)
        weights = grouped_softmax(scores, cell_idx, cell.shape[0])
        out = torch.zeros_like(cell)
        out.index_add_(0, cell_idx, region[region_idx] * weights.unsqueeze(-1))
        return out

    @staticmethod
    def _special_region_mask_from_batch(
        batch: Mapping[str, Tensor],
        n_regions: int,
        *,
        device: torch.device,
    ) -> Tensor:
        center_mask = batch.get("center_neighbor_region_mask")
        pair_mask = batch.get("center_neighbor_pair_region_mask")
        if center_mask is None:
            center_mask = torch.zeros(n_regions, dtype=torch.bool, device=device)
        else:
            center_mask = center_mask.to(device=device, dtype=torch.bool)
        if pair_mask is None:
            pair_mask = torch.zeros(n_regions, dtype=torch.bool, device=device)
        else:
            pair_mask = pair_mask.to(device=device, dtype=torch.bool)
        return center_mask | pair_mask

    def _apply_region_type_encoding(
        self,
        region: Tensor,
        batch: Mapping[str, Tensor],
        *,
        special_mask: Tensor | None = None,
    ) -> Tensor:
        if self.region_type_encoder is None:
            return region
        type_features = batch.get("region_type_features")
        if type_features is None or type_features.numel() == 0:
            return region
        type_features = type_features.to(device=region.device, dtype=region.dtype)
        type_update = self.region_type_encoder(type_features)
        if self.region_type_encoder_mode == "special_only":
            if special_mask is None:
                special_mask = self._special_region_mask_from_batch(
                    batch,
                    int(region.shape[0]),
                    device=region.device,
                )
            type_update = type_update * special_mask.to(device=region.device).unsqueeze(-1)
        elif self.region_type_encoder_mode == "gated":
            if self.region_type_gate is None:
                raise RuntimeError("gated region-type mode requires region_type_gate.")
            type_update = self.region_type_gate(type_features) * type_update
        return region + type_update

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        cell = self.cell_encoder(
            torch.cat([batch["x0"], normalized_coords(batch["coords"])], dim=1)
        )
        for layer in self.rank1_layers:
            cell = layer(cell, batch["rank1_edge_index"], batch["rank1_features"])
        membership = batch["membership"].long()
        n_regions = int(batch["region_stats"].shape[0])
        region = attention_pool(
            cell,
            membership[0],
            membership[1],
            n_regions,
            self.cell_to_region_score,
        )
        region = region + self.region_stat_encoder(batch["region_stats"])
        region = self._apply_region_type_encoding(region, batch)
        for layer in self.rank2_layers:
            region = layer(region, batch["rank2_edge_index"], batch["rank2_features"])
        region_context = self._region_to_cell(cell, region, membership)
        feedback_input = torch.cat([cell, region_context], dim=1)
        gate = self.region_gate(feedback_input)
        cell = self.cell_norm(cell + gate * self.region_feedback(feedback_input))
        patch_cell = self.cell_readout(cell)
        patch_region = self.region_readout(region)
        if self.center_readout:
            head = torch.cat([cell[0], patch_cell, patch_region], dim=0)
        else:
            head = torch.cat([patch_cell, patch_region], dim=0)
        output = {
            "logits": self.classifier(head),
            "target_value_pred": torch.sigmoid(self.target_value_head(head)).squeeze(-1),
            "gene_reconstruction": self.decoder(cell),
            "cell_embedding": cell,
            "region_embedding": region,
            "patch_embedding": head,
            "region_gate_mean": gate.mean(),
        }
        if self.target_vector_head is not None:
            output["target_vector_pred"] = self.target_vector_head(head)
        return output


class CosmxTopoPatchResidualRank2(CosmxTopoCCNN):
    """Cell–region CCNN with a separate readout for center balls and sectors."""

    def __init__(
        self,
        gene_dim: int,
        n_classes: int,
        *,
        hidden_dim: int = 96,
        rank1_edge_dim: int = 5,
        rank2_edge_dim: int = 5,
        region_stat_dim: int = 6,
        region_type_dim: int = 0,
        region_type_encoder_mode: str = "add",
        n_rank1_layers: int = 1,
        n_rank2_layers: int = 1,
        dropout: float = 0.12,
        patch_logit_scale_init: float = 0.05,
        patch_logit_scale_trainable: bool = False,
        patch_delta_zero_init: bool = True,
        target_vector_zero_init: bool = False,
        target_vector_dim: int = 0,
        target_vector_independent_heads: bool = False,
        target_vector_head_layers: int = 3,
    ) -> None:
        super().__init__(
            gene_dim,
            n_classes,
            hidden_dim=hidden_dim,
            rank1_edge_dim=rank1_edge_dim,
            rank2_edge_dim=rank2_edge_dim,
            region_stat_dim=region_stat_dim,
            region_type_dim=region_type_dim,
            region_type_encoder_mode=region_type_encoder_mode,
            n_rank1_layers=n_rank1_layers,
            n_rank2_layers=n_rank2_layers,
            dropout=dropout,
            center_readout=True,
            target_vector_dim=0,
        )
        self.special_region_readout = AttentionReadout(hidden_dim)
        self.patch_logit_delta = mlp(
            5 * hidden_dim + 1,
            hidden_dim,
            1,
            layers=3,
            dropout=dropout,
        )
        target_vector_dim = int(target_vector_dim)
        target_vector_head_layers = max(1, int(target_vector_head_layers))
        target_vector_input_dim = 5 * hidden_dim + 1

        def make_target_head(out_dim: int) -> nn.Sequential:
            if target_vector_head_layers == 1:
                return nn.Sequential(nn.Linear(target_vector_input_dim, int(out_dim)))
            return mlp(
                target_vector_input_dim,
                hidden_dim,
                int(out_dim),
                layers=target_vector_head_layers,
                dropout=dropout,
            )

        self.target_vector_independent_heads = bool(target_vector_independent_heads)
        self.residual_target_vector_head = (
            make_target_head(target_vector_dim)
            if target_vector_dim > 0 and not self.target_vector_independent_heads
            else None
        )
        self.residual_target_vector_heads = (
            nn.ModuleList([make_target_head(1) for _ in range(target_vector_dim)])
            if target_vector_dim > 0 and self.target_vector_independent_heads
            else None
        )
        self.patch_logit_scale = nn.Parameter(
            torch.as_tensor(float(patch_logit_scale_init), dtype=torch.float32),
            requires_grad=bool(patch_logit_scale_trainable),
        )
        if patch_delta_zero_init:
            self._zero_init_patch_delta()
        if target_vector_zero_init:
            self._zero_init_target_vector_head()

    def _zero_init_patch_delta(self) -> None:
        for module in reversed(self.patch_logit_delta):
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                return

    def _zero_init_target_vector_head(self) -> None:
        heads = []
        if self.residual_target_vector_head is not None:
            heads.append(self.residual_target_vector_head)
        if self.residual_target_vector_heads is not None:
            heads.extend(self.residual_target_vector_heads)
        for head in heads:
            for module in reversed(head):
                if isinstance(module, nn.Linear):
                    nn.init.zeros_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                    break

    @staticmethod
    def _masked_readout(readout: AttentionReadout, values: Tensor, mask: Tensor) -> Tensor:
        if values.shape[0] == 0 or not bool(mask.any().item()):
            return torch.zeros(values.shape[1], dtype=values.dtype, device=values.device)
        return readout(values[mask])

    def _base_region_to_cell(
        self,
        cell: Tensor,
        region: Tensor,
        membership: Tensor,
        base_mask: Tensor,
    ) -> Tensor:
        if membership.numel() == 0:
            return torch.zeros_like(cell)
        keep = base_mask[membership[1].long()]
        return self._region_to_cell(cell, region, membership[:, keep])

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        cell = self.cell_encoder(
            torch.cat([batch["x0"], normalized_coords(batch["coords"])], dim=1)
        )
        for layer in self.rank1_layers:
            cell = layer(cell, batch["rank1_edge_index"], batch["rank1_features"])

        membership = batch["membership"].long()
        n_regions = int(batch["region_stats"].shape[0])
        region = attention_pool(
            cell,
            membership[0],
            membership[1],
            n_regions,
            self.cell_to_region_score,
        )
        region = region + self.region_stat_encoder(batch["region_stats"])
        special_mask_for_type = None
        if self.region_type_encoder_mode == "special_only":
            special_mask_for_type = self._special_region_mask_from_batch(
                batch,
                n_regions,
                device=region.device,
            )
        region = self._apply_region_type_encoding(
            region,
            batch,
            special_mask=special_mask_for_type,
        )
        for layer in self.rank2_layers:
            region = layer(region, batch["rank2_edge_index"], batch["rank2_features"])

        center_mask = batch.get("center_neighbor_region_mask")
        pair_mask = batch.get("center_neighbor_pair_region_mask")
        if center_mask is None:
            center_mask = torch.zeros(n_regions, dtype=torch.bool, device=region.device)
        else:
            center_mask = center_mask.to(device=region.device, dtype=torch.bool)
        if pair_mask is None:
            pair_mask = torch.zeros(n_regions, dtype=torch.bool, device=region.device)
        else:
            pair_mask = pair_mask.to(device=region.device, dtype=torch.bool)
        special_mask = center_mask | pair_mask
        base_mask = ~special_mask

        region_context = self._base_region_to_cell(cell, region, membership, base_mask)
        feedback_input = torch.cat([cell, region_context], dim=1)
        gate = self.region_gate(feedback_input)
        cell = self.cell_norm(cell + gate * self.region_feedback(feedback_input))

        patch_cell = self.cell_readout(cell)
        patch_region = self._masked_readout(self.region_readout, region, base_mask)
        base_head = torch.cat([cell[0], patch_cell, patch_region], dim=0)
        base_logits = self.classifier(base_head)
        base_target = torch.sigmoid(self.target_value_head(base_head)).squeeze(-1)

        if bool(center_mask.any().item()):
            center_indices = torch.nonzero(center_mask, as_tuple=False).view(-1)
            sizes = batch["region_stats"][center_indices, 0]
            full_special = region[center_indices[torch.argmax(sizes)]]
        else:
            full_special = torch.zeros_like(patch_region)
        special_summary = self._masked_readout(self.special_region_readout, region, special_mask)
        residual_input = torch.cat(
            [
                cell[0],
                patch_cell,
                patch_region,
                full_special,
                special_summary,
                base_target.view(1),
            ],
            dim=0,
        )
        patch_delta = self.patch_logit_delta(residual_input).squeeze(-1)
        base_logit = torch.logit(base_target.clamp(1e-6, 1.0 - 1e-6))
        target_value_pred = torch.sigmoid(base_logit + self.patch_logit_scale * patch_delta)
        output = {
            "logits": base_logits,
            "base_logits": base_logits,
            "patch_logit_delta": patch_delta,
            "patch_logit_scale": self.patch_logit_scale.detach(),
            "target_value_pred": target_value_pred.squeeze(-1),
            "base_target_value_pred": base_target.detach(),
            "gene_reconstruction": self.decoder(cell),
            "cell_embedding": cell,
            "region_embedding": region,
            "patch_embedding": residual_input,
            "region_gate_mean": gate.mean(),
        }
        if self.residual_target_vector_head is not None:
            output["target_vector_pred"] = self.residual_target_vector_head(residual_input)
        elif self.residual_target_vector_heads is not None:
            output["target_vector_pred"] = torch.cat(
                [head(residual_input).view(1) for head in self.residual_target_vector_heads],
                dim=0,
            )
        return output


def build_model(
    kind: str,
    *,
    gene_dim: int,
    n_classes: int,
    config: Mapping[str, object],
) -> nn.Module:
    hidden_dim = int(config.get("hidden_dim", 128))
    dropout = float(config.get("dropout", 0.1))
    if kind == "deepset":
        return DeepSetClassifier(
            gene_dim,
            n_classes,
            hidden_dim=hidden_dim,
            dropout=dropout,
            center_readout=bool(config.get("center_readout", False)),
            target_vector_zero_init=bool(config.get("target_vector_zero_init", False)),
            target_vector_dim=int(config.get("target_vector_dim", 0)),
        )
    if kind == "spatial_gat":
        return SpatialGATClassifier(
            gene_dim,
            n_classes,
            hidden_dim=hidden_dim,
            n_layers=int(config.get("n_rank1_layers", 2)),
            dropout=dropout,
            center_readout=bool(config.get("center_readout", False)),
            target_vector_zero_init=bool(config.get("target_vector_zero_init", False)),
            target_vector_dim=int(config.get("target_vector_dim", 0)),
        )
    if kind in {"cosmx_topo_patch_residual_rank2", "cosmx_topo_patch_residual_rank2_scratch"}:
        return CosmxTopoPatchResidualRank2(
            gene_dim,
            n_classes,
            hidden_dim=hidden_dim,
            rank2_edge_dim=int(config.get("rank2_edge_dim", 5)),
            region_type_dim=int(config.get("region_type_dim", 0)),
            region_type_encoder_mode=str(config.get("region_type_encoder_mode", "add")),
            n_rank1_layers=int(config.get("n_rank1_layers", 1)),
            n_rank2_layers=int(config.get("n_rank2_layers", 1)),
            dropout=dropout,
            patch_logit_scale_init=float(config.get("patch_logit_scale_init", 0.05)),
            patch_logit_scale_trainable=bool(config.get("patch_logit_scale_trainable", False)),
            patch_delta_zero_init=bool(config.get("patch_delta_zero_init", True)),
            target_vector_zero_init=bool(config.get("target_vector_zero_init", False)),
            target_vector_dim=int(config.get("target_vector_dim", 0)),
            target_vector_independent_heads=bool(
                config.get("target_vector_independent_heads", False)
            ),
            target_vector_head_layers=int(config.get("target_vector_head_layers", 3)),
        )
    raise ValueError(f"Unknown CosMx model kind {kind!r}.")
