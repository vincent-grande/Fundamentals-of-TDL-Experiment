"""Attention and pooling layers shared by the experiment models."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def grouped_softmax(scores: Tensor, groups: Tensor, n_groups: int) -> Tensor:
    if scores.numel() == 0:
        return scores
    max_per_group = torch.full(
        (n_groups,),
        -torch.inf,
        dtype=scores.dtype,
        device=scores.device,
    )
    max_per_group.scatter_reduce_(0, groups, scores, reduce="amax", include_self=True)
    stabilized = scores - max_per_group[groups]
    exp_scores = torch.exp(stabilized)
    denom = torch.zeros(n_groups, dtype=scores.dtype, device=scores.device)
    denom.scatter_add_(0, groups, exp_scores)
    return exp_scores / denom[groups].clamp_min(1e-12)


def mlp(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    *,
    layers: int = 2,
    dropout: float = 0.0,
) -> nn.Sequential:
    modules: list[nn.Module] = []
    current = int(in_dim)
    for _ in range(max(1, layers - 1)):
        modules.extend(
            [
                nn.Linear(current, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            ]
        )
        if dropout > 0:
            modules.append(nn.Dropout(dropout))
        current = hidden_dim
    modules.append(nn.Linear(current, out_dim))
    return nn.Sequential(*modules)


def normalized_coords(coords: Tensor) -> Tensor:
    if coords.numel() == 0:
        return coords
    min_xy = coords.min(dim=0, keepdim=True).values
    span = (coords.max(dim=0, keepdim=True).values - min_xy).clamp_min(1e-6)
    return (coords - min_xy) / span


def attention_pool(
    x: Tensor,
    source_index: Tensor,
    group_index: Tensor,
    n_groups: int,
    score_fn: nn.Module,
) -> Tensor:
    if source_index.numel() == 0:
        return torch.zeros(n_groups, x.shape[1], dtype=x.dtype, device=x.device)
    scores = score_fn(x[source_index]).squeeze(-1)
    weights = grouped_softmax(scores, group_index, n_groups)
    out = torch.zeros(n_groups, x.shape[1], dtype=x.dtype, device=x.device)
    out.index_add_(0, group_index, x[source_index] * weights.unsqueeze(-1))
    return out


class EdgeAttentionBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        edge_dim: int,
        *,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.edge_encoder = mlp(edge_dim, hidden_dim, hidden_dim, layers=2, dropout=dropout)
        self.score = mlp(3 * hidden_dim, hidden_dim, 1, layers=2, dropout=dropout)
        self.message = mlp(3 * hidden_dim, hidden_dim, hidden_dim, layers=2, dropout=dropout)
        self.update = mlp(2 * hidden_dim, hidden_dim, hidden_dim, layers=2, dropout=dropout)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        if edge_index.numel() == 0:
            return x
        src = edge_index[0].long()
        dst = edge_index[1].long()
        edge_state = self.edge_encoder(edge_attr)
        pair = torch.cat([x[src], x[dst], edge_state], dim=1)
        scores = self.score(pair).squeeze(-1)
        alpha = grouped_softmax(scores, dst, x.shape[0])
        messages = self.message(pair) * alpha.unsqueeze(-1)
        aggregated = torch.zeros_like(x)
        aggregated.index_add_(0, dst, messages)
        delta = self.update(torch.cat([x, aggregated], dim=1))
        return self.norm(x + self.dropout(delta))


class AttentionReadout(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.score = mlp(hidden_dim, hidden_dim, 1, layers=2)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[0] == 1:
            return x[0]
        scores = self.score(x).squeeze(-1)
        weights = torch.softmax(scores, dim=0)
        return torch.sum(x * weights.unsqueeze(-1), dim=0)
