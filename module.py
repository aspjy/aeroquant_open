"""Grouped encoding, masked attention, regional pooling, and spline quantiles."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class GroupedStateEncoder(nn.Module):
    def __init__(self, groups, hidden_dim, group_dim, dropout):
        super().__init__()
        self.group_names = tuple(groups)
        for name, columns in groups.items():
            self.register_buffer(f"indices_{name}", torch.tensor(columns, dtype=torch.long), persistent=False)
        self.group_mlps = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(len(columns), group_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(group_dim, group_dim),
                nn.ReLU(),
            )
            for name, columns in groups.items()
        })
        self.fuse = nn.Sequential(
            nn.Linear(group_dim * len(groups), hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, states, mask):
        groups = [
            self.group_mlps[name](states.index_select(-1, getattr(self, f"indices_{name}")))
            for name in self.group_names
        ]
        return self.fuse(torch.cat(groups, dim=-1)) * mask.unsqueeze(-1)


class MaskedSelfAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads, dropout):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, encoded, mask):
        batch_size, set_size, hidden_dim = encoded.shape
        projections = self.qkv(encoded).reshape(batch_size, set_size, 3, self.num_heads, self.head_dim)
        query, key, value = projections.permute(2, 0, 3, 1, 4).unbind(dim=0)
        scores = query @ key.transpose(-2, -1) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~mask[:, None, None, :], torch.finfo(scores.dtype).min)
        weights = self.attn_dropout(scores.softmax(dim=-1))
        attended = (weights @ value).transpose(1, 2).reshape(batch_size, set_size, hidden_dim)
        valid = mask.unsqueeze(-1)
        hidden = self.norm1(encoded + self.out(attended)) * valid
        return self.norm2(hidden + self.ffn(hidden)) * valid


class RegionalResidualPooling(nn.Module):
    def __init__(self, hidden_dim, input_dim, membership_columns, dropout, residual_init):
        super().__init__()
        self.membership_columns = membership_columns
        self.region_queries = nn.Parameter(torch.randn(2, hidden_dim) / math.sqrt(hidden_dim))
        self.physical_gate = nn.Linear(input_dim, 2)
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_init)))
        self.project = nn.Sequential(
            nn.Linear(3 * hidden_dim + 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, hidden, states, mask):
        valid = mask.unsqueeze(-1)
        query_logits = torch.einsum("bnd,rd->bnr", hidden, self.region_queries)
        query_logits = query_logits / math.sqrt(hidden.shape[-1])
        gates = torch.sigmoid(query_logits + self.physical_gate(states)) * valid
        gated_sum = torch.einsum("bnr,bnd->brd", gates, hidden)
        memberships = states[..., self.membership_columns] * valid
        current_sum = torch.einsum("bnr,bnd->brd", memberships, hidden)
        global_sum = (hidden * valid).sum(dim=1, keepdim=True).expand(-1, 2, -1)
        gate_mass = gates.sum(dim=1).unsqueeze(-1)
        count = mask.sum(dim=1).to(hidden.dtype)[:, None, None].expand(-1, 2, -1)
        summaries = torch.cat((gated_sum, current_sum, global_sum, gate_mass, count), dim=-1)
        return global_sum + self.residual_scale * self.project(summaries)


class MonotoneSplineQuantileHead(nn.Module):
    def __init__(self, hidden_dim, num_pieces):
        super().__init__()
        self.num_pieces = num_pieces
        self.region_heads = nn.ModuleList(nn.Linear(hidden_dim, 1 + 2 * num_pieces) for _ in range(2))

    @torch.no_grad()
    def initialize_medians(self, medians):
        """Set the initial softplus median to the observed training median."""
        positive = medians.clamp_min(1e-4)
        locations = positive + torch.log(-torch.expm1(-positive))
        for head, location in zip(self.region_heads, locations):
            head.weight[0].zero_()
            head.bias[0].copy_(location)

    def forward(self, tokens):
        raw = torch.stack([head(tokens[:, region]) for region, head in enumerate(self.region_heads)], dim=1)
        location = raw[..., :1]
        widths = raw[..., 1:1 + self.num_pieces].softmax(dim=-1)
        slopes = F.softplus(raw[..., 1 + self.num_pieces:]) + 1e-4
        knots = torch.cat((torch.zeros_like(widths[..., :1]), widths.cumsum(dim=-1)[..., :-1]), dim=-1)
        increments = torch.cat((slopes[..., :1], slopes.diff(dim=-1)), dim=-1)
        median_shape = ((0.5 - knots).relu() * increments).sum(dim=-1, keepdim=True)
        return location - median_shape, knots, increments

    @staticmethod
    def quantiles(parameters, levels):
        offset, knots, increments = parameters
        levels = torch.as_tensor(levels, device=offset.device, dtype=offset.dtype)
        hinges = (levels[..., None] - knots.unsqueeze(-2)).relu()
        shape = (hinges * increments.unsqueeze(-2)).sum(dim=-1)
        return F.softplus(offset + shape)


class SplineCRPSLoss(nn.Module):
    """Approximate the quantile integral using Gauss–Legendre quadrature."""

    def __init__(self, num_nodes=32):
        super().__init__()
        nodes, weights = np.polynomial.legendre.leggauss(num_nodes)
        self.register_buffer("levels", torch.tensor((nodes + 1.0) * 0.5, dtype=torch.float32))
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))

    def forward(self, model, parameters, targets):
        errors = targets.unsqueeze(-1) - model.quantiles(parameters, self.levels)
        pinball = torch.maximum(self.levels * errors, (self.levels - 1.0) * errors)
        return (pinball * self.weights).sum(dim=-1)
