"""AeroQuant on 18-feature aircraft states for AP and AC demand."""

import torch
from torch import nn

from dataloader import FEATURE_NAMES, GROUPS
from module import GroupedStateEncoder, MaskedSelfAttention, MonotoneSplineQuantileHead, RegionalResidualPooling


class AeroQuant(nn.Module):
    def __init__(self, hidden_dim=128, group_dim=32, num_heads=4, dropout=0.1,
                 num_spline_pieces=6, region_residual_init=0.1):
        super().__init__()
        feature_groups = {
            group: [FEATURE_NAMES.index(name) for name in names]
            for group, names in GROUPS.items()
        }
        self.encoder = GroupedStateEncoder(feature_groups, hidden_dim, group_dim, dropout)
        self.interaction = MaskedSelfAttention(hidden_dim, num_heads, dropout)
        membership_columns = (FEATURE_NAMES.index("is_in_AP"), FEATURE_NAMES.index("is_in_AR"))
        self.pooling = RegionalResidualPooling(
            hidden_dim, len(FEATURE_NAMES), membership_columns, dropout, region_residual_init
        )
        self.spline_head = MonotoneSplineQuantileHead(hidden_dim, num_spline_pieces)

    def forward(self, states, mask):
        """Encode a padded batch [batch, aircraft, features] into spline parameters."""
        hidden = self.encoder(states, mask)
        hidden = self.interaction(hidden, mask)
        return self.spline_head(self.pooling(hidden, states, mask))

    def quantiles(self, parameters, levels):
        """Evaluate quantile levels in [0, 1]. Returns [batch, region, level]."""
        return self.spline_head.quantiles(parameters, levels)

    def exceedance_probability(self, parameters, thresholds):
        """Return P(Y > threshold) for one threshold per forecast and region."""
        offset, _, _ = parameters
        thresholds = torch.as_tensor(thresholds, device=offset.device, dtype=offset.dtype)
        thresholds = torch.broadcast_to(thresholds, offset.shape[:-1]).unsqueeze(-1)
        low, high = torch.zeros_like(thresholds), torch.ones_like(thresholds)
        for _ in range(32):
            mid = (low + high) * 0.5
            below = self.quantiles(parameters, mid) <= thresholds
            low = torch.where(below, mid, low)
            high = torch.where(below, high, mid)
        return 1.0 - ((low + high) * 0.5).squeeze(-1)
