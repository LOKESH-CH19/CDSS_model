"""
ECG Modality Encoder.
1D-CNN that extracts morphological features from 10-second 100Hz ECG waveforms
into an `embed_dim`-dimensional embedding.

Includes:
- `ECGEncoder` (legacy default `in_channels=1, norm_type="batch"`) so existing
  `models/artifacts/fusion_model.pt` weights load with zero breaking changes.
- `ECGEncoderV2` (default `in_channels=12, norm_type="group"`) accepting 12-lead
  ECG `(batch, 12, 1000)` with automatic 1-lead fallback and GroupNorm/LayerNorm
  so `batch_size == 1` never needs a `.eval()` toggle hack.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _make_norm(num_channels: int, norm_type: str = "group") -> nn.Module:
    nt = norm_type.lower()
    if nt == "batch":
        return nn.BatchNorm1d(num_channels)
    if nt == "layer":
        # GroupNorm with 1 group is equivalent to Channel LayerNorm for Conv1d (B, C, L)
        return nn.GroupNorm(1, num_channels)
    # Default: GroupNorm with up to 8 groups (dividing num_channels evenly)
    groups = 8
    while groups > 1 and num_channels % groups != 0:
        groups //= 2
    return nn.GroupNorm(groups, num_channels)


class ECGEncoder(nn.Module):
    """
    1D-CNN Encoder for 10-second ECG signals (100Hz -> 1000 samples).
    Legacy default (`in_channels=1, norm_type="batch"`) preserves state_dict
    compatibility with `models/artifacts/fusion_model.pt`.
    """
    def __init__(self, in_channels: int = 1, embed_dim: int = 32, norm_type: str = "batch"):
        super().__init__()
        self.in_channels = in_channels
        self.norm_type = norm_type.lower()
        self.conv_net = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=7, stride=2, padding=3),
            _make_norm(16, norm_type),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            _make_norm(32, norm_type),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2),
            _make_norm(64, norm_type),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(
            nn.Linear(64, embed_dim),
            nn.ReLU(),
        )

    def _adapt_channels(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch, 1, L)
        c = x.size(1)
        if c == self.in_channels:
            return x
        if c == 1 and self.in_channels > 1:
            # 1-lead fallback when encoder expects 12-lead input: place Lead I in ch 0, zero-pad rest
            padded = torch.zeros(
                (x.size(0), self.in_channels, x.size(2)),
                dtype=x.dtype,
                device=x.device,
            )
            padded[:, 0:1, :] = x
            return padded
        if c > self.in_channels:
            return x[:, : self.in_channels, :]
        # General partial-lead padding (e.g., 3-lead or 6-lead input into 12-lead encoder)
        padded = torch.zeros(
            (x.size(0), self.in_channels, x.size(2)),
            dtype=x.dtype,
            device=x.device,
        )
        padded[:, :c, :] = x
        return padded

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._adapt_channels(x)

        # Legacy BatchNorm1d safeguard; GroupNorm/LayerNorm never need this toggle.
        if self.norm_type == "batch" and self.training and x.size(0) == 1:
            self.eval()
            features = self.conv_net(x).squeeze(-1)
            out = self.fc(features)
            self.train()
            return out

        features = self.conv_net(x).squeeze(-1)
        return self.fc(features)


class ECGEncoderV2(ECGEncoder):
    """
    Research-grade 12-lead ECG Encoder (default `(batch, 12, 1000)` with 1-lead fallback).
    Uses GroupNorm (or LayerNorm) instead of BatchNorm1d — completely batch-size independent,
    deterministic at `batch_size == 1`, and safe for Integrated Gradients & MC-Dropout.
    """
    def __init__(self, in_channels: int = 12, embed_dim: int = 32, norm_type: str = "group", dropout: float = 0.2):
        if norm_type.lower() == "batch":
            raise ValueError("ECGEncoderV2 prohibits BatchNorm1d; use 'group' or 'layer'.")
        super().__init__(in_channels=in_channels, embed_dim=embed_dim, norm_type=norm_type)
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(64, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
        )

