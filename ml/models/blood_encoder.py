"""
Blood Modality Encoder.
Encodes 7 blood analytes into 32-dim embedding.
Uses LayerNorm instead of BatchNorm1d for stability on small datasets
and consistent single-sample inference.
"""
import torch
import torch.nn as nn


class BloodEncoder(nn.Module):
    """
    MLP Encoder for 7-analyte blood panel.
    Input shape: (batch_size, 7) -> Output shape: (batch_size, embed_dim)
    """
    def __init__(self, input_dim: int = 7, embed_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(32, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
