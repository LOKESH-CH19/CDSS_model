"""
Patient Modality Encoder.
Encodes normalized tabular patient vitals & demographics into 32-dim embedding.
Uses LayerNorm instead of BatchNorm1d for stability on small tabular datasets
and consistent behavior at batch_size == 1.
"""
import torch
import torch.nn as nn


class PatientEncoder(nn.Module):
    """
    MLP Encoder for structured tabular patient data.
    Input shape: (batch_size, input_dim) -> Output shape: (batch_size, embed_dim)
    """
    def __init__(self, input_dim: int = 20, embed_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
