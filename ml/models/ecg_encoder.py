"""
ECG Modality Encoder.
1D-CNN that extracts morphological features from 1000-sample ECG waveform into 32-dim embedding.
"""
import torch
import torch.nn as nn


class ECGEncoder(nn.Module):
    """
    1D-CNN Encoder for 10-second ECG signals (100Hz -> 1000 samples).
    Input shape: (batch_size, 1, 1000) or (batch_size, 1000)
    Output shape: (batch_size, embed_dim)
    """
    def __init__(self, in_channels: int = 1, embed_dim: int = 32):
        super().__init__()
        self.conv_net = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            
            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(
            nn.Linear(64, embed_dim),
            nn.ReLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch, 1, 1000)
            
        if self.training and x.size(0) == 1:
            self.eval()
            features = self.conv_net(x).squeeze(-1)
            out = self.fc(features)
            self.train()
            return out
            
        features = self.conv_net(x).squeeze(-1)
        return self.fc(features)
