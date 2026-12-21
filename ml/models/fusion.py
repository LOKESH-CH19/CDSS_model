"""
Adaptive Multimodal Fusion Engine.
Core Research Contribution of the Framework.
Combines available modality embeddings using an availability mask and attention weighting:
F = sum(a_m * w_m * E_m) / sum(a_m * w_m)
"""
from typing import List, Tuple
import torch
import torch.nn as nn


class AdaptiveFusion(nn.Module):
    """
    Adaptive Fusion Module with availability masking and attention weighting.
    Allows dynamic inference across any non-empty subset of {patient, blood, ecg}.
    """
    def __init__(self, embed_dim: int = 32):
        super().__init__()
        self.embed_dim = embed_dim
        # Attention scoring network: maps 32-dim embedding to scalar relevance score
        self.attention = nn.Sequential(
            nn.Linear(embed_dim, 16),
            nn.Tanh(),
            nn.Linear(16, 1)
        )

    def forward(
        self, 
        embeddings: List[torch.Tensor], 
        mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            embeddings: list of 3 tensors [patient, blood, ecg], each shape (batch_size, embed_dim)
            mask: (batch_size, 3) float tensor of 0.0 or 1.0 availability flags
        Returns:
            fused: (batch_size, embed_dim) combined representation
            weights: (batch_size, 3) normalized modality attention weights used
        """
        # Stack embeddings: shape (batch_size, 3, embed_dim)
        stacked = torch.stack(embeddings, dim=1)
        
        # Compute raw attention scores for each modality: shape (batch_size, 3)
        raw_scores = self.attention(stacked).squeeze(-1)
        
        # Apply softmax over modalities
        soft_weights = torch.softmax(raw_scores, dim=1)
        
        # Mask out unavailable modalities: (batch_size, 3)
        masked_weights = soft_weights * mask
        
        # Re-normalize so sum of weights across available modalities equals 1.0
        weight_sum = masked_weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
        norm_weights = masked_weights / weight_sum
        
        # Weighted combination: sum over modality dimension (dim=1)
        fused = (stacked * norm_weights.unsqueeze(-1)).sum(dim=1)
        
        return fused, norm_weights
