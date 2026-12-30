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


class UniformAverageFusion(nn.Module):
    """Parameter-free masked uniform averaging baseline: F = sum(a_m * E_m) / sum(a_m)."""
    def __init__(self, embed_dim: int = 32):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(
        self,
        embeddings: List[torch.Tensor],
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        stacked = torch.stack(embeddings, dim=1)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1e-8)
        weights = mask / denom
        fused = (stacked * weights.unsqueeze(-1)).sum(dim=1)
        return fused, weights


class ZeroFillConcatFusion(nn.Module):
    """Zero-filled concatenation baseline (no mask re-normalization), projected to embed_dim."""
    def __init__(self, embed_dim: int = 32, n_modalities: int = 3):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_modalities = n_modalities
        self.proj = nn.Sequential(
            nn.Linear(embed_dim * n_modalities, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
        )

    def forward(
        self,
        embeddings: List[torch.Tensor],
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        masked = [emb * mask[:, i].unsqueeze(-1) for i, emb in enumerate(embeddings)]
        fused = self.proj(torch.cat(masked, dim=-1))
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1e-8)
        weights = mask / denom
        return fused, weights


class QualityGatedEntropyFusion(nn.Module):
    """
    Quality-Gated / Entropy-Weighted Adaptive Fusion.
    Each modality produces a learned quality gate q_m in (0, 1) and an auxiliary
    predictive entropy proxy via a lightweight per-modality logit head:
      score_m = log(q_m + eps) + alpha * (1 - H(p_m))
    Weights are masked softmax over available modalities, favoring confident,
    high-quality modalities while smoothly handling arbitrary missingness.
    """
    def __init__(self, embed_dim: int = 32, n_modalities: int = 3):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_modalities = n_modalities
        self.quality_gate = nn.Sequential(
            nn.Linear(embed_dim, 16),
            nn.LayerNorm(16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )
        self.modality_heads = nn.ModuleList([nn.Linear(embed_dim, 1) for _ in range(n_modalities)])
        self.entropy_alpha = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        embeddings: List[torch.Tensor],
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        stacked = torch.stack(embeddings, dim=1)  # (B, M, D)
        q_logits = self.quality_gate(stacked).squeeze(-1)  # (B, M)

        # Compute per-modality binary predictive certainty: 1 - H(p_m) in [0, 1]
        certs = []
        for i, emb in enumerate(embeddings):
            p = torch.sigmoid(self.modality_heads[i](emb)).squeeze(-1).clamp(1e-5, 1.0 - 1e-5)
            h = -(p * torch.log2(p) + (1.0 - p) * torch.log2(1.0 - p))
            certs.append(1.0 - h)
        cert_mat = torch.stack(certs, dim=1)  # (B, M)

        combined_scores = q_logits + self.entropy_alpha.clamp(0.0, 5.0) * cert_mat
        # Mask out unavailable modalities prior to softmax for exact zero leakage
        neg_inf = torch.full_like(combined_scores, -1e9)
        masked_scores = torch.where(mask > 0.0, combined_scores, neg_inf)

        any_avail = (mask.sum(dim=1, keepdim=True) > 0.0).float()
        soft_w = torch.softmax(masked_scores, dim=1) * mask
        norm_w = soft_w / soft_w.sum(dim=1, keepdim=True).clamp(min=1e-8)
        norm_w = norm_w * any_avail

        fused = (stacked * norm_w.unsqueeze(-1)).sum(dim=1)
        return fused, norm_w


def build_fusion_module(fusion_type: str = "adaptive", embed_dim: int = 32, n_modalities: int = 3) -> nn.Module:
    ft = fusion_type.lower()
    if ft == "adaptive":
        return AdaptiveFusion(embed_dim=embed_dim)
    if ft == "uniform":
        return UniformAverageFusion(embed_dim=embed_dim)
    if ft in ("concat", "zero_fill_concat"):
        return ZeroFillConcatFusion(embed_dim=embed_dim, n_modalities=n_modalities)
    if ft in ("quality_gated", "entropy_gated"):
        return QualityGatedEntropyFusion(embed_dim=embed_dim, n_modalities=n_modalities)
    raise ValueError(f"Unknown fusion_type: {fusion_type}")

