"""
Risk Prediction Head and End-to-End Multimodal CDSS Model.
Takes the 32-dim fused embedding and outputs cardiovascular risk logit and probability.
"""
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn

from ml.models.patient_encoder import PatientEncoder
from ml.models.blood_encoder import BloodEncoder
from ml.models.ecg_encoder import ECGEncoder, ECGEncoderV2
from ml.models.fusion import AdaptiveFusion, build_fusion_module


class RiskHead(nn.Module):
    """Classification head for cardiovascular risk endpoint."""
    def __init__(self, embed_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 1)
        )

    def forward(self, fused_embedding: torch.Tensor) -> torch.Tensor:
        return self.net(fused_embedding)


class MultimodalCDSSModel(nn.Module):
    """
    Complete End-to-End Multimodal CDSS Model.
    Integrates all three encoders, adaptive masked attention fusion, and risk head.
    """
    def __init__(self, patient_dim: int = 20, blood_dim: int = 7, embed_dim: int = 32):
        super().__init__()
        self.patient_dim = patient_dim
        self.blood_dim = blood_dim
        self.embed_dim = embed_dim
        
        self.patient_encoder = PatientEncoder(input_dim=patient_dim, embed_dim=embed_dim)
        self.blood_encoder = BloodEncoder(input_dim=blood_dim, embed_dim=embed_dim)
        self.ecg_encoder = ECGEncoder(in_channels=1, embed_dim=embed_dim)
        self.fusion = AdaptiveFusion(embed_dim=embed_dim)
        self.risk_head = RiskHead(embed_dim=embed_dim)

    def encode_modalities(
        self,
        patient_x: torch.Tensor,
        blood_x: torch.Tensor,
        ecg_x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute modality embeddings once so multiple masks can reuse them."""
        return (
            self.patient_encoder(patient_x),
            self.blood_encoder(blood_x),
            self.ecg_encoder(ecg_x),
        )

    def fuse_from_embeddings(
        self,
        e_pat: torch.Tensor,
        e_bld: torch.Tensor,
        e_ecg: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply availability mask, adaptive attention fusion, and risk head."""
        p_mask = mask[:, 0].unsqueeze(-1)
        b_mask = mask[:, 1].unsqueeze(-1)
        e_mask = mask[:, 2].unsqueeze(-1)

        fused_emb, weights = self.fusion(
            [e_pat * p_mask, e_bld * b_mask, e_ecg * e_mask],
            mask,
        )
        logits = self.risk_head(fused_emb)
        return logits, fused_emb, weights

    def forward(
        self,
        patient_x: torch.Tensor,
        blood_x: torch.Tensor,
        ecg_x: torch.Tensor,
        mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with modality masking.
        Args:
            patient_x: (batch, patient_dim)
            blood_x: (batch, blood_dim)
            ecg_x: (batch, 1, 1000) or (batch, 1000)
            mask: (batch, 3) float tensor [p_avail, b_avail, e_avail]
        Returns:
            logits: (batch, 1) raw risk logits
            fused_emb: (batch, embed_dim) fused representation
            weights: (batch, 3) modality attention weights
        """
        e_pat, e_bld, e_ecg = self.encode_modalities(patient_x, blood_x, ecg_x)
        return self.fuse_from_embeddings(e_pat, e_bld, e_ecg, mask)


class EnsembleRiskHead(nn.Module):
    """
    Lightweight Deep Ensemble of `n_heads` classification heads with dropout.
    Enables epistemic uncertainty estimation via inter-head variance and optional
    MC-Dropout sampling without running the heavy encoders multiple times.
    """
    def __init__(self, embed_dim: int = 32, hidden_dim: int = 16, n_heads: int = 5, dropout: float = 0.25):
        super().__init__()
        self.n_heads = n_heads
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(embed_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
            for _ in range(n_heads)
        ])

    def forward_all(self, fused_embedding: torch.Tensor) -> torch.Tensor:
        """Return logits from all heads: shape (n_heads, batch_size, 1)."""
        return torch.stack([h(fused_embedding) for h in self.heads], dim=0)

    def forward(self, fused_embedding: torch.Tensor) -> torch.Tensor:
        """Return mean logit across heads: shape (batch_size, 1)."""
        return self.forward_all(fused_embedding).mean(dim=0)


class MultimodalCDSSModelV2(nn.Module):
    """
    Upgraded Research Architecture (Path B):
    - `ECGEncoderV2`: 12-lead `(batch, 12, 1000)` with 1-lead fallback & GroupNorm/LayerNorm
      (zero BatchNorm `.eval()` toggle hack at `batch_size == 1`).
    - Pluggable fusion: `'adaptive'`, `'uniform'`, `'concat'`, `'quality_gated'`.
    - `EnsembleRiskHead`: 5 lightweight ensemble heads for calibrated epistemic uncertainty.
    """
    def __init__(
        self,
        patient_dim: int = 20,
        blood_dim: int = 7,
        embed_dim: int = 32,
        ecg_in_channels: int = 12,
        ecg_norm: str = "group",
        fusion_type: str = "adaptive",
        n_heads: int = 5,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.patient_dim = patient_dim
        self.blood_dim = blood_dim
        self.embed_dim = embed_dim
        self.ecg_in_channels = ecg_in_channels
        self.fusion_type = fusion_type
        self.n_heads = n_heads

        self.patient_encoder = PatientEncoder(input_dim=patient_dim, embed_dim=embed_dim)
        self.blood_encoder = BloodEncoder(input_dim=blood_dim, embed_dim=embed_dim)
        self.ecg_encoder = ECGEncoderV2(
            in_channels=ecg_in_channels,
            embed_dim=embed_dim,
            norm_type=ecg_norm,
            dropout=dropout,
        )
        self.fusion = build_fusion_module(fusion_type=fusion_type, embed_dim=embed_dim, n_modalities=3)
        self.risk_head = EnsembleRiskHead(embed_dim=embed_dim, n_heads=n_heads, dropout=dropout)

    def encode_modalities(
        self,
        patient_x: torch.Tensor,
        blood_x: torch.Tensor,
        ecg_x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.patient_encoder(patient_x),
            self.blood_encoder(blood_x),
            self.ecg_encoder(ecg_x),
        )

    def fuse_from_embeddings(
        self,
        e_pat: torch.Tensor,
        e_bld: torch.Tensor,
        e_ecg: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_mask = mask[:, 0].unsqueeze(-1)
        b_mask = mask[:, 1].unsqueeze(-1)
        e_mask = mask[:, 2].unsqueeze(-1)
        fused_emb, weights = self.fusion(
            [e_pat * p_mask, e_bld * b_mask, e_ecg * e_mask],
            mask,
        )
        logits = self.risk_head(fused_emb)
        return logits, fused_emb, weights

    def forward(
        self,
        patient_x: torch.Tensor,
        blood_x: torch.Tensor,
        ecg_x: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e_pat, e_bld, e_ecg = self.encode_modalities(patient_x, blood_x, ecg_x)
        return self.fuse_from_embeddings(e_pat, e_bld, e_ecg, mask)

    def forward_ensemble_logits(
        self,
        patient_x: torch.Tensor,
        blood_x: torch.Tensor,
        ecg_x: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (head_logits [n_heads, B, 1], weights [B, 3])."""
        e_pat, e_bld, e_ecg = self.encode_modalities(patient_x, blood_x, ecg_x)
        p_mask = mask[:, 0].unsqueeze(-1)
        b_mask = mask[:, 1].unsqueeze(-1)
        e_mask = mask[:, 2].unsqueeze(-1)
        fused_emb, weights = self.fusion(
            [e_pat * p_mask, e_bld * b_mask, e_ecg * e_mask],
            mask,
        )
        head_logits = self.risk_head.forward_all(fused_emb)
        return head_logits, weights

    def predict_with_uncertainty(
        self,
        patient_x: torch.Tensor,
        blood_x: torch.Tensor,
        ecg_x: torch.Tensor,
        mask: torch.Tensor,
        temperature: float = 1.0,
        mc_samples: int = 10,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute calibrated predictive probability + genuine epistemic uncertainty
        combining the 5-head Deep Ensemble and MC-Dropout across `mc_samples` passes.
        Restores original training/eval mode before returning.
        """
        was_training = self.training
        t_val = max(0.1, min(10.0, float(temperature)))
        # Keep norm layers deterministic (GroupNorm/LayerNorm are already batch-independent)
        # and enable only Dropout modules for MC-Dropout sampling.
        self.eval()
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout1d)):
                m.train()

        prob_samples = []
        weight_samples = []
        with torch.no_grad():
            for _ in range(max(1, int(mc_samples))):
                head_logits, weights = self.forward_ensemble_logits(patient_x, blood_x, ecg_x, mask)
                head_probs = torch.sigmoid(head_logits / t_val).squeeze(-1)  # (n_heads, B)
                prob_samples.append(head_probs)
                weight_samples.append(weights)

        if was_training:
            self.train()
        else:
            self.eval()

        # Shape: (mc_samples * n_heads, B)
        all_probs = torch.cat(prob_samples, dim=0)
        mean_prob = all_probs.mean(dim=0)
        std_prob = all_probs.std(dim=0, unbiased=False)
        var_prob = all_probs.var(dim=0, unbiased=False)

        # Head-only deterministic ensemble variance (without MC dropout)
        with torch.no_grad():
            det_logits, det_weights = self.forward_ensemble_logits(patient_x, blood_x, ecg_x, mask)
            det_probs = torch.sigmoid(det_logits / t_val).squeeze(-1)
            ensemble_var = det_probs.var(dim=0, unbiased=False)
            det_mean_prob = det_probs.mean(dim=0)

        # Mutual information (epistemic uncertainty): H[E[p]] - E[H[p]]
        eps = 1e-6
        p_clip = all_probs.clamp(eps, 1.0 - eps)
        mean_clip = mean_prob.clamp(eps, 1.0 - eps)
        total_entropy = -(mean_clip * torch.log2(mean_clip) + (1.0 - mean_clip) * torch.log2(1.0 - mean_clip))
        exp_entropy = -(p_clip * torch.log2(p_clip) + (1.0 - p_clip) * torch.log2(1.0 - p_clip)).mean(dim=0)
        epistemic_mi = (total_entropy - exp_entropy).clamp(min=0.0)

        return {
            "mean_prob": mean_prob,
            "det_mean_prob": det_mean_prob,
            "std_prob": std_prob,
            "total_variance": var_prob,
            "ensemble_variance": ensemble_var,
            "predictive_entropy": total_entropy,
            "epistemic_mutual_info": epistemic_mi,
            "weights": torch.stack(weight_samples, dim=0).mean(dim=0),
            "det_weights": det_weights,
        }

