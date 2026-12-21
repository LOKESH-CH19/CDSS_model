"""
Risk Prediction Head and End-to-End Multimodal CDSS Model.
Takes the 32-dim fused embedding and outputs cardiovascular risk logit and probability.
"""
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn

from ml.models.patient_encoder import PatientEncoder
from ml.models.blood_encoder import BloodEncoder
from ml.models.ecg_encoder import ECGEncoder
from ml.models.fusion import AdaptiveFusion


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
