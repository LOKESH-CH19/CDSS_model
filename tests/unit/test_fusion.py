"""
Unit tests for Adaptive Multimodal Fusion Module.
Verifies availability masking, attention normalization, and edge cases.
"""
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import pytest
from ml.models.fusion import AdaptiveFusion


def test_single_modality_matches_shape():
    """Verify single modality produces (batch, embed_dim) without NaNs."""
    fusion = AdaptiveFusion(embed_dim=4)
    patient = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    blood = torch.zeros(1, 4)
    ecg = torch.zeros(1, 4)
    mask = torch.tensor([[1.0, 0.0, 0.0]])
    
    out, weights = fusion([patient, blood, ecg], mask)
    assert out.shape == (1, 4)
    assert not torch.isnan(out).any()
    assert weights[0, 0].item() == pytest.approx(1.0, abs=1e-5)
    assert weights[0, 1].item() == 0.0
    assert weights[0, 2].item() == 0.0


def test_missing_modality_zero_contribution():
    """Verify that absent modality does not influence the fused embedding."""
    fusion = AdaptiveFusion(embed_dim=4)
    patient = torch.tensor([[1.0, 0.5, -0.5, 2.0]])
    blood1 = torch.tensor([[99.0, 99.0, 99.0, 99.0]])
    blood2 = torch.tensor([[-99.0, -99.0, -99.0, -99.0]])
    ecg = torch.zeros(1, 4)
    
    mask = torch.tensor([[1.0, 0.0, 0.0]])
    out1, _ = fusion([patient, blood1, ecg], mask)
    out2, _ = fusion([patient, blood2, ecg], mask)
    
    # Blood was masked out, so out1 and out2 must be identical despite wildly different blood embeddings
    assert torch.allclose(out1, out2, atol=1e-6)


def test_weights_sum_to_one():
    """Verify that normalized attention weights always sum to 1 across available modalities."""
    fusion = AdaptiveFusion(embed_dim=16)
    p = torch.randn(2, 16)
    b = torch.randn(2, 16)
    e = torch.randn(2, 16)
    
    # Test batch with mixed masks: sample 0 has [1,1,0], sample 1 has [1,1,1]
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    _, weights = fusion([p, b, e], mask)
    
    assert weights.shape == (2, 3)
    assert weights[0, 2].item() == 0.0
    assert weights[0].sum().item() == pytest.approx(1.0, abs=1e-4)
    assert weights[1].sum().item() == pytest.approx(1.0, abs=1e-4)


def test_all_zero_mask_does_not_crash():
    """Edge case: zero modalities available should not divide by zero or crash."""
    fusion = AdaptiveFusion(embed_dim=4)
    zeros = torch.zeros(1, 4)
    mask = torch.tensor([[0.0, 0.0, 0.0]])
    
    out, weights = fusion([zeros, zeros, zeros], mask)
    assert not torch.isnan(out).any()
