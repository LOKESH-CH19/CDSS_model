"""
Unit tests for Path A + Path B Research Upgrades:
- ECGEncoderV2 (12-lead, 1-lead fallback, GroupNorm/LayerNorm batch_size==1 safe)
- 4-way fusion modules (adaptive, quality_gated, uniform, concat)
- MultimodalCDSSModelV2 (5-head Deep Ensemble + MC-Dropout uncertainty)
- Pure-PyTorch IntegratedGradientsExplainer (direct neural attribution + completeness)
- NestedCalibrator, find_stable_threshold, SplitConformalClassifier, evaluate_subgroups
- Real cohort loaders (UCI 4-cohort 920 real patients + MIMIC-IV mock join)
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import pytest
import torch

from ml.calibration.uncertainty import (
    NestedCalibrator,
    SplitConformalClassifier,
    evaluate_subgroups,
    find_stable_threshold,
)
from ml.explainability import IntegratedGradientsExplainer
from ml.models.ecg_encoder import ECGEncoder, ECGEncoderV2
from ml.models.fusion import build_fusion_module
from ml.models.risk_head import MultimodalCDSSModel, MultimodalCDSSModelV2
from ml.pipelines.real_cohort_loader import (
    UCI_MULTICOHORT_PATH,
    build_tabular_splits_no_leak,
    get_cross_hospital_splits,
    load_mimic_iv_cohort,
    load_uci_multicohort,
)


def test_ecg_encoder_v2_12lead_and_1lead_fallback_bs1_train():
    enc = ECGEncoderV2(in_channels=12, embed_dim=32, norm_type="group")
    enc.train()
    # Batch size == 1 in TRAIN mode must work natively without BatchNorm crash or .eval() toggle
    x12 = torch.randn(1, 12, 1000)
    out12 = enc(x12)
    assert out12.shape == (1, 32)
    assert enc.training is True

    # 1-lead fallback (B, 1, 1000) and (B, 1000)
    out1 = enc(torch.randn(1, 1, 1000))
    out2d = enc(torch.randn(2, 1000))
    assert out1.shape == (1, 32)
    assert out2d.shape == (2, 32)
    assert not torch.isnan(out12).any()

    # LayerNorm option also works
    enc_ln = ECGEncoderV2(in_channels=12, embed_dim=16, norm_type="layer")
    assert enc_ln(torch.randn(1, 12, 1000)).shape == (1, 16)


def test_legacy_fusion_model_weights_still_load():
    weights_path = REPO_ROOT / "models" / "artifacts" / "fusion_model.pt"
    if not weights_path.exists():
        pytest.skip("Legacy fusion_model.pt not present")
    legacy = MultimodalCDSSModel(patient_dim=20, blood_dim=7, embed_dim=32)
    legacy.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    legacy.eval()
    assert isinstance(legacy.ecg_encoder, ECGEncoder)


@pytest.mark.parametrize("fusion_type", ["adaptive", "quality_gated", "uniform", "concat"])
def test_fusion_variants_masking_and_shapes(fusion_type):
    fusion = build_fusion_module(fusion_type=fusion_type, embed_dim=16, n_modalities=3)
    p = torch.randn(3, 16)
    b = torch.randn(3, 16)
    e = torch.randn(3, 16)
    mask = torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    fused, w = fusion([p, b, e], mask)
    assert fused.shape == (3, 16)
    assert w.shape == (3, 3)
    assert not torch.isnan(fused).any()
    assert w[0, 1].item() == pytest.approx(0.0, abs=1e-6)
    assert w[0, 2].item() == pytest.approx(0.0, abs=1e-6)
    assert w.sum(dim=1).tolist() == pytest.approx([1.0, 1.0, 1.0], abs=1e-4)

    # Zero mask safety
    z_out, z_w = fusion([torch.zeros(1, 16)] * 3, torch.zeros(1, 3))
    assert not torch.isnan(z_out).any()
    assert not torch.isnan(z_w).any()


def test_model_v2_ensemble_uncertainty():
    model = MultimodalCDSSModelV2(patient_dim=12, blood_dim=7, embed_dim=16, n_heads=5)
    model.eval()
    p = torch.randn(4, 12)
    b = torch.randn(4, 7)
    e = torch.randn(4, 12, 1000)
    m = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    res = model.predict_with_uncertainty(p, b, e, m, temperature=1.0, mc_samples=6)
    assert res["mean_prob"].shape == (4,)
    assert (res["mean_prob"] >= 0.0).all() and (res["mean_prob"] <= 1.0).all()
    assert (res["std_prob"] >= 0.0).all()
    assert (res["epistemic_mutual_info"] >= 0.0).all()
    assert model.training is False


def test_integrated_gradients_direct_neural_explainability():
    model = MultimodalCDSSModelV2(patient_dim=10, blood_dim=7, embed_dim=16, n_heads=3)
    ig = IntegratedGradientsExplainer(model, n_steps=32)
    p = torch.randn(1, 10)
    b = torch.randn(1, 7)
    e = torch.zeros(1, 12, 1000)
    m = torch.tensor([[1.0, 1.0, 0.0]])

    out_p = ig.explain_modality(p, b, e, m, [f"f{i}" for i in range(10)], target="patient", top_k=5)
    assert len(out_p["top_features"]) == 5
    assert out_p["completeness_delta"] < 0.15

    out_b = ig.explain_modality(p, b, e, m, [f"b{i}" for i in range(7)], target="blood", top_k=4)
    assert len(out_b["top_features"]) == 4
    assert out_b["completeness_delta"] < 0.15


def test_uncertainty_calibration_conformal_and_fairness():
    rng = np.random.RandomState(7)
    y = rng.randint(0, 2, size=200)
    logits = (y * 2.0 - 1.0) + rng.normal(0, 0.8, size=200)

    for method in ("temperature", "isotonic", "platt"):
        cal = NestedCalibrator(method=method).fit(logits[:100], y[:100])
        probs = cal.predict_proba(logits[100:])
        assert probs.shape == (100,)
        assert np.all((probs > 0.0) & (probs < 1.0))

    probs_all = 1.0 / (1.0 + np.exp(-logits))
    thr = find_stable_threshold(probs_all[:100], y[:100], n_bootstrap=50)
    assert 0.30 <= thr <= 0.70

    scc = SplitConformalClassifier(alpha=0.10).fit(probs_all[:100], y[:100])
    sets, labels = scc.predict_sets(probs_all[100:])
    assert len(sets) == 100
    assert set(labels).issubset({"Low", "Uncertain", "High"})
    cres = scc.evaluate(probs_all[100:], y[100:])
    assert 0.0 <= cres.empirical_coverage <= 1.0

    sex = rng.randint(0, 2, size=100)
    age = rng.randint(35, 80, size=100)
    coh = rng.choice(["cleveland", "hungarian"], size=100)
    fair = evaluate_subgroups(y[100:], probs_all[100:], thr, sex, age, cohort=coh)
    assert "Female" in fair["by_sex"] and "Male" in fair["by_sex"]
    assert "<50" in fair["by_age"] and "50-64" in fair["by_age"] and ">=65" in fair["by_age"]
    assert "cleveland" in fair["by_cohort"]


def test_uci_multicohort_loader_and_splits():
    if not UCI_MULTICOHORT_PATH.exists():
        pytest.skip("uci_heart_multicohort.csv not downloaded")
    bundle = load_uci_multicohort()
    assert len(bundle) == 920
    assert set(np.unique(bundle.cohorts)) == {"cleveland", "hungarian", "switzerland", "va"}
    # Honest mask: no fake blood/ECG
    assert (bundle.availability_mask[:, 0] == 1.0).all()
    assert (bundle.availability_mask[:, 1] == 0.0).all()
    assert (bundle.availability_mask[:, 2] == 0.0).all()
    assert bundle.ecg_signals is None

    tr_idx, te_idx = get_cross_hospital_splits(bundle.cohorts, ["cleveland", "hungarian"], ["switzerland", "va"])
    assert len(tr_idx) == 597 and len(te_idx) == 323

    X_tr, X_va, X_te, names, _ = build_tabular_splits_no_leak(
        bundle.raw_df, tr_idx[:450], tr_idx[450:], te_idx, add_missing_indicators=True
    )
    assert not np.isnan(X_tr).any() and not np.isnan(X_te).any()
    assert any(n.endswith("_missing") for n in names)


def test_mimic_iv_loader_mock_natural_missingness(tmp_path: Path):
    # Minimal mock MIMIC-IV tables verifying subject_id/hadm_id join & natural mask [1, a_B, 0]
    pd.DataFrame({
        "subject_id": [1, 2, 3],
        "gender": ["M", "F", "M"],
        "anchor_age": [62, 54, 71],
    }).to_csv(tmp_path / "patients.csv", index=False)

    pd.DataFrame({
        "subject_id": [1, 2, 3],
        "hadm_id": [101, 102, 103],
        "admittime": ["2024-01-01 08:00:00"] * 3,
        "dischtime": ["2024-01-03 12:00:00"] * 3,
    }).to_csv(tmp_path / "admissions.csv", index=False)

    pd.DataFrame({
        "subject_id": [1, 2],
        "hadm_id": [101, 102],
        "icd_code": ["I214", "J189"],
    }).to_csv(tmp_path / "diagnoses_icd.csv", index=False)

    # Only patient 1 & 3 have lab panels; patient 2 genuinely lacks labs -> a_B == 0
    pd.DataFrame({
        "hadm_id": [101, 101, 103],
        "itemid": [50905, 50931, 50904],
        "valuenum": [155.0, 128.0, 42.0],
    }).to_csv(tmp_path / "labevents.csv", index=False)

    bundle = load_mimic_iv_cohort(tmp_path)
    assert len(bundle) == 3
    assert bundle.labels.tolist() == [1, 0, 0]
    assert bundle.availability_mask[:, 0].tolist() == [1.0, 1.0, 1.0]
    assert bundle.availability_mask[:, 1].tolist() == [1.0, 0.0, 1.0]
    assert bundle.availability_mask[:, 2].tolist() == [0.0, 0.0, 0.0]
