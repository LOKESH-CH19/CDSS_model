"""
Model Information and Health Check Router.
Supplies model version, architecture parameters, and evaluation matrix to the dashboard.
"""
import json
from pathlib import Path
from fastapi import APIRouter
from backend.app.core.config import settings

router = APIRouter(tags=["Model Metadata & System"])
METADATA_DIR = Path(settings.MODELS_DIR) / "metadata"
RESEARCH_DIR = Path(settings.MODELS_DIR) / "research"


@router.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": settings.PROJECT_NAME,
        "environment": settings.ENV,
    }


@router.get("/model/info")
async def get_model_info():
    fusion_meta = {}
    eval_matrix = []
    baseline_meta = {}

    fusion_path = METADATA_DIR / "fusion_metrics.json"
    if fusion_path.exists():
        fusion_meta = json.loads(fusion_path.read_text(encoding="utf-8"))

    matrix_path = METADATA_DIR / "evaluation_matrix.json"
    if matrix_path.exists():
        eval_matrix = json.loads(matrix_path.read_text(encoding="utf-8"))

    baseline_path = METADATA_DIR / "uci-baseline.json"
    if baseline_path.exists():
        baseline_meta = json.loads(baseline_path.read_text(encoding="utf-8"))

    ablation_results = []
    ablation_path = METADATA_DIR / "ablation_results.json"
    if ablation_path.exists():
        ablation_results = json.loads(ablation_path.read_text(encoding="utf-8"))

    cv_evaluation = None
    cv_path = METADATA_DIR / "cv_evaluation.json"
    if cv_path.exists():
        cv_evaluation = json.loads(cv_path.read_text(encoding="utf-8"))

    # Optional additive real-cohort research benchmarks (zero impact on legacy artifacts)
    real_cohort_benchmarks = {}
    uci_mc_path = RESEARCH_DIR / "uci_multicohort_results.json"
    if uci_mc_path.exists():
        real_cohort_benchmarks["uci_multicohort"] = json.loads(uci_mc_path.read_text(encoding="utf-8"))
    ptbxl_path = RESEARCH_DIR / "ptbxl" / "ptbxl_2modality_results.json"
    if ptbxl_path.exists():
        real_cohort_benchmarks["ptbxl_2modality"] = json.loads(ptbxl_path.read_text(encoding="utf-8"))
    ptbxl_ld_path = RESEARCH_DIR / "ptbxl" / "ptbxl_2modality_lead_dropout_results.json"
    if ptbxl_ld_path.exists():
        real_cohort_benchmarks["ptbxl_lead_dropout"] = json.loads(ptbxl_ld_path.read_text(encoding="utf-8"))
    ptbxl_full_path = RESEARCH_DIR / "ptbxl_full" / "ptbxl_full_results.json"
    if ptbxl_full_path.exists():
        real_cohort_benchmarks["ptbxl_full"] = json.loads(ptbxl_full_path.read_text(encoding="utf-8"))

    return {
        "model_name": fusion_meta.get("model_name", "Adaptive Multimodal CDSS"),
        "version": fusion_meta.get("version", "fusion-v1.0"),
        "data_mode": fusion_meta.get("data_mode", "synthetic_paired_demo"),
        "architecture": {
            "patient_encoder": "MLP (20 -> 64 -> 32, LayerNorm)",
            "blood_encoder": "MLP (7 -> 32 -> 32, LayerNorm)",
            "ecg_encoder": "1D-CNN (1 -> 16 -> 32 -> 64 -> 32)",
            "fusion": "Masked Attention Normalized Sum F = sum(a_m * w_m * E_m) / sum(a_m * w_m)",
            "risk_head": "Classifier (32 -> 16 -> 1)",
            "calibration": "Per-Mask Post-hoc Temperature Scaling (Guo et al. 2017)",
        },
        "learned_temperature": fusion_meta.get("temperature", 1.0),
        "per_mask_temperatures": fusion_meta.get("per_mask_temperatures", {}),
        "per_mask_thresholds": fusion_meta.get("per_mask_thresholds", {}),
        "validation_ece": fusion_meta.get("validation_ece", 0.0),
        "baseline_metrics": baseline_meta,
        "evaluation_matrix": eval_matrix,
        "cv_evaluation": cv_evaluation,
        "ablation_results": ablation_results,
        "real_cohort_benchmarks": real_cohort_benchmarks,
        "disclaimer": "Educational research prototype. Not approved for clinical diagnostics.",
    }
