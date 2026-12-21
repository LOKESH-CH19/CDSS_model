"""
Rule-Based Clinical Recommendation Engine.
Deterministic, guideline-grounded decision support rules independent of ML parameters.
Translates model risk category, specific biomarker abnormalities, and missing modalities
into transparent, actionable clinical guidance.
"""
from typing import Any, Dict, List, Set, Union


def bucket_risk(probability: float) -> str:
    """
    Project-defined demonstration thresholding for decision-support display.
    Clearly documented as educational prototype stratification:
    - < 0.33: Low
    - 0.33 to 0.66: Moderate
    - >= 0.66: High
    """
    if probability < 0.33:
        return "Low"
    elif probability < 0.66:
        return "Moderate"
    else:
        return "High"


def generate_recommendations(
    risk_level: str,
    factors: Dict[str, Any],
    modalities_used: Union[Set[str], List[str]]
) -> List[str]:
    """
    Generate evidence-based clinical suggestions based on patient state.
    """
    mods = set(modalities_used)
    recs: List[str] = []
    
    # 1. Lipid abnormalities
    ldl = factors.get("ldl")
    if ldl is not None:
        val = ldl.get("value") if isinstance(ldl, dict) else ldl
        if val is not None and float(val) > 130.0:
            recs.append(f"Lipid management review recommended (LDL elevated at {val} mg/dL).")
            
    tg = factors.get("triglycerides")
    if tg is not None:
        val = tg.get("value") if isinstance(tg, dict) else tg
        if val is not None and float(val) > 200.0:
            recs.append(f"Triglyceride reduction strategies advised (Triglycerides elevated at {val} mg/dL).")

    # 2. Blood pressure abnormalities
    sbp = factors.get("trestbps") or factors.get("systolic_bp")
    if sbp is not None:
        val = float(sbp.get("value") if isinstance(sbp, dict) else sbp)
        if val >= 140.0:
            recs.append(f"Blood pressure monitoring / clinical antihypertensive review advised (Systolic BP: {val} mmHg).")
        elif val >= 130.0:
            recs.append(f"Stage 1 hypertension threshold observed (Systolic BP: {val} mmHg); lifestyle interventions advised.")

    # 3. Glycemic / Metabolic abnormalities
    glucose = factors.get("glucose") or factors.get("fbs")
    if glucose is not None:
        val = glucose.get("value") if isinstance(glucose, dict) else glucose
        if val is not None and float(val) > 125.0:
            recs.append(f"Fasting hyperglycemia noted ({val} mg/dL); evaluate for diabetes / metabolic syndrome.")

    hba1c = factors.get("hba1c")
    if hba1c is not None:
        val = hba1c.get("value") if isinstance(hba1c, dict) else hba1c
        if val is not None and float(val) >= 6.5:
            recs.append(f"Elevated HbA1c ({val}%); prioritize glycemic control management.")

    # 4. Inflammation marker
    crp = factors.get("crp")
    if crp is not None:
        val = crp.get("value") if isinstance(crp, dict) else crp
        if val is not None and float(val) > 3.0:
            recs.append(f"High-sensitivity CRP elevated ({val} mg/L), indicating elevated vascular inflammation.")

    # 5. Core risk category recommendations
    if risk_level == "High":
        recs.append("Cardiology referral recommended for comprehensive diagnostic workup and risk mitigation.")
    elif risk_level == "Moderate":
        recs.append("Schedule follow-up cardiovascular risk review within 3 months; reinforce diet and exercise counseling.")
    else:
        if not recs:
            recs.append("Patient demonstrates low risk profile; continue standard periodic preventive screening.")

    # 6. Adaptive Missing-Modality Guidance
    if "ecg" not in mods:
        recs.append("ECG not available — ordering a 12-lead ECG may resolve morphological uncertainties and increase confidence.")
        
    if "blood" not in mods:
        recs.append("Blood report not available — ordering fasting lipid panel & glucose will substantially improve multimodal precision.")

    return recs
