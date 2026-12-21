"""
Generates synthetic clinical PDF blood reports and ECG CSV waveforms
strictly labeled as SYNTHETIC TEST FIXTURES for demonstration and testing.
"""
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from ml.pipelines.ecg_pipeline import generate_synthetic_ecg

SYNTH_DIR = Path(__file__).resolve().parent.parent / "datasets" / "synthetic"
SYNTH_DIR.mkdir(parents=True, exist_ok=True)


def create_synthetic_pdf(filename: str, patient_name: str, values: dict):
    """
    Creates a clean digital PDF with text streams readable by pdfplumber/pypdf.
    """
    out_path = SYNTH_DIR / filename
    
    # We can create a simple PDF with a raw PDF stream
    text_content = f"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Kids [3 0 R] /Count 1 >>
endobj
3 0 obj
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>
endobj
4 0 obj
<< /Length {800} >>
stream
BT
/F1 14 Tf
50 720 Td
(METROPOLITAN CLINICAL LABORATORY - SYNTHETIC TEST FIXTURE) Tj
/F1 11 Tf
0 -25 Td
(Patient Name: {patient_name}   MRN: 994821   Specimen: Serum Fasting) Tj
0 -20 Td
(--------------------------------------------------------------------------) Tj
0 -25 Td
(Test Description              Result       Unit       Reference Interval) Tj
0 -18 Td
(Total Cholesterol:            {values.get('total_cholesterol', 215.0):<6}       mg/dL      < 200.0 mg/dL) Tj
0 -18 Td
(LDL Cholesterol:              {values.get('ldl', 142.0):<6}       mg/dL      < 100.0 mg/dL) Tj
0 -18 Td
(HDL Cholesterol:              {values.get('hdl', 38.0):<6}       mg/dL      > 40.0 mg/dL) Tj
0 -18 Td
(Triglycerides:                {values.get('triglycerides', 185.0):<6}       mg/dL      < 150.0 mg/dL) Tj
0 -18 Td
(Fasting Blood Glucose:        {values.get('glucose', 115.0):<6}       mg/dL      70.0 - 99.0 mg/dL) Tj
0 -18 Td
(HbA1c:                        {values.get('hba1c', 6.2):<6}       %          < 5.7 %) Tj
0 -18 Td
(High-Sensitivity CRP:         {values.get('crp', 3.4):<6}       mg/L       < 1.0 mg/L) Tj
0 -25 Td
(--------------------------------------------------------------------------) Tj
0 -20 Td
(AUTHENTICATED RESEARCH FIXTURE - NOT FOR CLINICAL DIAGNOSTIC USE) Tj
ET
endstream
endobj
5 0 obj
<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>
endobj
xref
0 6
0000000000 65535 f 
0000000010 00000 n 
0000000059 00000 n 
0000000116 00000 n 
0000000230 00000 n 
0000001080 00000 n 
trailer
<< /Size 6 /Root 1 0 R >>
startxref
1148
%%EOF
"""
    out_path.write_bytes(text_content.encode("latin-1"))
    print(f"Created synthetic blood PDF: {out_path}")


def create_sample_ecg_csv(filename: str, heart_rate: int = 72, elevated_st: bool = False):
    out_path = SYNTH_DIR / filename
    raw = generate_synthetic_ecg(duration_sec=10, sampling_rate=100)
    if elevated_st:
        raw += 0.25 * np.sin(np.linspace(0, 15 * np.pi, len(raw)))
        
    df = pd.DataFrame({"Lead_I": raw})
    df.to_csv(out_path, index=False)
    print(f"Created synthetic ECG CSV: {out_path}")


def main():
    # 1. Abnormal High-Risk Blood Report
    create_synthetic_pdf(
        "sample_blood_report_high_risk.pdf",
        "Robert Chen",
        {
            "total_cholesterol": 245.0,
            "ldl": 165.0,
            "hdl": 35.0,
            "triglycerides": 210.0,
            "glucose": 135.0,
            "hba1c": 6.8,
            "crp": 4.5,
        },
    )

    # 2. Normal Moderate-Risk Blood Report
    create_synthetic_pdf(
        "sample_blood_report_moderate.pdf",
        "Sarah Jenkins",
        {
            "total_cholesterol": 205.0,
            "ldl": 125.0,
            "hdl": 48.0,
            "triglycerides": 145.0,
            "glucose": 98.0,
            "hba1c": 5.5,
            "crp": 1.2,
        },
    )

    # 3. ECG Waveforms
    create_sample_ecg_csv("sample_ecg_normal_lead1.csv", heart_rate=72, elevated_st=False)
    create_sample_ecg_csv("sample_ecg_ischemic_lead1.csv", heart_rate=88, elevated_st=True)


if __name__ == "__main__":
    main()
