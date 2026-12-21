"""
Blood Report Processing Pipeline.
Extracts digital PDF text (pdfplumber/pypdf) with OCR fallback (pytesseract/OpenCV),
applies regex extraction for 7 key cardiovascular analytes,
normalizes units (mmol/L -> mg/dL), and produces structured JSON + 7-dim embedding vector.
"""
from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pdfplumber
from pypdf import PdfReader

# Supported blood analytes in order
BLOOD_ANALYTES = [
    "total_cholesterol",
    "ldl",
    "hdl",
    "triglycerides",
    "glucose",
    "hba1c",
    "crp",
]

# Standard reference intervals / normal medians used for imputation/scaling
NORMAL_BLOOD_VALUES = {
    "total_cholesterol": 180.0,  # mg/dL (< 200 normal)
    "ldl": 100.0,                # mg/dL (< 100 optimal)
    "hdl": 50.0,                 # mg/dL (> 40 M, > 50 F)
    "triglycerides": 130.0,      # mg/dL (< 150 normal)
    "glucose": 95.0,             # mg/dL (70-99 normal fasting)
    "hba1c": 5.4,                # % (< 5.7 normal)
    "crp": 1.0,                  # mg/L (< 1.0 low risk)
}

PARAM_PATTERNS = {
    "total_cholesterol": r"(?:total\s+cholesterol|cholesterol,?\s*total|total\s+chol)\s*[:|]?\s*(?P<val>\d{1,4}(?:[.,]\d{1,2})?)\s*(?P<unit>mg/dl|mmol/l)?",
    "ldl": r"\bldl(?:[- ]?c)?(?:holesterol)?\s*[:|]?\s*(?P<val>\d{1,4}(?:[.,]\d{1,2})?)\s*(?P<unit>mg/dl|mmol/l)?",
    "hdl": r"\bhdl(?:[- ]?c)?(?:holesterol)?\s*[:|]?\s*(?P<val>\d{1,3}(?:[.,]\d{1,2})?)\s*(?P<unit>mg/dl|mmol/l)?",
    "triglycerides": r"(?:triglycerides?|\btg\b)\s*[:|]?\s*(?P<val>\d{1,4}(?:[.,]\d{1,2})?)\s*(?P<unit>mg/dl|mmol/l)?",
    "glucose": r"(?:fasting\s+glucose|\bglucose\b|\bglu\b|blood\s+sugar)\s*[:|]?\s*(?P<val>\d{1,4}(?:[.,]\d{1,2})?)\s*(?P<unit>mg/dl|mmol/l)?",
    "hba1c": r"(?:\bhba1c\b|\ba1c\b|glycated\s+hemoglobin)\s*[:|]?\s*(?P<val>\d{1,2}(?:[.,]\d{1,2})?)\s*(?P<unit>%|mmol/mol)?",
    "crp": r"(?:high[- ]sensitivity\s+crp|hs[- ]crp|c[- ]reactive\s+protein|\bcrp\b)\s*[:|]?\s*(?P<val>\d{1,3}(?:[.,]\d{1,2})?)\s*(?P<unit>mg/l)?",
}


def canonical_value(analyte: str, value: float, unit: Optional[str]) -> Tuple[float, str]:
    """Convert international units (e.g. mmol/L) to standard mg/dL or %."""
    if not unit:
        # Default units by analyte
        default_unit = "%" if analyte == "hba1c" else ("mg/L" if analyte == "crp" else "mg/dL")
        return value, default_unit
        
    u = unit.lower().replace(" ", "")
    if analyte in {"total_cholesterol", "ldl", "hdl"}:
        if u == "mmol/l":
            return round(value / 0.02586, 1), "mg/dL"
        return value, "mg/dL"
    elif analyte == "triglycerides":
        if u == "mmol/l":
            return round(value / 0.01129, 1), "mg/dL"
        return value, "mg/dL"
    elif analyte == "glucose":
        if u == "mmol/l":
            return round(value / 0.0555, 1), "mg/dL"
        return value, "mg/dL"
    elif analyte == "hba1c":
        return value, "%"
    elif analyte == "crp":
        return value, "mg/L"
    return value, unit


def extract_text_native(payload: bytes | str | Path) -> str:
    """Extract embedded text from digital PDF using pdfplumber / pypdf."""
    text_chunks: list[str] = []
    
    # Path or bytes
    if isinstance(payload, (str, Path)):
        with pdfplumber.open(payload) as pdf:
            for page in pdf.pages:
                t = page.extract_text() or ""
                if t.strip():
                    text_chunks.append(t)
    else:
        reader = PdfReader(io.BytesIO(payload))
        for page in reader.pages:
            t = page.extract_text() or ""
            if t.strip():
                text_chunks.append(t)
                
    return "\n".join(text_chunks)


def extract_text_ocr(payload: bytes | str | Path) -> str:
    """OCR fallback for scanned/image PDFs using pytesseract if available."""
    try:
        import pytesseract
        import cv2
        from PIL import Image
        
        # If payload is bytes or path
        if isinstance(payload, (str, Path)):
            with open(payload, "rb") as f:
                data = f.read()
        else:
            data = payload
            
        # Try pypdfium2 to render pages
        import pypdfium2 as pdfium
        pdf_doc = pdfium.PdfDocument(data)
        ocr_chunks = []
        for i in range(len(pdf_doc)):
            bitmap = pdf_doc[i].render(scale=200/72)
            pil_img = bitmap.to_pil()
            cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
            cv_img = cv2.threshold(cv_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            text = pytesseract.image_to_string(cv_img)
            if text.strip():
                ocr_chunks.append(text)
        pdf_doc.close()
        return "\n".join(ocr_chunks)
    except Exception:
        # Fallback if tesseract or OCR components unavailable
        return ""


def parse_blood_report(payload: bytes | str | Path, filename: str = "report.pdf") -> Dict[str, Any]:
    """
    Parse a blood report PDF or text into structured JSON.
    Returns: {
        'extraction_method': 'native_text' | 'ocr_fallback' | 'raw_text',
        'values': {analyte: {'value': float, 'unit': str, 'confidence': str, 'review_required': bool}},
        'warnings': list[str]
    }
    """
    method = "native_text"
    raw_text = ""
    
    if isinstance(payload, str) and not payload.lower().endswith(".pdf") and len(payload) > 10:
        raw_text = payload
        method = "raw_text"
    else:
        try:
            raw_text = extract_text_native(payload)
        except Exception:
            raw_text = ""
            
        if len(raw_text.strip()) < 20:
            ocr_text = extract_text_ocr(payload)
            if ocr_text.strip():
                raw_text = ocr_text
                method = "ocr_fallback"
                
    result: Dict[str, Any] = {
        "extraction_method": method,
        "values": {},
        "warnings": [],
        "raw_text_snippet": raw_text[:500] if raw_text else "",
    }
    
    text_lower = raw_text.lower()
    for analyte, pattern in PARAM_PATTERNS.items():
        match = re.search(pattern, text_lower, re.IGNORECASE)
        if match:
            raw_val = float(match.group("val").replace(",", "."))
            raw_unit = match.group("unit") if "unit" in match.groupdict() else None
            canon_val, canon_unit = canonical_value(analyte, raw_val, raw_unit)
            
            result["values"][analyte] = {
                "value": canon_val,
                "unit": canon_unit,
                "confidence": "high" if method in ("native_text", "raw_text") else "medium",
                "source_snippet": match.group(0),
                "review_required": True,  # Per clinical decision support safety rule
            }
        else:
            result["values"][analyte] = None
            result["warnings"].append(f"{analyte} not detected — manual entry or confirmation required")
            
    return result


def build_blood_vector(values_dict: Dict[str, Any]) -> Tuple[np.ndarray, bool]:
    """
    Converts extracted values dict into a 7-dimensional normalized vector for BloodEncoder.
    Returns:
        vector: np.ndarray shape (1, 7)
        is_available: bool (True if at least one lab value is present)
    """
    vec = []
    present_count = 0
    for analyte in BLOOD_ANALYTES:
        entry = values_dict.get(analyte)
        if entry is not None and isinstance(entry, dict) and entry.get("value") is not None:
            val = float(entry["value"])
            present_count += 1
        elif isinstance(entry, (int, float)):
            val = float(entry)
            present_count += 1
        else:
            val = NORMAL_BLOOD_VALUES[analyte]
            
        # Log-ratio or simple standard scaling relative to normal median
        norm = NORMAL_BLOOD_VALUES[analyte]
        scaled = (val - norm) / norm
        vec.append(scaled)
        
    is_available = present_count > 0
    return np.array([vec], dtype=np.float32), is_available
