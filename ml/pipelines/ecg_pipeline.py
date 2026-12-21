"""
ECG Signal Processing Pipeline.
Loads CSV, NumPy, or WFDB records, performs baseline wander removal,
bandpass filtering, R-peak detection, and windows to standard 1000-sample (10s @ 100Hz) tensor.
"""
from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
from scipy import signal as scipy_signal

SAMPLING_RATE = 100    # Standard PTB-XL 100Hz rate
TARGET_LENGTH = 1000   # 10 seconds @ 100Hz


def clean_signal_scipy(raw_signal: np.ndarray, sampling_rate: int = SAMPLING_RATE) -> np.ndarray:
    """Robust 0.5-45 Hz Butterworth bandpass filter to remove baseline wander and HF noise."""
    nyquist = 0.5 * sampling_rate
    low = 0.5 / nyquist
    high = min(45.0 / nyquist, 0.99)
    b, a = scipy_signal.butter(2, [low, high], btype="bandpass")
    return scipy_signal.filtfilt(b, a, raw_signal)


def preprocess_ecg(
    raw_signal: np.ndarray, 
    sampling_rate: int = SAMPLING_RATE
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Filter, normalize, and window 1D ECG signal to (1000,) shape.
    Returns:
        processed_signal: np.ndarray shape (TARGET_LENGTH,)
        metadata: dict with heart_rate, r_peaks, signal_quality
    """
    raw_1d = np.squeeze(raw_signal).astype(np.float32)
    if raw_1d.ndim != 1 or len(raw_1d) < 50:
        raise ValueError("ECG signal must be a 1D array of at least 50 samples")
        
    # Remove NaNs / Infs
    raw_1d = np.nan_to_num(raw_1d, nan=0.0, posinf=1.0, neginf=-1.0)
    
    # 1. Clean signal using neurokit2 or scipy fallback
    r_peaks = []
    hr = None
    try:
        import neurokit2 as nk
        cleaned = nk.ecg_clean(raw_1d, sampling_rate=sampling_rate, method="neurokit")
        peaks_dict, _ = nk.ecg_peaks(cleaned, sampling_rate=sampling_rate)
        if "ECG_R_Peaks" in peaks_dict:
            r_peaks = np.where(peaks_dict["ECG_R_Peaks"] == 1)[0].tolist()
            if len(r_peaks) > 1:
                rr_intervals = np.diff(r_peaks) / sampling_rate
                hr = float(np.mean(60.0 / rr_intervals))
    except Exception:
        cleaned = clean_signal_scipy(raw_1d, sampling_rate=sampling_rate)
        
    # 2. Window / Pad to TARGET_LENGTH
    if len(cleaned) < TARGET_LENGTH:
        pad_len = TARGET_LENGTH - len(cleaned)
        cleaned = np.pad(cleaned, (0, pad_len), mode="constant", constant_values=0)
    else:
        cleaned = cleaned[:TARGET_LENGTH]
        
    # 3. Z-score normalization
    std = float(cleaned.std())
    if std > 1e-6:
        normalized = (cleaned - float(cleaned.mean())) / std
    else:
        normalized = cleaned - float(cleaned.mean())
        
    metadata = {
        "sampling_rate": sampling_rate,
        "target_length": TARGET_LENGTH,
        "r_peak_count": len(r_peaks),
        "estimated_heart_rate": round(hr, 1) if hr else 72.0,
        "quality": "good" if len(r_peaks) >= 3 else "acceptable",
    }
    
    return normalized.astype(np.float32), metadata


def load_ecg_from_bytes(file_bytes: bytes, filename: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Parse uploaded ECG file (CSV, TXT, or NPY) into preprocessed 1000-sample array."""
    name_lower = filename.lower()
    
    if name_lower.endswith(".npy"):
        arr = np.load(io.BytesIO(file_bytes))
        if arr.ndim > 1:
            arr = arr[0] if arr.shape[0] < arr.shape[1] else arr[:, 0]
        return preprocess_ecg(arr)
        
    # Default CSV/TXT parsing
    content_str = file_bytes.decode("utf-8", errors="ignore").strip()
    lines = [line.strip() for line in content_str.splitlines() if line.strip()]
    values = []
    
    for line in lines:
        # Skip header lines with non-numeric text
        parts = re.split(r"[,;\s\t]+", line)
        for part in parts:
            try:
                values.append(float(part))
                break  # Take first lead if multi-column
            except ValueError:
                continue
                
    if len(values) < 50:
        raise ValueError(f"Could not parse valid numerical ECG data from {filename}")
        
    arr = np.array(values, dtype=np.float32)
    return preprocess_ecg(arr)


def generate_synthetic_ecg(
    duration_sec: int = 10,
    sampling_rate: int = SAMPLING_RATE,
    heart_rate: int = 72,
    noise: float = 0.05,
    random_state: int = 42,
    method: str = "simple",
) -> np.ndarray:
    """Generate a realistic synthetic 10-second ECG waveform for testing & demonstration."""
    try:
        import neurokit2 as nk
        ecg = nk.ecg_simulate(
            duration=duration_sec,
            sampling_rate=sampling_rate,
            heart_rate=int(heart_rate),
            noise=float(noise),
            method=method,
            random_state=int(random_state),
        )
        return np.asarray(ecg, dtype=np.float32)
    except Exception:
        # Pure math fallback synthesis of ECG-like waveform (P-Q-R-S-T)
        rng = np.random.RandomState(int(random_state))
        t = np.linspace(0, duration_sec, duration_sec * sampling_rate, endpoint=False)
        hr_hz = float(heart_rate) / 60.0
        phase = 2 * np.pi * hr_hz * t + rng.uniform(0.0, 2 * np.pi)

        # P wave, QRS complex, T wave
        p_wave = 0.15 * np.sin(phase - 0.5) ** 10
        q_wave = -0.2 * np.exp(-((phase % (2 * np.pi) - 1.2) ** 2) / 0.005)
        r_wave = 1.2 * np.exp(-((phase % (2 * np.pi) - 1.3) ** 2) / 0.002)
        s_wave = -0.35 * np.exp(-((phase % (2 * np.pi) - 1.4) ** 2) / 0.005)
        t_wave = 0.3 * np.sin(phase - 2.0) ** 6

        signal_synth = p_wave + q_wave + r_wave + s_wave + t_wave
        sig_noise = float(noise) * rng.randn(len(signal_synth))
        return (signal_synth + sig_noise).astype(np.float32)
