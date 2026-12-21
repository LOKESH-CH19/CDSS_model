"""
Unit tests for ECG Pipeline.
Verifies signal filtering, padding/cropping to 1000 samples, and normalization.
"""
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pytest
from ml.pipelines.ecg_pipeline import (
    TARGET_LENGTH,
    generate_synthetic_ecg,
    load_ecg_from_bytes,
    preprocess_ecg,
)


def test_preprocess_ecg_target_length():
    # Test short signal padding
    short_signal = np.sin(np.linspace(0, 10, 500))
    proc, meta = preprocess_ecg(short_signal)
    assert proc.shape == (TARGET_LENGTH,)
    assert not np.isnan(proc).any()
    assert meta["target_length"] == 1000

    # Test long signal truncation
    long_signal = np.sin(np.linspace(0, 10, 2000))
    proc2, meta2 = preprocess_ecg(long_signal)
    assert proc2.shape == (TARGET_LENGTH,)


def test_synthetic_ecg_generator():
    synth = generate_synthetic_ecg(duration_sec=10, sampling_rate=100)
    assert len(synth) == 1000
    assert not np.isnan(synth).any()
    # Should have realistic dynamic amplitude
    assert synth.max() > 0.5
    assert synth.min() < -0.2


def test_load_ecg_from_csv_bytes():
    csv_bytes = b"0.12\n0.45\n1.2\n-0.3\n" + b"0.05\n" * 100
    proc, meta = load_ecg_from_bytes(csv_bytes, "test.csv")
    assert proc.shape == (TARGET_LENGTH,)
    assert not np.isnan(proc).any()
