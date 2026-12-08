"""Smoke tests for the evaluation / demo tooling (no audio device needed)."""
import numpy as np
import pytest
import soundfile as sf

from conftest import random_model
from demucs_onnx.export import export_streaming
from demucs_onnx.legacy import legacy_app_loop
from demucs_onnx.metrics import compute_all, si_sdr


def _speechlike(seconds=2.0, sr=16000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    env = 0.5 * (1 + np.sin(2 * np.pi * 3 * t))
    tone = sum(np.sin(2 * np.pi * f * t) for f in (220, 440, 880, 1320))
    return (0.05 * env * tone + 0.002 * rng.standard_normal(t.size)).astype(np.float64)


def test_metrics_identity_and_ordering():
    clean = _speechlike()
    noisy = clean + 0.05 * np.random.default_rng(1).standard_normal(clean.size)
    perfect = compute_all(clean, clean)
    degraded = compute_all(clean, noisy)
    assert perfect["pesq"] > 4.4 and perfect["stoi"] > 0.99
    for key in ("pesq", "stoi", "si_sdr"):
        assert degraded[key] < perfect[key]


def test_metrics_reject_length_mismatch():
    with pytest.raises(ValueError):
        compute_all(np.zeros(16000), np.zeros(15999))


def test_si_sdr_scale_invariant():
    x = _speechlike()
    y = x + 0.01 * np.random.default_rng(2).standard_normal(x.size)
    assert si_sdr(x, 3 * y) == pytest.approx(si_sdr(x, y), abs=1e-6)


def test_legacy_loop_shape():
    model = random_model("lstm")
    x = _speechlike(1.3).astype(np.float32)
    assert legacy_app_loop(model, x).shape == x.shape


def test_demo_file_mode(tmp_path):
    from app.demo import process_file

    export_streaming(random_model("gru"), tmp_path / "m.onnx")
    src = tmp_path / "in.wav"
    sf.write(str(src), _speechlike(1.5, sr=48000), 48000)
    process_file(tmp_path / "m.onnx", src, tmp_path / "out.wav")
    out, sr = sf.read(str(tmp_path / "out.wav"))
    assert sr == 16000 and out.shape == (24000,)


def test_evaluate_run_names_are_unique():
    from scripts.evaluate import _run_names
    assert _run_names(["a/best.pth", "b/best.pth", "c/x.pth"]) == ["a_best", "b_best", "x"]
