"""Objective speech-enhancement metrics (16 kHz).

* PESQ: wide-band, ITU-T P.862.2 (``pesq`` package), as in Défossez et al. 2020.
* STOI and CSIG/CBAK/COVL: ``pysepm`` (the implementation used in the paper). At
  16 kHz pysepm's composite measures use the raw wide-band PESQ score.
* SI-SDR in dB.

Metric failures raise: a silent NaN would bias averages (the paper-era scripts
swallowed exceptions and used ``nanmean``).
"""
from typing import Dict

import numpy as np

SAMPLE_RATE = 16000


def si_sdr(ref: np.ndarray, est: np.ndarray, eps: float = 1e-12) -> float:
    ref = ref - ref.mean()
    est = est - est.mean()
    target = (est @ ref) / (ref @ ref + eps) * ref
    noise = est - target
    return float(10 * np.log10((target @ target + eps) / (noise @ noise + eps)))


def pesq_wb(ref: np.ndarray, est: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    from pesq import pesq

    return float(pesq(sr, ref, est, "wb"))


def compute_all(ref: np.ndarray, est: np.ndarray, sr: int = SAMPLE_RATE) -> Dict[str, float]:
    import pysepm

    if sr != SAMPLE_RATE:
        raise ValueError("metrics are defined at 16 kHz")
    ref = np.asarray(ref, dtype=np.float64)
    est = np.asarray(est, dtype=np.float64)
    if ref.shape != est.shape or ref.ndim != 1:
        raise ValueError(f"expected two 1-D signals of equal length, got {ref.shape} and {est.shape}")
    csig, cbak, covl = pysepm.composite(ref, est, sr)
    return {
        "pesq": pesq_wb(ref, est, sr),
        "stoi": float(pysepm.stoi(ref, est, sr)),
        "csig": float(csig),
        "cbak": float(cbak),
        "covl": float(covl),
        "si_sdr": si_sdr(ref, est),
    }
