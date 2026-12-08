import csv
import math

import numpy as np
import pytest
import soundfile as sf
import torch

from demucs_onnx.data import split_by_group, valentini_speaker, mssnsd_utterance
from demucs_onnx.losses import CombinedLoss
from demucs_onnx.model import CausalDemucs, load_model, save_model
from scripts.train import train



def _make_valentini(root, n=8, seed=0):
    rng = np.random.default_rng(seed)
    noisy_d = root / "noisy_trainset_56spk_wav"
    clean_d = root / "clean_trainset_56spk_wav"
    noisy_d.mkdir(parents=True)
    clean_d.mkdir(parents=True)
    for i in range(n):
        T = int(16000 * rng.uniform(1.5, 3.0))
        clean = 0.1 * rng.standard_normal(T)
        noisy = clean + 0.05 * rng.standard_normal(T)
        name = f"p{200 + i // 2}_{i:03d}.wav"
        sf.write(str(clean_d / name), clean, 16000, subtype="FLOAT")
        sf.write(str(noisy_d / name), noisy, 16000, subtype="FLOAT")


def _cfg(tmp_path, **kw):
    cfg = dict(dataset="valentini", data_root=str(tmp_path), out_dir=str(tmp_path / "run"),
               batch_size=2, epochs=1, max_steps=2, num_workers=0, tensorboard=False,
               augment={"shift": {"shift": 1000}}, segment_seconds=0.5, device="cpu",
               model={"hidden": 8, "depth": 3})
    cfg.update(kw)
    return cfg


def test_split_by_group():
    pairs = [(f"n{g}_{s}.wav", f"g{g}.wav") for g in range(10) for s in range(5)]
    tr, va = split_by_group(pairs, mssnsd_utterance, 0.2, seed=3)
    assert len(va) == 2 * 5 and len(tr) + len(va) == len(pairs)
    assert not {p[1] for p in tr} & {p[1] for p in va}
    assert (tr, va) == split_by_group(pairs, mssnsd_utterance, 0.2, seed=3)
    assert valentini_speaker(("a/noisy.wav", "a/p226_001.wav")) == "p226"


def test_train_smoke(tmp_path):
    _make_valentini(tmp_path)
    best = train(_cfg(tmp_path))
    assert best.exists()
    load_model(best)
    rows = list(csv.DictReader(open(tmp_path / "run" / "metrics.csv")))
    assert len(rows) == 1
    assert all(math.isfinite(float(v)) for v in rows[0].values())
    assert (tmp_path / "run" / "last.pth").exists() and (tmp_path / "run" / "config.yaml").exists()


def test_missing_init_from(tmp_path):
    with pytest.raises(FileNotFoundError):
        train(_cfg(tmp_path, init_from=str(tmp_path / "nope.pth")))


def test_init_from_takes_architecture_from_checkpoint(tmp_path):
    _make_valentini(tmp_path)
    ckpt = tmp_path / "gru.pth"
    save_model(CausalDemucs(hidden=8, depth=3, rnn="gru"), ckpt)
    with pytest.raises(ValueError, match="rnn"):  # explicit conflicting key: refuse
        train(_cfg(tmp_path, init_from=str(ckpt), model={"rnn": "lstm"}))
    best = train(_cfg(tmp_path, init_from=str(ckpt), model={}))  # unset keys: checkpoint wins
    assert load_model(best).cfg.rnn == "gru"


def test_combined_loss_matches_legacy():
    """Value computed with the paper-era losses.py (tag paper-v1) on the same inputs:
    CombinedLoss(factor_sc=0.1, factor_mag=0.1), torch.stft(return_complex=False)."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 1, 8000, generator=g)
    y = torch.randn(2, 1, 8000, generator=g)
    assert CombinedLoss()(x, y).item() == pytest.approx(1.2733874320983887, rel=1e-5)
