"""Paired (noisy, clean) datasets and leak-free train/validation splitting."""

import math
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio.transforms as T

Pair = Tuple[str, str]


class PairedDataset(torch.utils.data.Dataset):
    """Loads (noisy, clean) wav pairs as mono float32 tensors of shape (1, T) at ``sample_rate``.

    If ``segment_length`` is None the full signal is returned (evaluation). Otherwise both
    signals are cropped with the same offset (random if ``random_crop`` else 0) or zero-padded
    at the end when shorter.
    """

    def __init__(self, pairs: Sequence[Pair], segment_length: Optional[int],
                 sample_rate: int = 16000, random_crop: bool = True):
        self.pairs = [(str(a), str(b)) for a, b in pairs]
        self.segment_length = segment_length
        self.sample_rate = sample_rate
        self.random_crop = random_crop
        self._resamplers: Dict[int, T.Resample] = {}

    def __len__(self):
        return len(self.pairs)

    def _load(self, path: str) -> torch.Tensor:
        data, sr = sf.read(path, dtype="float32", always_2d=True)  # (T, C)
        wav = torch.from_numpy(data.T.copy()).mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            if sr not in self._resamplers:
                self._resamplers[sr] = T.Resample(sr, self.sample_rate)
            wav = self._resamplers[sr](wav)
        return wav.float()

    def _crop_or_pad(self, noisy, clean):
        target = self.segment_length
        length = noisy.shape[-1]
        if length > target:
            start = random.randint(0, length - target) if self.random_crop else 0
            noisy = noisy[..., start:start + target]
            clean = clean[..., start:start + target]
        elif length < target:
            pad = target - length
            noisy = F.pad(noisy, (0, pad))
            clean = F.pad(clean, (0, pad))
        return noisy, clean

    def __getitem__(self, idx):
        noisy_path, clean_path = self.pairs[idx]
        noisy, clean = self._load(noisy_path), self._load(clean_path)
        n = min(noisy.shape[-1], clean.shape[-1])  # guard against off-by-one after resampling
        noisy, clean = noisy[..., :n], clean[..., :n]
        if self.segment_length is not None:
            noisy, clean = self._crop_or_pad(noisy, clean)
        return noisy, clean


def valentini_pairs(root, split: str = "train", speakers: str = "56spk") -> List[Pair]:
    """Sorted (noisy, clean) pairs of the Valentini dataset; files are paired by identical name."""
    root = Path(root)
    if split == "train":
        noisy_dir = root / f"noisy_trainset_{speakers}_wav"
        clean_dir = root / f"clean_trainset_{speakers}_wav"
    elif split == "test":
        noisy_dir, clean_dir = root / "noisy_testset_wav", root / "clean_testset_wav"
    else:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    noisy = sorted(p.name for p in noisy_dir.glob("*.wav"))
    clean = sorted(p.name for p in clean_dir.glob("*.wav"))
    if noisy != clean:
        raise ValueError(
            f"Noisy/clean file names differ in {noisy_dir} / {clean_dir} "
            f"({len(noisy)} vs {len(clean)} files, {len(set(noisy) ^ set(clean))} unmatched)")
    if not noisy:
        raise ValueError(f"No wav files found in {noisy_dir}")
    return [(str(noisy_dir / n), str(clean_dir / n)) for n in noisy]


def mssnsd_pairs(root, noisy_dir: str = "NoisySpeech_training",
                 clean_dir: str = "CleanSpeech_training") -> List[Pair]:
    """For each clean ``X.wav`` all noisy files named ``*_X.wav`` (one directory listing)."""
    root = Path(root)
    noisy_root, clean_root = root / noisy_dir, root / clean_dir
    by_suffix = defaultdict(list)
    for name in sorted(os.listdir(noisy_root)):
        if not name.endswith(".wav"):
            continue
        for i, ch in enumerate(name):
            if ch == "_":
                by_suffix[name[i + 1:]].append(name)
    pairs: List[Pair] = []
    for clean_name in sorted(os.listdir(clean_root)):
        if not clean_name.endswith(".wav"):
            continue
        for noisy_name in by_suffix.get(clean_name, []):
            pairs.append((str(noisy_root / noisy_name), str(clean_root / clean_name)))
    if not pairs:
        raise ValueError(f"No paired files found in {noisy_root} / {clean_root}")
    return pairs


def valentini_speaker(pair: Pair) -> str:
    """Speaker id (e.g. 'p226'): filename prefix before the first '_'."""
    return os.path.basename(pair[1]).split("_", 1)[0]


def mssnsd_utterance(pair: Pair) -> str:
    """MS-SNSD group: the clean utterance (shared by all SNR versions of it).

    Caveat: MS-SNSD's synthesizer builds each ``clnspN`` file by concatenating randomly
    drawn source utterances (with replacement), so this keeps identical *targets* out of
    validation but cannot guarantee that no source sentence appears on both sides.
    """
    return pair[1]


def split_by_group(pairs: Sequence[Pair], group_fn: Callable[[Pair], str],
                   val_fraction: float = 0.2, seed: int = 0) -> Tuple[List[Pair], List[Pair]]:
    """Split pairs into (train, val) so that no group appears on both sides.

    The legacy scripts used a random per-file ``random_split``. For MS-SNSD that put the
    5 SNR versions of one utterance into both train and validation (the clean target leaks),
    and for Valentini it mixed speakers across the split. Here whole groups are assigned:
    unique groups are sorted, shuffled with ``random.Random(seed)`` and the first
    ``ceil(val_fraction * n_groups)`` go to validation.
    """
    groups = sorted({group_fn(p) for p in pairs})
    random.Random(seed).shuffle(groups)
    n_val = math.ceil(val_fraction * len(groups))
    val_groups = set(groups[:n_val])
    train = [p for p in pairs if group_fn(p) not in val_groups]
    val = [p for p in pairs if group_fn(p) in val_groups]
    return train, val
