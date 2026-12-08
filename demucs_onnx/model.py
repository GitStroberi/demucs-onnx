# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# author: adefossez
#
# Modified by Andrei Filip (2025): split encode / bottleneck / decode,
# selectable LSTM or GRU bottleneck, fixed-length training for ONNX opset 9.
"""Causal Demucs speech-enhancement model (H=48, depth 5, K=8, S=4, U=4 by default)."""
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .resample import downsample2, upsample2

SAMPLE_RATE = 16000


@dataclass
class DemucsConfig:
    chin: int = 1
    chout: int = 1
    hidden: int = 48
    depth: int = 5
    kernel_size: int = 8
    stride: int = 4
    resample: int = 4
    growth: float = 2.0
    max_hidden: int = 10_000
    normalize: bool = True
    glu: bool = True
    floor: float = 1e-3
    rnn: str = "lstm"
    rnn_layers: int = 2


class CausalDemucs(nn.Module):
    """Causal Demucs with a unidirectional LSTM or GRU bottleneck.

    ``normalize=True`` divides the input by its standard deviation and multiplies
    the output back, exactly what the training scripts of the paper did
    externally (``external_normalize``) with ``normalize=False``.

    The bottleneck module is stored as ``self.lstm`` or ``self.gru`` so that the
    published checkpoints load without key remapping; use ``self.rnn`` in code.
    """

    def __init__(self, cfg: Optional[DemucsConfig] = None, **kwargs):
        super().__init__()
        cfg = cfg or DemucsConfig(**kwargs)
        if cfg.rnn not in ("lstm", "gru"):
            raise ValueError(f"rnn must be 'lstm' or 'gru', got {cfg.rnn!r}")
        if cfg.resample not in (1, 2, 4):
            raise ValueError("resample must be 1, 2 or 4")
        self.cfg = cfg
        self.chin, self.chout = cfg.chin, cfg.chout
        self.depth, self.kernel_size, self.stride = cfg.depth, cfg.kernel_size, cfg.stride
        self.resample, self.normalize, self.floor = cfg.resample, cfg.normalize, cfg.floor

        activation = nn.GLU(dim=1) if cfg.glu else nn.ReLU()
        ch_scale = 2 if cfg.glu else 1
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        chin, hidden, chout = cfg.chin, cfg.hidden, cfg.chout
        for index in range(cfg.depth):
            self.encoder.append(nn.Sequential(
                nn.Conv1d(chin, hidden, cfg.kernel_size, cfg.stride),
                nn.ReLU(),
                nn.Conv1d(hidden, hidden * ch_scale, 1),
                activation,
            ))
            decode = [
                nn.Conv1d(hidden, ch_scale * hidden, 1),
                activation,
                nn.ConvTranspose1d(hidden, chout, cfg.kernel_size, cfg.stride),
            ]
            if index > 0:
                decode.append(nn.ReLU())
            self.decoder.insert(0, nn.Sequential(*decode))
            chout = hidden
            chin = hidden
            hidden = min(int(cfg.growth * hidden), cfg.max_hidden)

        rnn_cls = nn.LSTM if cfg.rnn == "lstm" else nn.GRU
        setattr(self, cfg.rnn, rnn_cls(chin, chin, num_layers=cfg.rnn_layers, batch_first=True))

    # ------------------------------------------------------------------ helpers
    @property
    def rnn(self) -> nn.RNNBase:
        return getattr(self, self.cfg.rnn)

    @property
    def latent_channels(self) -> int:
        return self.rnn.hidden_size

    @property
    def total_stride(self) -> int:
        return self.stride ** self.depth // self.resample

    def valid_length(self, length: int) -> int:
        """Smallest length >= ``length`` for which the output length equals the input length."""
        length = math.ceil(length * self.resample)
        for _ in range(self.depth):
            length = math.ceil((length - self.kernel_size) / self.stride) + 1
            length = max(length, 1)
        for _ in range(self.depth):
            length = (length - 1) * self.stride + self.kernel_size
        return int(math.ceil(length / self.resample))

    def _upsample(self, x):
        for _ in range({1: 0, 2: 1, 4: 2}[self.resample]):
            x = upsample2(x)
        return x

    def _downsample(self, x):
        for _ in range({1: 0, 2: 1, 4: 2}[self.resample]):
            x = downsample2(x)
        return x

    # ---------------------------------------------------------------- forward
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """``x``: (B, C, T) with T a valid length. Returns (latent, skips).

        ``skips[-1]`` *is* ``latent``: the decoder adds it back to the RNN output.
        """
        x = self._upsample(x)
        skips = []
        for encode in self.encoder:
            x = encode(x)
            skips.append(x)
        return x, skips

    def bottleneck(self, latent: torch.Tensor, state=None):
        """(B, C, T) -> (B, C, T), returning the new RNN state too."""
        y, state = self.rnn(latent.permute(0, 2, 1), state)
        return y.permute(0, 2, 1), state

    def decode(self, x: torch.Tensor, skips: List[torch.Tensor]) -> torch.Tensor:
        """``x`` is the raw RNN output; every skip (including the latent) is added here."""
        skips = list(skips)
        for decode in self.decoder:
            skip = skips.pop(-1)
            x = x + skip[..., : x.shape[-1]]
            x = decode(x)
        return self._downsample(x)

    def forward(self, mix: torch.Tensor) -> torch.Tensor:
        """(B, T) or (B, C, T) noisy audio -> (B, C, T) enhanced audio."""
        if mix.dim() == 2:
            mix = mix.unsqueeze(1)
        if self.normalize:
            mono = mix.mean(dim=1, keepdim=True)
            std = mono.std(dim=-1, keepdim=True)
            mix = mix / (self.floor + std)
        else:
            std = 1
        length = mix.shape[-1]
        x = F.pad(mix, (0, self.valid_length(length) - length))
        latent, skips = self.encode(x)
        y, _ = self.bottleneck(latent)
        out = self.decode(y, skips)[..., :length]
        return std * out


# ---------------------------------------------------------------- checkpoints
def load_model(path: Union[str, Path], map_location="cpu", **overrides) -> CausalDemucs:
    """Load a checkpoint.

    Accepts both formats:
      * new: ``{"config": {...}, "state_dict": {...}}`` written by :func:`save_model`;
      * legacy (paper-era): a bare ``state_dict``. The bottleneck type is inferred
        from the keys (``lstm.*`` / ``gru.*``); those checkpoints were trained with
        external normalisation, i.e. ``normalize=True`` here.
    """
    blob = torch.load(path, map_location=map_location, weights_only=True)
    if isinstance(blob, dict) and "state_dict" in blob and "config" in blob:
        cfg = DemucsConfig(**{**blob["config"], **overrides})
        state = blob["state_dict"]
    else:
        state = blob
        rnn = "gru" if any(k.startswith("gru.") for k in state) else "lstm"
        cfg = DemucsConfig(**{"rnn": rnn, **overrides})
    model = CausalDemucs(cfg)
    model.load_state_dict(state, strict=True)
    return model.eval()


def save_model(model: CausalDemucs, path: Union[str, Path], **extra) -> None:
    torch.save({"config": asdict(model.cfg), "state_dict": model.state_dict(), **extra}, path)
