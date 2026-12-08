# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# author: adefossez
"""Windowed-sinc 2x up/down-sampling used around the Demucs U-Net.

Both functions accept ``(C, T)`` or ``(B, C, T)`` tensors. The filters are
symmetric (non-causal): each output sample depends on ``ZEROS`` input samples on
either side, which is why streaming needs a small look-ahead buffer.
"""
import math

import torch
import torch.nn.functional as F

ZEROS = 56


def _sinc_kernel(zeros: int = ZEROS) -> torch.Tensor:
    t = torch.linspace(-zeros + 0.5, zeros - 0.5, 2 * zeros)
    sinc = torch.where(t == 0, torch.tensor(1.0), torch.sin(math.pi * t) / (math.pi * t))
    window = torch.hann_window(4 * zeros + 1, periodic=False)[1::2]
    return (sinc * window).view(1, 1, -1)


_KERNEL = _sinc_kernel()


def _kernel_like(x: torch.Tensor) -> torch.Tensor:
    return _KERNEL.to(device=x.device, dtype=x.dtype)


def upsample2(x: torch.Tensor, zeros: int = ZEROS) -> torch.Tensor:
    """Upsample by 2 along the last axis: ``(..., T) -> (..., 2T)``."""
    *other, time = x.shape
    out = F.conv1d(x.reshape(-1, 1, time), _kernel_like(x), padding=zeros)[..., 1:]
    out = out.reshape(*other, time)
    y = torch.stack([x, out], dim=-1)
    return y.reshape(*other, -1)


def downsample2(x: torch.Tensor, zeros: int = ZEROS) -> torch.Tensor:
    """Downsample by 2 along the last axis: ``(..., T) -> (..., ceil(T/2))``."""
    if x.shape[-1] % 2 != 0:
        x = F.pad(x, (0, 1))
    # Reshape instead of strided slicing: Slice with steps needs ONNX opset >= 10.
    *other, time2 = x.shape
    pairs = x.reshape(*other, time2 // 2, 2)
    xeven, xodd = pairs[..., 0], pairs[..., 1]
    time = time2 // 2
    filtered = F.conv1d(xodd.reshape(-1, 1, time), _kernel_like(x), padding=zeros)[..., :-1]
    return 0.5 * (xeven + filtered.reshape(*other, time))
