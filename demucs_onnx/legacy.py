"""Reproduction of the paper-era real-time loop (``app.py`` at tag ``paper-v1``).

Kept only for comparison: it is NOT a correct streaming implementation. Each
16 ms hop re-encodes the last 597 samples on their own, normalises them by that
window's std, decodes them without the transposed-convolution overlap of the
previous hops, adds the latent twice (``lstm_out + latent`` is fed to a decoder
that adds the latent skip again) and keeps the last 256 samples, i.e. the part
of the window whose future context is missing. Use :class:`OnnxStreamer` instead.
"""
import numpy as np
import torch

from .model import CausalDemucs

FRAME_LENGTH = 597
STRIDE = 256


@torch.no_grad()
def legacy_app_loop(model: CausalDemucs, noisy: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Enhance a 1-D signal exactly like paper-v1 ``app.py`` (output aligned to input)."""
    n_hops = -(-len(noisy) // STRIDE)
    padded = np.zeros(n_hops * STRIDE, np.float32)
    padded[: len(noisy)] = noisy
    buf = np.zeros(FRAME_LENGTH, np.float32)
    state, outs = None, []
    for k in range(n_hops):
        buf = np.roll(buf, -STRIDE)
        buf[-STRIDE:] = padded[k * STRIDE: (k + 1) * STRIDE]
        std = float(np.std(buf))  # numpy std (ddof=0), as in app.py
        window = torch.from_numpy(buf / (std + eps))[None, None]
        latent, skips = model.encode(window)
        rnn_out, state = model.bottleneck(latent, state)
        decoded = model.decode(rnn_out + latent, skips)[0, 0].numpy() * std
        outs.append(decoded[-STRIDE:])
    return np.concatenate(outs)[: len(noisy)]
