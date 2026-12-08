"""Streaming inference with ONNX Runtime only (numpy + onnxruntime, no torch).

    streamer = OnnxStreamer("denoiser_lstm.onnx")       # also loads denoiser_lstm_init.onnx
    out = streamer.feed(chunk)                           # any chunk size, float32 (T,) or (C, T)
    tail = streamer.flush()                              # at end of stream

Output is aligned with the input (sample i of the output corresponds to sample i of
the input) and lags it by ``latency_samples`` (661 samples = 41.3 ms by default).
"""
import json
from pathlib import Path
from typing import Optional, Union

import numpy as np
import onnxruntime as ort


def _session(path: Path, threads: int, providers) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=providers or ["CPUExecutionProvider"])


class OnnxStreamer:
    def __init__(self, path: Union[str, Path], dry: float = 0.0, threads: int = 1,
                 init_path: Optional[Union[str, Path]] = None, providers=None):
        path = Path(path)
        init_path = Path(init_path) if init_path else path.with_name(path.stem + "_init.onnx")
        self.step = _session(path, threads, providers)
        self.init = _session(init_path, threads, providers)
        meta = {k: json.loads(v) for k, v in self.step.get_modelmeta().custom_metadata_map.items()}
        self.meta = meta
        self.sample_rate = meta["sample_rate"]
        self.total_length = meta["total_length"]
        self.stride = meta["stride"]
        self.channels = meta["channels"]
        self.state_names = meta["state_names"]
        self.state_shapes = {k: tuple(v) for k, v in meta["state_shapes"].items()}
        self.init_outputs = meta["init_outputs"]
        self.dry = dry
        self.reset()

    @property
    def latency_samples(self) -> int:
        return self.total_length

    def reset(self) -> None:
        self.state = {n: np.zeros(s, np.float32) for n, s in self.state_shapes.items()}
        self.pending = np.zeros((self.channels, 0), np.float32)
        self.started = False

    def feed(self, wav: np.ndarray) -> np.ndarray:
        """Feed ``(T,)`` or ``(C, T)`` audio; returns ``(C, n)`` enhanced samples (n may be 0)."""
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim == 1:
            wav = wav[None]
        if wav.ndim != 2 or wav.shape[0] != self.channels:
            raise ValueError(f"expected ({self.channels}, T) audio, got {wav.shape}")
        self.pending = np.concatenate([self.pending, wav], axis=1)
        outs = []
        while self.pending.shape[1] >= self.total_length:
            frame = np.ascontiguousarray(self.pending[:, : self.total_length])
            if not self.started:
                enc = self.init.run(self.init_outputs, {"frame": frame})
                self.state.update(zip(self.init_outputs, enc))
                self.started = True
            res = self.step.run(None, {"frame": frame, **self.state})
            out = res[0]
            self.state = dict(zip(self.state_names, res[1:]))
            if self.dry:
                out = self.dry * frame[:, : self.stride] + (1 - self.dry) * out
            outs.append(out)
            self.pending = self.pending[:, self.stride:]
        if outs:
            return np.concatenate(outs, axis=1)
        return np.zeros((self.channels, 0), np.float32)

    def flush(self) -> np.ndarray:
        """Process what is left (zero-padded) without resetting the state."""
        pending = self.pending.shape[1]
        out = self.feed(np.zeros((self.channels, self.total_length), np.float32))
        return out[:, :pending]

    def process(self, wav: np.ndarray) -> np.ndarray:
        """Convenience: enhance a whole signal from a fresh state; output length == input length."""
        self.reset()
        wav = np.asarray(wav, dtype=np.float32)
        out = np.concatenate([self.feed(wav), self.flush()], axis=1)
        return out[0] if wav.ndim == 1 else out
