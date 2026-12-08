# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# author: adefossez
#
# Modified by Andrei Filip (2025-2026): GRU support, batch_first RNN layout, flush()
# keeps state, and StreamingStep: the same algorithm as a stateless, fixed-shape
# module that can be exported to ONNX opset 9.
"""Real-time (streaming) inference for :class:`CausalDemucs`.

Timing (defaults, 16 kHz): every hop consumes ``stride`` = 256 new samples (16 ms)
and returns 256 enhanced samples. Producing them needs a window of
``frame_length`` = 597 samples plus ``resample_lookahead`` = 64 samples, so the
algorithmic latency is 661 samples = 41.3 ms (+ compute time).
"""
import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from .model import CausalDemucs
from .resample import downsample2, upsample2


def _fast_conv(conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
    """Matmul shortcut when kernel size is 1 or the input is exactly one kernel long."""
    batch, chin, length = x.shape
    chout, chin, kernel = conv.weight.shape
    assert batch == 1
    if kernel == 1:
        out = torch.addmm(conv.bias.view(-1, 1), conv.weight.view(chout, chin), x.view(chin, length))
    elif length == kernel:
        out = torch.addmm(conv.bias.view(-1, 1), conv.weight.view(chout, chin * kernel),
                          x.view(chin * kernel, 1))
    else:
        out = conv(x)
    return out.view(batch, chout, -1)


def _resample_steps(resample: int) -> int:
    return {1: 0, 2: 1, 4: 2}[resample]


class DemucsStreamer:
    """Reference streaming implementation (PyTorch), feed any amount of audio at a time.

    Args:
        demucs: the model (``normalize`` controls online normalisation).
        dry: fraction of the dry input kept in the output.
        num_frames: hops processed per model call (latency grows with it).
        resample_lookahead: extra future samples used by the sinc resampler.
        resample_buffer: past samples kept for the resampler.
    """

    def __init__(self, demucs: CausalDemucs, dry: float = 0.0, num_frames: int = 1,
                 resample_lookahead: int = 64, resample_buffer: int = 256):
        device = next(iter(demucs.parameters())).device
        self.demucs = demucs
        self.rnn_state = None
        self.conv_state = None
        self.dry = dry
        self.resample_lookahead = resample_lookahead
        resample_buffer = min(demucs.total_stride, resample_buffer)
        self.resample_buffer = resample_buffer
        self.frame_length = demucs.valid_length(1) + demucs.total_stride * (num_frames - 1)
        self.total_length = self.frame_length + self.resample_lookahead
        self.stride = demucs.total_stride * num_frames
        self.resample_in = torch.zeros(demucs.chin, resample_buffer, device=device)
        self.resample_out = torch.zeros(demucs.chin, resample_buffer, device=device)
        self.frames = 0
        self.variance = 0.0
        self.pending = torch.zeros(demucs.chin, 0, device=device)

    def flush(self) -> torch.Tensor:
        """Return the enhanced tail of the pending input (pads with zeros).

        Unlike the original implementation this does not reset the RNN/conv state
        first, so the last chunk is processed with the same context as the rest.
        """
        pending_length = self.pending.shape[1]
        padding = torch.zeros(self.demucs.chin, self.total_length, device=self.pending.device)
        out = self.feed(padding)
        return out[:, :pending_length]

    def feed(self, wav: torch.Tensor) -> torch.Tensor:
        """``wav``: (C, T). Returns as many enhanced samples as possible so far."""
        demucs = self.demucs
        resample_buffer = self.resample_buffer
        stride = self.stride
        resample = demucs.resample
        if wav.dim() != 2 or wav.shape[0] != demucs.chin:
            raise ValueError(f"wav must be ({demucs.chin}, T), got {tuple(wav.shape)}")
        self.pending = torch.cat([self.pending, wav], dim=1)
        outs = []
        while self.pending.shape[1] >= self.total_length:
            self.frames += 1
            frame = self.pending[:, : self.total_length]
            dry_signal = frame[:, :stride]
            if demucs.normalize:
                mono = frame.mean(0)
                variance = (mono ** 2).mean()
                self.variance = variance / self.frames + (1 - 1 / self.frames) * self.variance
                frame = frame / (demucs.floor + math.sqrt(self.variance))
            padded_frame = torch.cat([self.resample_in, frame], dim=-1)
            self.resample_in[:] = frame[:, stride - resample_buffer: stride]
            frame = padded_frame
            for _ in range(_resample_steps(resample)):
                frame = upsample2(frame)
            frame = frame[:, resample * resample_buffer:]
            frame = frame[:, : resample * self.frame_length]

            out, extra = self._separate_frame(frame)
            padded_out = torch.cat([self.resample_out, out, extra], 1)
            self.resample_out[:] = out[:, -resample_buffer:]
            out = padded_out
            for _ in range(_resample_steps(resample)):
                out = downsample2(out)
            out = out[:, resample_buffer // resample:]
            out = out[:, :stride]
            if demucs.normalize:
                out = out * math.sqrt(self.variance)
            out = self.dry * dry_signal + (1 - self.dry) * out
            outs.append(out)
            self.pending = self.pending[:, stride:]
        if outs:
            return torch.cat(outs, 1)
        return torch.zeros(demucs.chin, 0, device=wav.device)

    def _separate_frame(self, frame: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        demucs = self.demucs
        skips = []
        next_state = []
        first = self.conv_state is None
        stride = self.stride * demucs.resample
        x = frame[None]
        for idx, encode in enumerate(demucs.encoder):
            stride //= demucs.stride
            length = x.shape[2]
            if idx == demucs.depth - 1:
                x = _fast_conv(encode[0], x)
                x = encode[1](x)
                x = _fast_conv(encode[2], x)
                x = encode[3](x)
            else:
                if not first:
                    prev = self.conv_state.pop(0)
                    prev = prev[..., stride:]
                    tgt = (length - demucs.kernel_size) // demucs.stride + 1
                    missing = tgt - prev.shape[-1]
                    offset = length - demucs.kernel_size - demucs.stride * (missing - 1)
                    x = x[..., offset:]
                x = encode[1](encode[0](x))
                x = _fast_conv(encode[2], x)
                x = encode[3](x)
                if not first:
                    x = torch.cat([prev, x], -1)
                next_state.append(x)
            skips.append(x)

        # The RNN is batch_first: (B, T, C). (The paper-era code passed (T, B, C),
        # which is only correct for num_frames=1.)
        x, self.rnn_state = demucs.rnn(x.permute(0, 2, 1), self.rnn_state)
        x = x.permute(0, 2, 1)
        # x holds only "complete" samples (covered by two windows of the upper layer);
        # extra holds samples to the right, used only as better padding for resampling.
        extra = None
        for idx, decode in enumerate(demucs.decoder):
            skip = skips.pop(-1)
            x += skip[..., : x.shape[-1]]
            x = _fast_conv(decode[0], x)
            x = decode[1](x)
            if extra is not None:
                skip = skip[..., x.shape[-1]:]
                extra += skip[..., : extra.shape[-1]]
                extra = decode[2](decode[1](decode[0](extra)))
            x = decode[2](x)
            next_state.append(x[..., -demucs.stride:] - decode[2].bias.view(-1, 1))
            if extra is None:
                extra = x[..., -demucs.stride:]
            else:
                extra[..., : demucs.stride] += next_state[-1]
            x = x[..., : -demucs.stride]
            if not first:
                prev = self.conv_state.pop(0)
                x[..., : demucs.stride] += prev
            if idx != demucs.depth - 1:
                x = decode[3](x)
                extra = decode[3](extra)
        self.conv_state = next_state
        return x[0], extra[0]


class StreamingStep(nn.Module):
    """One streaming hop of :class:`DemucsStreamer` with all state passed explicitly.

    ``forward(frame, *state) -> (out, *new_state)`` where ``frame`` is
    ``(chin, total_length)`` and ``out`` is the *wet* output ``(chin, stride)``
    (dry/wet mixing is left to the caller). Every shape is static and the graph has
    no data-dependent control flow, so it exports to ONNX opset 9.

    State initialisation: the reference streamer computes the encoder on the whole
    first frame. To reproduce that exactly, build the initial state with
    :meth:`initial_state` passing the first frame (which runs :class:`StreamingInit`).
    All-zero encoder state is *not* equivalent: the difference persists through the
    RNN state and costs about 0.01 PESQ.
    """

    def __init__(self, demucs: CausalDemucs, num_frames: int = 1,
                 resample_lookahead: int = 64, resample_buffer: int = 256):
        super().__init__()
        self.demucs = demucs
        self.resample_buffer = min(demucs.total_stride, resample_buffer)
        self.frame_length = demucs.valid_length(1) + demucs.total_stride * (num_frames - 1)
        self.total_length = self.frame_length + resample_lookahead
        self.stride = demucs.total_stride * num_frames
        self._state_shapes = self._compute_state_shapes()

    # ------------------------------------------------------------- state layout
    def _compute_state_shapes(self) -> Dict[str, Tuple[int, ...]]:
        """Run the reference streamer once to read off every state tensor's shape."""
        d = self.demucs
        ref = DemucsStreamer(d, num_frames=self.stride // d.total_stride,
                             resample_lookahead=self.total_length - self.frame_length,
                             resample_buffer=self.resample_buffer)
        with torch.no_grad():
            ref.feed(torch.zeros(d.chin, self.total_length + self.stride))
        shapes = {"resample_in": (d.chin, self.resample_buffer),
                  "resample_out": (d.chin, self.resample_buffer)}
        for i in range(d.depth - 1):
            shapes[f"enc_state{i}"] = tuple(ref.conv_state[i].shape)
        for i in range(d.depth):
            shapes[f"dec_state{i}"] = tuple(ref.conv_state[d.depth - 1 + i].shape)
        rnn = d.rnn
        shapes["rnn_h"] = (rnn.num_layers, 1, rnn.hidden_size)
        if isinstance(rnn, nn.LSTM):
            shapes["rnn_c"] = (rnn.num_layers, 1, rnn.hidden_size)
        shapes["variance"] = (1,)
        shapes["frames"] = (1,)
        return shapes

    @property
    def state_names(self) -> List[str]:
        return list(self._state_shapes)

    @property
    def state_shapes(self) -> Dict[str, Tuple[int, ...]]:
        return dict(self._state_shapes)

    def initial_state(self, first_frame: torch.Tensor = None) -> List[torch.Tensor]:
        """Zero state, with the encoder state filled from ``first_frame`` if given."""
        param = next(self.parameters())  # match the model's device and dtype
        state = {name: param.new_zeros(shape) for name, shape in self._state_shapes.items()}
        if first_frame is not None:
            for i, s in enumerate(StreamingInit(self)(first_frame)):
                state[f"enc_state{i}"] = s
        return list(state.values())

    def _prepare(self, frame, resample_in, variance, frames):
        """Online normalisation + resampler buffering + upsampling of one frame."""
        d = self.demucs
        stride, rb, resample = self.stride, self.resample_buffer, d.resample
        scale = None
        if d.normalize:
            frames = frames + 1
            mono = frame.mean(0)
            variance = (mono ** 2).mean().reshape(1) / frames + (1 - 1 / frames) * variance
            scale = torch.sqrt(variance)
            frame = frame / (d.floor + scale)
        new_resample_in = frame[:, stride - rb: stride]
        x = torch.cat([resample_in, frame], dim=-1)
        for _ in range(_resample_steps(resample)):
            x = upsample2(x)
        x = x[:, resample * rb: resample * rb + resample * self.frame_length]
        return x, new_resample_in, variance, frames, scale

    # ------------------------------------------------------------------ forward
    def forward(self, frame: torch.Tensor, *state: torch.Tensor):
        d = self.demucs
        names = self.state_names
        if len(state) != len(names):
            raise ValueError(f"expected {len(names)} state tensors ({names}), got {len(state)}")
        st = dict(zip(names, state))
        stride, rb, resample = self.stride, self.resample_buffer, d.resample

        x, new_resample_in, variance, frames, scale = self._prepare(
            frame, st["resample_in"], st["variance"], st["frames"])

        out, extra, enc_states, dec_states, rnn_state = self._separate(x, st)

        new_resample_out = out[:, -rb:]
        y = torch.cat([st["resample_out"], out, extra], 1)
        for _ in range(_resample_steps(resample)):
            y = downsample2(y)
        y = y[:, rb // resample: rb // resample + stride]
        if d.normalize:
            y = y * scale

        new_state = {"resample_in": new_resample_in, "resample_out": new_resample_out,
                     "variance": variance, "frames": frames}
        for i, s in enumerate(enc_states):
            new_state[f"enc_state{i}"] = s
        for i, s in enumerate(dec_states):
            new_state[f"dec_state{i}"] = s
        new_state.update(rnn_state)
        return (y,) + tuple(new_state[n] for n in names)

    def _separate(self, frame: torch.Tensor, st: Dict[str, torch.Tensor]):
        d = self.demucs
        K, S = d.kernel_size, d.stride
        skips, enc_states = [], []
        stride = self.stride * d.resample
        x = frame[None]
        for idx, encode in enumerate(d.encoder):
            stride //= S
            length = x.shape[2]
            if idx == d.depth - 1:
                x = encode(x)
            else:
                prev = st[f"enc_state{idx}"][..., stride:]
                tgt = (length - K) // S + 1
                missing = tgt - prev.shape[-1]
                offset = length - K - S * (missing - 1)
                x = encode(x[..., offset:])
                x = torch.cat([prev, x], -1)
                enc_states.append(x)
            skips.append(x)

        if isinstance(d.rnn, nn.LSTM):
            x, (h, c) = d.rnn(x.permute(0, 2, 1), (st["rnn_h"], st["rnn_c"]))
            rnn_state = {"rnn_h": h, "rnn_c": c}
        else:
            x, h = d.rnn(x.permute(0, 2, 1), st["rnn_h"])
            rnn_state = {"rnn_h": h}
        x = x.permute(0, 2, 1)

        extra = None
        dec_states = []
        for idx, decode in enumerate(d.decoder):
            skip = skips.pop(-1)
            x = x + skip[..., : x.shape[-1]]
            x = decode[1](decode[0](x))
            if extra is not None:
                skip = skip[..., x.shape[-1]:]
                extra = extra + skip[..., : extra.shape[-1]]
                extra = decode[2](decode[1](decode[0](extra)))
            x = decode[2](x)
            tail = x[..., -S:] - decode[2].bias.view(-1, 1)
            dec_states.append(tail)
            if extra is None:
                extra = x[..., -S:]
            else:
                extra = torch.cat([extra[..., :S] + tail, extra[..., S:]], -1)
            x = x[..., :-S]
            x = torch.cat([x[..., :S] + st[f"dec_state{idx}"], x[..., S:]], -1)
            if idx != d.depth - 1:
                x = decode[3](x)
                extra = decode[3](extra)
        return x[0], extra[0], enc_states, dec_states, rnn_state


class StreamingInit(nn.Module):
    """Encoder state for the first hop, computed from the first frame.

    ``forward(frame) -> (enc_state0, ..., enc_state{depth-2})``. With these states
    (everything else zero), :class:`StreamingStep` reproduces the reference
    :class:`DemucsStreamer` exactly from the very first hop. Exported as a separate,
    small ONNX graph (encoder layers 0..depth-2 only) that runs once per stream.
    """

    def __init__(self, step: StreamingStep):
        super().__init__()
        self.step = step

    def forward(self, frame: torch.Tensor):
        step, d = self.step, self.step.demucs
        zeros = frame.new_zeros
        x, *_ = step._prepare(frame, zeros(d.chin, step.resample_buffer), zeros(1), zeros(1))
        x = x[None]
        stride = step.stride * d.resample
        states = []
        for encode in list(d.encoder)[:-1]:
            stride //= d.stride
            x = encode(x)
            # StreamingStep only reads state[..., stride:], which must equal the first
            # (length - stride) outputs of this layer on the full first frame.
            states.append(torch.cat([x[..., :stride] * 0, x[..., : x.shape[-1] - stride]], -1))
        return tuple(states)
