# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# author: adefossez

import math
import torch
import torchaudio
import torch.nn as nn
import torch.nn.functional as F

# Demucs design parameters
H = 48      # initial number of hidden channels.
L = 5       # number of encoder/decoder layers.
K = 8       # kernel size.
S_conv = 4  # stride.
RESAMPLE_FACTOR = 4  # upsample/downsample factor.

SAMPLE_RATE = 16000
TARGET_AUDIO_LENGTH = 0.037  # in seconds, change as needed.
#TARGET_AUDIO_LENGTH = 2 # in seconds, change as needed.

# --- Compute a valid length ---
def compute_valid_length(base_length, depth, kernel_size, stride, resample):
    """
    Compute the nearest valid input length such that after the upsampling,
    convolution, downsampling operations the output length equals the input length.
    """
    L_val = math.ceil(base_length * resample)
    for _ in range(depth):
        L_val = math.ceil((L_val - kernel_size) / stride) + 1
        L_val = max(L_val, 1)
    for _ in range(depth):
        L_val = (L_val - 1) * stride + kernel_size
    valid_length = int(math.ceil(L_val / resample))
    return valid_length

BASE_LENGTH = int(SAMPLE_RATE * TARGET_AUDIO_LENGTH)
VALID_LENGTH = compute_valid_length(BASE_LENGTH, L, K, S_conv, RESAMPLE_FACTOR)
print("Valid input length for the network:", VALID_LENGTH)
FRAME_LENGTH = VALID_LENGTH

UPSAMPLE_ZEROS = 56
_kernel_up = None
_kernel_down = None

def get_upsample_kernel():
    global _kernel_up
    if _kernel_up is None:
        t = torch.linspace(-UPSAMPLE_ZEROS + 0.5, UPSAMPLE_ZEROS - 0.5, 2 * UPSAMPLE_ZEROS)
        sinc_filter = torch.where(t == 0, torch.tensor(1.0), torch.sin(math.pi * t) / (math.pi * t))
        window = torch.hann_window(4 * UPSAMPLE_ZEROS + 1, periodic=False)[1::2]
        kernel = (sinc_filter * window).view(1, 1, -1)
        _kernel_up = kernel
    return _kernel_up

def get_downsample_kernel():
    global _kernel_down
    if _kernel_down is None:
        t = torch.linspace(-UPSAMPLE_ZEROS + 0.5, UPSAMPLE_ZEROS - 0.5, 2 * UPSAMPLE_ZEROS)
        sinc_filter = torch.where(t == 0, torch.tensor(1.0), torch.sin(math.pi * t) / (math.pi * t))
        window = torch.hann_window(4 * UPSAMPLE_ZEROS + 1, periodic=False)[1::2]
        kernel = (sinc_filter * window).view(1, 1, -1)
        _kernel_down = kernel
    return _kernel_down

def upsample2(x):
    kernel = get_upsample_kernel().to(x.device).to(x.dtype)
    B, C, T = x.shape
    filtered = F.conv1d(x.view(-1, 1, T), kernel, padding=UPSAMPLE_ZEROS)[..., 1:]
    filtered = filtered.view(B, C, -1)
    out = torch.stack((x, filtered), dim=3)  # shape: (B, C, T, 2)
    out = out.view(B, C, -1)  # shape: (B, C, 2*T)
    return out

def downsample2(x):
    kernel = get_downsample_kernel().to(x.device).to(x.dtype)
    B, C, T = x.shape
    if T % 2 == 1:
        x = F.pad(x, (0, 1))
        T += 1
    x_reshaped = x.view(B, C, T//2, 2)
    x_even = x_reshaped[..., 0]
    x_odd  = x_reshaped[..., 1]
    filtered = F.conv1d(x_odd.view(-1, 1, x_odd.shape[-1]), kernel, padding=UPSAMPLE_ZEROS)
    filtered = filtered.view(B, C, -1)[..., :-1]  # drop extra sample
    out = 0.5 * (x_even + filtered)
    return out

# Modified by Andrei Filip, May 2025:
# – Changed the model to be split into encoder, LSTM, and decoder so that the encoder and decoder can be exported to ONNX.

class CausalDemucsSplit(nn.Module):
    def __init__(self, chin=1, chout=1, hidden=H, depth=L, kernel_size=K, stride=S_conv,
                 causal=True, resample=RESAMPLE_FACTOR, growth=2.0, max_hidden=10_000,
                 normalize=False, glu=True):
        """
        Causal Demucs model split into encoder, LSTM, and decoder.
        The encoder and decoder parts are ONNX-compatible (fixed input size).
        The LSTM bottleneck remains in PyTorch and can be executed on the CPU.
        """
        super().__init__()
        assert causal, "Only causal mode is supported for ONNX export."
        self.normalize = normalize
        self.floor = 1e-3
        self.resample = resample
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.kernel_size = kernel_size
        self.stride = stride
        self.chin = chin
        encoder_channels = []
        in_channels = chin
        ch = hidden
        activation = nn.GLU(dim=1) if glu else nn.ReLU()
        # Build encoder: record the output channels for each layer.
        for i in range(depth):
            out_channels = min(int(ch), max_hidden)
            encoder_channels.append(out_channels)
            enc_block = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=0),
                nn.ReLU(),
                nn.Conv1d(out_channels, out_channels * 2, kernel_size=1),
                activation
            )
            self.encoder.append(enc_block)
            in_channels = out_channels
            ch *= growth
        # LSTM bottleneck with input size equal to the output of the final encoder layer.
        self.lstm = nn.LSTM(input_size=encoder_channels[-1], hidden_size=encoder_channels[-1],
                            num_layers=2, batch_first=True, bidirectional=False)
        # Build decoder in reverse order.
        for i in range(depth - 1, -1, -1):
            if i == 0:
                out_ch = chout
            else:
                out_ch = encoder_channels[i - 1]
            dec_block = nn.Sequential(
                nn.Conv1d(encoder_channels[i], encoder_channels[i] * 2, kernel_size=1),
                activation,
                nn.ConvTranspose1d(encoder_channels[i], out_ch, kernel_size, stride=stride, padding=0)
            )
            if i != 0:
                dec_block.add_module("relu", nn.ReLU())
            self.decoder.append(dec_block)
        self.encoder_channels = encoder_channels
        self.depth = depth
        
    def valid_length(self, length):
        """
        Return the nearest valid length to use with the model so that
        there is no time steps left over in a convolutions, e.g. for all
        layers, size of the input - kernel_size % stride = 0.

        If the mixture has a valid length, the estimated sources
        will have exactly the same length.
        """
        length = math.ceil(length * self.resample)
        for idx in range(self.depth):
            length = math.ceil((length - self.kernel_size) / self.stride) + 1
            length = max(length, 1)
        for idx in range(self.depth):
            length = (length - 1) * self.stride + self.kernel_size
        length = int(math.ceil(length / self.resample))
        return int(length)
    
    @property
    def total_stride(self):
        return self.stride ** self.depth // self.resample

    def encode(self, audio):
        """
        Process input audio through the encoder.
        Returns:
           latent: output of the final encoder layer (to be fed into the LSTM)
           skips: list of all encoder outputs (skip connections) in order
           orig_len: original input length (or padded length)
        """
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)
        orig_len = audio.shape[-1]
        x = audio
        x = F.pad(x, (0, self.valid_length(orig_len) - orig_len))
        if self.normalize:
            mono = x.mean(dim=1, keepdim=True)
            std = mono.std(dim=-1, keepdim=True)
            x = x / (std + self.floor)
        if self.resample == 2:
            x = upsample2(x)
        elif self.resample == 4:
            x = upsample2(x)
            x = upsample2(x)
        skips = []
        for enc in self.encoder:
            x = enc(x)
            skips.append(x)
        latent = x  # final encoder output
        return latent, skips, orig_len

    def process_bottleneck(self, latent):
        """
        Process the encoder latent representation through the LSTM.
        """
        x = latent.permute(0, 2, 1)
        x, _ = self.lstm(x)
        x = x.permute(0, 2, 1)
        return x

    def decode(self, x, skip_list, orig_len):
        """
        Decode the LSTM-processed latent using the stored skip connections.
        """
        skips = skip_list.copy()
        for dec in self.decoder:
            if skips:
                skip = skips.pop()
                assert skip.shape[-1] == x.shape[-1], "Mismatch in feature lengths between skip and decoder."
                x = x + skip
                x = dec(x)
            else:
                raise ValueError("Not enough skip connections for decoding.")
        if self.resample == 2:
            x = downsample2(x)
        elif self.resample == 4:
            x = downsample2(x)
            x = downsample2(x)
        x = x[..., :orig_len]  # trim to original length
        assert x.shape[-1] == orig_len, f"Output length {x.shape[-1]} does not match input length {orig_len}"
        return x

    def forward(self, audio):
        """
        Full end-to-end forward pass: encode -> LSTM bottleneck -> decode.
        """
        latent, skip_list, orig_len = self.encode(audio)
        processed_latent = self.process_bottleneck(latent)
        enhanced = self.decode(processed_latent, skip_list, orig_len)
        return enhanced
    
##########################
# --- ONNX Wrapper Classes ---
##########################
# These wrappers allow exporting the encoder and decoder separately.
class DemucsEncoderONNX(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, audio):
        # Return latent and all skip connections as separate outputs.
        latent, skips, _ = self.model.encode(audio)
        # Return a tuple: first element is latent, then each skip.
        outs = [latent] + skips
        return tuple(outs)

class DemucsDecoderONNX(nn.Module):
    def __init__(self, model, frame_length=FRAME_LENGTH):
        super().__init__()
        self.model = model
        self.frame_length = frame_length
    def forward(self, *inputs):
        # Expect inputs: first is the LSTM output (to be added with latent) then the skip connections.
        latent_out = inputs[0]
        skip_list = list(inputs[1:])
        return self.model.decode(latent_out, skip_list, self.frame_length)
    
class DemucsLSTMONNX(nn.Module):
    """
    Wraps the PyTorch LSTM inside CausalDemucsSplit so that we can export it
    to ONNX.  The forward signature is:
      (latent, h0, c0) -> (lstm_out, hn, cn)

    - latent:  (B, feat, T)      i.e. same “latent” from the encoder, with shape (1, C, T_enc).
    - h0 & c0: (num_layers, B, hidden_size)
    """
    def __init__(self, model: CausalDemucsSplit):
        super().__init__()
        # We rely on model.lstm being the LSTM instance inside CausalDemucsSplit
        self.lstm = model.lstm

    def forward(self, latent: torch.Tensor,
                      h0: torch.Tensor,
                      c0: torch.Tensor):
        # latent: (B, C, T)  →  LSTM wants (B, T, C) because batch_first=True
        x = latent.permute(0, 2, 1)          # shape (B, T, C)
        # Run the PyTorch LSTM
        y, (hn, cn) = self.lstm(x, (h0, c0))
        # y is (B, T, C) again (because batch_first=True). We want to return (B, C, T).
        y = y.permute(0, 2, 1)               # shape (B, C, T)
        return y, hn, cn
    
def fast_conv(conv, x):
    """
    Faster convolution evaluation if either kernel size is 1
    or length of sequence is 1.
    """
    batch, chin, length = x.shape
    chout, chin, kernel = conv.weight.shape
    assert batch == 1
    if kernel == 1:
        x = x.view(chin, length)
        out = torch.addmm(conv.bias.view(-1, 1),
                       conv.weight.view(chout, chin), x)
    elif length == kernel:
        x = x.view(chin * kernel, 1)
        out = torch.addmm(conv.bias.view(-1, 1),
                       conv.weight.view(chout, chin * kernel), x)
    else:
        out = conv(x)
    return out.view(batch, chout, -1)

import time

class DemucsStreamer:
    """
    Streaming implementation for Demucs. It supports being fed with any amount
    of audio at a time. You will get back as much audio as possible at that
    point.

    Args:
        - demucs (Demucs): Demucs model.
        - dry (float): amount of dry (e.g. input) signal to keep. 0 is maximum
            noise removal, 1 just returns the input signal. Small values > 0
            allows to limit distortions.
        - num_frames (int): number of frames to process at once. Higher values
            will increase overall latency but improve the real time factor.
        - resample_lookahead (int): extra lookahead used for the resampling.
        - resample_buffer (int): size of the buffer of previous inputs/outputs
            kept for resampling.
    """
    def __init__(self, demucs,
                 dry=0,
                 num_frames=1,
                 resample_lookahead=64,
                 resample_buffer=256):
        device = next(iter(demucs.parameters())).device
        self.demucs = demucs
        self.lstm_state = None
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
        self.total_time = 0
        self.variance = 0
        self.pending = torch.zeros(demucs.chin, 0, device=device)

        bias = demucs.decoder[0][2].bias
        weight = demucs.decoder[0][2].weight
        chin, chout, kernel = weight.shape
        self._bias = bias.view(-1, 1).repeat(1, kernel).view(-1, 1)
        self._weight = weight.permute(1, 2, 0).contiguous()

    def reset_time_per_frame(self):
        self.total_time = 0
        self.frames = 0

    @property
    def time_per_frame(self):
        return self.total_time / self.frames

    def flush(self):
        """
        Flush remaining audio by padding it with zero and initialize the previous
        status. Call this when you have no more input and want to get back the last
        chunk of audio.
        """
        self.lstm_state = None
        self.conv_state = None
        pending_length = self.pending.shape[1]
        padding = torch.zeros(self.demucs.chin, self.total_length, device=self.pending.device)
        out = self.feed(padding)
        return out[:, :pending_length]

    def feed(self, wav):
        """
        Apply the model to mix using true real time evaluation.
        Normalization is done online as is the resampling.
        """
        begin = time.time()
        demucs = self.demucs
        resample_buffer = self.resample_buffer
        stride = self.stride
        resample = demucs.resample

        if wav.dim() != 2:
            raise ValueError("input wav should be two dimensional.")
        chin, _ = wav.shape
        if chin != demucs.chin:
            raise ValueError(f"Expected {demucs.chin} channels, got {chin}")

        self.pending = torch.cat([self.pending, wav], dim=1)
        outs = []
        while self.pending.shape[1] >= self.total_length:
            self.frames += 1
            frame = self.pending[:, :self.total_length]
            dry_signal = frame[:, :stride]
            if demucs.normalize:
                mono = frame.mean(0)
                variance = (mono**2).mean()
                self.variance = variance / self.frames + (1 - 1 / self.frames) * self.variance
                frame = frame / (demucs.floor + math.sqrt(self.variance))
            padded_frame = torch.cat([self.resample_in, frame], dim=-1)
            self.resample_in[:] = frame[:, stride - resample_buffer:stride]
            frame = padded_frame

            if resample == 4:
                frame = upsample2(upsample2(frame))
            elif resample == 2:
                frame = upsample2(frame)
            frame = frame[:, resample * resample_buffer:]  # remove pre sampling buffer
            frame = frame[:, :resample * self.frame_length]  # remove extra samples after window

            out, extra = self._separate_frame(frame)
            padded_out = torch.cat([self.resample_out, out, extra], 1)
            self.resample_out[:] = out[:, -resample_buffer:]
            if resample == 4:
                out = downsample2(downsample2(padded_out))
            elif resample == 2:
                out = downsample2(padded_out)
            else:
                out = padded_out

            out = out[:, resample_buffer // resample:]
            out = out[:, :stride]

            if demucs.normalize:
                out *= math.sqrt(self.variance)
            out = self.dry * dry_signal + (1 - self.dry) * out
            outs.append(out)
            self.pending = self.pending[:, stride:]

        self.total_time += time.time() - begin
        if outs:
            out = torch.cat(outs, 1)
        else:
            out = torch.zeros(chin, 0, device=wav.device)
        return out

    def _separate_frame(self, frame):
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
                # This is sligthly faster for the last conv
                x = fast_conv(encode[0], x)
                x = encode[1](x)
                x = fast_conv(encode[2], x)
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
                x = fast_conv(encode[2], x)
                x = encode[3](x)
                if not first:
                    x = torch.cat([prev, x], -1)
                next_state.append(x)
            skips.append(x)

        x = x.permute(2, 0, 1)
        x, self.lstm_state = demucs.lstm(x, self.lstm_state)
        x = x.permute(1, 2, 0)
        # In the following, x contains only correct samples, i.e. the one
        # for which each time position is covered by two window of the upper layer.
        # extra contains extra samples to the right, and is used only as a
        # better padding for the online resampling.
        extra = None
        for idx, decode in enumerate(demucs.decoder):
            skip = skips.pop(-1)
            x += skip[..., :x.shape[-1]]
            x = fast_conv(decode[0], x)
            x = decode[1](x)

            if extra is not None:
                skip = skip[..., x.shape[-1]:]
                extra += skip[..., :extra.shape[-1]]
                extra = decode[2](decode[1](decode[0](extra)))
            x = decode[2](x)
            next_state.append(x[..., -demucs.stride:] - decode[2].bias.view(-1, 1))
            if extra is None:
                extra = x[..., -demucs.stride:]
            else:
                extra[..., :demucs.stride] += next_state[-1]
            x = x[..., :-demucs.stride]

            if not first:
                prev = self.conv_state.pop(0)
                x[..., :demucs.stride] += prev
            if idx != demucs.depth - 1:
                x = decode[3](x)
                extra = decode[3](extra)
        self.conv_state = next_state
        return x[0], extra[0]