#!/usr/bin/env python3
"""
test_streaming.py

Benchmark a CausalDemucsSplit model in “offline” vs. “streaming” (DemucsStreamer) mode,
and print out model size, relative error between offline/streaming, initial lag, stride,
time-per-frame, RTF, and total lag.

Usage:
    python test_streaming.py \
        --depth 5 \
        --resample 4 \
        --hidden 48 \
        --sample_rate 16000 \
        --device cpu \
        --num_frames 1
"""

import argparse
import torch as th

from model_def import CausalDemucsSplit, DemucsStreamer

from model_def_gru import upsample2 as _orig_upsample2, downsample2 as _orig_downsample2
import torch

def upsample2(x):
    # if x is (C, T), treat it as batch size 1
    if x.dim() == 2:
        y = _orig_upsample2(x.unsqueeze(0))  # now (1, C, 2T)
        return y.squeeze(0)                 # back to (C, 2T)
    else:
        return _orig_upsample2(x)           # regular 3-D path

def downsample2(x):
    if x.dim() == 2:
        y = _orig_downsample2(x.unsqueeze(0))  # (1, C, T//2)
        return y.squeeze(0)                    # back to (C, T//2)
    else:
        return _orig_downsample2(x)

# overwrite the module’s symbols so DemucsStreamer will pick them up:
import model_def_gru
model_def_gru.upsample2   = upsample2
model_def_gru.downsample2 = downsample2

def test():
    parser = argparse.ArgumentParser(
        prog="test_streaming.py",
        description="Benchmark the streaming CausalDemucsSplit implementation and compare to offline."
    )
    parser.add_argument("--depth",      default=5,      type=int,   help="Number of encoder/decoder layers")
    parser.add_argument("--resample",   default=4,      type=int,   help="Upsample/downsample factor")
    parser.add_argument("--hidden",     default=48,     type=int,   help="Initial number of hidden channels")
    parser.add_argument("--sample_rate",default=16000,  type=float, help="Sampling rate in Hz")
    parser.add_argument("--device",     default="cpu",  type=str,   help="‘cpu’ or ‘cuda’")
    parser.add_argument("-t", "--num_threads", type=int, help="Number of PyTorch threads (optional)")
    parser.add_argument("-f", "--num_frames",  type=int, default=1,
                        help="Number of frames to process per streamer.feed() call")
    args = parser.parse_args()

    if args.num_threads:
        th.set_num_threads(args.num_threads)

    device = th.device(args.device)
    sr = int(args.sample_rate)
    sr_ms = sr / 1000.0  # samples per millisecond

    # ------------------------------
    # 1) Instantiate your model:
    # ------------------------------
    # CausalDemucsSplit signature:
    #   CausalDemucsSplit(chin=1, chout=1, hidden=H, depth=L,
    #                     kernel_size=8, stride=4,
    #                     causal=True, resample=RESAMPLE_FACTOR,
    #                     growth=2.0, max_hidden=10000,
    #                     normalize=True, glu=True)
    #
    demucs = CausalDemucsSplit(
        chin=1,
        chout=1,
        hidden=args.hidden,
        depth=args.depth,
        kernel_size=8,
        stride=4,
        causal=True,
        resample=args.resample,
        growth=2.0,
        max_hidden=10_000,
        normalize=True,
        glu=True
    ).to(device)

    # ------------------------------
    # 2) Prepare a random test signal:
    # ------------------------------
    # We generate 4 seconds of white noise (batch size = 1).
    x_batch = th.randn(1, sr * 4, device=device)  # shape: (1, length)

    # ------------------------------
    # 3) Compute “offline” output:
    # ------------------------------
    # CausalDemucsSplit.forward expects input of shape (batch, length) or (batch, 1, length).
    # If we pass (1, length), the code will unsqueeze a channel dimension automatically.
    with th.no_grad():
        offline_out = demucs(x_batch)     # ⇒ shape: (1, 1, length)
        # Remove the batch‐dimension: (1, 1, length) → (1, length)
        offline_out = offline_out.squeeze(0)

    # ------------------------------
    # 4) Create a streamer and run “streaming” inference:
    # ------------------------------
    streamer = DemucsStreamer(
        demucs,
        dry=0.0,                   # fully denoise
        num_frames=args.num_frames,
        resample_lookahead=64,     # same defaults as in your model_def
        resample_buffer=256
    )

    # We need to feed the streamer a tensor of shape (channels, T), i.e. (1, total_length).
    # Our x_batch is (1, length), where “1” is the batch dimension. So:
    x_stream = x_batch[0:1]        # extracts shape (1, length) but now “1”=channels, no batch.

    out_rt_chunks = []
    frame_size = streamer.total_length  # how many input samples needed for first feed()

    with th.no_grad():
        # While we still have >0 samples left in x_stream:
        while x_stream.shape[1] > 0:
            # Take the next frame_size samples
            chunk = x_stream[:, :frame_size]             # shape: (1, frame_size)
            out_chunk = streamer.feed(chunk)             # shape: (1, <=frame_size)
            out_rt_chunks.append(out_chunk)

            # Remove those frame_size samples from x_stream
            x_stream = x_stream[:, frame_size:]
            # For subsequent iterations, we only need stride * num_frames in each call
            frame_size = streamer.stride * args.num_frames

        # After the loop, flush any remaining buffers
        out_rt_chunks.append(streamer.flush())

    # Concatenate along time axis → shape: (1, total_length)
    out_rt = th.cat(out_rt_chunks, dim=1)

    # ------------------------------
    # 5) Compute statistics and print:
    # ------------------------------
    # Model size in MB (32-bit floats → 4 bytes each):
    model_size_mb = sum(p.numel() for p in demucs.parameters()) * 4 / (2**20)

    # We know offline_out has shape (1, length) and out_rt is also (1, length).
    # Compute the relative error:
    delta = th.norm(offline_out - out_rt) / th.norm(offline_out)

    initial_lag = streamer.total_length / sr_ms  # milliseconds of lookahead before first output
    tpf = 1000.0 * streamer.time_per_frame       # milliseconds spent computing each frame
    stride_ms = (streamer.stride * args.num_frames) / sr_ms

    # Real-Time Factor = (ms to compute one frame) / (ms of audio covered by that frame)
    rtf = tpf / stride_ms

    total_lag = initial_lag + tpf

    # Print everything:
    print(f"Model size: {model_size_mb:.1f} MB")
    print(f"Delta offline/streaming: {delta:.2%}")
    print(f"Initial lag (lookahead): {initial_lag:.1f} ms")
    print(f"Stride per feed: {stride_ms:.1f} ms")
    print(f"Time per frame (compute): {tpf:.1f} ms")
    print(f"RTF (ms compute ÷ ms audio): {rtf:.2f}")
    print(f"Total lag (lookahead + compute): {total_lag:.1f} ms")


if __name__ == "__main__":
    test()
