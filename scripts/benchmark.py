#!/usr/bin/env python3
"""Latency / real-time-factor benchmark of the streaming pipelines (single thread).

Reports for each checkpoint: parameters and size, algorithmic latency (samples the
model must see before it can emit the first output), compute time per 16 ms hop for
the PyTorch streamer and for ONNX Runtime, and RTF = compute / hop duration.
Replaces the paper-era test_streaming.py, which reported compute time as "lag".

    python scripts/benchmark.py --checkpoints weights/lstm_mssnsd_aug.pth weights/gru_mssnsd_aug.pth
"""
import argparse
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from demucs_onnx import SAMPLE_RATE, DemucsStreamer, load_model  # noqa: E402
from demucs_onnx.export import export_streaming  # noqa: E402
from demucs_onnx.ort_runtime import OnnxStreamer  # noqa: E402


def _cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def time_hops(feed, wav, stride, total_length, warmup=20):
    """Feed one hop at a time; return per-hop wall times (s) after warm-up."""
    feed(wav[:, :total_length - stride])
    times = []
    pos = total_length - stride
    while pos + stride <= wav.shape[1]:
        chunk = wav[:, pos: pos + stride]
        t0 = time.perf_counter()
        feed(chunk)
        times.append(time.perf_counter() - t0)
        pos += stride
    return np.array(times[warmup:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--json", type=Path, help="also write results as JSON")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)

    rng = np.random.default_rng(0)
    wav = (0.1 * rng.standard_normal((1, int(args.seconds * SAMPLE_RATE)))).astype(np.float32)
    results = []
    print(f"CPU: {_cpu_name()} | threads: {args.threads} | torch {torch.__version__}")
    for ckpt in args.checkpoints:
        model = load_model(ckpt)
        params = sum(p.numel() for p in model.parameters())
        streamer = DemucsStreamer(model)
        stride, total = streamer.stride, streamer.total_length
        hop_ms = 1000 * stride / SAMPLE_RATE
        t_torch = time_hops(lambda x: streamer.feed(torch.from_numpy(x)), wav, stride, total)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.onnx"
            export_streaming(model, path)
            onnx_mb = (path.stat().st_size + path.with_name("m_init.onnx").stat().st_size) / 2 ** 20
            ox = OnnxStreamer(path, threads=args.threads)
            t_onnx = time_hops(ox.feed, wav, stride, total)
        r = {"checkpoint": Path(ckpt).stem, "rnn": model.cfg.rnn, "params": params,
             "fp32_MB": params * 4 / 2 ** 20, "onnx_MB": onnx_mb,
             "algorithmic_latency_ms": 1000 * total / SAMPLE_RATE, "hop_ms": hop_ms,
             "torch_ms_per_hop": float(np.median(t_torch) * 1000),
             "torch_p99_ms": float(np.percentile(t_torch, 99) * 1000),
             "onnx_ms_per_hop": float(np.median(t_onnx) * 1000),
             "onnx_p99_ms": float(np.percentile(t_onnx, 99) * 1000)}
        r["torch_rtf"] = r["torch_ms_per_hop"] / hop_ms
        r["onnx_rtf"] = r["onnx_ms_per_hop"] / hop_ms
        results.append(r)
        print(f"{r['checkpoint']:20s} {params / 1e6:5.2f} M params ({r['fp32_MB']:.0f} MB) | latency "
              f"{r['algorithmic_latency_ms']:.1f} ms + compute | torch {r['torch_ms_per_hop']:.2f} ms/hop "
              f"(RTF {r['torch_rtf']:.2f}) | onnxruntime {r['onnx_ms_per_hop']:.2f} ms/hop "
              f"(p99 {r['onnx_p99_ms']:.2f}, RTF {r['onnx_rtf']:.2f})")
    if args.json:
        args.json.write_text(json.dumps({"cpu": _cpu_name(), "threads": args.threads,
                                         "torch": torch.__version__, "results": results}, indent=1))


if __name__ == "__main__":
    main()
