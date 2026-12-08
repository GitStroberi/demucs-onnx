#!/usr/bin/env python3
"""Export a checkpoint to ONNX.

Streaming (default): writes OUT.onnx (one 16 ms hop) and OUT_init.onnx (first frame),
opset 9, then checks ONNX Runtime against the PyTorch streamer on random audio.

    python scripts/export_onnx.py --checkpoint weights/lstm_mssnsd_aug.pth --out exports/denoiser_lstm.onnx
    python scripts/export_onnx.py --checkpoint ... --out exports/offline_2s.onnx --offline-seconds 2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from demucs_onnx import DemucsStreamer, load_model  # noqa: E402
from demucs_onnx.export import DEFAULT_OPSET, export_offline, export_streaming  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    ap.add_argument("--num-frames", type=int, default=1, help="hops per call (latency grows with it)")
    ap.add_argument("--offline-seconds", type=float, help="export the fixed-length offline graph instead")
    args = ap.parse_args()

    model = load_model(args.checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.offline_seconds:
        length = export_offline(model, args.out, args.offline_seconds, args.opset)
        print(f"offline graph: {args.out} (input/output length {length} samples)")
        return

    meta = export_streaming(model, args.out, args.num_frames, args.opset)
    print(json.dumps({k: v for k, v in meta.items() if k != "state_shapes"}, indent=1))

    from demucs_onnx.ort_runtime import OnnxStreamer
    wav = (0.1 * np.random.default_rng(0).standard_normal(16000 * 2)).astype(np.float32)
    with torch.no_grad():
        s = DemucsStreamer(model, num_frames=args.num_frames)
        ref = torch.cat([s.feed(torch.from_numpy(wav)[None]), s.flush()], 1)[0].numpy()
    out = OnnxStreamer(args.out).process(wav)
    err = float(np.abs(out - ref).max())
    print(f"check: max |onnx - torch| = {err:.2e} on 2 s of noise")
    if err > 1e-4:
        raise SystemExit("ONNX output does not match the PyTorch streamer")


if __name__ == "__main__":
    main()
