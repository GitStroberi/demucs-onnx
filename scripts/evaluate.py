#!/usr/bin/env python3
"""Evaluate checkpoints on a test set with several inference pipelines.

Pipelines (``--pipelines``):
  noisy         the unprocessed input (reference row)
  offline       whole utterance through the PyTorch model
  torch-stream  reference streaming algorithm (DemucsStreamer), PyTorch
  onnx-stream   exported opset-9 streaming graphs via ONNX Runtime (OnnxStreamer)
  legacy-app    the paper-v1 app.py loop (for comparison only, see demucs_onnx/legacy.py)

Protocols (``--protocols``):
  full          whole utterances (standard; use this)
  crop2s        noisy and clean padded/cropped to 32,085 samples (2 s) before
                enhancement, as the paper-era evaluation.py / streaming_eval.py did

Writes one CSV per checkpoint with per-utterance metrics to ``--out``; aggregate
with ``scripts/summarize.py``.

Example:
  python scripts/evaluate.py --dataset valentini --data-root $DEMUCS_DATA/valentini \
      --checkpoints weights/lstm_mssnsd_aug.pth --pipelines offline,onnx-stream --out results/valentini
"""
import argparse
import csv
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))

from demucs_onnx import DemucsStreamer, load_model  # noqa: E402
from demucs_onnx.data import PairedDataset, valentini_pairs  # noqa: E402
from demucs_onnx.export import export_streaming  # noqa: E402
from demucs_onnx.legacy import legacy_app_loop  # noqa: E402
from demucs_onnx.metrics import compute_all  # noqa: E402

PIPELINES = ("noisy", "offline", "torch-stream", "onnx-stream", "legacy-app")
PROTOCOLS = ("full", "crop2s")
CROP_LENGTH = 32085  # model.valid_length(2 s), the paper's training/eval length
METRICS = ("pesq", "stoi", "csig", "cbak", "covl", "si_sdr")


# ----------------------------------------------------------------- datasets
def load_test_set(args):
    """Returns a list of dicts with noisy/clean paths and optional labels."""
    if args.dataset == "valentini":
        items = [{"noisy": n, "clean": c} for n, c in valentini_pairs(args.data_root, "test")]
        log = Path(args.data_root) / "_download" / "logfiles" / "log_testset.txt"
        if args.valentini_log:
            log = Path(args.valentini_log)
        if log.exists():
            labels = {}
            for line in open(log):
                name, noise, snr = line.split()[:3]
                labels[name] = (noise, float(snr))
            for it in items:
                it["noise"], it["snr_db"] = labels[Path(it["noisy"]).stem]
    elif args.dataset == "mssnsd":
        root = Path(args.data_root)
        manifest = {}
        if (root / "manifest.csv").exists():
            with open(root / "manifest.csv") as f:
                for row in csv.DictReader(f):
                    manifest[row["file"]] = row
        items = []
        for noisy in sorted((root / "noisy").glob("*.wav")):
            it = {"noisy": str(noisy), "clean": str(root / "clean" / noisy.name)}
            if noisy.name in manifest:
                m = manifest[noisy.name]
                it["noise"] = m["noise_source"].rsplit("_", 1)[0]
                it["snr_db"] = float(m["actual_snr_db"])
            items.append(it)
    else:
        raise ValueError(args.dataset)
    if not items:
        raise SystemExit("empty test set")
    return items[: args.limit] if args.limit else items


# ----------------------------------------------------------------- workers
_W = {}


def _init_worker(ckpt, onnx_path):
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    # oneDNN compiles a kernel for every new input shape; with one length per utterance
    # that makes offline inference ~25x slower than the native convolution path.
    torch.backends.mkldnn.enabled = False
    _W["model"] = load_model(ckpt) if ckpt else None
    _W["onnx"] = None
    if onnx_path:
        from demucs_onnx.ort_runtime import OnnxStreamer
        _W["onnx"] = OnnxStreamer(onnx_path, threads=1)
    _W["loader"] = PairedDataset([], None)


def _enhance(pipeline, noisy):
    model = _W["model"]
    if pipeline == "noisy":
        return noisy
    if pipeline == "offline":
        return model(torch.from_numpy(noisy)[None, None])[0, 0].numpy()
    if pipeline == "torch-stream":
        s = DemucsStreamer(model)
        x = torch.from_numpy(noisy)[None]
        return torch.cat([s.feed(x), s.flush()], 1)[0].numpy()
    if pipeline == "onnx-stream":
        return _W["onnx"].process(noisy)
    if pipeline == "legacy-app":
        return legacy_app_loop(model, noisy)
    raise ValueError(pipeline)


def _pad_or_crop(x, n):
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


def _evaluate_item(job):
    item, pipelines, protocols = job
    loader = _W["loader"]
    noisy = loader._load(item["noisy"])[0].numpy()
    clean = loader._load(item["clean"])[0].numpy()
    n = min(len(noisy), len(clean))
    noisy, clean = noisy[:n], clean[:n]
    rows = []
    for protocol in protocols:
        if protocol == "crop2s":
            x, ref = _pad_or_crop(noisy, CROP_LENGTH), _pad_or_crop(clean, CROP_LENGTH)
        else:
            x, ref = noisy, clean
        for pipeline in pipelines:
            t0 = time.perf_counter()
            est = _enhance(pipeline, x)
            elapsed = time.perf_counter() - t0
            if est.shape != ref.shape:
                raise RuntimeError(f"{pipeline}: output length {est.shape} != {ref.shape}")
            row = {"file": Path(item["noisy"]).name, "pipeline": pipeline, "protocol": protocol,
                   "noise": item.get("noise", ""), "snr_db": item.get("snr_db", ""),
                   "seconds": len(ref) / 16000, "proc_seconds": round(elapsed, 4)}
            row.update({k: round(v, 5) for k, v in compute_all(ref, est.astype(np.float64)).items()})
            rows.append(row)
    return rows


def _run_names(checkpoints):
    """CSV/export name per checkpoint: the file stem, or ``<parent>_<stem>`` when stems collide."""
    stems = [Path(c).stem for c in checkpoints]
    names = [f"{Path(c).parent.name}_{Path(c).stem}" if stems.count(Path(c).stem) > 1 else Path(c).stem
             for c in checkpoints]
    if len(set(names)) != len(names):
        raise SystemExit(f"checkpoint names collide: {names}; rename the files")
    return names


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["valentini", "mssnsd"], required=True)
    ap.add_argument("--data-root", required=True, help="valentini root, or an MS-SNSD test set dir "
                    "(noisy/, clean/, manifest.csv) made by make_mssnsd_testset.py")
    ap.add_argument("--checkpoints", nargs="*", default=[])
    ap.add_argument("--pipelines", default="offline,torch-stream,onnx-stream")
    ap.add_argument("--protocols", default="full")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--exports", type=Path, default=REPO_ROOT / "exports",
                    help="where ONNX graphs are exported for onnx-stream")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, help="only the first N utterances (smoke runs)")
    ap.add_argument("--valentini-log", help="log_testset.txt with noise type/SNR per file")
    args = ap.parse_args()

    pipelines = [p for p in args.pipelines.split(",") if p]
    protocols = [p for p in args.protocols.split(",") if p]
    for p in pipelines:
        if p not in PIPELINES:
            raise SystemExit(f"unknown pipeline {p}; choose from {PIPELINES}")
    for p in protocols:
        if p not in PROTOCOLS:
            raise SystemExit(f"unknown protocol {p}; choose from {PROTOCOLS}")
    items = load_test_set(args)
    args.out.mkdir(parents=True, exist_ok=True)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"  # inherited by the spawned workers: one thread each

    runs = list(zip(_run_names(args.checkpoints), args.checkpoints))
    if "noisy" in pipelines:  # model-free reference row, once
        runs.insert(0, ("noisy", None))
    for name, ckpt in runs:
        run_pipes = ["noisy"] if ckpt is None else [p for p in pipelines if p != "noisy"]
        if not run_pipes:
            continue
        onnx_path = None
        if "onnx-stream" in run_pipes:
            args.exports.mkdir(parents=True, exist_ok=True)
            onnx_path = args.exports / f"{name}.onnx"
            export_streaming(load_model(ckpt), onnx_path)  # always: a stale export would go unnoticed
        t0 = time.time()
        jobs = [(it, run_pipes, protocols) for it in items]
        with mp.get_context("spawn").Pool(args.workers, _init_worker, (ckpt, onnx_path)) as pool:
            rows = [r for rs in pool.imap(_evaluate_item, jobs, chunksize=4) for r in rs]
        out_csv = args.out / f"{name}.csv"
        if out_csv.exists():  # keep earlier rows for pipeline/protocol pairs not rerun here
            rerun = {(r["pipeline"], r["protocol"]) for r in rows}
            with open(out_csv, newline="") as f:
                kept = [r for r in csv.DictReader(f) if (r["pipeline"], r["protocol"]) not in rerun]
            rows = kept + rows
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n{name}: {len(items)} utterances, {time.time() - t0:.0f} s -> {out_csv}")
        for protocol in protocols:
            for pipeline in run_pipes:
                sel = [r for r in rows if r["pipeline"] == pipeline and r["protocol"] == protocol]
                means = "  ".join(f"{m.upper()} {np.mean([r[m] for r in sel]):.3f}" for m in METRICS)
                print(f"  {pipeline:13s} {protocol:7s} {means}")


if __name__ == "__main__":
    main()
