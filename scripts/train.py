#!/usr/bin/env python
"""Train a causal Demucs from a YAML config.

    python scripts/train.py --config configs/valentini_aug.yaml [--data-root ...] [--out ...]
"""
import argparse
import copy
import csv
import dataclasses
import datetime
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":  # allow running without the editable install
    sys.path.insert(0, str(REPO_ROOT))

from demucs_onnx.augment import build_augment  # noqa: E402
from demucs_onnx.data import (PairedDataset, mssnsd_pairs, mssnsd_utterance,  # noqa: E402
                              split_by_group, valentini_pairs, valentini_speaker)
from demucs_onnx.losses import CombinedLoss, time_domain_l1  # noqa: E402
from demucs_onnx.model import CausalDemucs, DemucsConfig, load_model, save_model  # noqa: E402

SAMPLE_RATE = 16000

DEFAULTS = {
    "dataset": "valentini",
    "data_root": None,
    "out_dir": None,
    "init_from": None,
    "seed": 0,
    "model": {},
    "segment_seconds": 2.0,
    "batch_size": 32,
    "epochs": 1,
    "lr": 3e-4,
    "betas": [0.9, 0.999],
    "eta_min": 1e-6,
    "grad_clip": 1.0,
    "augment": False,
    "val_fraction": 0.2,
    "num_workers": 4,
    "max_steps": None,
    "tensorboard": True,
    "device": None,
}

DATASETS = {
    "valentini": ("valentini", lambda root: valentini_pairs(root, "train"), valentini_speaker),
    "mssnsd": ("MS-SNSD", mssnsd_pairs, mssnsd_utterance),
}


def _git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                             text=True, check=True)
        return out.stdout.strip() or None
    except Exception:
        return None


def resolve_config(cfg: dict, config_stem: str = "run") -> dict:
    cfg = {**copy.deepcopy(DEFAULTS), **copy.deepcopy(cfg)}
    if cfg["dataset"] not in DATASETS:
        raise ValueError(f"dataset must be one of {list(DATASETS)}, got {cfg['dataset']!r}")
    if cfg["data_root"] is None:
        cfg["data_root"] = os.path.join(os.environ.get("DEMUCS_DATA", "data"),
                                        DATASETS[cfg["dataset"]][0])
    if cfg["out_dir"] is None:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        cfg["out_dir"] = os.path.join("runs", f"{config_stem}_{stamp}")
    cfg["data_root"], cfg["out_dir"] = str(cfg["data_root"]), str(cfg["out_dir"])
    if cfg["device"] is None:
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    return cfg


def run_epoch(model, loader, criterion, device, optimizer=None, augment=None, grad_clip=1.0,
              step_budget=None, writer=None, global_step=0, desc="Training"):
    """One pass over ``loader``. Trains if ``optimizer`` is given, else evaluates.

    Returns (mean loss, mean L1, global_step). Means are per sample over the samples seen.
    """
    training = optimizer is not None
    model.train(training)
    total, total_l1, n = 0.0, 0.0, 0
    bar = tqdm(loader, desc=desc, leave=False)
    with torch.set_grad_enabled(training):
        for noisy, clean in bar:
            if training and step_budget is not None and global_step >= step_budget:
                break
            noisy, clean = noisy.to(device), clean.to(device)
            if training and augment is not None:
                noise = noisy - clean
                sources = augment(torch.stack([noise, clean]))
                noise, clean = sources[0], sources[1]
                noisy = noise + clean
            enhanced = model(noisy)  # the model normalises internally
            loss = criterion(enhanced, clean)
            l1 = time_domain_l1(enhanced, clean)
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()
                global_step += 1
                if writer is not None:
                    writer.add_scalars("Loss/Iteration", {"Train Total": loss.item(),
                                                          "Train L1": l1.item()}, global_step)
            bs = noisy.size(0)
            total += loss.item() * bs
            total_l1 += l1.item() * bs
            n += bs
            bar.set_postfix(total_loss=loss.item(), l1_loss=l1.item())
    n = max(n, 1)
    return total / n, total_l1 / n, global_step


def train(cfg: dict) -> Path:
    """Run training; returns the path of the best checkpoint."""
    cfg = resolve_config(cfg)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = torch.device(cfg["device"])

    # ---- model
    init_from = cfg["init_from"]
    if init_from is not None:
        if not Path(init_from).is_file():
            raise FileNotFoundError(f"init_from checkpoint not found: {init_from}")
        model = load_model(init_from)
        # Only keys the config sets explicitly are checked; the rest come from the checkpoint.
        ckpt_cfg = dataclasses.asdict(model.cfg)
        conflicts = {k: (v, ckpt_cfg.get(k)) for k, v in cfg["model"].items() if ckpt_cfg.get(k) != v}
        if conflicts:
            raise ValueError(f"config 'model' conflicts with {init_from} (config, checkpoint): {conflicts}; "
                             "pick a matching init_from or drop the keys")
        print(f"Initialised from {init_from}")
    else:
        model = CausalDemucs(DemucsConfig(**cfg["model"]))
    model.to(device)
    cfg["model"] = dataclasses.asdict(model.cfg)

    # ---- data
    _, pairs_fn, group_fn = DATASETS[cfg["dataset"]]
    pairs = pairs_fn(cfg["data_root"])
    train_pairs, val_pairs = split_by_group(pairs, group_fn, cfg["val_fraction"], cfg["seed"])
    if not train_pairs or not val_pairs:
        raise ValueError("Train or validation split is empty; check data and val_fraction")
    n_groups = lambda ps: len({group_fn(p) for p in ps})  # noqa: E731
    print(f"train: {len(train_pairs)} pairs / {n_groups(train_pairs)} groups; "
          f"val: {len(val_pairs)} pairs / {n_groups(val_pairs)} groups")
    segment = model.valid_length(int(cfg["segment_seconds"] * SAMPLE_RATE))
    train_loader = torch.utils.data.DataLoader(
        PairedDataset(train_pairs, segment, SAMPLE_RATE, random_crop=True),
        batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"],
        pin_memory=device.type == "cuda", drop_last=len(train_pairs) > cfg["batch_size"])
    val_loader = torch.utils.data.DataLoader(
        PairedDataset(val_pairs, segment, SAMPLE_RATE, random_crop=False),
        batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"],
        pin_memory=device.type == "cuda")

    # ---- optim
    augment = None
    if cfg["augment"]:
        augment = build_augment(cfg["augment"] if isinstance(cfg["augment"], dict) else {})
        if augment is not None:
            augment.to(device)
            print("Augmentations:", [type(m).__name__ for m in augment])
    criterion = CombinedLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"], eta_min=cfg["eta_min"])

    # ---- outputs
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    writer = None
    if cfg["tensorboard"]:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(out_dir / "tb"))
    commit = _git_commit()
    best_path, last_path = out_dir / "best.pth", out_dir / "last.pth"
    best = math.inf
    global_step = 0

    with open(out_dir / "metrics.csv", "w", newline="") as mf:
        csv_w = csv.writer(mf)
        csv_w.writerow(["epoch", "train_loss", "train_l1", "val_loss", "val_l1"])
        for epoch in range(1, cfg["epochs"] + 1):
            tr_loss, tr_l1, global_step = run_epoch(
                model, train_loader, criterion, device, optimizer, augment, cfg["grad_clip"],
                cfg["max_steps"], writer, global_step, desc=f"Train {epoch}")
            scheduler.step()
            va_loss, va_l1, _ = run_epoch(model, val_loader, criterion, device, desc=f"Val {epoch}")
            print(f"epoch {epoch}/{cfg['epochs']} train {tr_loss:.4f} (L1 {tr_l1:.4f}) "
                  f"val {va_loss:.4f} (L1 {va_l1:.4f}) lr {scheduler.get_last_lr()[0]:.2e}")
            csv_w.writerow([epoch, tr_loss, tr_l1, va_loss, va_l1])
            mf.flush()
            if writer is not None:
                writer.add_scalars("Loss/Epoch", {"Train Total": tr_loss, "Train L1": tr_l1,
                                                  "Val Total": va_loss, "Val L1": va_l1}, epoch)
            extra = dict(epoch=epoch, val_loss=va_loss, train_config=cfg, git_commit=commit)
            if va_loss < best:
                best = va_loss
                save_model(model, best_path, **extra)
            save_model(model, last_path, **extra)
            if cfg["max_steps"] is not None and global_step >= cfg["max_steps"]:
                print(f"Reached max_steps={cfg['max_steps']}; stopping.")
                break
    if writer is not None:
        writer.close()
    return best_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-root")
    ap.add_argument("--out")
    ap.add_argument("--init-from")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--device")
    ap.add_argument("--seed", type=int)
    args = ap.parse_args(argv)
    with open(args.config) as f:
        cfg = yaml.safe_load(f) or {}
    for key, val in [("data_root", args.data_root), ("out_dir", args.out),
                     ("init_from", args.init_from), ("epochs", args.epochs),
                     ("max_steps", args.max_steps), ("device", args.device), ("seed", args.seed)]:
        if val is not None:
            cfg[key] = val
    cfg = resolve_config(cfg, Path(args.config).stem)
    best = train(cfg)
    print("Best checkpoint:", best)


if __name__ == "__main__":
    main()
