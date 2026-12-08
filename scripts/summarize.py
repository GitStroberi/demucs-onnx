#!/usr/bin/env python3
"""Aggregate scripts/evaluate.py CSVs into mean tables (Markdown + CSV).

    python scripts/summarize.py results/valentini results/mssnsd --out results/summary.md
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ("pesq", "stoi", "csig", "cbak", "covl", "si_sdr")
ORDER = ["noisy", "lstm_valentini_noaug", "lstm_valentini_aug", "lstm_mssnsd_noaug", "lstm_mssnsd_aug",
         "gru_valentini_aug", "gru_mssnsd_noaug", "gru_mssnsd_aug",
         "app_shipped_apr2025", "lstm_valentini_aug_apr2025"]
PIPE_ORDER = ["noisy", "offline", "torch-stream", "onnx-stream", "legacy-app"]


def _key(name):
    return (ORDER.index(name) if name in ORDER else len(ORDER), name)


def summarize(result_dir: Path):
    rows = []
    for path in sorted(result_dir.glob("*.csv"), key=lambda p: _key(p.stem)):
        with open(path) as f:
            for r in csv.DictReader(f):
                r["checkpoint"] = path.stem
                rows.append(r)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["protocol"], r["checkpoint"], r["pipeline"])].append(r)
    out = []
    for (protocol, ckpt, pipe), rs in sorted(groups.items(), key=lambda kv: (
            kv[0][0], _key(kv[0][1]), PIPE_ORDER.index(kv[0][2]))):
        audio = sum(float(r["seconds"]) for r in rs)
        proc = sum(float(r["proc_seconds"]) for r in rs)
        entry = {"dataset": result_dir.name, "protocol": protocol, "checkpoint": ckpt, "pipeline": pipe,
                 "n": len(rs)}
        entry.update({m: float(np.mean([float(r[m]) for r in rs])) for m in METRICS})
        entry["rtf_1thread"] = proc / audio if pipe != "noisy" else 0.0
        out.append(entry)
    return out


def to_markdown(entries):
    lines = []
    for (dataset, protocol) in dict.fromkeys((e["dataset"], e["protocol"]) for e in entries):
        sel = [e for e in entries if e["dataset"] == dataset and e["protocol"] == protocol]
        lines += [f"### {dataset} — {protocol} (n={sel[0]['n']})", "",
                  "| checkpoint | pipeline | PESQ | STOI | CSIG | CBAK | COVL | SI-SDR |",
                  "|---|---|---|---|---|---|---|---|"]
        for e in sel:
            lines.append(f"| {e['checkpoint']} | {e['pipeline']} | {e['pesq']:.3f} | {e['stoi']:.3f} | "
                         f"{e['csig']:.3f} | {e['cbak']:.3f} | {e['covl']:.3f} | {e['si_sdr']:.2f} |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/summary.md"))
    args = ap.parse_args()
    entries = [e for d in args.dirs for e in summarize(d)]
    args.out.write_text(to_markdown(entries))
    with open(args.out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(entries[0]))
        w.writeheader()
        for e in entries:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()})
    print(args.out.read_text())


if __name__ == "__main__":
    main()
