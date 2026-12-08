#!/usr/bin/env python3
"""Build a seeded, reproducible MS-SNSD noisy test set.

Do not use MS-SNSD's own ``noisyspeech_synthesizer.py`` for this: its output folders
are hard-coded to ``*_training`` and it would overwrite the training set.

Mixing reproduces MS-SNSD's ``audiolib.snr_mixer`` exactly, including its known
square-root bug: the *actual* SNR is half the nominal one (nominal 0/10/20/30/40 dB
-> actual 0/5/10/15/20 dB). We keep the bug so the test distribution matches the
training data generated with the same code, and record both values.

Example:
    python scripts/make_mssnsd_testset.py --root $DEMUCS_DATA/MS-SNSD --out $DEMUCS_DATA/MS-SNSD/testset_seed0
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf

NOMINAL_SNRS = (0, 10, 20, 30, 40)


def snr_mixer(clean: np.ndarray, noise: np.ndarray, snr: float):
    """Verbatim port of MS-SNSD audiolib.snr_mixer (both normalised to -25 dBFS)."""
    clean = clean * (10 ** (-25 / 20) / (clean ** 2).mean() ** 0.5)
    rmsclean = (clean ** 2).mean() ** 0.5
    noise = noise * (10 ** (-25 / 20) / (noise ** 2).mean() ** 0.5)
    rmsnoise = (noise ** 2).mean() ** 0.5
    noisescalar = np.sqrt(rmsclean / (10 ** (snr / 20)) / rmsnoise)
    noise = noise * noisescalar
    return clean, noise, clean + noise


def read_mono(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float64")
    if sr != 16000:
        raise ValueError(f"{path}: expected 16 kHz, got {sr}")
    return x if x.ndim == 1 else x.mean(axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, type=Path, help="MS-SNSD checkout (has clean_test/, noise_test/)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--num", type=int, default=400, help="utterances (each used once, SNRs balanced)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    cleans = sorted((args.root / "clean_test").glob("*.wav"))
    noises = sorted((args.root / "noise_test").glob("*.wav"))
    if not cleans or not noises:
        raise SystemExit(f"no clean_test/noise_test wavs under {args.root}")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} exists and is not empty; refusing to overwrite")
    chosen = rng.choice(len(cleans), size=min(args.num, len(cleans)), replace=False)
    (args.out / "noisy").mkdir(parents=True)
    (args.out / "clean").mkdir()

    rows = []
    for i, ci in enumerate(sorted(chosen)):
        clean = read_mono(cleans[ci])
        noise_path = noises[rng.integers(len(noises))]
        noise = read_mono(noise_path)
        while len(noise) < len(clean):  # MS-SNSD concatenates noise until long enough
            noise = np.concatenate([noise, read_mono(noises[rng.integers(len(noises))])])
        offset = int(rng.integers(0, len(noise) - len(clean) + 1))
        noise = noise[offset: offset + len(clean)]
        nominal = NOMINAL_SNRS[i % len(NOMINAL_SNRS)]
        clean_n, noise_n, noisy = snr_mixer(clean, noise, nominal)
        name = f"{i:04d}_snr{nominal:02d}_{cleans[ci].stem}.wav"
        sf.write(str(args.out / "noisy" / name), noisy.astype(np.float32), 16000, subtype="FLOAT")
        sf.write(str(args.out / "clean" / name), clean_n.astype(np.float32), 16000, subtype="FLOAT")
        actual = 10 * np.log10((clean_n ** 2).sum() / (noise_n ** 2).sum())
        rows.append({"file": name, "clean_source": cleans[ci].name, "noise_source": noise_path.name,
                     "noise_offset": offset, "nominal_snr_db": nominal, "actual_snr_db": round(actual, 3)})
    with open(args.out / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} pairs to {args.out} (seed {args.seed})")


if __name__ == "__main__":
    main()
