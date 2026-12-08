#!/usr/bin/env python3
"""Download released checkpoints / ONNX graphs and verify their SHA-256.

    python scripts/fetch_weights.py                 # everything listed in weights.json
    python scripts/fetch_weights.py lstm_mssnsd_aug.pth denoiser_lstm.onnx denoiser_lstm_init.onnx
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "weights.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="subset of files to fetch (default: all)")
    ap.add_argument("--dest", type=Path, default=REPO_ROOT / "weights")
    args = ap.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    files = manifest["files"]
    wanted = args.files or list(files)
    unknown = [f for f in wanted if f not in files]
    if unknown:
        sys.exit(f"not in {MANIFEST.name}: {unknown}")
    args.dest.mkdir(parents=True, exist_ok=True)
    for name in wanted:
        target = args.dest / name
        expected = files[name]["sha256"]
        if target.exists() and sha256(target) == expected:
            print(f"ok       {name}")
            continue
        url = f"{manifest['base_url']}/{name}"
        print(f"download {name} ({files[name]['bytes'] / 2 ** 20:.1f} MB)")
        tmp = target.with_suffix(target.suffix + ".part")
        try:
            urllib.request.urlretrieve(url, tmp)
            ok = sha256(tmp) == expected
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        if not ok:
            tmp.unlink()
            sys.exit(f"checksum mismatch for {name}")
        tmp.replace(target)
    print(f"weights in {args.dest}")


if __name__ == "__main__":
    main()
