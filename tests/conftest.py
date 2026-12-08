import os
from pathlib import Path

import pytest
import torch

from demucs_onnx import CausalDemucs

# Optional: directory with the published checkpoints (lstm_mssnsd_aug.pth, ...).
CKPT_DIR = Path(os.environ.get("DEMUCS_CKPT_DIR", Path(__file__).resolve().parents[1] / "weights"))


@pytest.fixture(autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


def random_model(rnn: str, seed: int = 0, **kw) -> CausalDemucs:
    torch.manual_seed(seed)
    return CausalDemucs(rnn=rnn, **kw).eval()


def checkpoint(name: str) -> Path:
    path = CKPT_DIR / name
    if not path.exists():
        pytest.skip(f"checkpoint {path} not available (set DEMUCS_CKPT_DIR)")
    return path
