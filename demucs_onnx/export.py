"""ONNX export (opset 9 by default, the constraint of the deployment toolchain).

Streaming export writes two graphs:

* ``<name>.onnx``       one 16 ms hop: ``(frame, *state) -> (out, *next_state)``
* ``<name>_init.onnx``  run once on the first frame: ``frame -> enc_state0..N``

Both carry their timing constants and state layout in the ONNX metadata, which
:class:`demucs_onnx.ort_runtime.OnnxStreamer` reads; no Python-side config needed.
"""
import json
import warnings
from pathlib import Path
from typing import Union

import torch

from .model import SAMPLE_RATE, CausalDemucs
from .streaming import StreamingInit, StreamingStep

DEFAULT_OPSET = 9


def _set_metadata(path: Path, meta: dict) -> None:
    import onnx

    model = onnx.load(str(path))
    del model.metadata_props[:]
    for key, value in meta.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, json.dumps(value)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _export(module, args, path, input_names, output_names, opset):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # tracer warnings about python ints are expected
        torch.onnx.export(module, args, str(path), opset_version=opset,
                          input_names=input_names, output_names=output_names,
                          dynamic_axes=None, do_constant_folding=True, dynamo=False)


@torch.no_grad()
def export_streaming(model: CausalDemucs, out_path: Union[str, Path], num_frames: int = 1,
                     opset: int = DEFAULT_OPSET) -> dict:
    """Export the streaming step and its init graph. Returns the metadata dict."""
    out_path = Path(out_path)
    model = model.eval().cpu()
    step = StreamingStep(model, num_frames=num_frames).eval()
    init = StreamingInit(step).eval()
    names = step.state_names
    frame = torch.zeros(model.chin, step.total_length)
    state = step.initial_state()

    meta = {
        "sample_rate": SAMPLE_RATE,
        "total_length": step.total_length,
        "frame_length": step.frame_length,
        "stride": step.stride,
        "channels": model.chin,
        "rnn": model.cfg.rnn,
        "normalize": model.normalize,
        "state_names": names,
        "state_shapes": {n: list(s) for n, s in step.state_shapes.items()},
        "init_outputs": [f"enc_state{i}" for i in range(model.depth - 1)],
        "algorithmic_latency_ms": 1000 * step.total_length / SAMPLE_RATE,
        "opset": opset,
    }
    _export(step, (frame, *state), out_path, ["frame", *names], ["out", *[f"next_{n}" for n in names]], opset)
    _set_metadata(out_path, meta)
    init_path = out_path.with_name(out_path.stem + "_init.onnx")
    _export(init, (frame,), init_path, ["frame"], meta["init_outputs"], opset)
    _set_metadata(init_path, meta)
    return meta


@torch.no_grad()
def export_offline(model: CausalDemucs, out_path: Union[str, Path], seconds: float = 2.0,
                   opset: int = DEFAULT_OPSET) -> int:
    """Fixed-length whole-utterance graph (the paper's 2 s configuration). Returns its length."""
    model = model.eval().cpu()
    length = model.valid_length(int(seconds * SAMPLE_RATE))
    _export(model, (torch.zeros(1, model.chin, length),), Path(out_path), ["noisy"], ["enhanced"], opset)
    _set_metadata(Path(out_path), {"sample_rate": SAMPLE_RATE, "length": length, "rnn": model.cfg.rnn,
                                   "normalize": model.normalize, "opset": opset})
    return length
