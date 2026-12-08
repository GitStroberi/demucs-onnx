import numpy as np
import onnx
import pytest
import torch

from conftest import random_model
from demucs_onnx import DemucsStreamer
from demucs_onnx.export import export_offline, export_streaming
from demucs_onnx.ort_runtime import OnnxStreamer


@pytest.fixture(scope="module", params=["lstm", "gru"])
def exported(request, tmp_path_factory):
    model = random_model(request.param)
    path = tmp_path_factory.mktemp(request.param) / "denoiser.onnx"
    export_streaming(model, path)
    return model, path


def test_graphs_are_opset9(exported):
    _, path = exported
    for p in (path, path.with_name("denoiser_init.onnx")):
        graph = onnx.load(str(p))
        onnx.checker.check_model(graph)
        assert graph.opset_import[0].version == 9


def test_onnx_matches_torch_streamer(exported):
    model, path = exported
    wav = torch.randn(1, 16000) * 0.1
    with torch.no_grad():
        s = DemucsStreamer(model)
        ref = torch.cat([s.feed(wav), s.flush()], 1)[0].numpy()
    out = OnnxStreamer(path).process(wav.numpy()[0])
    assert out.shape == ref.shape
    np.testing.assert_allclose(out, ref, atol=1e-5, rtol=1e-4)


def test_onnx_chunk_size_invariance(exported):
    _, path = exported
    rng = np.random.default_rng(0)
    wav = (0.1 * rng.standard_normal(9000)).astype(np.float32)
    streamer = OnnxStreamer(path)
    whole = streamer.process(wav)
    streamer.reset()
    parts, i = [], 0
    while i < len(wav):
        n = int(rng.integers(1, 1500))
        parts.append(streamer.feed(wav[i: i + n]))
        i += n
    parts.append(streamer.flush())
    np.testing.assert_array_equal(np.concatenate(parts, 1)[0], whole)


def test_offline_export_matches_torch(tmp_path):
    import onnxruntime as ort

    model = random_model("lstm")
    length = export_offline(model, tmp_path / "offline.onnx", seconds=0.5)
    x = (0.1 * np.random.default_rng(0).standard_normal((1, 1, length))).astype(np.float32)
    out = ort.InferenceSession(str(tmp_path / "offline.onnx")).run(None, {"noisy": x})[0]
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(out, ref, atol=1e-5, rtol=1e-4)
