import pytest
import torch

from conftest import checkpoint, random_model
from demucs_onnx import DemucsStreamer, StreamingStep, load_model


def run_step(model, wav, num_frames=1):
    step = StreamingStep(model, num_frames=num_frames)
    T, S = step.total_length, step.stride
    state = step.initial_state(wav[:, :T])
    outs, k = [], 0
    while k * S + T <= wav.shape[1]:
        out, *state = step(wav[:, k * S: k * S + T], *state)
        outs.append(out)
        k += 1
    return torch.cat(outs, 1)


@pytest.mark.parametrize("rnn", ["lstm", "gru"])
@pytest.mark.parametrize("num_frames", [1, 2])
def test_step_matches_reference_streamer(rnn, num_frames):
    model = random_model(rnn)
    wav = torch.randn(1, 16000) * 0.1
    ref = DemucsStreamer(model, num_frames=num_frames).feed(wav)
    out = run_step(model, wav, num_frames)
    assert ref.shape[1] > 0 and out.shape[1] >= ref.shape[1]
    torch.testing.assert_close(out[:, : ref.shape[1]], ref, rtol=1e-4, atol=1e-5)


def test_zero_encoder_state_is_not_equivalent():
    """Documents why StreamingInit exists: zero encoder state changes the output."""
    model = random_model("lstm")
    wav = torch.randn(1, 8000) * 0.1
    step = StreamingStep(model)
    ref = run_step(model, wav)
    state, outs = step.initial_state(), []
    for k in range(ref.shape[1] // step.stride):
        out, *state = step(wav[:, k * step.stride: k * step.stride + step.total_length], *state)
        outs.append(out)
    assert (torch.cat(outs, 1) - ref).abs().max() > 1e-4


@pytest.mark.parametrize("rnn", ["lstm", "gru"])
def test_streamer_chunking_invariance(rnn):
    model = random_model(rnn)
    wav = torch.randn(1, 12000) * 0.1
    whole = DemucsStreamer(model)
    a = torch.cat([whole.feed(wav), whole.flush()], 1)
    chunked = DemucsStreamer(model)
    parts = [chunked.feed(c) for c in torch.split(wav, 777, dim=1)] + [chunked.flush()]
    torch.testing.assert_close(torch.cat(parts, 1), a)
    assert a.shape == wav.shape


def test_trained_streaming_close_to_offline():
    model = load_model(checkpoint("lstm_mssnsd_aug.pth"))
    torch.manual_seed(0)
    wav = torch.randn(1, 3 * 16000) * 0.1
    s = DemucsStreamer(model)
    stream = torch.cat([s.feed(wav), s.flush()], 1)
    offline = model(wav[None])[0]
    assert (offline - stream).norm() / offline.norm() < 0.05
