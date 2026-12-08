import pytest
import torch

from conftest import checkpoint, random_model
from demucs_onnx import load_model, save_model


@pytest.mark.parametrize("rnn", ["lstm", "gru"])
def test_output_length_matches_input(rnn):
    model = random_model(rnn)
    for length in (597, 1000, 16000, 32085):
        assert model(torch.randn(1, 1, length)).shape == (1, 1, length)


def test_valid_length_is_fixed_point():
    model = random_model("lstm")
    assert model.valid_length(1) == 597          # one latent step = streaming frame
    assert model.valid_length(32000) == 32085    # the paper's 2 s training length
    for n in (597, 32085):
        assert model.valid_length(n) == n
    assert model.total_stride == 256


def test_internal_normalisation_equals_external():
    """normalize=True must equal the paper's external normalisation around normalize=False."""
    model = random_model("lstm")
    raw = random_model("lstm")
    raw.normalize = False
    x = torch.randn(2, 1, 32085) * 0.3
    std = x.std(dim=-1, keepdim=True)
    expected = raw(x / (std + 1e-3)) * std
    torch.testing.assert_close(model(x), expected, rtol=1e-5, atol=1e-6)


def test_normalised_output_has_input_scale():
    """Regression: the paper-era forward() divided by std but never multiplied back."""
    model = random_model("lstm")
    x = torch.randn(1, 1, 16000)
    ratio = model(100 * x).abs().mean() / model(x).abs().mean()
    assert 90 < ratio < 110


@pytest.mark.parametrize("rnn", ["lstm", "gru"])
def test_save_load_roundtrip(tmp_path, rnn):
    model = random_model(rnn)
    save_model(model, tmp_path / "m.pth")
    loaded = load_model(tmp_path / "m.pth")
    assert loaded.cfg == model.cfg
    x = torch.randn(1, 1, 4000)
    torch.testing.assert_close(loaded(x), model(x))


@pytest.mark.parametrize("name,rnn", [("lstm_mssnsd_aug.pth", "lstm"), ("gru_mssnsd_aug.pth", "gru")])
def test_published_checkpoints_load(name, rnn):
    model = load_model(checkpoint(name))
    assert model.cfg.rnn == rnn and model.normalize
