# Changes since `paper-v1`

## Streaming ONNX path rewritten

The old `app.py`/`inference.py` loop:
- decoded every 597-sample window on its own, without the transposed-convolution overlap or the
  resampler buffers;
- added the latent to the decoder input twice;
- kept the last 256 samples, which have no future context.

On Valentini it scores PESQ 1.5–2.1, against 2.6–2.8 for the new exact streaming. It is kept
as `demucs_onnx/legacy.py` (pipeline `legacy-app`) only for that comparison.

## Fixes

- `forward(normalize=True)` now rescales its output.
- The streamer feeds the `batch_first` RNN with the correct layout. Before, only
  `num_frames=1` worked.
- `flush()` keeps the streaming state.
- `scripts/benchmark.py` replaces `test_streaming.py`, which crashed.

## Evaluation

- Full utterances by default. The paper-era scripts cropped every test file to 2 s. 68% of the
  Valentini test files are longer, so 24% of the test audio went unscored. The old protocol is
  still available as `--protocols crop2s`, and with it the checkpoints reproduce the paper's
  Tables 1–2.
- Metric errors raise instead of turning into NaN.

## Repository

- One model class for LSTM and GRU.
- Package layout, configs, tests and a cross-platform environment.
- Weights moved out of git into the GitHub release.
