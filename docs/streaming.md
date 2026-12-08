# How the streaming export works

| | samples @16 kHz | ms |
|---|---|---|
| hop (input consumed / output produced per call) | 256 | 16 |
| model window (`valid_length(1)`, one latent step) | 597 | 37.3 |
| resampler look-ahead | 64 | 4 |
| **algorithmic latency** (input needed before the first output sample) | **661** | **41.3** |

The LSTM/GRU is causal, but the convolutional U-Net is not sample-causal. A hop's 256 output
samples are computed from a 661-sample window that extends 405 samples (25 ms) beyond the end of
that hop. Latency is therefore 41.3 ms plus compute time, not the 16 ms hop. The original causal
Denoiser has the same structure (37 ms frame + 3 ms look-ahead).

`demucs_onnx.export.export_streaming()` writes two graphs:

- `<name>.onnx` processes one hop: `(frame[1,661], *state) -> (out[1,256], *next_state)`. The
  state holds:
  - 4 encoder caches
  - 5 transposed-convolution overlaps
  - 2 resampler buffers
  - the LSTM (h, c) or the GRU h
  - the running variance and frame count
- `<name>_init.onnx` runs once on the first frame and returns the initial encoder caches. Starting
  from zero encoder state is *not* equivalent, because the error persists through the RNN state.

Both graphs use only Conv, ConvTranspose, LSTM/GRU, Slice, Concat and elementwise ops, with static
shapes. The timing constants and the state layout are stored in the ONNX metadata.
`demucs_onnx.ort_runtime.OnnxStreamer` handles the buffering and state, and its output does not
depend on the chunk size.
