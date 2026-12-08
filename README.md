# demucs-onnx

Real-time speech denoising with a causal [Demucs](https://github.com/facebookresearch/denoiser)
(LSTM or GRU bottleneck), exported to **ONNX opset 9** and run frame by frame with ONNX Runtime.
The streaming graphs match the PyTorch reference streamer to ~1e-6, with 41 ms algorithmic
latency and ~4.5 ms of compute per 16 ms hop on one CPU thread.

Accompanies the chapter *Compact Real-Time Speech Enhancement for ONNX* (CCIS, Springer 2026,
[doi:10.1007/978-3-032-12478-4_4](https://doi.org/10.1007/978-3-032-12478-4_4)). The code as
published is at tag [`paper-v1`](../../tree/paper-v1); see the [changelog](CHANGELOG.md).

## Install

```bash
conda env create -f environment.yml && conda activate demucs-onnx   # or: pip install -r requirements.txt && pip install -e .
python scripts/fetch_weights.py                                      # checkpoints + ONNX graphs from the release
```

## Use

```bash
python app/demo.py --model weights/denoiser_lstm.onnx --input noisy.wav --output enhanced.wav
python app/demo.py --model weights/denoiser_lstm.onnx      # live mic -> speakers GUI (needs the [app] extras)
```

```python
from demucs_onnx.ort_runtime import OnnxStreamer
streamer = OnnxStreamer("weights/denoiser_lstm.onnx")   # numpy + onnxruntime only
for chunk in audio_chunks:                              # float32, 16 kHz, any chunk size
    out = streamer.feed(chunk)
tail = streamer.flush()
```

How the streaming export works: [docs/streaming.md](docs/streaming.md).

## Results

Valentini (VoiceBank-DEMAND) test set, 824 full utterances, PESQ-wb / STOI:

| Model | Offline | Streaming ONNX |
|---|---|---|
| noisy input | 1.971 / 0.921 | |
| lstm_valentini_aug | 2.899 / 0.946 | 2.709 / 0.938 |
| gru_valentini_aug | 2.890 / 0.946 | 2.730 / 0.939 |
| lstm_mssnsd_aug ¹ | 2.972 / 0.948 | 2.787 / 0.939 |
| gru_mssnsd_aug ¹ | 2.954 / 0.948 | 2.803 / 0.940 |

¹ Fine-tuned with MS-SNSD noise, which includes the Valentini test noises, so not a held-out result.

**Limitation:** all models were trained on VCTK speakers only and do not generalise to other
speech corpora. On an MS-SNSD test set they make the audio worse than the noisy input.

All metrics, models and test sets, with the analysis: [results/](results/README.md).

## Train, evaluate, export

See [docs/reproduce.md](docs/reproduce.md). Run `pytest -q` for the tests (~1 min on CPU).

## License and citation

CC BY-NC 4.0, inherited from [facebookresearch/denoiser](https://github.com/facebookresearch/denoiser).
To cite, use [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button).
