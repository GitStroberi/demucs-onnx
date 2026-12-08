# demucs-onnx

Real-time, causal speech enhancement (denoising) based on Facebook Research's
[Denoiser / Demucs](https://github.com/facebookresearch/denoiser), packaged for
deployment as **ONNX opset 9** graphs that run frame-by-frame with ONNX Runtime.

- Causal Demucs (H=48, depth 5, K=8, S=4, U=4) with an **LSTM or GRU** bottleneck.
- **Streaming export that is exact:** two small, fixed-shape opset-9 graphs that reproduce the
  reference PyTorch streaming algorithm to ~1e-6. Each 16 ms hop carries its state explicitly
  (convolution overlap, resampler buffers, RNN state, running normalisation).
- Numpy-only runtime (`OnnxStreamer`), a file/GUI demo, training with leak-free validation
  splits, and an evaluation harness that scores every inference path on full utterances.

This code accompanies the chapter *Compact Real-Time Speech Enhancement for ONNX*
(CCIS, Springer 2026, [doi:10.1007/978-3-032-12478-4_4](https://doi.org/10.1007/978-3-032-12478-4_4)).
**The code as it was at publication time is preserved at tag [`paper-v1`](../../tree/paper-v1).**
The rest of this README describes the current version. See [Changes since `paper-v1`](#changes-since-paper-v1).

## Install

```bash
conda env create -f environment.yml          # or: pip install -r requirements.txt && pip install -e .
conda activate demucs-onnx
python scripts/fetch_weights.py              # checkpoints + ONNX graphs from the GitHub release
pytest -q                                    # ~1 min on CPU
```

## Quick start

Enhance a file with ONNX Runtime only:

```bash
python app/demo.py --model weights/denoiser_lstm.onnx --input noisy.wav --output enhanced.wav
```

Live microphone → speakers with waveforms and spectrograms (`pip install sounddevice PyQt5 pyqtgraph`):

```bash
python app/demo.py --model weights/denoiser_lstm.onnx
```

From Python:

```python
from demucs_onnx.ort_runtime import OnnxStreamer
streamer = OnnxStreamer("weights/denoiser_lstm.onnx")   # loads denoiser_lstm_init.onnx too
for chunk in audio_chunks:                              # float32, 16 kHz, any chunk size
    out = streamer.feed(chunk)                          # (1, n) enhanced samples, n may be 0
tail = streamer.flush()
```

## How the streaming works

| | samples @16 kHz | ms |
|---|---|---|
| hop (new input consumed / output produced per call) | 256 | 16 |
| model window (`valid_length(1)`, one latent step) | 597 | 37.3 |
| resampler look-ahead | 64 | 4 |
| **algorithmic latency** (input needed before the first output sample) | **661** | **41.3** |

The LSTM/GRU is causal, but the convolutional U-Net is not sample-causal. A hop's 256 output
samples are computed from a 661-sample window that extends 405 samples (25 ms) beyond the end of
that hop. Latency is therefore 41.3 ms plus compute time, as for the original causal Denoiser
(37 ms frame + 3 ms look-ahead), not the 16 ms hop.

`export_streaming()` writes:

- `<name>.onnx`: one hop, `(frame[1,661], *state) -> (out[1,256], *next_state)`. The state covers
  4 encoder caches, 5 transposed-convolution overlaps, 2 resampler buffers, the LSTM (h, c) or GRU h,
  and the running variance and frame count.
- `<name>_init.onnx`: runs once on the first frame and returns the initial encoder caches. Zero
  encoder state is *not* equivalent: the error persists through the RNN state.

Both graphs use only Conv, ConvTranspose, LSTM/GRU, Slice, Concat and elementwise ops, with static
shapes. Timing constants and the state layout are stored in the ONNX metadata.

## Results

All numbers are means over the test set, with PESQ-wb, STOI, the composite CSIG/CBAK/COVL
measures and SI-SDR (dB). Per-utterance CSVs are in [`results/`](results/), and every table
(including the paper-protocol 2 s crop) is in [`results/summary.md`](results/summary.md).
Model names: `<rnn>_<training data>_<aug|noaug>`. The `mssnsd` models start from
`lstm_valentini_aug` / `gru_valentini_aug`. They are then fine-tuned on new mixtures of the same VCTK
training speech with MS-SNSD training noise, as data augmentation (new noise, same speakers);
see [Reproduce](#reproduce).

### Valentini (VoiceBank-DEMAND) test set, 824 full utterances

| Model | Offline PESQ | Offline STOI | Offline SI-SDR | **Streaming ONNX** PESQ | STOI | SI-SDR |
|---|---|---|---|---|---|---|
| noisy input | 1.971 | 0.921 | 8.44 | | | |
| lstm_valentini_noaug | 2.793 | 0.943 | 17.59 | 2.667 | 0.935 | 16.29 |
| lstm_valentini_aug | 2.899 | 0.946 | 17.52 | 2.709 | 0.938 | 15.45 |
| gru_valentini_aug | 2.890 | 0.946 | 17.81 | 2.730 | 0.939 | 16.10 |
| lstm_mssnsd_noaug ¹ | 2.885 | 0.944 | 17.40 | 2.733 | 0.936 | 16.42 |
| lstm_mssnsd_aug ¹ | 2.972 | 0.948 | 18.08 | 2.787 | 0.939 | 16.42 |
| gru_mssnsd_noaug ¹ | 2.893 | 0.945 | 17.56 | 2.745 | 0.936 | 16.52 |
| gru_mssnsd_aug ¹ | 2.954 | 0.948 | 18.18 | 2.803 | 0.940 | 16.67 |

¹ **Not a held-out result.** The Valentini test noises (bus, cafe, living, office, psquare) are
DEMAND recordings that also appear in MS-SNSD's `noise_train` (`Bus_1`, `Cafe_1`, `LivingRoom_1`,
`Office_1`, `Square_1`). The `mssnsd` models have heard these test noises. The
`valentini` rows are the clean comparison.

- **Streaming vs offline.** Streaming is causal at 41.3 ms algorithmic latency and costs about
  0.13–0.19 PESQ against offline processing of the whole utterance. The ONNX graphs reproduce the
  PyTorch streaming reference to ~1e-6 per sample: the mean metrics of `onnx-stream` and
  `torch-stream` agree within 0.003 (see `results/summary.md`).
- **Paper protocol.** With the paper-era protocol (offline, every file cropped or padded to 2 s,
  `--protocols crop2s`) the checkpoints reproduce the offline numbers of the paper's Tables 1–2.

### Old app loop vs exact streaming (Valentini, full utterances)

| Model | Offline | **Streaming ONNX (this repo)** | Old `app.py` loop (`paper-v1`) |
|---|---|---|---|
| lstm_mssnsd_aug | 2.972 | **2.787** | 1.997 |
| lstm_valentini_aug | 2.899 | **2.709** | 1.518 |
| checkpoint the old ONNX files were exported from | 2.879 | **2.647** | 2.083 |

The values are PESQ; the noisy input scores 1.971. The old loop decoded each window on its own
(see [Changes](#changes-since-paper-v1)), so it lost most of the improvement. For some models it
scored below the unprocessed input.

### MS-SNSD test set (400 mixtures, 0–20 dB SNR, unseen speech and noise)

Generated with `scripts/make_mssnsd_testset.py` (seed 0) from MS-SNSD's `clean_test` and `noise_test`.

| Model | PESQ | STOI | SI-SDR |
|---|---|---|---|
| noisy input | 1.669 | 0.906 | 10.00 |
| lstm_valentini_noaug | 1.840 | 0.879 | 7.79 |
| lstm_valentini_aug | 1.426 | 0.693 | 2.61 |
| gru_valentini_aug | 1.481 | 0.730 | 3.28 |
| lstm_mssnsd_aug | 1.129 | 0.438 | −4.44 |
| gru_mssnsd_aug | 1.142 | 0.520 | −2.77 |

**These models do not generalise beyond VCTK speech.** Every checkpoint was trained on VCTK
speakers only; the MS-SNSD fine-tuning added MS-SNSD noise, not MS-SNSD speech. On MS-SNSD's
`clean_test` speech, a different corpus, the models treat part of the speech itself as noise. Feeding *clean* `clean_test` speech through `lstm_mssnsd_aug` gives a
median SI-SDR of −0.5 dB against its input, whereas clean speech of the held-out Valentini test
speakers passes through at 45 dB. The `mssnsd` models are the worst affected. MS-SNSD's
noise set contains babble and announcements, i.e. other people speaking, so the fine-tuning
probably taught them that voices unlike the training speakers are noise. Training on a broader speech corpus (e.g. DNS
Challenge) is the obvious next step. Note also that MS-SNSD's mixer applies SNRs at half the
nominal dB value; the test set records both in `manifest.csv`.

### Speed (single CPU thread, AMD Threadripper PRO 5955WX)

| Model | Params | Size | ONNX Runtime per 16 ms hop | RTF | PyTorch streamer per hop |
|---|---|---|---|---|---|
| LSTM | 18.9 M | 72 MB | 4.50 ms (p99 4.66) | 0.28 | 14.6 ms |
| GRU | 16.5 M | 63 MB | 4.17 ms (p99 4.36) | 0.26 | 7.8 ms |

End-to-end latency is the 41.3 ms algorithmic latency plus the compute time of one hop, plus
audio I/O buffering. From `scripts/benchmark.py`; raw output in `results/benchmark.json`.

## Reproduce

Data layout (`DEMUCS_DATA` points at the parent folder):

```
$DEMUCS_DATA/valentini/{clean,noisy}_{trainset_56spk,testset}_wav/
$DEMUCS_DATA/MS-SNSD/{CleanSpeech_training,NoisySpeech_training,clean_test,noise_test}/
```

The `mssnsd` fine-tuning mixtures (`CleanSpeech_training` / `NoisySpeech_training`) are VCTK speech
mixed with MS-SNSD noise:

1. Clone [MS-SNSD](https://github.com/microsoft/MS-SNSD).
2. Replace its `clean_train/` with the Valentini `clean_trainset_56spk_wav` files, resampled to
   16 kHz.
3. Run its `noisyspeech_synthesizer.py` with `audio_length: 2`, `total_hours: 20`, `snr_lower: 0`,
   `snr_upper: 40` and `total_snrlevels: 5`. Because of the mixer's SNR bug, the actual SNRs are
   0–20 dB.

```bash
# seeded MS-SNSD test set (never run MS-SNSD's own synthesizer for this: it writes into *_training)
python scripts/make_mssnsd_testset.py --root $DEMUCS_DATA/MS-SNSD --out $DEMUCS_DATA/MS-SNSD/testset_seed0

# evaluation (per-utterance CSVs) and summary tables
python scripts/evaluate.py --dataset valentini --data-root $DEMUCS_DATA/valentini \
    --checkpoints weights/*.pth --pipelines noisy,offline,torch-stream,onnx-stream \
    --protocols full --out results/valentini
python scripts/summarize.py results/valentini results/mssnsd --out results/summary.md

# latency / RTF
python scripts/benchmark.py --checkpoints weights/lstm_mssnsd_aug.pth weights/gru_mssnsd_aug.pth

# export
python scripts/export_onnx.py --checkpoint weights/lstm_mssnsd_aug.pth --out exports/denoiser_lstm.onnx

# training (Valentini, then fine-tuning on MS-SNSD)
python scripts/train.py --config configs/valentini_aug.yaml
python scripts/train.py --config configs/mssnsd_aug.yaml --init-from runs/<valentini run>/best.pth
```

Training uses validation splits that never share a Valentini speaker or an MS-SNSD utterance with
the training split. `--init-from` must exist, and runs never resume silently. Every checkpoint
stores its config and the git commit.

## Changes since `paper-v1`

- **Streaming ONNX path rewritten.** The old `app.py`/`inference.py` loop decoded every 597-sample
  window independently, without the transposed-convolution overlap or resampler buffers. It added
  the latent to the decoder input twice and kept the last 256 samples, which have no future
  context. It is kept as `demucs_onnx/legacy.py` (pipeline `legacy-app`) only to quantify the
  difference; see the results above.
- **Fixes:**
  - `forward(normalize=True)` now rescales its output.
  - The streamer feeds the `batch_first` RNN with the correct layout (only `num_frames=1`
    worked before).
  - `flush()` keeps state.
  - `test_streaming.py` (which crashed) is replaced by `scripts/benchmark.py`.
- **Evaluation:**
  - Full utterances by default. The paper-era scripts cropped every test file to 2 s; 68% of
    Valentini test files are longer, so 24% of the test audio went unscored. That protocol remains
    available as `--protocols crop2s`.
  - Metric errors raise instead of turning into NaN.
- **Repository:**
  - One model class for LSTM and GRU.
  - Package layout, configs, tests, a cross-platform environment.
  - Weights moved out of git into the GitHub release.

## License

CC BY-NC 4.0, inherited from [facebookresearch/denoiser](https://github.com/facebookresearch/denoiser)
(see `LICENSE`). Cite via `CITATION.cff`.
