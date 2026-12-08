# Results

The tables show means over each test set. The metrics are PESQ-wb, STOI, the composite
CSIG/CBAK/COVL (in [summary.md](summary.md)) and SI-SDR in dB.

- **Raw data:** the per-utterance CSVs are in [`valentini/`](valentini) and [`mssnsd/`](mssnsd).
- **All tables:** [summary.md](summary.md), including the paper-era 2 s crop protocol.
- **Model names:** `<rnn>_<training data>_<aug|noaug>`. The `mssnsd` models start from the
  `valentini_aug` ones and are fine-tuned on VCTK speech mixed with MS-SNSD noise.

## Valentini (VoiceBank-DEMAND) test set, 824 full utterances

| Model | Offline PESQ | STOI | SI-SDR | Streaming ONNX PESQ | STOI | SI-SDR |
|---|---|---|---|---|---|---|
| noisy input | 1.971 | 0.921 | 8.44 | | | |
| lstm_valentini_noaug | 2.793 | 0.943 | 17.59 | 2.667 | 0.935 | 16.29 |
| lstm_valentini_aug | 2.899 | 0.946 | 17.52 | 2.709 | 0.938 | 15.45 |
| gru_valentini_aug | 2.890 | 0.946 | 17.81 | 2.730 | 0.939 | 16.10 |
| lstm_mssnsd_noaug ¹ | 2.885 | 0.944 | 17.40 | 2.733 | 0.936 | 16.42 |
| lstm_mssnsd_aug ¹ | 2.972 | 0.948 | 18.08 | 2.787 | 0.939 | 16.42 |
| gru_mssnsd_noaug ¹ | 2.893 | 0.945 | 17.56 | 2.745 | 0.936 | 16.52 |
| gru_mssnsd_aug ¹ | 2.954 | 0.948 | 18.18 | 2.803 | 0.940 | 16.67 |

¹ **Not held out.** The Valentini test noises are DEMAND recordings: bus, cafe, living, office
and psquare. The same recordings are in MS-SNSD's `noise_train` (`Bus_1`, `Cafe_1`,
`LivingRoom_1`, `Office_1`, `Square_1`), so the `mssnsd` models have heard the test noises.

- **Streaming vs offline.** Streaming costs 0.13–0.19 PESQ against processing the whole utterance
  offline. The ONNX graphs match the PyTorch reference streamer: their mean metrics agree within
  0.003.
- **Paper protocol.** With `--protocols crop2s` (offline, each file cropped or padded to 2 s), the
  checkpoints reproduce the offline numbers of the paper's Tables 1–2.

## Old app loop vs exact streaming (Valentini, PESQ)

| Model | Offline | Streaming ONNX | Old `app.py` loop (`paper-v1`) |
|---|---|---|---|
| lstm_mssnsd_aug | 2.972 | **2.787** | 1.997 |
| lstm_valentini_aug | 2.899 | **2.709** | 1.518 |
| checkpoint the old ONNX files were exported from | 2.879 | **2.647** | 2.083 |

The noisy input scores 1.971. The old loop decoded each window on its own and lost most of the
improvement. For some models it scored below the unprocessed input. See the
[changelog](../CHANGELOG.md).

## MS-SNSD test set: 400 mixtures, 0–20 dB, unseen speech and noise

The mixtures come from `scripts/make_mssnsd_testset.py` (seed 0), using MS-SNSD's `clean_test`
and `noise_test`.

| Model | PESQ | STOI | SI-SDR |
|---|---|---|---|
| noisy input | 1.669 | 0.906 | 10.00 |
| lstm_valentini_noaug | 1.840 | 0.879 | 7.79 |
| lstm_valentini_aug | 1.426 | 0.693 | 2.61 |
| gru_valentini_aug | 1.481 | 0.730 | 3.28 |
| lstm_mssnsd_aug | 1.129 | 0.438 | −4.44 |
| gru_mssnsd_aug | 1.142 | 0.520 | −2.77 |

**The models do not generalise beyond VCTK speech.** All of them were trained on VCTK speakers
only; the MS-SNSD fine-tuning added new noise, not new speech. On MS-SNSD's `clean_test`
speech, the models treat part of the speech itself as noise:

- **Unfamiliar speech is mangled.** Clean `clean_test` speech fed through `lstm_mssnsd_aug` comes
  out at a median SI-SDR of −0.5 dB against its input.
- **Familiar-style speech passes.** Clean speech of the held-out Valentini test speakers comes out
  at 45 dB.
- **The `mssnsd` models are the worst.** MS-SNSD's noise set includes babble and announcements,
  so the fine-tuning probably taught them that voices unlike the training speakers are noise.

Training on a broader speech corpus, such as DNS Challenge, is the obvious next step.

## Speed (single CPU thread, AMD Threadripper PRO 5955WX)

| Model | Params | Size | ONNX Runtime per 16 ms hop | RTF | PyTorch streamer per hop |
|---|---|---|---|---|---|
| LSTM | 18.9 M | 72 MB | 4.50 ms (p99 4.66) | 0.28 | 14.6 ms |
| GRU | 16.5 M | 63 MB | 4.17 ms (p99 4.36) | 0.26 | 7.8 ms |

End-to-end latency adds up three parts:
- the 41.3 ms algorithmic latency
- the compute time of one hop
- audio I/O buffering

Raw output: [benchmark.json](benchmark.json), from `scripts/benchmark.py`.
