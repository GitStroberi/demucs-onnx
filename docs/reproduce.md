# Train, evaluate, export

## Data

`DEMUCS_DATA` points at the parent folder:

```
$DEMUCS_DATA/valentini/{clean,noisy}_{trainset_56spk,testset}_wav/
$DEMUCS_DATA/MS-SNSD/{CleanSpeech_training,NoisySpeech_training,clean_test,noise_test}/
```

The `mssnsd` fine-tuning mixtures are **VCTK speech mixed with MS-SNSD noise**, used as data
augmentation (new noise, same speakers). To rebuild them:

1. Clone [MS-SNSD](https://github.com/microsoft/MS-SNSD).
2. Replace its `clean_train/` with the Valentini `clean_trainset_56spk_wav` files, resampled to 16 kHz.
3. Run `noisyspeech_synthesizer.py` with `audio_length: 2`, `total_hours: 20`, `snr_lower: 0`,
   `snr_upper: 40` and `total_snrlevels: 5`. MS-SNSD's mixer applies half the nominal dB, so the
   actual SNRs are 0–20 dB.

The MS-SNSD *test* set comes from a separate, seeded script. Don't use the synthesizer for it:
the synthesizer writes into the `*_training` folders.

```bash
python scripts/make_mssnsd_testset.py --root $DEMUCS_DATA/MS-SNSD --out $DEMUCS_DATA/MS-SNSD/testset_seed0
```

## Train

```bash
python scripts/train.py --config configs/valentini_aug.yaml
python scripts/train.py --config configs/mssnsd_aug.yaml --init-from runs/<valentini run>/best.pth
```

- **Validation split:** it never shares a Valentini speaker or an MS-SNSD utterance with training.
- **Initialisation:** `--init-from` must exist; it also fixes the architecture.
- **No silent resume:** runs never pick up an earlier run on their own.
- **Checkpoints:** each stores its config and the git commit.

## Evaluate

```bash
python scripts/evaluate.py --dataset valentini --data-root $DEMUCS_DATA/valentini \
    --checkpoints weights/*.pth --pipelines noisy,offline,onnx-stream --protocols full \
    --out results/valentini
python scripts/summarize.py results/valentini results/mssnsd --out results/summary.md
python scripts/benchmark.py --checkpoints weights/lstm_mssnsd_aug.pth weights/gru_mssnsd_aug.pth
```

**Pipelines:**
- `offline`: the whole utterance in PyTorch
- `torch-stream`: the PyTorch reference streamer
- `onnx-stream`: the exported graphs through ONNX Runtime
- `legacy-app`: the `paper-v1` app loop

**Protocols:**
- `full`: whole utterances
- `crop2s`: the paper-era 2 s crop

Rerunning other pipelines adds them to the existing CSVs instead of overwriting them.

## Export

```bash
python scripts/export_onnx.py --checkpoint weights/lstm_mssnsd_aug.pth --out exports/denoiser_lstm.onnx
```

The script checks the exported graph against PyTorch before it finishes.
