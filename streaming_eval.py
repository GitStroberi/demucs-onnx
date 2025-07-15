import os
import glob
import math
import numpy as np
import torch
import torchaudio
from pysepm import pesq, stoi, composite
from model_def_gru import CausalDemucsSplit, DemucsStreamer
from model_def_gru import upsample2 as _orig_upsample2, downsample2 as _orig_downsample2
import torch

def upsample2(x):
    # if x is (C, T), treat it as batch size 1
    if x.dim() == 2:
        y = _orig_upsample2(x.unsqueeze(0))  # now (1, C, 2T)
        return y.squeeze(0)                 # back to (C, 2T)
    else:
        return _orig_upsample2(x)           # regular 3-D path

def downsample2(x):
    if x.dim() == 2:
        y = _orig_downsample2(x.unsqueeze(0))  # (1, C, T//2)
        return y.squeeze(0)                    # back to (C, T//2)
    else:
        return _orig_downsample2(x)

# overwrite the module’s symbols so DemucsStreamer will pick them up:
import model_def_gru
model_def_gru.upsample2   = upsample2
model_def_gru.downsample2 = downsample2

# ----------------------------------
# CONFIGURATION & PARAMETERS
# ----------------------------------
SAMPLE_RATE = 16000
TARGET_AUDIO_LENGTH = 2.0
TARGET_NUM_SAMPLES = int(SAMPLE_RATE * TARGET_AUDIO_LENGTH)

L = 5
K = 8
S_conv = 4
RESAMPLE_FACTOR = 4

def compute_valid_length(base_length, depth, kernel_size, stride, resample):
    L_val = math.ceil(base_length * resample)
    for _ in range(depth):
        L_val = math.ceil((L_val - kernel_size) / stride) + 1
        L_val = max(L_val, 1)
    for _ in range(depth):
        L_val = (L_val - 1) * stride + kernel_size
    return int(math.ceil(L_val / resample))

FRAME_LENGTH = compute_valid_length(
    TARGET_NUM_SAMPLES, L, K, S_conv, RESAMPLE_FACTOR
)

NOISY_TEST_DIR = r"..\datasets\DS_10283_2791\noisy_testset_wav" # change to your noisy test set directory
CLEAN_TEST_DIR = r"..\datasets\DS_10283_2791\clean_testset_wav" # change to your clean test set directory

# ----------------------------------
# DEVICE & PERFORMANCE TWEAKS
# ----------------------------------
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")

model = CausalDemucsSplit(
    chin=1, chout=1, hidden=48,
    depth=L, kernel_size=K, stride=S_conv,
    causal=True, resample=RESAMPLE_FACTOR,
    normalize=True, glu=True
).to(device)

checkpoint = torch.load("./gru_mssnsd_aug.pth", map_location=device)
model.load_state_dict(checkpoint, strict=True)
model.eval()

print("Model ready on", device)

# ----------------------------------
# HELPERS: cached resamplers & torch pad/crop
# ----------------------------------
resamplers = {}
def get_resampler(orig_sr):
    if orig_sr == SAMPLE_RATE:
        return None
    if orig_sr not in resamplers:
        resamplers[orig_sr] = torchaudio.transforms.Resample(orig_sr, SAMPLE_RATE)
    return resamplers[orig_sr]

import torch.nn.functional as F
def pad_or_crop_torch(x, target_len):
    """x is shape (1, N); returns shape (1, target_len)."""
    n = x.size(1)
    if n < target_len:
        return F.pad(x, (0, target_len - n))
    else:
        return x[:, :target_len]

# ----------------------------------
# EVALUATION
# ----------------------------------
noisy_files = sorted(glob.glob(os.path.join(NOISY_TEST_DIR, "*.wav")))
clean_files = sorted(glob.glob(os.path.join(CLEAN_TEST_DIR, "*.wav")))
assert len(noisy_files) == len(clean_files), "Mismatch in file counts"

pesq_scores, stoi_scores = [], []
csig_list, cbak_list, covl_list = [], [], []

with torch.no_grad():
    for noisy_path, clean_path in zip(noisy_files, clean_files):
        # --- load + resample ---
        noisy_wav, sr_noisy = torchaudio.load(noisy_path)   # (C, N)
        clean_wav, sr_clean = torchaudio.load(clean_path)

        # Resample if needed
        rn = get_resampler(sr_noisy)
        if rn:
            noisy_wav = rn(noisy_wav)
        rc = get_resampler(sr_clean)
        if rc:
            clean_wav = rc(clean_wav)

        # to mono + pad/crop on CPU with torch
        noisy = noisy_wav.mean(dim=0, keepdim=True)
        clean = clean_wav.mean(dim=0, keepdim=True)
        noisy = pad_or_crop_torch(noisy, FRAME_LENGTH)
        clean = pad_or_crop_torch(clean, FRAME_LENGTH)

        # move to device
        noisy = noisy.to(device)

        # --- inference with mixed precision if on GPU ---
        streamer = DemucsStreamer(model, dry=0.0, num_frames=1)
        out1 = streamer.feed(noisy)
        out2 = streamer.flush()

        enhanced = torch.cat([out1, out2], dim=1).cpu().squeeze(0).numpy()

        # --- compute metrics on NumPy arrays ---
        clean_np = clean.cpu().squeeze(0).numpy()

        # PESQ wideband
        try:
            pesq_scores.append(pesq(clean_np, enhanced, SAMPLE_RATE)[1])
        except:
            pesq_scores.append(float("nan"))

        # STOI
        try:
            stoi_scores.append(stoi(clean_np, enhanced, SAMPLE_RATE))
        except:
            stoi_scores.append(float("nan"))

        # CSIG / CBAK / COVL
        try:
            c, b, o = composite(clean_np, enhanced, SAMPLE_RATE)
        except:
            c, b, o = math.nan, math.nan, math.nan
        csig_list.append(c)
        cbak_list.append(b)
        covl_list.append(o)

        print(f"{os.path.basename(noisy_path):30}"
              f"PESQ(wb)={pesq_scores[-1]:.3f}  "
              f"STOI={stoi_scores[-1]:.3f}  "
              f"CSIG={c: .3f}  CBAK={b: .3f}  COVL={o: .3f}")

# --- final averages ---
print("\n=== Evaluation Complete ===")
print(f"Average PESQ:      {np.nanmean(pesq_scores):.3f}")
print(f"Average STOI:      {np.nanmean(stoi_scores):.3f}")
print(f"Average CSIG:      {np.nanmean(csig_list):.3f}")
print(f"Average CBAK:      {np.nanmean(cbak_list):.3f}")
print(f"Average COVL:      {np.nanmean(covl_list):.3f}")
