#!/usr/bin/env python
import os
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import onnxruntime as ort
import sounddevice as sd

from model_def import (
    SAMPLE_RATE, FRAME_LENGTH,
    CausalDemucsSplit,
    DemucsEncoderONNX,
    DemucsDecoderONNX,
    DemucsLSTMONNX
)

##############################
# Global Hyperparameters & Parameters
##############################
# For live inference:
DRY_MIX = 0.0  # fraction of dry (original) audio in the final mix.
SAMPLE_RATE = 16000
print("Frame length (samples):", FRAME_LENGTH)

##############################
# External Normalization Function (NumPy version)
##############################
def external_normalize_np(audio, eps=1e-3):
    """
    Normalize the audio externally.
    Audio is expected to be a NumPy array of shape (B, 1, T).
    Returns:
      normalized_audio: audio divided by (std + eps)
      std: computed per-sample standard deviation (used later for re-scaling)
    """
    mono = np.mean(audio, axis=1, keepdims=True)
    std = np.std(mono, axis=-1, keepdims=True)
    normalized = audio / (std + eps)
    return normalized, std

##############################
# Load Trained Model & Create ONNX Sessions
##############################
device = torch.device("cpu")
# Create an instance of your split model and load weights.
model = CausalDemucsSplit(chin=1, chout=1, hidden=48, depth=5, kernel_size=8,
                          stride=4, causal=True, resample=4, normalize=False, glu=True).to(device)
# Adjust the following path as needed.
checkpoint_path = "best_model_ms_snsd_split.pth"
assert os.path.exists(checkpoint_path), f"Checkpoint {checkpoint_path} not found!"
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model.eval()
print("Trained split model loaded (for LSTM processing).")

##########################
# Export Encoder & Decoder to ONNX 
##########################
encoder_onnx_module = DemucsEncoderONNX(model).to(device)
decoder_onnx_module = DemucsDecoderONNX(model).to(device)

# Export Encoder:
dummy_input = torch.randn(1, 1, FRAME_LENGTH).to(device)
# encoder returns (latent, skip1, skip2, ..., skip_{depth}) => total outputs = depth+1.
encoder_output_names = []
encoder_output_names.append("latent")
for i in range(1, model.depth+1):
    encoder_output_names.append(f"skip{i}")
encoder_onnx_path = "demucs_encoder.onnx"
torch.onnx.export(encoder_onnx_module, dummy_input, encoder_onnx_path,
                  opset_version=9,
                  input_names=["audio"],
                  output_names=encoder_output_names,
                  dynamic_axes=None)
print("Encoder exported to ONNX:", encoder_onnx_path)

# 2) LSTM
# ----------------------
with torch.no_grad():
    latent_dummy, _, _ = model.encode(dummy_input)  
    # Build zeros for h0, c0: each (num_layers, batch=1, hidden_size).
    num_layers = model.lstm.num_layers
    hidden_size = model.lstm.hidden_size
    h0_dummy = torch.zeros(num_layers, 1, hidden_size, dtype=torch.float32).to(device)
    c0_dummy = torch.zeros_like(h0_dummy)

lstm_wrapper = DemucsLSTMONNX(model).to(device)  # our new PyTorch wrapper
lstm_onnx_path = "demucs_lstm.onnx"

# Export the wrapper.  We name inputs “latent”, “h0”, “c0” and outputs “lstm_out”, “hn”, “cn”.
torch.onnx.export(
    lstm_wrapper,
    (latent_dummy, h0_dummy, c0_dummy),
    lstm_onnx_path,
    opset_version=9,
    input_names=["latent", "h0", "c0"],
    output_names=["lstm_out", "hn", "cn"],
    dynamic_axes={
        # allow time‐dimension (axis=2 of latent) to vary at inference
        "latent": {2: "time"},
        "lstm_out": {2: "time"},
    }
)
print("LSTM bottleneck exported to ONNX:", lstm_onnx_path)

# Prepare dummy output for decoder export.
with torch.no_grad():
    dummy_encoder_outputs = encoder_onnx_module(dummy_input)
    # Process dummy latent through LSTM:
    latent_dummy = dummy_encoder_outputs[0]
    latent_tensor = latent_dummy.float().to(device)
    latent_seq = latent_tensor.permute(0, 2, 1)
    lstm_out, _ = model.lstm(latent_seq)
    lstm_out = lstm_out.permute(0, 2, 1)
    # Combine LSTM output with original latent
    latent_for_decoder = lstm_out + latent_tensor
    # Assemble dummy decoder inputs: first latent_for_decoder, then each skip output (as Tensors)
    dummy_decoder_inputs = (latent_for_decoder,) + tuple(dummy_encoder_outputs[1:])
decoder_onnx_path = "demucs_decoder.onnx"
decoder_input_names = ["latent_out"]
for i in range(1, model.depth+1):
    decoder_input_names.append(f"skip{i}")
torch.onnx.export(decoder_onnx_module, dummy_decoder_inputs, decoder_onnx_path,
                  opset_version=9,
                  input_names=decoder_input_names,
                  output_names=["enhanced_audio"],
                  dynamic_axes=None)
print("Decoder exported to ONNX:", decoder_onnx_path)


encoder_sess = ort.InferenceSession(encoder_onnx_path)
decoder_sess = ort.InferenceSession(decoder_onnx_path)
lstm_sess = ort.InferenceSession(lstm_onnx_path)
encoder_input_name = encoder_sess.get_inputs()[0].name
decoder_input_names = [inp.name for inp in decoder_sess.get_inputs()]
decoder_output_name = decoder_sess.get_outputs()[0].name
lstm_input_names = [inp.name for inp in lstm_sess.get_inputs()]
lstm_output_names = [out.name for out in lstm_sess.get_outputs()]
print("Encoder and decoder ONNX sessions created.")

##############################
# Global LSTM State (for stateful inference)
##############################
lstm_h = None
lstm_c = None

##############################
# Real-Time Audio Processing Callback
##############################
def audio_callback(indata, outdata, frames, time_info, status):
    global lstm_h, lstm_c

    if status:
        print("Status:", status)

    # 1) Convert incoming audio to shape (1,1,frames) and normalize.
    noisy_audio = np.expand_dims(indata.T, axis=0).astype(np.float32)
    normalized_audio, std = external_normalize_np(noisy_audio)

    # 2) Run Encoder ONNX (pure NumPy) → get latent_np + skips
    enc_inputs = {encoder_input_name: normalized_audio}
    enc_outputs = encoder_sess.run(None, enc_inputs)
    latent_np   = enc_outputs[0]
    skip_list_np = enc_outputs[1:]

    # 3) Prepare h/c for LSTM ONNX.  If first block, create zeros.
    if lstm_h is None or lstm_c is None:
        # num_layers × batch × hidden_size:
        num_layers = model.lstm.num_layers
        hidden_size = model.lstm.hidden_size
        lstm_h = np.zeros((num_layers, 1, hidden_size), dtype=np.float32)
        lstm_c = np.zeros((num_layers, 1, hidden_size), dtype=np.float32)

    # 4) Run LSTM ONNX in a causal fashion:
    ort_inputs = {
        "latent": latent_np,    # shape (1, C, T_enc)
        "h0": lstm_h,           # shape (num_layers, 1, hidden)
        "c0": lstm_c
    }
    lstm_outputs = lstm_sess.run(None, ort_inputs)
    lstm_out_np, next_h, next_c = lstm_outputs
    # lstm_out_np: (1, C, T_enc)
    # next_h, next_c: each (num_layers, 1, hidden)

    # 5) Update states for next callback
    lstm_h = next_h
    lstm_c = next_c

    # 6) Combine LSTM output with the original latent
    combined_latent = lstm_out_np + latent_np  # (1, C, T_enc)

    # 7) Run Decoder ONNX
    dec_inputs = {decoder_input_names[0]: combined_latent}
    for i, skip_np in enumerate(skip_list_np, start=1):
        dec_inputs[decoder_input_names[i]] = skip_np
    dec_output = decoder_sess.run([decoder_output_name], dec_inputs)[0]
    # dec_output: shape (1, 1, FRAME_LENGTH)

    # 8) Re‐scale by std, mix dry/wet, and write to outdata
    enhanced_audio = dec_output * std
    enhanced_audio = enhanced_audio.reshape(frames, 1)  # (T, 1)
    final_audio = DRY_MIX * indata + (1 - DRY_MIX) * enhanced_audio
    outdata[:] = final_audio

##############################
# Main: Start Real-Time Streaming Inference
##############################
if __name__ == '__main__':
    print("Starting real-time streaming denoising with split model...")
    stream = sd.Stream(
        samplerate=SAMPLE_RATE,
        blocksize=FRAME_LENGTH,
        dtype='float32',
        channels=1,
        callback=audio_callback
    )
    try:
        with stream:
            while True:
                sd.sleep(1000)
    except KeyboardInterrupt:
        print("Streaming stopped.")