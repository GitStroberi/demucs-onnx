#!/usr/bin/env python3
import sys
import numpy as np
import sounddevice as sd
import onnxruntime as ort

from PyQt5 import QtWidgets, QtCore
import pyqtgraph as pg

# Constants
FRAME_LENGTH      = 597     # total receptive-field length
STRIDE            = 256     # how many new samples per inference (≈16 ms @16 kHz)
N_FRAMES_DISPLAY  = 100     # number of hops to accumulate for plotting
SPEC_N_FFT        = 1024    # FFT size for spectrogram
EPS               = 1e-6    # eps for dB conversion

# ONNX model file paths
ENCODER_ONNX = "demucs_encoder.onnx"
LSTM_ONNX    = "demucs_lstm.onnx"
DECODER_ONNX = "demucs_decoder.onnx"


def external_normalize_np(audio: np.ndarray, eps: float = 1e-3):
    # audio shape: (batch=1, channels=1, time=FRAME_LENGTH)
    mono = np.mean(audio, axis=1, keepdims=True)   # → (1,1,FRAME_LENGTH)
    std  = np.std(mono, axis=-1, keepdims=True)    # → (1,1)
    return audio / (std + eps), std                # norm: same shape, std: (1,1)


class AudioProcessor(QtCore.QObject):
    frameProcessed = QtCore.pyqtSignal(np.ndarray, np.ndarray)

    def __init__(self, dry_mix: float = 0.0, samplerate: int = 16000):
        super().__init__()
        self.dry_mix   = dry_mix
        self.samplerate= samplerate

        # Load ONNX sessions
        self.encoder_session = ort.InferenceSession(ENCODER_ONNX)
        self.lstm_session    = ort.InferenceSession(LSTM_ONNX)
        self.decoder_session = ort.InferenceSession(DECODER_ONNX)
        self.enc_in = self.encoder_session.get_inputs()[0].name
        self.lstm_ins = [inp.name for inp in self.lstm_session.get_inputs()]
        self.dec_ins  = [inp.name for inp in self.decoder_session.get_inputs()]
        self.dec_out  = self.decoder_session.get_outputs()[0].name

        # LSTM state
        self.h_state = None
        self.c_state = None

        # rolling buffer for context + lookahead
        self.input_buffer = np.zeros((1,1,FRAME_LENGTH), dtype=np.float32)

        self._create_stream()

    def _create_stream(self):
        self.stream = sd.Stream(
            samplerate = self.samplerate,
            blocksize  = STRIDE,        # now processing STRIDE samples per callback
            dtype      = 'float32',
            channels   = 1,
            callback   = self.audio_callback
        )

    def start(self):
        if not self.stream.active:
            try:
                self.stream.start()
            except Exception:
                self._create_stream()
                self.stream.start()

    def stop(self):
        if self.stream.active:
            self.stream.stop()

    def set_dry_mix(self, mix):
        self.dry_mix = float(mix)

    def audio_callback(self, indata, outdata, frames, *_):
        """
        indata:  shape (STRIDE, 1)
        outdata: shape (STRIDE, 1)
        """

        # 1) roll history left by STRIDE, append new samples
        self.input_buffer = np.roll(self.input_buffer, -STRIDE, axis=-1)
        # indata.T → (1, STRIDE), reshape → (1,1,STRIDE)
        self.input_buffer[..., -STRIDE:] = indata.T.reshape(1,1,STRIDE)

        # 2) normalize & run encoder
        norm, std = external_normalize_np(self.input_buffer)
        enc = self.encoder_session.run(None, {self.enc_in: norm})
        latent, *skips = enc

        # 3) init LSTM states if first run
        if self.h_state is None:
            n_layers = self.lstm_session.get_inputs()[1].shape[0]
            sz       = self.lstm_session.get_inputs()[1].shape[2]
            self.h_state = np.zeros((n_layers,1,sz), dtype=np.float32)
            self.c_state = np.zeros_like(self.h_state)

        lstm_out, self.h_state, self.c_state = self.lstm_session.run(
            None, {
                self.lstm_ins[0]: latent,
                self.lstm_ins[1]: self.h_state,
                self.lstm_ins[2]: self.c_state
            }
        )

        # 4) decoder
        combined = latent + lstm_out
        dec_in = {self.dec_ins[0]: combined}
        for i, s in enumerate(skips, start=1):
            dec_in[self.dec_ins[i]] = s
        decoded = self.decoder_session.run([self.dec_out], dec_in)[0]
        decoded = decoded.reshape(FRAME_LENGTH)       # (FRAME_LENGTH,)

        # 5) denormalize and slice off last STRIDE samples
        decoded *= std.reshape(-1)                    # broadcast std
        out_seg  = decoded[-STRIDE:]                  # new-only output

        # 6) dry/wet mix
        mix_out = self.dry_mix * indata[:,0] + (1-self.dry_mix) * out_seg

        # write back to output
        outdata[:] = mix_out.reshape(STRIDE,1)

        # emit for GUI plotting
        self.frameProcessed.emit(indata[:,0].copy(),
                                 mix_out.copy())


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Real-Time Denoising with ONNX")
        self.proc = AudioProcessor()
        self.proc.frameProcessed.connect(self._update)
        self._setup_ui()
        self._init_buffers()

    def _setup_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)

        # controls
        ctrl = QtWidgets.QHBoxLayout()
        self.btn = QtWidgets.QPushButton("Start")
        self.btn.clicked.connect(self._toggle)
        ctrl.addWidget(self.btn)
        ctrl.addWidget(QtWidgets.QLabel("Dry Mix:"))
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slider.setRange(0,100)
        slider.valueChanged.connect(lambda v: self.proc.set_dry_mix(v/100))
        ctrl.addWidget(slider)
        layout.addLayout(ctrl)

        # plots
        grid = QtWidgets.QGridLayout()
        layout.addLayout(grid)
        # waveforms
        self.win  = pg.PlotWidget(); self.wcurve = self.win.plot()
        grid.addWidget(self.win,  0,0)
        self.wout = pg.PlotWidget(); self.owcurve = self.wout.plot()
        grid.addWidget(self.wout, 0,1)
        # spectrograms
        self.sin  = pg.PlotWidget(); self.siimg = pg.ImageItem()
        self.sin.addItem(self.siimg); grid.addWidget(self.sin, 1,0)
        self.sout = pg.PlotWidget(); self.soimg = pg.ImageItem()
        self.sout.addItem(self.soimg); grid.addWidget(self.sout,1,1)
        cmap = pg.colormap.get('inferno').getLookupTable(0,1,256)
        self.siimg.setLookupTable(cmap)
        self.soimg.setLookupTable(cmap)

    def _init_buffers(self):
        self.win_buf  = np.zeros(N_FRAMES_DISPLAY * STRIDE, dtype=np.float32)
        self.out_buf  = np.zeros_like(self.win_buf)
        self.spec_bins= SPEC_N_FFT//2 + 1
        self.sin_buf  = np.zeros((self.spec_bins, N_FRAMES_DISPLAY), dtype=np.float32)
        self.sout_buf = np.zeros_like(self.sin_buf)
        self.idx      = 0

    def _toggle(self):
        if self.proc.stream.active:
            self.proc.stop()
            self.btn.setText("Start")
        else:
            self.proc.start()
            self.btn.setText("Stop")

    def _update(self, xin, xout):
        L = xin.shape[0]  # = STRIDE
        # — waveform scrolling —
        self.win_buf[:-L] = self.win_buf[L:]
        self.out_buf[:-L]= self.out_buf[L:]
        self.win_buf[-L:] = xin
        self.out_buf[-L:] = xout
        peak = max(np.max(np.abs(self.win_buf)),
                   np.max(np.abs(self.out_buf)), 1e-3)
        self.win.setYRange(-peak, peak)
        self.wout.setYRange(-peak, peak)
        self.wcurve.setData(self.win_buf)
        self.owcurve.setData(self.out_buf)

        # — spectrogram scrolling —
        window = np.hanning(L)
        si = np.abs(np.fft.rfft(xin * window, n=SPEC_N_FFT))
        so = np.abs(np.fft.rfft(xout* window, n=SPEC_N_FFT))
        dbi = 20*np.log10(si  + EPS)
        dbo = 20*np.log10(so  + EPS)
        col = self.idx % N_FRAMES_DISPLAY
        self.sin_buf[:, col]  = dbi
        self.sout_buf[:, col] = dbo
        self.idx += 1
        disp_i = np.roll(self.sin_buf,  -col, axis=1)
        disp_o = np.roll(self.sout_buf, -col, axis=1)
        self.siimg.setLevels((-80,0))
        self.soimg.setLevels((-80,0))
        self.siimg.setImage(disp_i, autoLevels=False)
        self.soimg.setImage(disp_o, autoLevels=False)

    def closeEvent(self, event):
        self.proc.stop()
        super().closeEvent(event)


def main():
    app = QtWidgets.QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
