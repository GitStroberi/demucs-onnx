#!/usr/bin/env python3
"""Real-time denoising demo with ONNX Runtime.

GUI (microphone -> speakers, live waveforms/spectrograms, dry/wet slider):
    python app/demo.py --model weights/denoiser_lstm.onnx
File mode (no audio device or Qt needed):
    python app/demo.py --model weights/denoiser_lstm.onnx --input noisy.wav --output enhanced.wav

The output lags the input by the model's algorithmic latency (41.3 ms) plus the
audio device buffers; the GUI shows both.
"""
import argparse
import collections
import sys
import threading
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from demucs_onnx.ort_runtime import OnnxStreamer  # noqa: E402


def process_file(model: Path, src: Path, dst: Path, dry: float = 0.0) -> None:
    import soundfile as sf
    from scipy.signal import resample_poly

    wav, sr = sf.read(str(src), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    streamer = OnnxStreamer(model, dry=dry)
    if sr != streamer.sample_rate:
        wav = resample_poly(wav, streamer.sample_rate, sr).astype(np.float32)
    sf.write(str(dst), streamer.process(wav), streamer.sample_rate)
    print(f"wrote {dst} ({len(wav) / streamer.sample_rate:.1f} s)")


class LiveDenoiser:
    """sounddevice duplex stream; enhanced audio is queued and played as it becomes ready."""

    def __init__(self, model: Path, dry: float = 0.0, on_block=None):
        import sounddevice as sd

        self.streamer = OnnxStreamer(model, dry=dry)
        self.on_block = on_block
        self.lock = threading.Lock()
        self.queue = collections.deque()
        self.stream = sd.Stream(samplerate=self.streamer.sample_rate, blocksize=self.streamer.stride,
                                dtype="float32", channels=1, callback=self._callback)

    def set_dry(self, dry: float) -> None:
        self.streamer.dry = float(dry)

    def _callback(self, indata, outdata, frames, time_info, status):
        enhanced = self.streamer.feed(indata[:, 0])[0]
        with self.lock:
            if enhanced.size:
                self.queue.append(enhanced)
            out = np.zeros(frames, np.float32)
            filled = 0
            while filled < frames and self.queue:  # play what is ready, silence until then
                block = self.queue[0]
                take = min(frames - filled, block.size)
                out[filled: filled + take] = block[:take]
                filled += take
                if take == block.size:
                    self.queue.popleft()
                else:
                    self.queue[0] = block[take:]
        outdata[:, 0] = out
        if self.on_block is not None:
            self.on_block(indata[:, 0].copy(), out)


def run_gui(model: Path) -> None:
    import pyqtgraph as pg
    from PyQt5 import QtCore, QtWidgets

    n_blocks, n_fft = 100, 512

    class Window(QtWidgets.QMainWindow):
        block = QtCore.pyqtSignal(np.ndarray, np.ndarray)

        def __init__(self):
            super().__init__()
            self.setWindowTitle("Real-time denoising (ONNX)")
            self.live = LiveDenoiser(model, on_block=lambda i, o: self.block.emit(i, o))
            self.block.connect(self._update)
            stride = self.live.streamer.stride
            self.buf_in = np.zeros(n_blocks * stride, np.float32)
            self.buf_out = np.zeros_like(self.buf_in)
            self.spec_in = np.full((n_fft // 2 + 1, n_blocks), -80.0, np.float32)
            self.spec_out = self.spec_in.copy()
            central = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(central)
            ctrl = QtWidgets.QHBoxLayout()
            self.button = QtWidgets.QPushButton("Start")
            self.button.clicked.connect(self._toggle)
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setRange(0, 100)
            slider.valueChanged.connect(lambda v: self.live.set_dry(v / 100))
            latency = self.live.streamer.latency_samples * 1000 / self.live.streamer.sample_rate
            ctrl.addWidget(self.button)
            ctrl.addWidget(QtWidgets.QLabel("Dry mix:"))
            ctrl.addWidget(slider)
            ctrl.addWidget(QtWidgets.QLabel(f"model latency {latency:.1f} ms"))
            layout.addLayout(ctrl)
            grid = QtWidgets.QGridLayout()
            layout.addLayout(grid)
            self.curves, self.images = [], []
            for col, title in enumerate(("input", "output")):
                plot = pg.PlotWidget(title=title)
                self.curves.append(plot.plot())
                plot.setYRange(-1, 1)
                grid.addWidget(plot, 0, col)
                spec = pg.PlotWidget()
                img = pg.ImageItem()
                img.setLookupTable(pg.colormap.get("inferno").getLookupTable(0, 1, 256))
                spec.addItem(img)
                self.images.append(img)
                grid.addWidget(spec, 1, col)
            self.setCentralWidget(central)

        def _toggle(self):
            stream = self.live.stream
            if stream.active:
                stream.stop()
                self.button.setText("Start")
            else:
                stream.start()
                self.button.setText("Stop")

        def _update(self, xin, xout):
            n = xin.size
            for buf, x in ((self.buf_in, xin), (self.buf_out, xout)):
                buf[:-n] = buf[n:]
                buf[-n:] = x
            for spec, x in ((self.spec_in, xin), (self.spec_out, xout)):
                spec[:, :-1] = spec[:, 1:]
                spec[:, -1] = 20 * np.log10(np.abs(np.fft.rfft(x * np.hanning(n), n=n_fft)) + 1e-6)
            for curve, buf in zip(self.curves, (self.buf_in, self.buf_out)):
                curve.setData(buf)
            for img, spec in zip(self.images, (self.spec_in, self.spec_out)):
                img.setImage(spec.T, levels=(-80, 0), autoLevels=False)

        def closeEvent(self, event):
            self.live.stream.stop()
            super().closeEvent(event)

    app = QtWidgets.QApplication(sys.argv)
    window = Window()
    window.show()
    sys.exit(app.exec_())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path, help="streaming .onnx (its _init.onnx alongside)")
    ap.add_argument("--input", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--dry", type=float, default=0.0)
    args = ap.parse_args()
    if args.input:
        if not args.output:
            ap.error("--output is required with --input")
        process_file(args.model, args.input, args.output, args.dry)
    else:
        run_gui(args.model)


if __name__ == "__main__":
    main()
