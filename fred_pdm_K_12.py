"""
FrED PdM — Live Audio Dashboard
================================

A PyQt5 + pyqtgraph dashboard for a Predictive Maintenance demo.
Streams audio from a selected input device and visualises:

  * Time-domain waveform
  * FFT (raw + filtered, each toggleable)
  * Spectrogram waterfall
  * RMS / dB level meter
  * Dominant-frequency readout
  * Learned brightness/noisiness baseline (anomaly score + alarm)
  * LPF / HPF / BPF Butterworth filter chain (toggleable, adjustable)
  * Record short snippet, play back filtered or unfiltered

Run:  python fred_pdm_K_12.py
"""

from __future__ import annotations

import os
import stat
import sys
from math import gcd

import numpy as np
import pyqtgraph as pg
import sounddevice as sd
from PyQt5 import QtCore, QtGui, QtWidgets
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi

# ---------------------------------------------------------------------------
# Audio / DSP configuration
# ---------------------------------------------------------------------------
SAMPLE_RATE = 44_100          # Hz
BLOCK_SIZE = 1024             # samples per audio callback
WAVEFORM_SECONDS = 2.0        # rolling window shown on waveform plot
FFT_SIZE = 4096               # samples used for each FFT frame
SPEC_HISTORY = 200            # number of FFT frames kept in the spectrogram
RECORD_SECONDS = 3.0          # length of the snippet captured by Record
BASELINE_SECONDS = 5.0        # length of the averaging window for "Capture baseline"
REFRESH_MS = 50               # dashboard refresh interval
SPEC_SECONDS = SPEC_HISTORY * REFRESH_MS / 1000.0
AUDIO_BUFFER_SECONDS = 0.2    # tolerate UI work without audio buffer dropouts


def prepare_qt_plugins():
    """Make bundled macOS plugins discoverable before QApplication starts.

    Some tools mark ignored virtual-environment files with UF_HIDDEN. Qt's
    plugin scanner excludes those files even though they exist and can load.
    Clear only that visibility flag on the installed Qt plugin libraries;
    leave permissions, other flags, and the hidden .venv directory intact.
    """
    if sys.platform != "darwin":
        return
    plugin_dir = QtCore.QLibraryInfo.location(QtCore.QLibraryInfo.PluginsPath)
    for directory, _, filenames in os.walk(plugin_dir):
        for filename in filenames:
            if not filename.endswith(".dylib"):
                continue
            path = os.path.join(directory, filename)
            flags = os.stat(path).st_flags
            if flags & stat.UF_HIDDEN:
                try:
                    os.chflags(path, flags & ~stat.UF_HIDDEN)
                except OSError as error:
                    raise RuntimeError(
                        f"Qt cannot discover the hidden plugin {path}. "
                        "Clear its macOS hidden flag or recreate .venv."
                    ) from error


# ---------------------------------------------------------------------------
# Filter helpers
# ---------------------------------------------------------------------------
def design_filter(kind: str, fs: int, f1: float, f2: float | None = None, order: int = 4):
    """Return a second-order-sections Butterworth filter."""
    nyq = fs / 2.0
    if kind == "low":
        # avoid extremely tiny normalized cutoffs which can produce
        # pathological SOS coefficients; use a slightly larger floor.
        wn = np.clip(f1 / nyq, 1e-3, 0.999)
        return butter(order, wn, btype="low", output="sos")
    if kind == "high":
        wn = np.clip(f1 / nyq, 1e-4, 0.999)
        return butter(order, wn, btype="high", output="sos")
    if kind == "band":
        lo = np.clip(min(f1, f2) / nyq, 1e-4, 0.998)
        hi = np.clip(max(f1, f2) / nyq, 1e-4, 0.999)
        if hi <= lo:
            hi = min(lo + 1e-3, 0.999)
        return butter(order, [lo, hi], btype="band", output="sos")
    raise ValueError(kind)


class FilterChain:
    """Streaming filter chain: LPF -> HPF -> BPF, each independently toggled."""

    def __init__(self, fs: int):
        self.fs = fs
        self.lp_on = False
        self.hp_on = False
        self.bp_on = False
        self.lp_cut = 5000.0
        self.hp_cut = 200.0
        self.bp_lo = 500.0
        self.bp_hi = 2000.0
        self._rebuild()

    def _rebuild(self):
        self.lp_sos = design_filter("low", self.fs, self.lp_cut)
        self.hp_sos = design_filter("high", self.fs, self.hp_cut)
        self.bp_sos = design_filter("band", self.fs, self.bp_lo, self.bp_hi)
        self.lp_zi = sosfilt_zi(self.lp_sos) * 0.0
        self.hp_zi = sosfilt_zi(self.hp_sos) * 0.0
        self.bp_zi = sosfilt_zi(self.bp_sos) * 0.0

    def update_cutoffs(self, lp=None, hp=None, bp_lo=None, bp_hi=None):
        if lp is not None:
            self.lp_cut = float(lp)
        if hp is not None:
            self.hp_cut = float(hp)
        if bp_lo is not None:
            self.bp_lo = float(bp_lo)
        if bp_hi is not None:
            self.bp_hi = float(bp_hi)
        maximum = int(self.fs * 0.499)
        self.lp_cut = float(np.clip(self.lp_cut, 50, maximum))
        self.hp_cut = float(np.clip(self.hp_cut, 20, maximum))
        self.bp_lo = float(np.clip(self.bp_lo, 20, maximum - 1))
        self.bp_hi = float(np.clip(self.bp_hi, self.bp_lo + 1, maximum))
        self._rebuild()

    def process(self, x: np.ndarray) -> np.ndarray:
        """Streaming filter — preserves state across blocks."""
        y = x.astype(np.float32, copy=True)
        if self.lp_on:
            y, self.lp_zi = sosfilt(self.lp_sos, y, zi=self.lp_zi)
        if self.hp_on:
            y, self.hp_zi = sosfilt(self.hp_sos, y, zi=self.hp_zi)
        if self.bp_on:
            y, self.bp_zi = sosfilt(self.bp_sos, y, zi=self.bp_zi)
        return y.astype(np.float32, copy=False)

    def process_offline(self, x: np.ndarray) -> np.ndarray:
        """One-shot version for recorded playback (no state carry)."""
        y = x.astype(np.float32, copy=True)
        if self.lp_on:
            y = sosfilt(self.lp_sos, y)
        if self.hp_on:
            y = sosfilt(self.hp_sos, y)
        if self.bp_on:
            y = sosfilt(self.bp_sos, y)
        return y.astype(np.float32, copy=False)

    @property
    def any_on(self) -> bool:
        return self.lp_on or self.hp_on or self.bp_on


# ---------------------------------------------------------------------------
# Synthetic fault sources (soundboard)
# ---------------------------------------------------------------------------
SYNTH_PRESETS = [
    "🟢 Healthy motor",
    "🔴 Imbalance (1×)",
    "🟠 Misalignment (2×)",
    "🟣 Bearing rattle",
    "🟡 Belt squeal",
    "🟤 Looseness / rub",
    "🔵 Gear mesh",
]


def _preset_key(name: str) -> str:
    """Strip the leading emoji + space from a soundboard preset label."""
    parts = name.split(" ", 1)
    return parts[1] if len(parts) == 2 and not parts[0].isalnum() else name


class SynthSource:
    """Block-wise synthesizer for fault-like audio. Preserves phase between blocks."""

    def __init__(self, fs: int, block: int):
        self.fs = fs
        self.block = block
        self.preset = "Healthy motor"
        self._t = 0  # sample counter (monotonic)
        self._rng = np.random.default_rng(1234)
        # State for impulsive bearing rattle: schedule of (sample_idx, freq, decay, amp)
        self._impulses: list[tuple[int, float, float, float]] = []

    def set_preset(self, name: str):
        if name in SYNTH_PRESETS:
            self.preset = _preset_key(name)
        elif name in {_preset_key(p) for p in SYNTH_PRESETS}:
            self.preset = name

    def next_block(self, n: int | None = None) -> np.ndarray:
        if n is None:
            n = self.block
        fs = self.fs
        t0 = self._t
        idx = np.arange(n, dtype=np.float64)
        t = (t0 + idx) / fs

        # Base "motor" presence: a fundamental + a few harmonics + low broadband
        f0 = 30.0  # Hz, simulated rotational frequency
        sig = (
            0.05 * np.sin(2 * np.pi * f0 * t)
            + 0.03 * np.sin(2 * np.pi * 2 * f0 * t)
            + 0.02 * np.sin(2 * np.pi * 3 * f0 * t)
            + 0.01 * self._rng.standard_normal(n)
        )

        p = self.preset
        if p == "Healthy motor":
            pass
        elif p == "Imbalance (1×)":
            # Big bump at 1×
            sig += 0.45 * np.sin(2 * np.pi * f0 * t)
        elif p == "Misalignment (2×)":
            # Big bump at 2×, smaller at 3×
            sig += 0.35 * np.sin(2 * np.pi * 2 * f0 * t)
            sig += 0.18 * np.sin(2 * np.pi * 3 * f0 * t)
        elif p == "Bearing rattle":
            # Sparse impulses ringing at ~3.5 kHz (band the BPF/HPF can isolate)
            sig += self._render_impulses(t0, n, ring_hz=3500.0, rate_hz=18.0, amp=0.6)
        elif p == "Belt squeal":
            # 2–3 kHz tone with FM wobble
            phase = 2 * np.pi * 2430.0 * t - (8.0 / 3.0) * np.cos(2 * np.pi * 3.0 * t)
            sig += 0.35 * np.sin(phase)
        elif p == "Looseness / rub":
            # Half-order subharmonic + broadband thumps
            sig += 0.25 * np.sin(2 * np.pi * 0.5 * f0 * t)
            sig += self._render_impulses(t0, n, ring_hz=800.0, rate_hz=6.0, amp=0.5)
        elif p == "Gear mesh":
            # Sharp tone at gear-mesh frequency with sidebands at f0
            fm = 0.4 * np.sin(2 * np.pi * f0 * t)
            sig += 0.30 * np.sin(2 * np.pi * 1450.0 * t + fm)

        self._t += n
        # Keep within [-1, 1]
        return np.clip(sig, -1.0, 1.0).astype(np.float32)

    def _render_impulses(self, t0: int, n: int, ring_hz: float, rate_hz: float, amp: float) -> np.ndarray:
        """Schedule + render decaying-sinusoid impulses (bearing-fault style)."""
        out = np.zeros(n, dtype=np.float64)
        fs = self.fs
        # Schedule new impulses for this block: Poisson-ish
        expected = rate_hz * n / fs
        n_new = self._rng.poisson(expected)
        for _ in range(n_new):
            offset = int(self._rng.integers(0, n))
            jitter_hz = ring_hz * (1.0 + 0.05 * self._rng.standard_normal())
            decay = self._rng.uniform(180.0, 400.0)  # 1/s
            a = amp * self._rng.uniform(0.5, 1.0)
            self._impulses.append((t0 + offset, jitter_hz, decay, a))

        # Render all live impulses; drop ones that have decayed below noise floor
        alive: list[tuple[int, float, float, float]] = []
        for start, fring, decay, a in self._impulses:
            local = np.arange(t0, t0 + n) - start
            mask = local >= 0
            if not np.any(mask):
                alive.append((start, fring, decay, a))
                continue
            tau = local[mask] / fs
            env = a * np.exp(-decay * tau)
            out[mask] += env * np.sin(2 * np.pi * fring * tau)
            # Keep if still meaningful at end of block
            if env[-1] > 1e-3:
                alive.append((start, fring, decay, a))
        self._impulses = alive
        return out


# ---------------------------------------------------------------------------
# Playful "K-12 Activity" theme — applied app-wide via QSS.
# ---------------------------------------------------------------------------
APP_QSS = """
* {
    font-family: "Helvetica Neue", sans-serif;
    color: #f4f1ff;
}
QMainWindow, QWidget {
    background-color: #1a1530;
}
QLabel {
    color: #f4f1ff;
    font-size: 13px;
}
QLabel[role="section"] {
    color: #ffd166;
    font-size: 16px;
    font-weight: 700;
    padding: 6px 0 2px 0;
}
QLabel[role="hint"] {
    color: #a89cd9;
    font-size: 11px;
    font-style: italic;
}
QLabel#peakReadout { font-size: 48px; font-weight: 700; }
QLabel#alarmReadout { font-size: 36px; font-weight: 700; }
QFrame#demoBanner QLabel, QFrame#bigBanner QLabel { background-color: transparent; }
QScrollArea { border: none; }
QScrollBar:vertical { background: #1a1530; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: #4a417f; min-height: 30px; border-radius: 5px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QPushButton {
    background-color: #2e2a5a;
    color: #f4f1ff;
    border: 2px solid #4a417f;
    border-radius: 10px;
    padding: 8px 12px;
    font-size: 13px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #3d3878;
    border-color: #7c6cff;
}
QPushButton:pressed {
    background-color: #524ba0;
}
QPushButton:disabled {
    color: #777;
    background-color: #221e3d;
    border-color: #2a264a;
}
QPushButton:checked {
    background-color: #06d6a0;
    color: #0a1226;
    border-color: #06d6a0;
}
QComboBox, QDoubleSpinBox, QSpinBox {
    background-color: #2e2a5a;
    color: #f4f1ff;
    border: 2px solid #4a417f;
    border-radius: 8px;
    padding: 4px 8px;
    font-size: 13px;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QComboBox QAbstractItemView {
    background-color: #2e2a5a;
    color: #f4f1ff;
    selection-background-color: #7c6cff;
    selection-color: #0a1226;
    border: 1px solid #4a417f;
}
QCheckBox {
    color: #f4f1ff;
    font-size: 13px;
    spacing: 8px;
}
QCheckBox::indicator {
    width: 18px; height: 18px;
    border: 2px solid #7c6cff;
    border-radius: 5px;
    background: #1a1530;
}
QCheckBox::indicator:checked {
    background: #ffd166;
    border-color: #ffd166;
}
QSlider::groove:horizontal {
    border: none;
    height: 6px;
    background: #2e2a5a;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #ef476f;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #ffd166;
    border: 2px solid #1a1530;
    width: 18px;
    margin: -8px 0;
    border-radius: 11px;
}
QSlider::handle:horizontal:hover {
    background: #fff;
}
QToolTip {
    background-color: #2e2a5a;
    color: #f4f1ff;
    border: 1px solid #7c6cff;
    padding: 4px;
    border-radius: 4px;
}
QMessageBox { background-color: #1a1530; }
"""


# ---------------------------------------------------------------------------
# Audio engine
# ---------------------------------------------------------------------------
class PlaybackWorker(QtCore.QThread):
    """Feed a buffered output stream without real-time Python callbacks."""

    def __init__(self, clip: np.ndarray, capture_fs: int, parent=None):
        super().__init__(parent)
        self.clip = np.ascontiguousarray(clip, dtype=np.float32)
        self.capture_fs = capture_fs
        self.output_fs = capture_fs
        self.underflows = 0
        self.cancelled = False
        self.error: str | None = None

    def run(self):
        try:
            output_device = sd.default.device[1]
            output = sd.query_devices(output_device, "output")
            self.output_fs = int(round(output["default_samplerate"]))
            audio = self.clip
            if self.output_fs != self.capture_fs:
                divisor = gcd(self.output_fs, self.capture_fs)
                audio = resample_poly(audio, self.output_fs // divisor,
                                      self.capture_fs // divisor)
            # Filtering/resampling is finished before the stream starts.
            audio = np.ascontiguousarray(np.clip(audio, -1.0, 1.0), dtype=np.float32)
            if self.isInterruptionRequested():
                self.cancelled = True
                return
            with sd.OutputStream(
                device=output_device, samplerate=self.output_fs, channels=1,
                dtype="float32", blocksize=0, latency=AUDIO_BUFFER_SECONDS,
            ) as stream:
                # Blocking writes run here, away from Qt's event loop. A
                # generous native buffer covers brief Python/plotting stalls.
                # Short writes also let Stop playback respond promptly.
                chunk_size = max(1, int(0.1 * self.output_fs))
                for offset in range(0, len(audio), chunk_size):
                    if self.isInterruptionRequested():
                        self.cancelled = True
                        stream.abort()
                        break
                    self.underflows += int(stream.write(audio[offset:offset + chunk_size]))
                # The context manager drains the final buffer before closing.
        except Exception as error:
            self.error = str(error)


class AudioEngine(QtCore.QObject):
    """Owns the sounddevice InputStream and shared ring buffers."""

    # Emitted whenever the active sample rate changes (e.g. when the user picks
    # a device whose native rate differs from the default).  Listeners should
    # rebuild any cached fs-dependent state (FFT freq axis, plot rects, etc.).
    samplerate_changed = QtCore.pyqtSignal(int)
    recording_finished = QtCore.pyqtSignal(bool)

    def __init__(self, fs: int = SAMPLE_RATE, block: int = BLOCK_SIZE):
        super().__init__()
        self.fs = fs
        self.block = block
        self.chain = FilterChain(fs)

        n_wave = int(WAVEFORM_SECONDS * fs)
        self.raw_buf = np.zeros(n_wave, dtype=np.float32)
        self.flt_buf = np.zeros(n_wave, dtype=np.float32)
        # Write index for the ring buffers; data is written at [_w : _w+n] (mod len)
        self._w = 0
        self.samples_received = 0
        # A linear view (oldest → newest) is recomputed lazily for plotting
        self._raw_view = np.zeros(n_wave, dtype=np.float32)
        self._flt_view = np.zeros(n_wave, dtype=np.float32)

        self._stream: sd.InputStream | None = None
        self._device: int | None = None

        # Synth source (soundboard) — can either replace mic or inject into it
        self.synth = SynthSource(fs, block)
        self._synth_active = False
        self._synth_additive = True
        self._synth_timer: QtCore.QTimer | None = None

        # Recording
        self._recording = False
        self._record_buffer: np.ndarray | None = None
        self._record_max = int(RECORD_SECONDS * fs)
        self._record_have = 0
        self._record_dropouts = 0
        self.last_record_dropouts = 0
        self.last_record_raw: np.ndarray | None = None
        self.last_record_flt: np.ndarray | None = None
        # Sample rate the last clip was captured at, so playback uses the same
        # rate even if the engine later switches devices / sample rates.
        self.last_record_fs = fs

    # -- device control --------------------------------------------------
    def list_devices(self):
        devs = sd.query_devices()
        return [(i, d) for i, d in enumerate(devs) if d["max_input_channels"] > 0]

    def start(self, device_index: int):
        self.stop()
        self._stop_synth_timer()
        self._device = device_index

        # Capture at the input device's preferred rate. Playback separately
        # resamples to the output device's preferred rate when needed.
        try:
            dev = sd.query_devices(device_index)
            native_fs = int(round(float(dev.get("default_samplerate") or self.fs)))
        except Exception:
            native_fs = self.fs

        if native_fs != self.fs:
            self._set_samplerate(native_fs)

        # blocksize=0 lets PortAudio pick its native hardware block size,
        # which avoids extra buffer adaptation and dropouts.
        self.reset_buffers()
        try:
            self._stream = sd.InputStream(
                samplerate=self.fs,
                blocksize=0,
                latency=AUDIO_BUFFER_SECONDS,
                device=device_index,
                channels=1,
                dtype="float32",
                callback=self._callback,
            )
            self._stream.start()
        except Exception:
            self.stop()
            if self._synth_active:
                self._start_synth_timer()
            raise
        if self._synth_active and self._synth_additive:
            self._stop_synth_timer()

    def _set_samplerate(self, new_fs: int):
        """Reconfigure all fs-dependent state for a new sample rate."""
        if new_fs == self.fs:
            return
        self.cancel_recording()
        self.fs = new_fs
        # Resize ring buffers to keep WAVEFORM_SECONDS of audio.
        n_wave = int(WAVEFORM_SECONDS * new_fs)
        self.raw_buf = np.zeros(n_wave, dtype=np.float32)
        self.flt_buf = np.zeros(n_wave, dtype=np.float32)
        self._raw_view = np.zeros(n_wave, dtype=np.float32)
        self._flt_view = np.zeros(n_wave, dtype=np.float32)
        self._w = 0
        self.samples_received = 0
        # Rebuild filter chain at the new fs while preserving the user's settings.
        old = self.chain
        self.chain = FilterChain(new_fs)
        self.chain.lp_on, self.chain.hp_on, self.chain.bp_on = old.lp_on, old.hp_on, old.bp_on
        self.chain.update_cutoffs(lp=old.lp_cut, hp=old.hp_cut,
                                  bp_lo=old.bp_lo, bp_hi=old.bp_hi)
        # Update the recording buffer size and the synth source.
        self._record_max = int(RECORD_SECONDS * new_fs)
        preset = self.synth.preset
        self.synth = SynthSource(new_fs, self.block)
        self.synth.set_preset(preset)
        if self._synth_timer is not None and self._synth_timer.isActive():
            self._start_synth_timer()
        self.samplerate_changed.emit(new_fs)

    def stop(self):
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self.cancel_recording()

    @property
    def is_running(self) -> bool:
        return self._stream is not None or self._synth_active

    def reset_buffers(self):
        self.raw_buf.fill(0)
        self.flt_buf.fill(0)
        self._w = 0
        self.samples_received = 0
        self.chain._rebuild()

    # -- synth (soundboard) ---------------------------------------------
    def is_synth_active(self) -> bool:
        return self._synth_active

    def start_synth(self, preset: str):
        """Start generating synthetic audio.

        In additive mode, the synth is mixed directly into the mic callback
        when the mic is running. If no mic is running, it falls back to a
        timer-generated synth-only stream so the soundboard still works.
        """
        if not self.is_running:
            self.reset_buffers()
        self.synth.set_preset(preset)
        self._synth_active = True
        if self._synth_additive and self._stream is not None:
            self._stop_synth_timer()
        else:
            if not self._synth_additive:
                self.stop()
            self._start_synth_timer()

    def set_synth_mode(self, additive: bool):
        self._synth_additive = bool(additive)
        if not self._synth_active:
            return
        if self._synth_additive:
            # Additive: the synth is mixed inside the mic callback. If the mic
            # is running we don't need the timer; if it isn't, the timer keeps
            # synth-only audio alive until the caller (re)starts the mic.
            if self._stream is not None:
                self._stop_synth_timer()
            else:
                self._start_synth_timer()
        else:
            # Replace: the synth owns the output. Stop the mic and drive the
            # synth from the timer instead.
            self.stop()
            self._start_synth_timer()

    def set_synth_preset(self, preset: str):
        self.synth.set_preset(preset)

    def stop_synth(self):
        self.cancel_recording()
        self._stop_synth_timer()
        self._synth_active = False

    def _start_synth_timer(self):
        if self._synth_timer is None:
            self._synth_timer = QtCore.QTimer(self)
            self._synth_timer.setTimerType(QtCore.Qt.PreciseTimer)
            self._synth_timer.timeout.connect(self._synth_tick)
        interval_ms = max(1, int(1000 * self.block / self.fs))
        self._synth_timer.start(interval_ms)

    def _stop_synth_timer(self):
        if self._synth_timer is not None:
            self._synth_timer.stop()

    def _synth_tick(self):
        self._handle_block(self.synth.next_block())

    # -- recording -------------------------------------------------------
    def start_recording(self):
        if not self.is_running or self._recording:
            return
        # Allocate once on the GUI thread. The capture callback only copies
        # into this array; it never concatenates a whole clip at its deadline.
        self._record_buffer = np.empty(self._record_max, dtype=np.float32)
        self._record_have = 0
        self._record_dropouts = 0
        self._recording = True

    def cancel_recording(self):
        if self._recording:
            self._recording = False
            self._record_buffer = None
            self.recording_finished.emit(False)

    def _finish_recording(self):
        if self._record_buffer is None:
            self._recording = False
            return
        self.last_record_raw = self._record_buffer
        self.last_record_flt = None
        # Remember the capture rate for correct-pitch playback.
        self.last_record_fs = self.fs
        self.last_record_dropouts = self._record_dropouts
        self._record_buffer = None
        self._recording = False
        self.recording_finished.emit(True)

    # -- audio callback (runs on PortAudio thread) -----------------------
    def _callback(self, indata, frames, time_info, status):
        if self._recording and (status.input_overflow or status.input_underflow):
            # Report from the GUI after capture, never print from this
            # time-sensitive callback (console I/O can itself cause gaps).
            self._record_dropouts += 1
        x = indata[:, 0].astype(np.float32, copy=False)
        if self._synth_active and self._synth_additive:
            x = np.clip(x + self.synth.next_block(len(x)), -1.0, 1.0).astype(np.float32)
        self._handle_block(x)

    def _handle_block(self, x: np.ndarray):
        """Shared path for both mic callback and synth timer."""
        y = self.chain.process(x)

        # Write into the ring buffers without allocating (no np.roll)
        n = len(x)
        L = self.raw_buf.shape[0]
        w = self._w
        end = w + n
        if end <= L:
            self.raw_buf[w:end] = x
            self.flt_buf[w:end] = y
        else:
            first = L - w
            self.raw_buf[w:] = x[:first]
            self.raw_buf[: end - L] = x[first:]
            self.flt_buf[w:] = y[:first]
            self.flt_buf[: end - L] = y[first:]
        self._w = end % L
        self.samples_received += n

        # Capture for recording
        recording = self._record_buffer
        if self._recording and recording is not None:
            remaining = self._record_max - self._record_have
            take = min(remaining, n)
            recording[self._record_have:self._record_have + take] = x[:take]
            if recording is self._record_buffer:
                self._record_have += take
                if self._record_have >= self._record_max:
                    self._finish_recording()

    def get_views(self) -> tuple[np.ndarray, np.ndarray]:
        """Return oldest→newest linearised views of the raw/filtered buffers."""
        w = self._w
        L = self.raw_buf.shape[0]
        # np.concatenate is one allocation; cheaper than two rolls per block
        self._raw_view = np.concatenate((self.raw_buf[w:], self.raw_buf[:w]))
        self._flt_view = np.concatenate((self.flt_buf[w:], self.flt_buf[:w]))
        return self._raw_view, self._flt_view

    def latest(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the most-recent `n` samples of (raw, filtered) without rolling."""
        L = self.raw_buf.shape[0]
        n = min(n, L)
        w = self._w
        if w >= n:
            return self.raw_buf[w - n: w], self.flt_buf[w - n: w]
        # wraps
        head = n - w
        raw = np.concatenate((self.raw_buf[L - head:], self.raw_buf[:w]))
        flt = np.concatenate((self.flt_buf[L - head:], self.flt_buf[:w]))
        return raw, flt


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class Dashboard(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🐾 FrED K-12 Activity — Listen to Machines!")
        self.resize(1500, 900)

        self.engine = AudioEngine()
        self._playback_worker: PlaybackWorker | None = None
        self._playback_label = "original"

        # Spectrogram history (rows = time, cols = freq bins) — written via a
        # ring index instead of np.roll so each tick is allocation-free.
        self.n_bins = FFT_SIZE // 2 + 1
        self.spec_img = np.full((SPEC_HISTORY, self.n_bins), -120.0, dtype=np.float32)
        self._spec_w = 0
        # ML feature baseline storage: (brightness, noisiness) per frame.
        self._baseline_feats: list[tuple[float, float]] = []

        # Cached DSP state to avoid per-tick allocations
        self._fft_window = np.hanning(FFT_SIZE).astype(np.float32)
        # Mask of "too low to be a real fault peak" bins — computed once
        # (uses the rfft frequency grid, set up further down in _build_ui)

        # Frame counter so we can throttle expensive redraws
        self._tick = 0

        # Baseline spectrum (for the dashed "healthy" curve on the FFT plot)
        self.baseline_db: np.ndarray | None = None

        # --- Simple ML model of the healthy sound ---
        # The computer learns two easy-to-picture numbers about "healthy":
        #   * brightness  = spectral centroid (is the sound high or low?)
        #   * noisiness   = spectral flatness (a smooth hum vs. a rough hiss?)
        # It then draws a "healthy circle" and rings the alarm when the live
        # sound wanders too far outside it. One number, one picture — no magic.
        self._baseline_feat_means: np.ndarray | None = None   # (2,) raw mean
        self._baseline_feat_stds: np.ndarray | None = None    # (2,) raw std
        self._baseline_radius_norm: float | None = None       # healthy radius (z-units)
        # Sensitivity: the alarm rings when the sound is this many healthy-radii
        # from the centre of the healthy cloud. 1.0 = right on the edge.
        self.anomaly_threshold = 2.0
        self.anomaly_score = 0.0

        # Baseline capture state
        self._baseline_capturing = False
        self._baseline_power_sum: np.ndarray | None = None
        self._baseline_frames = 0
        self._baseline_end_ms = 0
        self._baseline_timer: QtCore.QTimer | None = None
        self._baseline_last_sample = 0
        self._last_plot_sample = 0

        # Demo-script state
        self.demo_step = -1  # -1 == inactive

        self._build_ui()
        self._populate_devices()
        self.engine.samplerate_changed.connect(self._on_samplerate_changed)
        self.engine.recording_finished.connect(self._after_recording)
        self.device_combo.currentIndexChanged.connect(self._on_device_changed)
        self._sync_controls()

        # GUI refresh timer (~20 fps is plenty for visual feedback and far
        # lighter on CPU than 30 fps when log-FFT + spectrogram are drawing).
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._update_plots)
        self.timer.start(REFRESH_MS)

    # -- UI construction -------------------------------------------------
    def _section(self, text: str) -> QtWidgets.QLabel:
        lbl = QtWidgets.QLabel(text)
        lbl.setProperty("role", "section")
        return lbl

    def _hint(self, text: str) -> QtWidgets.QLabel:
        lbl = QtWidgets.QLabel(text)
        lbl.setProperty("role", "hint")
        lbl.setWordWrap(True)
        return lbl

    def _build_ui(self):
        # Brighter plot palette for a friendlier look
        # antialias=False is ~3–5× faster for line plots in pyqtgraph; the
        # difference is barely visible in the live view but the lag drops a lot.
        pg.setConfigOptions(antialias=False, background="#0e0a24", foreground="#f4f1ff", useOpenGL=False)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # ---- left control panel (scrollable) ----
        side_scroll = QtWidgets.QScrollArea()
        side_scroll.setWidgetResizable(True)
        side_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        side_scroll.setFixedWidth(330)
        side_scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        side_host = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(side_host)
        side.setContentsMargins(8, 4, 12, 12)
        side.setSpacing(6)
        side_scroll.setWidget(side_host)
        root.addWidget(side_scroll, 0)

        # Friendly title at the top of the sidebar
        title = QtWidgets.QLabel("🐾 <b>FrED K-12 Activity</b><br>"
                                 "<span style='color:#a89cd9;font-size:11px'>"
                                 "Listen to machines. Spot the troublemakers.</span>")
        title.setStyleSheet("font-size: 18px; color: #ffd166; padding: 4px 0 8px 0;")
        title.setWordWrap(True)
        side.addWidget(title)

        # Device picker
        side.addWidget(self._section("🎧 Where am I listening?"))
        self.device_combo = QtWidgets.QComboBox()
        self.device_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.device_combo.setMinimumContentsLength(18)
        side.addWidget(self.device_combo)

        self.synth_combo = QtWidgets.QComboBox()
        self.synth_combo.addItem("🎙️ Microphone only", userData=None)
        for name in SYNTH_PRESETS:
            self.synth_combo.addItem(name, userData=name)
        self.synth_combo.currentIndexChanged.connect(self._on_synth_changed)
        side.addWidget(self.synth_combo)
        self.synth_inject_cb = QtWidgets.QCheckBox("Mix soundboard with microphone")
        self.synth_inject_cb.setChecked(True)
        self.synth_inject_cb.toggled.connect(self._on_synth_inject_toggled)
        side.addWidget(self.synth_inject_cb)
        side.addWidget(self._hint("No machine? Choose a soundboard preset. Record and replay a clip to hear it."))
        self.start_btn = QtWidgets.QPushButton("▶  Start listening")
        self.start_btn.setCheckable(True)
        self.start_btn.toggled.connect(self._on_start_toggled)
        self.start_btn.setMinimumHeight(40)
        side.addWidget(self.start_btn)
        self.source_status = self._hint("Stopped — choose a source to begin.")
        side.addWidget(self.source_status)

        side.addSpacing(8)

        # Filters
        side.addWidget(self._section("🎛️  Sound filters"))
        side.addWidget(self._hint("Choose frequencies to keep. Use Play filtered to hear the result."))
        self.lp_btn, self.lp_slider, self.lp_lbl = self._make_filter_row(
            "Low-pass", 50, 20000, int(self.engine.chain.lp_cut),
            lambda v: self._on_lp_changed(v),
            lambda on: self._on_filter_toggled("lp", on),
        )
        side.addLayout(self.lp_btn)
        self.hp_btn_row, self.hp_slider, self.hp_lbl = self._make_filter_row(
            "High-pass", 20, 10000, int(self.engine.chain.hp_cut),
            lambda v: self._on_hp_changed(v),
            lambda on: self._on_filter_toggled("hp", on),
        )
        side.addLayout(self.hp_btn_row)

        # Band-pass needs two sliders
        self.bp_btn = QtWidgets.QPushButton("Band-pass · Off")
        self.bp_btn.setCheckable(True)
        self.bp_btn.toggled.connect(lambda on: self._on_filter_toggled("bp", on))
        side.addWidget(self.bp_btn)
        self.bp_lo_slider, self.bp_lo_lbl = self._make_slider(
            "Lower cutoff", 20, 19999, int(self.engine.chain.bp_lo), self._on_bp_lo_changed)
        side.addLayout(self.bp_lo_lbl[1])
        self.bp_hi_slider, self.bp_hi_lbl = self._make_slider(
            "Upper cutoff", 21, 20000, int(self.engine.chain.bp_hi), self._on_bp_hi_changed)
        side.addLayout(self.bp_hi_lbl[1])

        side.addSpacing(8)

        # FFT trace toggles
        side.addWidget(self._section("📈  What to show on the FFT"))
        self.show_raw_cb = QtWidgets.QCheckBox("Original spectrum")
        self.show_raw_cb.setChecked(True)
        self.show_flt_cb = QtWidgets.QCheckBox("Filtered spectrum")
        self.show_flt_cb.setChecked(True)
        side.addWidget(self.show_raw_cb)
        side.addWidget(self.show_flt_cb)

        side.addSpacing(8)

        # Baseline / anomaly
        side.addWidget(self._section("🎯  Learn the healthy sound"))
        side.addWidget(self._hint(
            f"Press the button while the machine is healthy. "
            f"We'll learn from {BASELINE_SECONDS:.0f} seconds of original audio."))
        self.baseline_btn = QtWidgets.QPushButton("🎓 Capture baseline")
        self.baseline_btn.setMinimumHeight(40)
        self.baseline_btn.clicked.connect(self._on_capture_baseline)
        side.addWidget(self.baseline_btn)
        self.clear_baseline_btn = QtWidgets.QPushButton("✖ Forget baseline")
        self.clear_baseline_btn.clicked.connect(self._on_clear_baseline)
        side.addWidget(self.clear_baseline_btn)

        side.addWidget(self._hint(
            "Alarm threshold: allowed distance from the healthy sound. "
            "A higher number makes the alarm less sensitive."))
        thresh_row = QtWidgets.QHBoxLayout()
        thresh_row.addWidget(QtWidgets.QLabel("Alarm threshold:"))
        self.thresh_spin = QtWidgets.QDoubleSpinBox()
        self.thresh_spin.setRange(1.0, 5.0)
        self.thresh_spin.setSingleStep(0.25)
        self.thresh_spin.setValue(self.anomaly_threshold)
        self.thresh_spin.valueChanged.connect(self._on_thresh_changed)
        thresh_row.addWidget(self.thresh_spin)
        side.addLayout(thresh_row)

        self.anomaly_lbl = QtWidgets.QLabel("Anomaly score: — (no baseline yet)")
        self.anomaly_lbl.setWordWrap(True)
        f = self.anomaly_lbl.font()
        f.setPointSize(13)
        f.setBold(True)
        self.anomaly_lbl.setFont(f)
        side.addWidget(self.anomaly_lbl)

        side.addSpacing(8)

        # Record / playback
        side.addWidget(self._section("📼  Record & replay"))
        self.record_btn = QtWidgets.QPushButton(f"🔴 Record {RECORD_SECONDS:.0f}s clip")
        self.record_btn.setMinimumHeight(40)
        self.record_btn.clicked.connect(self._on_record_clicked)
        side.addWidget(self.record_btn)
        self.play_raw_btn = QtWidgets.QPushButton("▶ Play original")
        self.play_raw_btn.clicked.connect(lambda: self._play_back(filtered=False))
        side.addWidget(self.play_raw_btn)
        self.play_flt_btn = QtWidgets.QPushButton("▶ Play filtered")
        self.play_flt_btn.clicked.connect(lambda: self._play_back(filtered=True))
        side.addWidget(self.play_flt_btn)
        self.stop_playback_btn = QtWidgets.QPushButton("■ Stop playback")
        self.stop_playback_btn.clicked.connect(self._stop_playback)
        side.addWidget(self.stop_playback_btn)
        self.record_status = QtWidgets.QLabel("No recording yet.")
        self.record_status.setProperty("role", "hint")
        self.record_status.setWordWrap(True)
        side.addWidget(self.record_status)

        side.addSpacing(8)

        # Presentation / event mode
        side.addWidget(self._section("🎬  Show mode"))
        self.bigtext_cb = QtWidgets.QCheckBox("Large readouts")
        self.bigtext_cb.toggled.connect(self._on_bigtext_toggled)
        side.addWidget(self.bigtext_cb)
        self.demo_btn = QtWidgets.QPushButton("🚀 Start guided demo")
        self.demo_btn.setMinimumHeight(40)
        self.demo_btn.clicked.connect(self._on_demo_start)
        side.addWidget(self.demo_btn)

        side.addStretch(1)

        # ---- right side: banners + plots ----
        right = QtWidgets.QVBoxLayout()
        root.addLayout(right, 1)

        # Demo-script banner (one big button, hidden until activated)
        self.demo_banner = QtWidgets.QFrame()
        self.demo_banner.setObjectName("demoBanner")
        self.demo_banner.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.demo_banner.setStyleSheet(
            "QFrame#demoBanner { background-color: #2a1a4a; border: 3px solid #7c6cff; border-radius: 14px; }"
        )
        demo_lay = QtWidgets.QHBoxLayout(self.demo_banner)
        self.demo_step_lbl = QtWidgets.QLabel("")
        df = self.demo_step_lbl.font(); df.setPointSize(16); df.setBold(True)
        self.demo_step_lbl.setFont(df)
        self.demo_step_lbl.setWordWrap(True)
        self.demo_step_lbl.setStyleSheet("color: #ffffff;")
        demo_lay.addWidget(self.demo_step_lbl, 1)
        self.demo_next_btn = QtWidgets.QPushButton("Next ▶")
        nf = self.demo_next_btn.font(); nf.setPointSize(18); nf.setBold(True)
        self.demo_next_btn.setFont(nf)
        self.demo_next_btn.setMinimumSize(110, 54)
        self.demo_next_btn.setStyleSheet(
            "QPushButton { background-color: #06d6a0; color: #0a1226; border-radius: 10px; padding: 8px 18px; border: none; }"
            "QPushButton:hover { background-color: #2af0bb; }"
        )
        self.demo_next_btn.clicked.connect(self._on_demo_next)
        demo_lay.addWidget(self.demo_next_btn, 0)
        self.demo_exit_btn = QtWidgets.QPushButton("Exit")
        self.demo_exit_btn.setMinimumHeight(54)
        self.demo_exit_btn.clicked.connect(self._on_demo_exit)
        demo_lay.addWidget(self.demo_exit_btn, 0)
        self.demo_banner.setVisible(False)
        right.addWidget(self.demo_banner)

        # Big-text overlay (huge peak Hz + alarm state, visible from far away)
        self.big_banner = QtWidgets.QFrame()
        self.big_banner.setObjectName("bigBanner")
        self.big_banner.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.big_banner.setStyleSheet(
            "QFrame#bigBanner { background-color: #0e0a24; border: 3px solid #ffd166; border-radius: 14px; }"
        )
        big_lay = QtWidgets.QHBoxLayout(self.big_banner)
        # Peak frequency big readout
        peak_col = QtWidgets.QVBoxLayout()
        peak_cap = QtWidgets.QLabel("DOMINANT FREQUENCY")
        self.big_peak_caption = peak_cap
        pc = peak_cap.font(); pc.setPointSize(11); pc.setBold(True); peak_cap.setFont(pc)
        peak_cap.setStyleSheet("color: #aaaaaa;")
        peak_cap.setAlignment(QtCore.Qt.AlignCenter)
        self.big_peak_lbl = QtWidgets.QLabel("— Hz")
        self.big_peak_lbl.setObjectName("peakReadout")
        bf = self.big_peak_lbl.font(); bf.setPointSize(60); bf.setBold(True)
        self.big_peak_lbl.setFont(bf)
        self.big_peak_lbl.setStyleSheet("color: #ffd166;")
        self.big_peak_lbl.setAlignment(QtCore.Qt.AlignCenter)
        peak_col.addWidget(peak_cap)
        peak_col.addWidget(self.big_peak_lbl)
        big_lay.addLayout(peak_col, 1)

        # Alarm state big readout
        alarm_col = QtWidgets.QVBoxLayout()
        alarm_cap = QtWidgets.QLabel("MACHINE STATE")
        ac = alarm_cap.font(); ac.setPointSize(11); ac.setBold(True); alarm_cap.setFont(ac)
        alarm_cap.setStyleSheet("color: #aaaaaa;")
        alarm_cap.setAlignment(QtCore.Qt.AlignCenter)
        self.big_alarm_lbl = QtWidgets.QLabel("— no baseline —")
        self.big_alarm_lbl.setObjectName("alarmReadout")
        af = self.big_alarm_lbl.font(); af.setPointSize(48); af.setBold(True)
        self.big_alarm_lbl.setFont(af)
        self.big_alarm_lbl.setStyleSheet("color: #888;")
        self.big_alarm_lbl.setAlignment(QtCore.Qt.AlignCenter)
        alarm_col.addWidget(alarm_cap)
        alarm_col.addWidget(self.big_alarm_lbl)
        big_lay.addLayout(alarm_col, 1)
        self.big_banner.setVisible(False)
        right.addWidget(self.big_banner)

        # ---- right plot area ----
        plots = pg.GraphicsLayoutWidget()
        # Preserve readable chart heights when presentation banners are open.
        # Smaller windows can scroll the charts instead of crushing their axes.
        plots.setMinimumHeight(680)
        plot_scroll = QtWidgets.QScrollArea()
        plot_scroll.setWidgetResizable(True)
        plot_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        plot_scroll.setWidget(plots)
        right.addWidget(plot_scroll, 1)

        # Waveform
        self.wave_plot = plots.addPlot(row=0, col=0, title="🌊 Waveform — the sound as a wiggle")
        self.wave_plot.setYRange(-1.0, 1.0)
        self.wave_plot.setLabel("bottom", "Time", units="s")
        self.wave_plot.showGrid(x=True, y=True, alpha=0.2)
        self.wave_plot.addLegend(offset=(10, 10), colCount=2,
                                  brush=pg.mkBrush(14, 10, 36, 220))
        n_wave = len(self.engine.raw_buf)
        self._wave_t = np.arange(-n_wave, 0) / self.engine.fs
        self.wave_plot.setXRange(-WAVEFORM_SECONDS, 0, padding=0)
        self.wave_plot.setLabel("left", "Amplitude")
        self.wave_raw_curve = self.wave_plot.plot(
            self._wave_t, self.engine.raw_buf, pen=pg.mkPen((124, 108, 255), width=1.5), name="original")
        self.wave_flt_curve = self.wave_plot.plot(
            self._wave_t, self.engine.flt_buf, pen=pg.mkPen((255, 209, 102), width=1.5), name="filtered")

        # Level meter (compact, next to waveform)
        self.level_plot = plots.addPlot(row=0, col=1, title="Level · original")
        self.level_plot.setMaximumWidth(160)
        self.level_plot.setYRange(-80, 0)
        self.level_plot.setXRange(0, 1)
        self.level_plot.setMouseEnabled(x=False, y=False)
        self.level_plot.hideAxis("bottom")
        self.level_bar = pg.BarGraphItem(
            x=[0.5], y0=[-80], height=[0], width=0.6, brush=(80, 220, 120))
        self.level_plot.addItem(self.level_bar)
        self.level_text = pg.TextItem("— dBFS", anchor=(0.5, 0.0), color=(230, 230, 230),
                                      fill=pg.mkBrush(14, 10, 36, 220))
        self.level_text.setPos(0.5, -2)
        self.level_plot.addItem(self.level_text)

        # FFT
        self.fft_plot = plots.addPlot(row=1, col=0, colspan=2, title="🎶 FFT — which notes are inside?")
        self.fft_plot.setLogMode(x=True, y=False)
        self.fft_plot.setLabel("bottom", "Frequency", units="Hz")
        self.fft_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.fft_plot.getAxis("bottom").setTicks([[
            (np.log10(hz), label) for hz, label in (
                (20, "20"), (50, "50"), (100, "100"), (200, "200"),
                (500, "500"), (1000, "1k"), (2000, "2k"), (5000, "5k"),
                (10000, "10k"), (20000, "20k"))
        ]])
        self.fft_plot.setLabel("left", "Level", units="dBFS")
        self.fft_plot.setYRange(-100, 0)
        self.fft_plot.showGrid(x=True, y=True, alpha=0.2)
        self.fft_plot.addLegend(offset=(10, -10), colCount=3,
                                 brush=pg.mkBrush(14, 10, 36, 220))
        self._fft_f = np.fft.rfftfreq(FFT_SIZE, 1.0 / self.engine.fs)
        self._fft_f_safe = np.where(self._fft_f <= 0, 1e-1, self._fft_f)
        self._lowmask = self._fft_f < 30
        self.fft_plot.setXRange(np.log10(20), np.log10(self.engine.fs / 2), padding=0)
        self.fft_raw_curve = self.fft_plot.plot(
            self._fft_f_safe, np.full(self.n_bins, -120.0),
            pen=pg.mkPen((124, 108, 255), width=1.6), name="original")
        self.fft_flt_curve = self.fft_plot.plot(
            self._fft_f_safe, np.full(self.n_bins, -120.0),
            pen=pg.mkPen((255, 209, 102), width=1.6), name="filtered")
        self.fft_base_curve = self.fft_plot.plot(
            self._fft_f_safe, np.full(self.n_bins, -120.0),
            pen=pg.mkPen((6, 214, 160), width=1.6, style=QtCore.Qt.DashLine), name="healthy")
        self.peak_marker = pg.InfiniteLine(angle=90, pen=pg.mkPen((239, 71, 111), width=1.5, style=QtCore.Qt.DotLine))
        self.fft_plot.addItem(self.peak_marker)
        self.peak_text = pg.TextItem("", color=(239, 71, 111), anchor=(0, 0),
                                     fill=pg.mkBrush(14, 10, 36, 220))
        self.fft_plot.addItem(self.peak_text)

        # Spectrogram
        self.spec_plot = plots.addPlot(row=2, col=0, colspan=2, title="🌈 Spectrogram — original sound, brighter = louder")
        # Time should be along the X axis (left→right) and frequency along Y.
        self.spec_plot.setLabel("bottom", "Time (newest at right)", units="s")
        self.spec_plot.setLabel("left", "Frequency", units="Hz")
        self.spec_img_item = pg.ImageItem(axisOrder="row-major")
        self.spec_img_item.setImage(self.spec_img.T, autoLevels=False)
        self.spec_plot.addItem(self.spec_img_item)
        # Map image pixels to frequency on y axis
        f_max = self.engine.fs / 2
        # Now X extent = time history (columns), Y extent = frequency (rows)
        self.spec_img_item.setRect(QtCore.QRectF(-SPEC_SECONDS, 0, SPEC_SECONDS, f_max))
        self.spec_plot.setXRange(-SPEC_SECONDS, 0, padding=0)
        self.spec_plot.setYRange(0, f_max, padding=0)
        cmap = pg.colormap.get("magma")
        self.spec_img_item.setLookupTable(cmap.getLookupTable())
        self.spec_img_item.setLevels([-100, -10])

        # ---- ML "brain" view: healthy cloud + live dot + alarm boundary ----
        self.feat_plot = plots.addPlot(
            row=3, col=0, colspan=2,
            title="🔬 The computer's brain — capture a healthy baseline to begin")
        self.feat_plot.setLabel('bottom', 'Brightness', units='Hz')
        self.feat_plot.setLabel('left', 'Noisiness (0–1)')
        self.feat_plot.getAxis('left').enableAutoSIPrefix(False)
        self.feat_plot.setXRange(0, self.engine.fs / 2, padding=0)
        self.feat_plot.setYRange(0, 1, padding=0)
        self.feat_plot.showGrid(x=True, y=True, alpha=0.2)
        self.feat_plot.addLegend(offset=(10, 10), colCount=3,
                                  brush=pg.mkBrush(14, 10, 36, 220))
        # Green cloud = the healthy examples the computer learned
        self.feat_scatter = pg.ScatterPlotItem(
            size=7, pen=None, brush=pg.mkBrush(6, 214, 160, 120), name="healthy examples")
        self.feat_plot.addItem(self.feat_scatter)
        # Dashed circle = the alarm boundary (grows/shrinks with sensitivity)
        self.feat_circle = self.feat_plot.plot(
            [], [], pen=pg.mkPen((255, 209, 102), width=2, style=QtCore.Qt.DashLine),
            name="alarm boundary")
        # Big dot = the live sound right now (green inside, red outside)
        self.feat_curr = pg.ScatterPlotItem(
            size=16, pen=pg.mkPen('w', width=1.5), brush=pg.mkBrush(255, 200, 80),
            name="right now")
        self.feat_plot.addItem(self.feat_curr)

        # Give each stacked plot a sensible share of the vertical space so
        # nothing gets squashed on smaller screens.
        layout = plots.ci.layout
        layout.setRowStretchFactor(0, 2)  # waveform + level
        layout.setRowStretchFactor(1, 3)  # FFT
        layout.setRowStretchFactor(2, 3)  # spectrogram
        layout.setRowStretchFactor(3, 3)  # ML brain view
        self.wave_flt_curve.hide()
        self.fft_flt_curve.hide()
        self.fft_base_curve.hide()
        self.peak_marker.hide()
        self.peak_text.hide()

    def _make_slider(self, label, lo, hi, val, cb):
        row = QtWidgets.QVBoxLayout()
        row.setSpacing(3)
        lbl = QtWidgets.QLabel(f"{label}: {val:,} Hz")
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slider.setRange(lo, hi)
        slider.setValue(val)
        slider.valueChanged.connect(lambda v: (lbl.setText(f"{label}: {v:,} Hz"), cb(v)))
        row.addWidget(lbl)
        row.addWidget(slider)
        return slider, (lbl, row)

    def _make_filter_row(self, name, lo, hi, val, cb_val, cb_on):
        outer = QtWidgets.QVBoxLayout()
        btn = QtWidgets.QPushButton(f"{name} · Off")
        btn.setCheckable(True)
        btn.toggled.connect(cb_on)
        outer.addWidget(btn)
        slider, (lbl, row) = self._make_slider("Cutoff", lo, hi, val, cb_val)
        outer.addLayout(row)
        # Attach btn for later styling
        outer.btn = btn  # type: ignore[attr-defined]
        return outer, slider, lbl

    # -- device list -----------------------------------------------------
    def _populate_devices(self):
        self.device_combo.clear()
        try:
            devs = self.engine.list_devices()
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Audio error", str(e))
            return
        default_in = sd.default.device[0] if sd.default.device else None
        chosen = 0
        for i, (idx, d) in enumerate(devs):
            label = f"[{idx}] {d['name']}  ({int(d['default_samplerate'])} Hz)"
            self.device_combo.addItem(label, userData=idx)
            if idx == default_in:
                chosen = i
        if devs:
            self.device_combo.setCurrentIndex(chosen)
        else:
            self.device_combo.addItem("No microphone available", userData=None)

    def _sync_controls(self):
        """Keep all controls tied to the same actual audio/capture state."""
        running = self.engine.is_running
        self.start_btn.blockSignals(True)
        self.start_btn.setChecked(running)
        self.start_btn.blockSignals(False)
        self.start_btn.setText("■  Stop listening" if running else "▶  Start listening")
        self.start_btn.setEnabled(running or self.device_combo.currentData() is not None
                                  or self.synth_combo.currentData() is not None)
        self.synth_inject_cb.setEnabled(self.synth_combo.currentData() is not None
                                        and self.device_combo.currentData() is not None)
        ready = running and self.engine.samples_received >= FFT_SIZE
        self.baseline_btn.setEnabled(ready and not self._baseline_capturing)
        self.clear_baseline_btn.setEnabled(self.baseline_db is not None or self._baseline_capturing)
        playing = self._playback_worker is not None
        self.record_btn.setEnabled(running and not self.engine._recording and not playing)
        has_clip = (self.engine.last_record_raw is not None and not self.engine._recording
                    and not playing and not self._baseline_capturing)
        self.play_raw_btn.setEnabled(has_clip)
        self.play_flt_btn.setEnabled(has_clip and self.engine.chain.any_on)
        self.stop_playback_btn.setEnabled(playing)
        sources = []
        if self.engine._stream is not None:
            sources.append("microphone")
        if self.engine.is_synth_active():
            sources.append(self.engine.synth.preset)
        self.source_status.setText(
            f"Live · {' + '.join(sources)} · {self.engine.fs:,} Hz"
            if running else "Stopped — choose a source to begin.")

    def _on_device_changed(self, _index: int):
        if self.engine.is_running and (not self.engine.is_synth_active()
                                       or self.synth_inject_cb.isChecked()):
            self._on_clear_baseline()
            self._on_start_toggled(True)
        self._sync_controls()

    def _on_samplerate_changed(self, new_fs: int):
        """Rebuild fs-dependent state when the engine adopts a new sample rate."""
        # Waveform time axis (length matches new ring buffer)
        n_wave = len(self.engine.raw_buf)
        self._wave_t = np.arange(-n_wave, 0) / new_fs

        # FFT frequency grid + dependent caches
        self._fft_f = np.fft.rfftfreq(FFT_SIZE, 1.0 / new_fs)
        self._fft_f_safe = np.where(self._fft_f <= 0, 1e-1, self._fft_f)
        self._lowmask = self._fft_f < 30

        # Spectrogram mapping: X=time history, Y=frequency
        f_max = new_fs / 2
        self.spec_img_item.setRect(QtCore.QRectF(-SPEC_SECONDS, 0, SPEC_SECONDS, f_max))
        self.spec_plot.setYRange(0, f_max, padding=0)
        self.fft_plot.setXRange(np.log10(20), np.log10(f_max), padding=0)

        # Clear the spectrogram + any baseline (it was captured at the old fs)
        self.spec_img.fill(-120.0)
        self._spec_w = 0
        self._last_plot_sample = 0
        self._on_clear_baseline()
        maximum = min(20000, int(new_fs * 0.499))
        chain = self.engine.chain
        controls = (
            (self.lp_slider, self.lp_lbl, "Cutoff", maximum, chain.lp_cut),
            (self.hp_slider, self.hp_lbl, "Cutoff", min(10000, maximum), chain.hp_cut),
            (self.bp_lo_slider, self.bp_lo_lbl[0], "Lower cutoff", maximum - 1, chain.bp_lo),
            (self.bp_hi_slider, self.bp_hi_lbl[0], "Upper cutoff", maximum, chain.bp_hi),
        )
        for slider, label, name, limit, value in controls:
            slider.blockSignals(True)
            slider.setMaximum(limit)
            slider.setValue(int(value))
            slider.blockSignals(False)
            label.setText(f"{name}: {slider.value():,} Hz")
        chain.update_cutoffs(lp=self.lp_slider.value(), hp=self.hp_slider.value(),
                             bp_lo=self.bp_lo_slider.value(), bp_hi=self.bp_hi_slider.value())

        # Show the actual running rate in the status / title for transparency
        self.setWindowTitle(
            f"🐾 FrED K-12 Activity — Listen to Machines!  ({new_fs} Hz)"
        )

    # -- handlers --------------------------------------------------------
    def _on_start_toggled(self, on: bool):
        if on:
            preset = self.synth_combo.currentData()
            if preset is not None and not self.engine.is_synth_active():
                self.engine.start_synth(preset)
            # In replace mode, an active soundboard preset owns the stream.
            # In additive mode, start the mic so the synth can be injected.
            if self.engine.is_synth_active() and not self.engine._synth_additive:
                self._sync_controls()
                return
            idx = self.device_combo.currentData()
            if idx is None:
                if self.synth_combo.currentData() is not None:
                    self.engine.start_synth(self.synth_combo.currentData())
                self._sync_controls()
                return
            try:
                self.engine.start(int(idx))
            except Exception as e:
                QtWidgets.QMessageBox.critical(self, "Stream error", str(e))
        else:
            self.engine.stop()
            self.engine.stop_synth()
            if self._baseline_capturing:
                self._on_clear_baseline()
        self._sync_controls()
        self._update_plots()

    def _on_filter_toggled(self, which, on):
        chain = self.engine.chain
        if which == "lp":
            chain.lp_on = on
            self.lp_btn.btn.setText(f"Low-pass · {'On' if on else 'Off'}")
        elif which == "hp":
            chain.hp_on = on
            self.hp_btn_row.btn.setText(f"High-pass · {'On' if on else 'Off'}")
        elif which == "bp":
            chain.bp_on = on
            self.bp_btn.setText(f"Band-pass · {'On' if on else 'Off'}")
        chain._rebuild()
        self._sync_controls()

    def _on_lp_changed(self, v): self.engine.chain.update_cutoffs(lp=v)
    def _on_hp_changed(self, v): self.engine.chain.update_cutoffs(hp=v)
    def _on_bp_lo_changed(self, v):
        if v >= self.bp_hi_slider.value():
            self.bp_hi_slider.setValue(v + 1)
        self.engine.chain.update_cutoffs(bp_lo=v, bp_hi=self.bp_hi_slider.value())

    def _on_bp_hi_changed(self, v):
        if v <= self.bp_lo_slider.value():
            self.bp_lo_slider.setValue(v - 1)
        self.engine.chain.update_cutoffs(bp_lo=self.bp_lo_slider.value(), bp_hi=v)

    def _on_capture_baseline(self):
        # Start a rolling average across BASELINE_SECONDS of audio.
        if (self._baseline_capturing or not self.engine.is_running
                or self.engine.samples_received < FFT_SIZE):
            return
        self._on_clear_baseline()
        self._baseline_capturing = True
        self._baseline_power_sum = np.zeros(self.n_bins, dtype=np.float64)
        self._baseline_frames = 0
        self._baseline_feats = []
        self._baseline_last_sample = self.engine.samples_received
        self._baseline_end_ms = int(QtCore.QDateTime.currentMSecsSinceEpoch()
                                    + BASELINE_SECONDS * 1000)
        if self._baseline_timer is None:
            self._baseline_timer = QtCore.QTimer(self)
            self._baseline_timer.timeout.connect(self._baseline_tick)
        # Sample ~10 frames per second
        self._baseline_timer.start(100)
        self.baseline_btn.setEnabled(False)
        self.baseline_btn.setText(f"Capturing baseline… {BASELINE_SECONDS:.0f}s")
        self._sync_controls()

    def _baseline_tick(self):
        if not self._baseline_capturing:
            return
        if not self.engine.is_running:
            self._on_clear_baseline()
            return
        if self.engine.samples_received == self._baseline_last_sample:
            return
        self._baseline_last_sample = self.engine.samples_received
        # Accumulate one FFT power frame + its 2 features from recent audio.
        spec_db = self._compute_fft_db(self.engine.latest(FFT_SIZE)[0])
        power = np.power(10.0, spec_db / 10.0)
        assert self._baseline_power_sum is not None
        self._baseline_power_sum += power

        centroid, flatness = self._features_from_db(spec_db)
        self._baseline_feats.append((centroid, flatness))
        self._baseline_frames += 1

        remaining_ms = self._baseline_end_ms - int(QtCore.QDateTime.currentMSecsSinceEpoch())
        if remaining_ms > 0:
            self.baseline_btn.setText(
                f"Capturing baseline… {remaining_ms / 1000:.1f}s")
            return

        # ---- Finalise: build the healthy model from the collected examples ----
        if self._baseline_timer is not None:
            self._baseline_timer.stop()

        feats = np.array(self._baseline_feats, dtype=np.float64)
        if self._baseline_frames > 0 and feats.shape[0] >= 2:
            # Average spectrum → the dashed "healthy" curve on the FFT plot.
            avg_power = self._baseline_power_sum / float(self._baseline_frames)
            self.baseline_db = (10.0 * np.log10(avg_power + 1e-30)).astype(np.float32)

            # Learn the centre (mean) and spread (std) of each feature so we
            # can measure "how many spreads away" the live sound is.
            means = feats.mean(axis=0)
            stds = feats.std(axis=0)
            stds = np.where(stds < 1e-9, 1.0, stds)  # guard near-constant features
            self._baseline_feat_means = means
            self._baseline_feat_stds = stds

            # Healthy radius = how far the healthy examples typically sit from
            # the centre, in "spreads" (z-units). 90th percentile ignores a
            # couple of noisy outliers; floor of 0.5 keeps the circle visible.
            cloud_norm = (feats - means) / stds
            dists = np.linalg.norm(cloud_norm, axis=1)
            self._baseline_radius_norm = float(max(0.5, np.percentile(dists, 90)))

            self.feat_scatter.setData(feats[:, 0].tolist(), feats[:, 1].tolist())
            self._update_baseline_circle_display()
            self.fft_base_curve.setData(self._fft_f_safe, self.baseline_db)
            self.fft_base_curve.show()
            self.feat_plot.enableAutoRange()
            self.feat_plot.setTitle(
                "🔬 The computer's brain — stay inside the healthy boundary")
            self.baseline_btn.setText("🎓 Recapture baseline")
        else:
            self.baseline_btn.setText("🎓 Capture baseline")
        self._baseline_capturing = False
        self._baseline_power_sum = None
        self._sync_controls()

    def _on_clear_baseline(self):
        # Cancel any in-progress capture
        if self._baseline_capturing and self._baseline_timer is not None:
            self._baseline_timer.stop()
            self._baseline_capturing = False
            self._baseline_power_sum = None
            self.baseline_btn.setEnabled(True)
        self.baseline_db = None
        self._baseline_feat_means = None
        self._baseline_feat_stds = None
        self._baseline_radius_norm = None
        self._baseline_feats = []
        self.anomaly_score = 0.0
        self.fft_base_curve.setData(self._fft_f_safe, np.full(self.n_bins, -120.0))
        self.fft_base_curve.hide()
        self.feat_scatter.setData([], [])
        self.feat_circle.setData([], [])
        self.feat_curr.setData([], [])
        self.feat_plot.setTitle(
            "🔬 The computer's brain — capture a healthy baseline to begin")
        self.feat_plot.setXRange(0, self.engine.fs / 2, padding=0)
        self.feat_plot.setYRange(0, 1, padding=0)
        self.baseline_btn.setText("🎓 Capture baseline")
        self.anomaly_lbl.setText("Anomaly score: — (no baseline yet)")
        self.anomaly_lbl.setStyleSheet("")
        self.big_alarm_lbl.setText("— no baseline —")
        self.big_alarm_lbl.setStyleSheet("color: #888;")
        self._sync_controls()

    def _on_thresh_changed(self, v):
        self.anomaly_threshold = float(v)
        # Grow/shrink the healthy boundary circle to match the new sensitivity.
        self._update_baseline_circle_display()
        self._update_plots()

    def _update_baseline_circle_display(self):
        """Draw the alarm boundary = healthy radius × sensitivity, on the raw axes.

        The model lives in normalised (z-score) space where the healthy cloud
        is centred at 0. We scale the healthy radius by the sensitivity, then
        map the circle back to the brightness/noisiness axes for display.
        """
        if self._baseline_feat_means is None or self._baseline_radius_norm is None:
            self.feat_circle.setData([], [])
            return
        R = self._baseline_radius_norm * self.anomaly_threshold
        th = np.linspace(0, 2 * np.pi, 128)
        means = self._baseline_feat_means
        stds = self._baseline_feat_stds
        xs = R * np.cos(th) * stds[0] + means[0]
        ys = R * np.sin(th) * stds[1] + means[1]
        self.feat_circle.setData(xs, ys)

    # -- soundboard ------------------------------------------------------
    def _on_synth_inject_toggled(self, additive: bool):
        if self._baseline_capturing:
            self._on_clear_baseline()
        self.engine.set_synth_mode(additive)
        # Additive mixes the synth into the live mic. If the user is meant to be
        # listening (Start is on) but replace-mode had stopped the mic, restart
        # it so switching back to additive is fully reversible.
        if additive and self.engine.is_synth_active() and self.start_btn.isChecked():
            if self.engine._stream is None:
                idx = self.device_combo.currentData()
                if idx is not None:
                    try:
                        self.engine.start(int(idx))
                    except Exception as e:
                        QtWidgets.QMessageBox.critical(self, "Stream error", str(e))
        self._sync_controls()

    def _on_synth_changed(self, _idx: int):
        if self._baseline_capturing:
            self._on_clear_baseline()
        self.engine.cancel_recording()
        preset = self.synth_combo.currentData()
        if preset is None:
            # Switch back to mic if the user previously had the stream on
            self.engine.stop_synth()
            if self.start_btn.isChecked():
                idx = self.device_combo.currentData()
                if idx is not None:
                    try:
                        self.engine.start(int(idx))
                    except Exception as e:
                        QtWidgets.QMessageBox.critical(self, "Stream error", str(e))
        else:
            # Start synth; in additive mode it mixes into the mic if running.
            self.engine.start_synth(preset)
            if self.engine._synth_additive and self.engine._stream is None:
                idx = self.device_combo.currentData()
                if idx is not None:
                    try:
                        self.engine.start(int(idx))
                    except Exception as e:
                        QtWidgets.QMessageBox.critical(self, "Stream error", str(e))
        self._sync_controls()
        self._update_plots()

    # -- big-text / demo script -----------------------------------------
    def _on_bigtext_toggled(self, on: bool):
        self.big_banner.setVisible(on)

    DEMO_STEPS = [
        ("🎧 Step 1 — Pick a sound source",
         "Choose a microphone and press Start listening, or choose a soundboard preset to start a simulated machine."),
        ("🎯 Step 2 — Learn the healthy sound",
         "Let the machine purr along normally. Press 🎓 Capture baseline and hold still while it listens for 5 seconds."),
        ("🔨 Step 3 — Break something! (gently)",
         "Tap the frame, push on the belt, or switch the Soundboard to Imbalance or Bearing rattle. Watch the alarm flash ⚠ ANOMALY."),
        ("🎯 Step 4 — Zoom in on the fault",
         "Turn on Band-pass and set its lower and upper cutoffs around the suspicious peak in the FFT."),
        ("🔴 Step 5 — Record what you hear",
         "Press 🔴 Record on the left to capture a 3-second clip of the faulty sound."),
        ("▶ Step 6 — Hear it cleaned up",
         "Press Play filtered to hear the frequencies kept by your band-pass filter. Compare with Play original."),
        ("🎉 You did it!",
         "That’s the whole predictive-maintenance loop: listen → learn healthy → spot the fault → isolate it. Press ↺ to restart, or Exit to play freely."),
    ]

    def _on_demo_start(self):
        self.demo_step = 0
        self.demo_banner.setVisible(True)
        self._refresh_demo_step()

    def _on_demo_exit(self):
        self.demo_step = -1
        self.demo_banner.setVisible(False)

    def _on_demo_next(self):
        if self.demo_step < 0:
            return
        self.demo_step += 1
        if self.demo_step >= len(self.DEMO_STEPS):
            self.demo_step = 0  # loop back to step 1
        self._refresh_demo_step()

    def _refresh_demo_step(self):
        if self.demo_step < 0:
            return
        title, body = self.DEMO_STEPS[self.demo_step]
        self.demo_step_lbl.setText(f"<span style='color:#7fb8ff'>{title}</span><br><span style='font-size:13pt'>{body}</span>")
        if self.demo_step == len(self.DEMO_STEPS) - 1:
            self.demo_next_btn.setText("↺ Restart")
        else:
            self.demo_next_btn.setText("Next ▶")

    def _maybe_advance_demo(self):
        """Auto-advance disabled: demo steps advance only via the Next button."""
        return

    def _on_record_clicked(self):
        if self._playback_worker is not None:
            return
        self.engine.start_recording()
        if self.engine._recording:
            self.record_status.setText(f"Recording {RECORD_SECONDS:.0f}s …")
        self._sync_controls()

    def _after_recording(self, completed: bool):
        if completed and self.engine.last_record_raw is not None:
            if self.engine.last_record_dropouts:
                self.record_status.setText(
                    f"Recording has {self.engine.last_record_dropouts} audio gap(s). "
                    "Record again for a clean clip.")
            else:
                self.record_status.setText(
                    f"Recorded {len(self.engine.last_record_raw)/self.engine.last_record_fs:.1f}s ✓")
        else:
            previous = " Previous clip kept." if self.engine.last_record_raw is not None else ""
            self.record_status.setText(f"Recording cancelled.{previous}")
        self._sync_controls()

    def _play_back(self, filtered: bool):
        if self._playback_worker is not None or self.engine._recording:
            return
        raw = self.engine.last_record_raw
        if raw is None:
            self.record_status.setText("Nothing recorded yet.")
            return
        # Apply today's settings at the clip's capture rate, even after a
        # device change. Coefficients from the live rate would shift cutoffs.
        if filtered:
            current = self.engine.chain
            playback_chain = FilterChain(self.engine.last_record_fs)
            playback_chain.lp_on = current.lp_on
            playback_chain.hp_on = current.hp_on
            playback_chain.bp_on = current.bp_on
            playback_chain.update_cutoffs(lp=current.lp_cut, hp=current.hp_cut,
                                          bp_lo=current.bp_lo, bp_hi=current.bp_hi)
            clip = playback_chain.process_offline(raw)
        else:
            clip = raw.copy()
        clip = np.asarray(clip, dtype=np.float32)

        # Gentle level matching:
        #   - If the clip is essentially silent, DO NOT normalise — otherwise
        #     we just amplify the noise floor and the user hears static.
        #   - If it's quiet (e.g. distant mic), boost up to ~12 dB.
        #   - If it's already loud, leave it alone (just prevent clipping).
        peak = float(np.max(np.abs(clip)))
        SILENCE_PEAK = 1e-3       # ~-60 dBFS — treat as nothing-was-recorded
        TARGET_PEAK = 0.7         # comfortable playback level
        MAX_BOOST = 4.0           # ~+12 dB

        if peak < SILENCE_PEAK:
            self.record_status.setText(
                f"Recording was silent (peak {20*np.log10(peak+1e-12):.0f} dBFS). "
                "Nothing to play back."
            )
            return

        if peak < TARGET_PEAK:
            gain = min(TARGET_PEAK / peak, MAX_BOOST)
            clip = clip * gain
        # Final safety clip in case the filter chain rang the signal up
        np.clip(clip, -1.0, 1.0, out=clip)

        self._playback_label = "filtered" if filtered else "original"
        self._playback_worker = PlaybackWorker(clip, self.engine.last_record_fs, self)
        self._playback_worker.finished.connect(self._after_playback)
        self.record_status.setText(f"Playing {self._playback_label} clip…")
        self._sync_controls()
        self._playback_worker.start()

    def _stop_playback(self):
        if self._playback_worker is not None:
            self._playback_worker.requestInterruption()
            self.record_status.setText("Stopping playback…")

    def _after_playback(self):
        worker = self._playback_worker
        if worker is None:
            return
        self._playback_worker = None
        if worker.error:
            self.record_status.setText(f"Playback error: {worker.error}")
        elif worker.cancelled:
            self.record_status.setText("Playback stopped.")
        elif worker.underflows:
            self.record_status.setText("Playback had an audio gap. Try replaying the clip.")
        elif self.engine.last_record_dropouts:
            self.record_status.setText("Playback finished. This recording contains capture gaps; record again.")
        else:
            self.record_status.setText(f"Played {self._playback_label} clip ✓")
        worker.deleteLater()
        self._sync_controls()

    # -- DSP helpers -----------------------------------------------------
    def _compute_fft_db(self, x: np.ndarray) -> np.ndarray:
        if len(x) < FFT_SIZE:
            x = np.pad(x, (FFT_SIZE - len(x), 0))
        else:
            x = x[-FFT_SIZE:]
        # Window is cached once — rebuilding np.hanning each tick is wasteful
        X = np.fft.rfft(x * self._fft_window)
        # Correct the Hann window's coherent gain: a full-scale sine is 0 dBFS.
        mag = np.abs(X) * (2.0 / self._fft_window.sum())
        mag[[0, -1]] *= 0.5
        return 20.0 * np.log10(mag + 1e-9)

    def _features_from_db(self, spec_db: np.ndarray) -> tuple[float, float]:
        """Two K-12-friendly numbers describing a sound:

            * brightness = spectral centroid  (Hz) — high vs. low pitch
            * noisiness  = spectral flatness  (0..1) — smooth hum vs. rough hiss
        """
        power = np.power(10.0, spec_db / 10.0)
        p_sum = float(np.sum(power) + 1e-30)
        brightness = float(np.sum(self._fft_f * power) / p_sum)
        geo = float(np.exp(np.mean(np.log(power + 1e-30))))
        arith = float(np.mean(power) + 1e-30)
        noisiness = float(geo / arith)
        return brightness, noisiness

    def _update_ml(self, raw_db: np.ndarray):
        """One distance-based score drives BOTH the picture and the alarm.

        We measure how far the live sound sits from the centre of the healthy
        cloud (in 'spreads'), divide by the healthy radius, and compare that to
        the sensitivity. score < 1 means inside the healthy cloud; the alarm
        rings once the dot leaves the boundary circle.
        """
        if self._baseline_capturing:
            self.feat_curr.setData([], [])
            self.big_alarm_lbl.setText("Learning…")
            self.big_alarm_lbl.setStyleSheet("color: #ffd166;")
            self.anomaly_lbl.setText(f"Learning healthy sound · {self._baseline_frames} examples")
            self.anomaly_lbl.setStyleSheet("")
            return
        if not self.engine.is_running or self.engine.samples_received < FFT_SIZE:
            self.feat_curr.setData([], [])
            state = "Waiting for audio…" if self.engine.is_running else "Stopped"
            self.big_alarm_lbl.setText(state)
            self.big_alarm_lbl.setStyleSheet("color: #a89cd9;")
            self.anomaly_lbl.setText(f"{state} · no live assessment")
            self.anomaly_lbl.setStyleSheet("")
            return
        if self._baseline_feat_means is None or self._baseline_radius_norm is None:
            self.feat_curr.setData([], [])
            self.big_alarm_lbl.setText("— no baseline —")
            self.big_alarm_lbl.setStyleSheet("color: #888;")
            self.anomaly_lbl.setText("Anomaly score: — (no baseline yet)")
            self.anomaly_lbl.setStyleSheet("")
            return

        brightness, noisiness = self._features_from_db(raw_db)
        means = self._baseline_feat_means
        stds = self._baseline_feat_stds
        feat_norm = (np.array([brightness, noisiness]) - means) / stds
        dist = float(np.hypot(feat_norm[0], feat_norm[1]))
        radius = self._baseline_radius_norm if self._baseline_radius_norm > 1e-9 else 1.0
        score = dist / radius
        self.anomaly_score = score
        is_anomaly = score > self.anomaly_threshold

        # Live dot: green when healthy, red when it escapes the circle.
        pt_color = (239, 71, 111) if is_anomaly else (6, 214, 160)
        self.feat_curr.setData([brightness], [noisiness], brush=pg.mkBrush(*pt_color))

        if is_anomaly:
            self.anomaly_lbl.setText(
                f"⚠ ANOMALY   score {score:0.2f}  (alarm at {self.anomaly_threshold:0.2f})")
            self.anomaly_lbl.setStyleSheet(
                "color: white; background-color: #b00020; padding: 4px;")
            self.big_alarm_lbl.setText("⚠ ANOMALY")
            self.big_alarm_lbl.setStyleSheet(
                "color: #ffffff; background-color: #b00020; border-radius: 8px; padding: 8px;")
        else:
            self.anomaly_lbl.setText(
                f"OK   score {score:0.2f}  (alarm at {self.anomaly_threshold:0.2f})")
            self.anomaly_lbl.setStyleSheet(
                "color: white; background-color: #1b6e2a; padding: 4px;")
            self.big_alarm_lbl.setText("OK")
            self.big_alarm_lbl.setStyleSheet(
                "color: #ffffff; background-color: #1b6e2a; border-radius: 8px; padding: 8px;")

    # -- main GUI tick ---------------------------------------------------
    def _update_plots(self):
        self._tick += 1
        self._sync_controls()
        raw, flt = self.engine.get_views()
        any_filt = self.engine.chain.any_on

        # Waveform — only redraw every other tick (10 Hz) to save CPU; the
        # FFT/spectrogram are what students actually look at.
        if self._tick % 2 == 0:
            self.wave_raw_curve.setData(self._wave_t, raw)
            if any_filt:
                self.wave_flt_curve.setData(self._wave_t, flt)
                self.wave_flt_curve.setVisible(True)
            else:
                self.wave_flt_curve.setVisible(False)

        # Level meter (RMS over last ~50 ms)
        n_lvl = int(0.05 * self.engine.fs)
        r_lvl, f_lvl = self.engine.latest(n_lvl)
        recent = f_lvl if any_filt else r_lvl
        rms = float(np.sqrt(np.mean(recent * recent)) + 1e-9)
        db = 20.0 * np.log10(rms)
        if db > -6:
            color = (255, 80, 80)
        elif db > -20:
            color = (255, 200, 80)
        else:
            color = (80, 220, 120)
        db_clamped = float(np.clip(db, -80.0, 0.0))
        self.level_bar.setOpts(height=[db_clamped - (-80)], brush=pg.mkBrush(*color))
        running = self.engine.is_running and self.engine.samples_received >= FFT_SIZE
        self.level_plot.setTitle(f"Level · {'filtered' if any_filt else 'original'}")
        self.level_text.setText(f"{db:5.1f} dBFS" if running else "— dBFS")
        if not running:
            self.level_bar.setOpts(height=[0])

        # FFT — compute on the most recent FFT_SIZE samples without copying
        r_fft, f_fft = self.engine.latest(FFT_SIZE)
        raw_db = self._compute_fft_db(r_fft)
        flt_db = self._compute_fft_db(f_fft)
        show_raw = self.show_raw_cb.isChecked()
        show_flt = self.show_flt_cb.isChecked() and any_filt
        self.big_peak_caption.setText(
            f"DOMINANT FREQUENCY · {'FILTERED' if show_flt else 'ORIGINAL'}")
        if show_raw:
            self.fft_raw_curve.setData(self._fft_f_safe, raw_db)
        flt_visible_now = self.fft_flt_curve.isVisible()
        if show_flt:
            self.fft_flt_curve.setData(self._fft_f_safe, flt_db)
        if show_raw != self.fft_raw_curve.isVisible():
            self.fft_raw_curve.setVisible(show_raw)
        if show_flt != flt_visible_now:
            self.fft_flt_curve.setVisible(show_flt)

        # Dominant-frequency marker (use whichever trace user is focusing on).
        # Use a copy here so the low-bin peak mask does not flatten the FFT
        # trace or spectrogram data shown to the user.
        spec_for_peak = (flt_db if show_flt else raw_db).copy()
        spec_for_peak[self._lowmask] = -200.0
        k = int(np.argmax(spec_for_peak))
        peak_hz = float(self._fft_f[k])
        peak_db = float(spec_for_peak[k])
        has_peak = running and (show_raw or show_flt) and peak_db > -100
        self.peak_marker.setVisible(has_peak)
        self.peak_text.setVisible(has_peak)
        if has_peak:
            log_hz = np.log10(peak_hz)
            self.peak_marker.setPos(log_hz)
            x_min, x_max = self.fft_plot.viewRange()[0]
            self.peak_text.setAnchor((1, 0) if log_hz > (x_min + x_max) / 2 else (0, 0))
            self.peak_text.setPos(log_hz, min(peak_db + 12, -2))
            self.peak_text.setText(f"  {'Filtered' if show_flt else 'Original'} peak: {peak_hz:.0f} Hz ({peak_db:.0f} dBFS)")
            self.big_peak_lbl.setText(f"{peak_hz:,.0f} Hz")
        else:
            self.big_peak_lbl.setText("— Hz")

        # Spectrogram update (raw spectrum, ring-indexed — no np.roll)
        # Only advance the spectrogram when microphone or synth is active.
        if running and self.engine.samples_received != self._last_plot_sample:
            self.spec_img[self._spec_w, :] = raw_db
            self._spec_w = (self._spec_w + 1) % SPEC_HISTORY
            self._last_plot_sample = self.engine.samples_received
        # Build a transposed view (oldest → newest) only every other tick;
        # setImage is the heaviest call in the redraw path.
        if self._tick % 2 == 0:
            ordered = np.concatenate(
                (self.spec_img[self._spec_w:], self.spec_img[: self._spec_w]),
                axis=0,
            )
            # `ordered` is (time_rows, freq_cols). We want Image shape
            # (freq, time) so transpose before passing to setImage. The
            # ImageItem rect maps X→time and Y→frequency.
            # Row-major image: rows are frequency, columns are time.
            self.spec_img_item.setImage(ordered.T, autoLevels=False)

        # ---- ML "brain": one distance score drives the picture AND the alarm ----
        self._update_ml(raw_db)

        # Demo-script auto-advance based on user actions
        self._maybe_advance_demo()

    # -- shutdown --------------------------------------------------------
    def closeEvent(self, event):
        self.timer.stop()
        if self._baseline_timer is not None:
            self._baseline_timer.stop()
        if self._playback_worker is not None:
            self._playback_worker.requestInterruption()
            # The worker checks cancellation every 100 ms and owns stream
            # cleanup. Never destroy a QThread while it is still running.
            self._playback_worker.wait()
            self._playback_worker = None
        self.engine.stop()
        self.engine.stop_synth()
        super().closeEvent(event)


# ---------------------------------------------------------------------------
def main():
    prepare_qt_plugins()
    app = QtWidgets.QApplication(sys.argv)
    app.setStyleSheet(APP_QSS)
    w = Dashboard()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
