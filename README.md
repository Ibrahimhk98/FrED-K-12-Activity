# FrED PdM — Audio Dashboard

Live-streaming audio dashboard for the FrED Predictive Maintenance demo.
Designed to show high-school students how vibration/acoustic monitoring can
detect machine faults.

## Features

- **Live time-domain waveform** of the selected input device (e.g. a USB-C mic).
- **Real-time FFT** with toggleable **raw** and **filtered** traces on the same plot.
- **Filters**: Low-pass / High-pass / Band-pass, each with on/off button and
  adjustable cutoff frequency sliders (Butterworth, 4th order, applied via SOS).
- **Spectrogram** (waterfall) for spotting tonal faults that come and go.
- **RMS level meter + dB readout** — instant "loudness" signal.
- **Dominant-frequency tracker** — shows the strongest tone (great for matching
  a motor's RPM × number of teeth / blades).
- **Baseline + Anomaly alarm** — capture the "healthy" spectrum once, then any
  later run is compared against it. The UI flashes ⚠ANOMALY when the spectral
  deviation exceeds a slider-controlled threshold. This is the core PdM idea.
- **Record / Playback** — record a snippet, play it back **with or without**
  the active filter chain, so students can *hear* what each filter does.

## Setup

```bash
cd "fred_pdm"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python fred_pdm_dashboard.py
```

On macOS, the first run will prompt for microphone access — allow it in
**System Settings → Privacy & Security → Microphone**.

## Usage tips for the event

1. Pick the USB-C mic from the **Input device** dropdown at the top.
2. Click **Capture baseline** while the demo machine runs in a healthy state.
3. Introduce a fault (loose belt, unbalanced load, rub, etc.) and watch the
   FFT peak shift / spectrogram lines move / anomaly score spike.
4. Use the band-pass filter around the suspected fault frequency to isolate
   it audibly — record a clip and toggle "Play filtered" to demonstrate.

## Suggested PdM demos to run with students

- **Bearing / belt fault**: tap a running motor frame; show how harmonics of
  the rotational frequency appear as evenly-spaced spikes.
- **Resonance**: hold the mic near a 3D-printer frame and change print speed
  — the dominant frequency in the spectrogram follows the stepper rate.
- **Filter intuition**: play music or speech, sweep the LPF cutoff from
  20 kHz → 200 Hz, and have students describe what they hear.
- **Anomaly-detection contest**: have one student capture a baseline while
  another secretly induces a fault — the dashboard reveals it.
