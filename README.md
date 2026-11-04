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
- **RMS level meter + dBFS readout** — level relative to digital full scale.
- **Dominant-frequency tracker** — shows the strongest tone (great for matching
  a motor's RPM × number of teeth / blades).
- **Baseline + Anomaly alarm** — learn five seconds of healthy sound, then
  compare its brightness (spectral centroid) and noisiness (spectral flatness)
  with the live original audio. The same distance score drives the plotted
  boundary and alarm. A higher alarm threshold makes detection less sensitive.
- **Soundboard** — simulate healthy and faulty machines, with or without a mic.
- **Large readouts + guided demo** — presentation controls for classroom use.
- **Record / Playback** — record a snippet, play it back **with or without**
  the active filter chain, so students can *hear* what each filter does.

## Setup

```bash
cd "FrED-K-12-Activity"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fred_pdm_K_12.py
```

For later runs, open a terminal in this project folder and use the existing
environment directly:

```bash
.venv/bin/python fred_pdm_K_12.py
```

The `.venv` folder is local to this project and excluded from Git.

On macOS, the first run will prompt for microphone access — allow it in
**System Settings → Privacy & Security → Microphone**.

The launcher also repairs macOS hidden flags on bundled Qt plugin libraries.
These flags can otherwise cause a `Could not find the Qt platform plugin
"cocoa"` error even when the dependencies are installed correctly.

## Usage tips for the event

1. Pick a microphone under **Where am I listening?** and press **Start listening**,
   or choose a soundboard preset to start a simulated machine. Uncheck
   **Mix soundboard with microphone** to use only the simulation.
2. Click **Capture baseline** while the demo machine runs in a healthy state.
   Capture becomes available once audio is arriving.
3. Introduce a fault (loose belt, unbalanced load, rub, etc.) and watch the
   FFT peak shift / spectrogram lines move / anomaly score spike.
4. Use the band-pass filter around the suspected fault frequency to isolate
   it audibly — record a clip, then compare **Play original** and **Play filtered**.
   The soundboard and filters do not play through the speakers until you replay
   a recording. Filtering affects the yellow traces and level meter; the
   spectrogram and healthy model always use original audio.

Replay runs in a separate worker with a 200 ms audio buffer and converts the
clip to the speaker's sample rate when necessary. Use **Stop playback** to end
a replay early. If the recording status reports capture gaps, record a fresh
clip; replay cannot reconstruct audio that the input device dropped.

The spectrogram shows approximately ten seconds of history: time runs left to
right, frequency runs bottom to top, and brighter colors indicate louder sound.
The FFT peak follows the filtered trace when visible, otherwise the original
trace. Stopped audio has no live level, peak, or machine-state assessment.

## Verification

The checks use simulated audio and mocked devices; no microphone or speakers
are required.

```bash
QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests -v
```

## Suggested PdM demos to run with students

- **Bearing / belt fault**: tap a running motor frame; show how harmonics of
  the rotational frequency appear as evenly-spaced spikes.
- **Resonance**: hold the mic near a 3D-printer frame and change print speed
  — the dominant frequency in the spectrogram follows the stepper rate.
- **Filter intuition**: play music or speech, sweep the LPF cutoff from
  20 kHz → 200 Hz, and have students describe what they hear.
- **Anomaly-detection contest**: have one student capture a baseline while
  another secretly induces a fault — the dashboard reveals it.
