# KeystrokeX

[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%2011%20ARM64-lightgrey.svg)](#requirements)
[![Built on kbd-audio](https://img.shields.io/badge/built%20on-kbd--audio-orange.svg)](https://github.com/ggerganov/kbd-audio)

**English** | [日本語](README.ja.md)

KeystrokeX is a GUI tool that **learns the sound of your own keystrokes and infers which keys you pressed**
(`a`–`z`, `0`–`9`, `space`, `Enter`, `Backspace`).
It uses the recording format (`.kbd`) and tooling from [ggerganov/kbd-audio](https://github.com/ggerganov/kbd-audio).

> **Ethics & legal notice** — Use this only on hardware you own. Recording or analysing someone else's
> device can be illegal. Recordings may contain sensitive input, so `data/` and `models/` are git-ignored
> and never published.

---

## Features

- **GUI workflow** — Collect → Train → Predict in one tkinter window (Japanese UI).
- **Flexible data collection** — words, sentences, digits, *all-keys drill* (each key pressed 5× in a row),
  single-key drills, or random letters. Sessions are tagged by mode and can be filtered at training time.
- **Noise reduction** — 100 Hz high-pass + spectral gate, applied to both training and inference
  (toggle in the Train tab; the setting is stored in the model).
- **Real-time inference** — onset detection with an energy gate, then per-keystroke classification.
  Ambient noise does not trigger false `?` output.
- **File inference** — analyse recordings in `.wav`, `.mp3`, `.flac`, `.ogg`, `.opus`, `.aiff`, `.m4a`, `.aac`, `.wma`
  or `.kbd` (long files are processed in 30 s chunks).
- **kbd-audio interop** — every session also saves `audio.kbd` (16 kHz mono float32 raw), the same format as
  `record-full`, so `keytap` / `keytap3` / `view-gui` can open it directly.
- **Baseline comparison** — includes a keytap-style average-waveform template matcher for comparison.
- **Housekeeping** — delete individual sessions/models, all recordings, or all models from the GUI.

---

## Hardware used for the pretrained model

| | |
|---|---|
| **PC** | Microsoft Surface Laptop for Business 13in 1st Ed (Snapdragon X Plus 8-core) |
| **OS** | Windows 11 ARM64 |
| **Keyboard** | Built-in keyboard (Japanese layout) |
| **Microphone** | Built-in microphone array (Qualcomm Aqstic) |
| **Recording format** | 44.1 kHz mono float32 |

---

## How it works

```
Collect        Type the shown text -> microphone audio + global keyboard-hook timestamps
Preprocess     Noise reduction -> spectral-flux onset detection -> align key events to onsets
Features       40 log-mel bins x 32 frames (~90 ms around each onset), normalised per window
Model          KeyNet: small CNN (3 conv blocks) -> 40 classes (a-z, 0-9, space, enter, backspace, other)
Train          Session-level train/val split, augmentation (time shift, noise, masks), label smoothing
Predict        Real-time onset detection + classification, or offline file inference
```

---

## Results (pretrained model)

Trained on **15 sessions** recorded on the hardware above (1,334 train / 419 validation keystrokes, ~14 min):

| Metric | Value |
|---|---|
| Validation accuracy (held-out sessions) | **83.3 %** |
| kbd-audio keytap-style template baseline | 3.3 % |

![confusion matrix](docs/confusion_matrix_KeystrokeX_内蔵キーボード.png)

More: [docs/report](docs/report_KeystrokeX_内蔵キーボード.json) · [training curve](docs/training_curve_KeystrokeX_内蔵キーボード.png)

---

## Pretrained model

Download from **Releases**:

- [`KeystrokeX_Surface-Laptop-for-Business-13in-built-in-keyboard-Japanese-layout.pt`](https://github.com/kou03-source/KeystrokeX/releases/tag/model-builtin-keyboard-v1)

Put it in `models/` and select it in the Predict tab. This model matches only the keyboard and microphone
position it was trained on.

---

## Requirements

- Windows 11 ARM64, Python 3.11+ (tested with 3.13 arm64)
- `numpy`, `scipy`, `sounddevice`, `soundfile`, `pynput`, `matplotlib`, `scikit-learn`, `torch`
- Optional: MSYS2 (CLANGARM64) to build kbd-audio

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -e .
```

Launch with `KeystrokeX.bat` (or the desktop shortcut), or:

```powershell
.\.venv\Scripts\python -m keystrokex
```

### Building kbd-audio (optional)

```bash
git submodule update --init --recursive
# winget install MSYS2.MSYS2
# C:\msys64\usr\bin\bash.exe -lc "pacman -S --noconfirm --needed mingw-w64-clang-aarch64-toolchain mingw-w64-clang-aarch64-SDL2 mingw-w64-clang-aarch64-cmake mingw-w64-clang-aarch64-fftw make"
C:\msys64\usr\bin\bash.exe -lc "bash scripts/build_kbd_audio.sh"
```

Binaries land in `third_party/kbd-audio/build/` (`record-full.exe`, `keytap.exe`, `keytap3.exe`, ...).

---

## Usage

### 1. Collect (収集)

Pick the microphone and keyboard name, choose a **collection mode**, then press Start and type the shown text:

| Mode | Content |
|---|---|
| 単語 (words) | Everyday English words |
| 文章 (sentences) | Short English sentences |
| 数字 (digits) | Digit groups |
| 全キー (all keys) | Each of a-z / 0-9 pressed 5× in a row |
| 特定キー (single key) | One chosen key repeated (`backspace`: type then erase) |
| ランダム文字 (random) | Random a-z letters |

Each session stores `audio.wav`, `audio.kbd`, and `events.json` under `data/sessions/<timestamp>/`.
Aim for 50–100 samples per key across several sessions; keep one or two sessions as validation.

### 2. Train (学習)

Choose which modes to include, toggle noise reduction, set epochs, and press Start.
The model is saved to `models/`, and a report plus confusion matrix go to `docs/`.

### 3. Predict (推論)

Select a model and microphone and press Start — or use **Predict from file...** for audio files.
`?` means “an onset was detected but confidence was below the threshold”; by default it is not inserted
into the text (checkbox in the Predict tab).

---

## Why does `?` appear?

`?` marks a detected onset whose top-class confidence is below the threshold. Ambient noise, mouse clicks,
voices or desk vibrations can all look like an acoustic change, so the onset detector uses an **energy gate**
(local noise floor + 9 dB and above −55 dBFS) and `?` is hidden from the output text by default.

---

## Repository layout

```
src/keystrokex/
  audio.py      microphone capture, device listing, .kbd/.wav I/O, denoise
  keylog.py     global keyboard hook for ground-truth labels
  collect.py    session save/load, text generators
  features.py   log-mel, onset detection, alignment
  dataset.py    sessions -> training samples
  model.py      KeyNet (CNN)
  train.py      training, evaluation, figures
  baseline.py   kbd-audio keytap-style template matcher
  predict.py    offline and real-time inference
  kbd_audio.py  wrapper for the kbd-audio binaries
  app.py        tkinter GUI
scripts/        kbd-audio build script, release publisher
third_party/    kbd-audio (git submodule)
tests/          unit tests and synthetic smoke test
docs/           plan, audit report, evaluation results
```

## Testing

```bash
.venv/Scripts/python -m pytest tests/test_units.py -q
.venv/Scripts/python tests/smoke_test.py
```

## Privacy

- No network communication at runtime.
- `data/` (recordings) and `models/` are git-ignored; nothing is uploaded.
- Session metadata no longer records the hostname.

## License

MIT — see [LICENSE](LICENSE). `third_party/kbd-audio` is also MIT.
