# NextVC

<div align="center">

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Language: Rust](https://img.shields.io/badge/Language-Rust_2021-orange.svg)](https://www.rust-lang.org/)
[![Inference: ONNX Runtime](https://img.shields.io/badge/Inference-ONNX_Runtime_1.24-brightgreen.svg)](https://onnxruntime.ai/)
[![GUI: egui](https://img.shields.io/badge/GUI-egui_/_eframe-blueviolet.svg)](https://github.com/emilk/egui)
[![Audio: CPAL + PipeWire](https://img.shields.io/badge/Audio-48_kHz_CPAL_%2B_PipeWire-red.svg)](https://github.com/RustAudio/cpal)
[![Platform: Linux](https://img.shields.io/badge/Platform-Linux_x86__64-informational.svg)](https://kernel.org/)

> **Real-Time Linux AI & Formant-DSP Voice Changer + Virtual Microphone Router in Pure Rust**  
> Combines OpenVoice V2 neural voice conversion (with 3.6 kHz Linkwitz-Riley consonant restoration & zero-shot `.wav` cloning), SwiftF0 neural pitch tracking, and a 48 kHz Dual-Grain Formant-Shifted TD-PSOLA engine with built-in PipeWire/PulseAudio virtual mic routing (`NextVCMic`) and a 4-tab `egui` studio UI.

[Overview](#overview) •
[Engine Modes](#engine-modes) •
[Key Features](#key-features) •
[Architecture](#architecture-overview) •
[Prerequisites](#prerequisites--system-setup) •
[Quick Start](#quick-start--building-from-source) •
[Studio UI](#studio-ui-4-tabs) •
[CLI Reference](#cli-reference) •
[Project Structure](#project-structure) •
[Troubleshooting](#troubleshooting) •
[License & Acknowledgments](#license--acknowledgments)

</div>

---

## Overview

**NextVC** is a standalone, native Linux real-time voice changer engineered in Rust (`cpal`, `rtrb`, `ort`, `realfft`, `nnnoiseless`, `eframe`/`egui`). It converts live microphone audio and streams it directly into a virtual microphone (`NextVCMic`) visible to Discord, OBS Studio, browsers, and games—with **zero Python runtime dependencies** during operation.

---

## Engine Modes

NextVC provides three live-switchable voice conversion engines sharing a unified 48 kHz real-time pipeline:

| Engine Mode | Backend Stack | Latency Profile | Key Strengths |
| :--- | :--- | :--- | :--- |
| **`Neural AI`** *(Default)* | OpenVoice V2 (`tone_converter.onnx` + `tone_ref_encoder.onnx`) + 512-phase Kaiser resampler + 3.6 kHz LR4 consonant restoration + SOLA stitcher | Block-streamed (`Fast` ~245 ms / `Balanced` ~315 ms / `Smooth` ~350 ms hop) | Natural neural timbre & cross-gender conversion, zero-shot custom `--target-wav` cloning, **Femaleness / Maleness** morph scaling |
| **`Hybrid AI`** | `SwiftF0` (`swift_f0.onnx`) neural pitch/voicing + 48 kHz Dual-Grain Formant TD-PSOLA + 14th-order LPC vocal-tract shaping | Ultra-low real-time chunked (~5.3 ms chunk) | Instant response, high speech clarity across extreme pitch shifts, hardware-light CPU usage |
| **`Pure DSP`** | 4×-decimated YIN pitch tracker + 48 kHz Dual-Grain Formant TD-PSOLA | Ultra-low real-time chunked (~5.3 ms chunk) | Runs with zero ONNX files or external AI dependencies |

---

## Key Features

- **Contextual `Femaleness` / `Maleness` Control (`0%–150%`) & 5 One-Click Styles**: Dynamically scales pitch, formant shifts, timbre brightness, breathiness, LTASS contour, and neural embedding strength from `Soft F`, `Clear F`, `Androg.`, `Warm M`, and `Deep M` presets.
- **Articulate Neural Conversion + High-Frequency Consonant Restoration**: Blends `clear_female` and `soft_female` target embeddings, calibrates live source speaker embeddings over a 320-frame voiced ring buffer, and restores RMS-matched high-frequency consonants above `3.6 kHz` so plosives and fricatives stay crisp.
- **High-Precision Resampling & Micro-Phase SOLA Crossfading**: Uses 80-tap/40-tap Kaiser windowed-sinc (`β = 9`, 512-phase) resampling between 48 kHz I/O and 22.05 kHz OpenVoice processing, plus `±56`-sample phase-aligned, correlation-adaptive crossfade stitching and silence-skip FIFO preservation.
- **Non-Uniform Independent Formants ($F_1, F_2, F_3$) & Acoustic Telemetry**: Tracks live 14th-order Levinson-Durbin LPC formants and $H_1 - H_2$ glottal tilt, with optional `Adaptive Realism`, vocal-fry recovery, split-band LR4 de-esser (`5.2 kHz`), and `Harmonic Split` air preservation.
- **Studio Input Gate & Optional Neural Denoiser**: Built-in `-58 dB` hysteresis noise gate (`180 ms` hold, configurable `-80` to `-20 dB`) plus optional 48 kHz RNNoise neural speech denoising & VAD (`nnnoiseless`).
- **Built-In PipeWire / PulseAudio Virtual Mic (`NextVCMic`)**: Automatically creates and links `NextVCSink` -> `NextVCMic` with `PR_SET_PDEATHSIG` and signal handlers for fail-safe teardown on exit, live listener count telemetry, and toggleable headphone monitoring (**Hear Myself** / `--monitor`).
- **One-Command Model Bootstrap & Headless Mode**: Downloads open-weight ONNX models on demand (`--download-models` or inside the GUI) and supports `--headless` daemon execution alongside hot-swappable audio devices.

---

## Architecture Overview

```
Microphone (48 kHz CPAL Input + Hysteresis Noise Gate)
   │
   ▼  Lock-free rtrb RingBuffer
Worker Thread (256-sample / 5.33 ms chunks)
   ├──► [Neural AI] RNNoise (opt.) ──► Kaiser 48k→22.05k ──► Worker Thread (OpenVoice V2 + 3.6kHz HF Restore + SOLA + AGC) ──► Kaiser 22.05k→48k ──► Chest/Presence EQ + LR4 De-Esser
   ├──► [Hybrid AI] RNNoise (opt.) ──► SwiftF0 ONNX + YIN/LPC Inference ──► 48 kHz Dual-Grain Formant TD-PSOLA + LTASS/Formant/De-Esser
   └──► [Pure DSP]  RNNoise (opt.) ──► YIN/LPC Inference ──────────────────► 48 kHz Dual-Grain Formant TD-PSOLA + LTASS/Formant/De-Esser
   │
   ▼  Lock-free rtrb RingBuffer
Output CPAL Stream ──► NextVCSink ─► NextVCMic (Discord / OBS / Browser)  [or Direct Headphones / --monitor]
```

---

## Prerequisites & System Setup

- **Rust Toolchain** *(building from source only)*: `rustc` and `cargo` (Rust 2021 edition).
- **Linux Audio Runtime**: PipeWire (`pipewire-pulse` / `pactl`) or PulseAudio (`pactl`), plus `libasound` (`libasound2-dev` when building from source).
- **ONNX Runtime**: Built-in and statically linked into the `nextvc` binary—no separate `libonnxruntime` package installation is required. If the `.onnx` model weights are not downloaded yet, NextVC runs in **Pure DSP** mode and shows an in-app **Download** button.

---

## Quick Start & Building from Source

```bash
git clone https://github.com/ultrapg/nextvc.git
cd nextvc
cargo build --release
```

### Run (GUI or `--download-models`)

```bash
./target/release/nextvc
```

If AI models are not downloaded yet, click the **Download** button at the top of the window (or pass `--download-models` to pre-download `swift_f0.onnx`, `tone_ref_encoder.onnx`, and `tone_converter.onnx` into `./models/`). Preset embeddings in [models/presets/](models/presets) are already included.

### Build a Portable Release Archive (`.tar.gz`)

```bash
./scripts/release.sh              # Packages dist/nextvc-linux-<arch>.tar.gz
./scripts/release.sh --publish    # Also creates/updates GitHub release v<version>
```

### Example CLI Workflows

```bash
# Male-to-Female Neural AI with headphone monitoring enabled
./target/release/nextvc --input-voice male --target-voice female --engine-mode neural --monitor

# Ultra-low-latency Hybrid AI (SwiftF0 + Formant DSP) in headless daemon mode
./target/release/nextvc --engine-mode hybrid --headless

# Zero-shot Neural AI voice cloning from a reference WAV file
./target/release/nextvc --engine-mode neural --target-wav /path/to/reference.wav

# Run unit & DSP integration tests
cargo test --release
```

---

## Studio UI (4 Tabs)

- **`Voice`**: Engine mode selector (`Neural AI` / `Hybrid AI` / `Pure DSP`), `Your Voice (Input)`, `Target Voice (Output)`, 5 Voice Style pills (`Soft F`, `Clear F`, `Androg.`, `Warm M`, `Deep M`), custom `Clone WAV` loader, `Adaptive Realism` & `Neural Denoise` switches, contextual **Femaleness / Maleness** (`0%–150%`), **Voice Morph**, **Pitch**, **Formant**, **Timbre**, **Breathiness**, live F0 readout, and VAD-aware level meters.
- **`Formants`**: Live `(F1, F2, F3)` and `H1-H2` telemetry plus `F1 / F2 / F3 Shift`, `Formant Softness`, `LPC Contour`, `Grain Interp`, `Glottal Softness`, `Glottal Phase`, and `Humanize`.
- **`Engine`**: `AI Block Size` (`Fast ~245ms` / `Balanced ~315ms` / `Smooth ~350ms`), `Silence Skip` & `SwiftF0 Pitch` toggles, `Adaptive Pitch & Prosody` (`Recalibrate`, `Realism Blend`, `Target Pitch`, `Intonation`, `Fry Recovery`, `Voicing Sens.`), `Harmonic Split`, `Air Preserve`, `Chest EQ`, `Presence EQ`, `De-Esser`, `Rumble HPF`, and `Dry / Wet Mix`.
- **`Audio`**: Virtual mic status (`NextVCMic`) with active listener count, **Hear Myself** monitor toggle, hot-swappable `Input Mic` & `Output Device` selectors, `Neural Denoise`, `Noise Gate` (`-80 dB` to `-20 dB`), `Input Gain`, `Output Volume`, and `Reset` / `Clean Mic` device recovery actions.

---

## CLI Reference

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--input-voice <male\|female\|auto>` | `male` | Natural speaking voice profile for pitch bounds & presets |
| `--target-voice <male\|female\|natural>` | `female` | Target output voice profile (`natural` passes dry audio through) |
| `--engine-mode <neural\|hybrid\|dsp>` | `neural` | Active synthesis engine |
| `--models-dir <PATH>` | `./models` | Directory containing ONNX models & `presets/` |
| `--download-models` | `false` | Download `swift_f0.onnx`, `tone_ref_encoder.onnx`, and `tone_converter.onnx` before start |
| `--target-wav <PATH>` | — | Custom reference `.wav` file for zero-shot Neural AI cloning |
| `-i, --input-device <NAME>` | Default mic | Input microphone device name substring |
| `-o, --output-device <NAME>` | Default sink | Output speaker/headphones device name substring |
| `-g, --gain <FLOAT>` | `1.0` | Initial microphone input gain multiplier |
| `-v, --volume <FLOAT>` | `1.0` | Initial output volume multiplier |
| `--no-virtual-mic` | `false` | Output directly to physical speakers instead of creating `NextVCMic` |
| `--monitor` | `false` | Enable headphone monitoring (**Hear Myself**) at startup |
| `--virtual-mic-name <NAME>` | `NextVCMic` | Virtual microphone device name shown in Discord/OBS |
| `--virtual-sink-name <NAME>` | `NextVCSink` | Internal virtual speaker sink name |
| `--clean-virtual-mic` | `false` | Remove any lingering virtual audio devices and exit |
| `--headless` | `false` | Run as a CLI daemon without opening the GUI window |
| `--list-devices` | `false` | List detected audio input/output devices and exit |

---

## Project Structure

```
nextvc/
├── Cargo.toml               # Rust crate manifest, dependencies & release LTO profile
├── Cargo.lock               # Locked dependency versions
├── LICENSE                  # GNU General Public License v3.0
├── README.md                # Documentation
├── models/
│   └── presets/             # 256-d OpenVoice V2 target speaker embeddings (.emb)
├── scripts/
│   └── release.sh           # Automated release build, .tar.gz packaging & `gh` publish script
├── src/
│   ├── lib.rs               # Crate exports
│   ├── main.rs              # CLI parser, CPAL <-> engine worker loop & GUI bootstrap
│   ├── audio.rs             # CPAL streams, rtrb ring buffers & hysteresis noise gate
│   ├── dsp.rs               # VoiceParams, 48 kHz Dual-Grain TD-PSOLA & RNNoise wrapper
│   ├── engine.rs            # Unified FormantVoiceEngine, post-FX & LR4 de-esser
│   ├── inference.rs         # Adaptive F0 calibration, Goertzel H1/H2, 14th-order LPC & LTASS
│   ├── neural.rs            # OpenVoice V2 & SwiftF0 ONNX sessions, 512-phase resampler & SOLA
│   ├── ui.rs                # 4-tab egui studio interface & live telemetry
│   └── virtual_mic.rs       # PipeWire & PulseAudio virtual mic creation & RAII cleanup
└── tests/
    └── test_engine.rs       # DSP, inference, resampler, gender-intensity & neural VC tests
```

---

## Troubleshooting

- **Virtual mic (`NextVCMic`) does not appear in Discord / OBS**:
  Ensure PipeWire (`pipewire-pulse`) or PulseAudio is running and `pactl` is installed (`pulseaudio-utils` on Debian/Ubuntu, `libpulse` on Arch/Fedora). Restart NextVC or click **Reset** in the `Audio` tab.
- **Lingering `NextVCMic` or `NextVCSink` device after a crash**:
  Run `./nextvc --clean-virtual-mic` (or click **Clean Mic** in the `Audio` tab).
- **Error loading `libasound.so.2`**:
  Install your distro's ALSA shared library (`libasound2t64` / `libasound2` on Debian/Ubuntu, `alsa-lib` on Arch/Fedora).
- **AI model download fails (`AI models not downloaded yet`)**:
  Verify `curl` is installed and internet access to Hugging Face is available, or run `./nextvc --download-models` in a terminal to inspect output. You can also pass `--models-dir <PATH>` to reuse existing `.onnx` weights.
- **`GLIBC_2.xx not found` when running a prebuilt release binary**:
  Prebuilt release archives target recent Linux distributions. On older distros, build locally from source with `cargo build --release`.

---

## License & Acknowledgments

- **License**: GNU General Public License v3.0+ — see [LICENSE](LICENSE).
- **Neural Models & Libraries**: [OpenVoice V2](https://huggingface.co/voiceclonnx/openvoice-v2), [SwiftF0](https://huggingface.co/FredrikKarlssonSpeech/swift-f0-onnx), `nnnoiseless` (RNNoise), `ort` (ONNX Runtime), `cpal`, and `egui` / `eframe`.
