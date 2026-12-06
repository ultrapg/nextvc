# NextVC v0.2.0

**NextVC** is a standalone native Rust AI real-time voice changer for Linux, powered by a clean-room implementation of the **Beatrice v2 (`2.0.0-rc.0`)** neural voice conversion architecture.

## Highlights

- **Single Portable Linux Executable**: Zero Python, PyTorch, ONNX Runtime, CUDA, or Docker runtime dependencies. All 4 built-in Beatrice v2 voices (`Claire`, `Elena`, `Marcus`, `Liam`) are embedded directly inside the binary (with shared base weights stored once).
- **100% Offline & Private**: Zero network requests, zero telemetry, zero accounts. Local configuration and user-imported models are stored strictly under XDG directories (`~/.config/nextvc/config.json` and `~/.local/share/nextvc/models/`).
- **Dual-Backend Inference**:
  - **CPU**: Runtime-dispatched `AVX2 + FMA + F16C` kernels with a portable scalar fallback (`force_scalar`) and zero-allocation 10 ms hop processing.
  - **GPU**: Portable Vulkan compute (`wgpu`) using packed `f16` (`unpack2x16float`) shaders—works across Intel, AMD, and NVIDIA GPUs with automatic CPU fallback.
- **PipeWire / PulseAudio Virtual Microphone**: Exposes `"NextVC Virtual Microphone"` system-wide for Discord, OBS, browsers, and conferencing apps, with automatic orphan cleanup and `SIGINT`/`SIGTERM`/panic teardown.
- **Native Desktop Studio UI & System Tray**: Built with `egui`/`eframe` (Dark, Light, and System themes), event-driven 0% idle repainting, live peak/RMS meters, noise suppression (`nnnoiseless`), noise gate, soft-knee limiter, and DBus StatusNotifierItem tray integration.

## Quick Start

### Launch Desktop GUI
```bash
./target/release/nextvc
```
Select `"NextVC Virtual Microphone"` as your input device in Discord, OBS, or your conferencing app.

### CLI Usage
```bash
nextvc --version
nextvc --help
nextvc --list-voices
nextvc --list-devices
nextvc --self-test
nextvc --convert-wav input.wav output.wav --voice claire --pitch 0.0 --formant 0.0 --backend auto
```

## System Requirements & Runtime Dependencies

- **OS / Architecture**: Linux x86-64 (baseline `glibc` + `libm` + `libgcc_s`; runtime AVX2+FMA+F16C dispatch with portable scalar fallback).
- **Audio & Virtual Mic**: PipeWire (`pipewire-pulse` / `pw-cli` + `pactl`) or PulseAudio (`libpulse.so.0`), and ALSA (`libasound.so.2`).
- **Graphics / Windowing**: OpenGL/EGL with X11 or Wayland (plus optional Vulkan `libvulkan.so.1` for GPU compute acceleration).
- **Direct Shared Library Dependencies (`ldd target/release/nextvc`)**:
  - `libpulse.so.0`, `libasound.so.2`, `libgcc_s.so.1`, `libm.so.6`, `libc.so.6` (with `egui`/`wgpu` dynamically loading X11/Wayland/EGL/Vulkan at runtime).

## Building from Source & Creating a Release ZIP

```bash
CARGO_TARGET_DIR=./target CARGO_BUILD_JOBS=2 cargo build --release --bin nextvc
```

To build a portable GitHub Release archive (`dist/nextvc-v<version>-linux-x86_64.zip` with `SHA256SUMS.txt`):

```bash
./scripts/package-release.sh
```

Or download the prebuilt `nextvc-v*-linux-x86_64.zip` from the **GitHub Releases** page, unzip it, and run `./nextvc`. Pushing a `v*` tag (or triggering the **Release** workflow manually) automatically builds and attaches the release ZIP via `.github/workflows/release.yml`.

## Workspace Crates

- `crates/nextvc-core`: Shared domain types, traits, telemetry contracts, and atomic XDG config persistence.
- `crates/nextvc-infer-cpu`: Clean-room Beatrice `2.0.0-rc.0` loader, DSP front/back-end, and AVX2/scalar streaming converter.
- `crates/nextvc-infer-gpu`: Portable Vulkan (`wgpu`) compute Beatrice v2 engine with automatic CPU fallback.
- `crates/nextvc-audio`: Lock-free PipeWire/PulseAudio + ALSA (`cpal`) audio I/O, `rubato` resampling, `nnnoiseless` noise suppression, noise gate, limiter, and glitch-free model switching.
- `crates/nextvc-linux`: PipeWire/PulseAudio virtual microphone lifecycle, DBus system tray, and signal/panic cleanup hooks.
- `crates/nextvc-ui`: Native `egui`/`eframe` desktop studio interface.
- `crates/nextvc-app`: CLI, embedded voices, local XDG model store, and integrated runtime.
- `crates/nextvc-qa`: Automated audio quality, F0, spectral parity, click detection, and resource profiler suite.

## Licenses

- NextVC source code: dual-licensed under `MIT OR Apache-2.0`.
- Bundled voice models and training corpus notices: see [MODELS_LICENSE.md](MODELS_LICENSE.md).
- Third-party Rust crate notices: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
