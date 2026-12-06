# Third-Party Notices — NextVC v0.2.0

NextVC is built in Rust using permissively licensed open-source crates. Key direct dependencies and their licenses are listed below:

| Crate | Purpose | License |
|---|---|---|
| `serde`, `serde_json` | Configuration & manifest serialization | MIT OR Apache-2.0 |
| `thiserror` | Ergonomic error types | MIT OR Apache-2.0 |
| `half` | IEEE 754 `f16` conversion | MIT OR Apache-2.0 |
| `toml` | Beatrice paraphernalia manifest parsing | MIT OR Apache-2.0 |
| `zip` | Imported `.zip` model archive support | MIT |
| `wgpu` | Portable Vulkan GPU compute shaders | MIT OR Apache-2.0 |
| `libpulse-binding` | PipeWire/PulseAudio async audio streams | MIT OR Apache-2.0 |
| `cpal` | Portable ALSA audio fallback | Apache-2.0 |
| `rtrb` | Lock-free SPSC ring buffers | MIT OR Apache-2.0 |
| `rubato` | High-quality sinc audio resampling | MIT |
| `nnnoiseless` | Pure-Rust RNNoise speech noise suppression | BSD-3-Clause |
| `eframe` / `egui` | Native cross-platform desktop GUI | MIT OR Apache-2.0 |
| `rfd` | XDG Desktop Portal native file dialogs | MIT |
| `ksni` | Pure-Rust DBus StatusNotifierItem tray | Unlicense |
| `zbus` | Pure-Rust DBus client/server | MIT |
| `signal-hook` | POSIX signal handling (`SIGINT`/`SIGTERM`/`SIGHUP`) | MIT OR Apache-2.0 |
| `crossbeam-channel` | Multi-producer/consumer message channels | MIT OR Apache-2.0 |

For complete transitive dependency license metadata, run `cargo metadata` in the workspace root.
