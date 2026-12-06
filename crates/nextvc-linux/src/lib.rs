//! Linux desktop & audio integration for NextVC v0.2.0:
//! - System-wide PipeWire / PulseAudio virtual microphone (`"NextVC Virtual Microphone"`)
//!   with orphan cleanup, health watchdog, and guaranteed teardown.
//! - Pure-Rust DBus StatusNotifierItem system tray with runtime tray host detection
//!   and graceful no-tray fallback.
//! - POSIX signal (`SIGINT`, `SIGTERM`, `SIGHUP`) and panic cleanup handlers.

pub mod signals;
pub mod tray;
pub mod virtual_mic;

pub use signals::{install_lifecycle_handlers, install_panic_cleanup_hook, ShutdownHandle};
pub use tray::{detect_tray_available, render_tray_icon_rgba, rgba_to_argb32, SystemTray};
pub use virtual_mic::{
    find_sink, find_source, get_default_sink, get_default_source, get_source_description,
    list_sinks, list_sources, ports_are_linked, pw_node_exists, set_default_sink,
    set_default_source, AudioDevice, VirtualMicBackend, VirtualMicBridge, VirtualMicConfig,
    VirtualMicManager, DEFAULT_CHANNELS, DEFAULT_MIC_DESC, DEFAULT_MIC_NAME, DEFAULT_SAMPLE_RATE,
    DEFAULT_SINK_DESC, DEFAULT_SINK_NAME,
};
