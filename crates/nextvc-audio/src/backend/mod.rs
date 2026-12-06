pub mod cpal_backend;
pub mod pulse;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Whether an audio device is a microphone/input or speaker/sink output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AudioDeviceKind {
    Input,
    Output,
}

/// Discovered host audio device metadata exposed to the UI and configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioDeviceInfo {
    /// Backend-specific stable device identifier (e.g., PulseAudio node name or ALSA name).
    pub id: String,
    /// User-friendly display label.
    pub description: String,
    pub kind: AudioDeviceKind,
    pub is_default: bool,
    pub sample_rate: u32,
    pub channels: u16,
}

/// Which OS audio I/O backend is currently active.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AudioBackendType {
    PulseAudio,
    CpalAlsa,
}

impl AudioBackendType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::PulseAudio => "PipeWire / PulseAudio",
            Self::CpalAlsa => "ALSA (cpal)",
        }
    }
}

/// Lock-free atomic stream health & xrun counters updated inside real-time callbacks.
#[derive(Debug, Default)]
pub struct StreamHealthFlags {
    pub capture_alive: AtomicBool,
    pub virtual_mic_alive: AtomicBool,
    pub monitor_alive: AtomicBool,
    pub capture_xruns: AtomicU64,
    pub virtual_mic_xruns: AtomicU64,
    pub monitor_xruns: AtomicU64,
    pub capture_samples: AtomicU64,
    pub virtual_mic_samples: AtomicU64,
    pub monitor_samples: AtomicU64,
    pub capture_max_burst: AtomicU64,
    pub virtual_mic_max_burst: AtomicU64,
    pub monitor_max_burst: AtomicU64,
    pub vm_rb_min_fill: AtomicU64,
    pub vm_rb_max_fill: AtomicU64,
    pub mon_rb_min_fill: AtomicU64,
    pub mon_rb_max_fill: AtomicU64,
}

/// Point-in-time diagnostic snapshot of stream xruns, burst sizes, and ring-buffer fill levels.
#[derive(Debug, Clone, Copy, Default)]
pub struct StreamDiagnostics {
    pub capture_xruns: u64,
    pub virtual_mic_xruns: u64,
    pub monitor_xruns: u64,
    pub capture_samples: u64,
    pub virtual_mic_samples: u64,
    pub monitor_samples: u64,
    pub capture_max_burst: u64,
    pub virtual_mic_max_burst: u64,
    pub monitor_max_burst: u64,
    pub vm_rb_min_fill: u64,
    pub vm_rb_max_fill: u64,
    pub mon_rb_min_fill: u64,
    pub mon_rb_max_fill: u64,
}

impl StreamHealthFlags {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            capture_alive: AtomicBool::new(false),
            virtual_mic_alive: AtomicBool::new(false),
            monitor_alive: AtomicBool::new(false),
            capture_xruns: AtomicU64::new(0),
            virtual_mic_xruns: AtomicU64::new(0),
            monitor_xruns: AtomicU64::new(0),
            capture_samples: AtomicU64::new(0),
            virtual_mic_samples: AtomicU64::new(0),
            monitor_samples: AtomicU64::new(0),
            capture_max_burst: AtomicU64::new(0),
            virtual_mic_max_burst: AtomicU64::new(0),
            monitor_max_burst: AtomicU64::new(0),
            vm_rb_min_fill: AtomicU64::new(u64::MAX),
            vm_rb_max_fill: AtomicU64::new(0),
            mon_rb_min_fill: AtomicU64::new(u64::MAX),
            mon_rb_max_fill: AtomicU64::new(0),
        })
    }

    #[inline]
    pub fn total_xruns(&self) -> u64 {
        self.capture_xruns.load(Ordering::Relaxed)
            + self.virtual_mic_xruns.load(Ordering::Relaxed)
            + self.monitor_xruns.load(Ordering::Relaxed)
    }

    pub fn snapshot(&self) -> StreamDiagnostics {
        let vm_min = self.vm_rb_min_fill.load(Ordering::Relaxed);
        let mon_min = self.mon_rb_min_fill.load(Ordering::Relaxed);
        StreamDiagnostics {
            capture_xruns: self.capture_xruns.load(Ordering::Relaxed),
            virtual_mic_xruns: self.virtual_mic_xruns.load(Ordering::Relaxed),
            monitor_xruns: self.monitor_xruns.load(Ordering::Relaxed),
            capture_samples: self.capture_samples.load(Ordering::Relaxed),
            virtual_mic_samples: self.virtual_mic_samples.load(Ordering::Relaxed),
            monitor_samples: self.monitor_samples.load(Ordering::Relaxed),
            capture_max_burst: self.capture_max_burst.load(Ordering::Relaxed),
            virtual_mic_max_burst: self.virtual_mic_max_burst.load(Ordering::Relaxed),
            monitor_max_burst: self.monitor_max_burst.load(Ordering::Relaxed),
            vm_rb_min_fill: if vm_min == u64::MAX { 0 } else { vm_min },
            vm_rb_max_fill: self.vm_rb_max_fill.load(Ordering::Relaxed),
            mon_rb_min_fill: if mon_min == u64::MAX { 0 } else { mon_min },
            mon_rb_max_fill: self.mon_rb_max_fill.load(Ordering::Relaxed),
        }
    }
}

/// Zero-allocation underrun smoother used inside real-time playback callbacks.
///
/// On ringbuffer underrun, smoothly decays the last output sample to 0.0 over ~64 samples
/// instead of emitting a harsh step click or buzz, and applies a 64-sample (~1.3 ms) fade-in
/// when valid samples resume.
#[derive(Debug, Clone)]
pub struct UnderrunSmoother {
    last_sample: f32,
    in_underrun: bool,
    resume_fade_step: usize,
    resume_fade_len: usize,
}

impl UnderrunSmoother {
    pub const fn new() -> Self {
        Self {
            last_sample: 0.0,
            in_underrun: false,
            resume_fade_step: 64,
            resume_fade_len: 64,
        }
    }

    /// Reads the next output sample from `consumer`, smoothing underruns gracefully.
    /// Returns `(sample, started_new_underrun)`.
    #[inline]
    pub fn next_sample(&mut self, consumer: &mut rtrb::Consumer<f32>) -> (f32, bool) {
        match consumer.pop() {
            Ok(raw) => {
                let s = if raw.is_finite() { raw } else { 0.0 };
                if self.in_underrun {
                    self.in_underrun = false;
                    self.resume_fade_step = 0;
                }
                let out = if self.resume_fade_step < self.resume_fade_len {
                    let gain = (self.resume_fade_step as f32 + 1.0) / (self.resume_fade_len as f32);
                    self.resume_fade_step += 1;
                    self.last_sample * (1.0 - gain) + s * gain
                } else {
                    s
                };
                self.last_sample = out;
                (out, false)
            }
            Err(_) => {
                let started = !self.in_underrun;
                self.in_underrun = true;
                // Smooth exponential decay to silence (~64 samples) preventing harsh buzz/click
                self.last_sample *= 0.92;
                if self.last_sample.abs() < 1e-6 {
                    self.last_sample = 0.0;
                }
                (self.last_sample, started)
            }
        }
    }
}

impl Default for UnderrunSmoother {
    fn default() -> Self {
        Self::new()
    }
}

pub use pulse::{resolve_physical_input_device, resolve_physical_output_device};

/// Lists available audio input and output devices, preferring PipeWire/PulseAudio
/// (which exposes named PipeWire nodes & descriptions) and falling back to ALSA (`cpal`).
pub fn list_audio_devices() -> (Vec<AudioDeviceInfo>, Vec<AudioDeviceInfo>, AudioBackendType) {
    if let Ok((inputs, outputs)) = pulse::list_pulse_devices() {
        return (inputs, outputs, AudioBackendType::PulseAudio);
    }
    let (inputs, outputs) = cpal_backend::list_cpal_devices();
    (inputs, outputs, AudioBackendType::CpalAlsa)
}
