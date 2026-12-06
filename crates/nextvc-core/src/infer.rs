use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::model::VoiceSettings;

fn default_true() -> bool {
    true
}

/// Per-hop runtime parameters passed to a streaming voice converter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversionParams {
    #[serde(default = "default_true")]
    pub auto_pitch: bool,
    pub pitch_semitones: f32,
    pub formant_shift: f32,
    pub conversion_strength: f32,
    pub speaker_id: u32,
    pub silence_gate_active: bool,
}

impl Default for ConversionParams {
    fn default() -> Self {
        Self {
            auto_pitch: true,
            pitch_semitones: 0.0,
            formant_shift: 0.0,
            conversion_strength: 0.0,
            speaker_id: 0,
            silence_gate_active: false,
        }
    }
}

impl From<&VoiceSettings> for ConversionParams {
    fn from(settings: &VoiceSettings) -> Self {
        Self {
            auto_pitch: settings.auto_pitch,
            pitch_semitones: settings.pitch_semitones,
            formant_shift: settings.formant_shift,
            conversion_strength: settings.conversion_strength,
            speaker_id: settings.speaker_id,
            silence_gate_active: false,
        }
    }
}

/// Requested inference execution backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum BackendKind {
    #[default]
    Auto,
    Cpu,
    Gpu {
        device_index: usize,
    },
}

/// Discovered GPU device capabilities and support status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDeviceInfo {
    pub index: usize,
    pub name: String,
    pub vendor: String,
    pub backend_api: String,
    pub is_discrete: bool,
    pub supported: bool,
    pub reason_if_unsupported: Option<String>,
}

/// CPU inference threading and SIMD dispatch configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuConfig {
    pub threads: usize,
    pub core_affinity: Option<Vec<usize>>,
    pub avx2_available: bool,
    pub force_scalar: bool,
}

impl Default for CpuConfig {
    fn default() -> Self {
        let avx2_available = detect_avx2();
        let threads = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(1, 2))
            .unwrap_or(2);
        Self {
            threads,
            core_affinity: None,
            avx2_available,
            force_scalar: false,
        }
    }
}

/// Detects runtime AVX2 support on x86/x86_64 without requiring `-C target-cpu=native`.
pub fn detect_avx2() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Streaming real-time voice conversion interface implemented by CPU and GPU backends.
pub trait StreamingVoiceConverter: Send {
    /// Processes one input hop of mono f32 PCM samples into `output`.
    fn process_hop(
        &mut self,
        input: &[f32],
        params: &ConversionParams,
        output: &mut [f32],
    ) -> Result<()>;

    /// Resets internal streaming state (e.g., on voice switch or stream discontinuity).
    fn reset(&mut self);

    /// Expected input sample rate in Hz (e.g., 16000).
    fn input_sample_rate(&self) -> u32;

    /// Produced output sample rate in Hz (e.g., 24000).
    fn output_sample_rate(&self) -> u32;

    /// Expected number of input samples per `process_hop` call.
    fn input_hop_samples(&self) -> usize;

    /// Expected number of output samples per `process_hop` call.
    fn output_hop_samples(&self) -> usize;

    /// Human-readable name of the active backend (e.g., `"CPU (AVX2)"`, `"GPU (Vulkan)"`).
    fn active_backend_name(&self) -> &str;
}
