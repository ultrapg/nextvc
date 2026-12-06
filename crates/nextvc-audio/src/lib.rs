//! NextVC Real-Time Lock-Free Audio Engine & DSP Pipeline.
//!
//! Architecture:
//! - Hardware capture callback (`libpulse-binding` on PipeWire/PulseAudio, `cpal` ALSA fallback)
//!   -> lock-free `rtrb` SPSC ring buffer
//!   -> dedicated real-time Audio/Inference Processing Thread (`AudioPipeline`)
//!   -> two lock-free `rtrb` SPSC output streams:
//!      1. Virtual Microphone output feeding `nextvc-linux`'s `"NextVCVirtualSink"`,
//!         kept continuously alive across model switches and window close.
//!      2. Optional Monitoring output routed to user-selected headphones/speakers.
//!
//! Hard Real-Time Guarantee:
//! Inside every OS audio callback (PulseAudio `set_read_callback`/`set_write_callback` and
//! `cpal` input/output callbacks), there are ZERO heap allocations, ZERO mutex locks,
//! ZERO syscalls/logging, and ZERO model loading operations.

pub mod backend;
pub mod dsp;
pub mod engine;
pub mod pipeline;
pub mod qa_offline;

pub use backend::{
    list_audio_devices, resolve_physical_input_device, resolve_physical_output_device,
    AudioBackendType, AudioDeviceInfo, AudioDeviceKind, StreamDiagnostics, StreamHealthFlags,
    UnderrunSmoother,
};
pub use dsp::{
    db_to_linear, linear_to_db, sanitize_sample, AtomicLevelMeter, Biquad, CrossfadeController,
    GainSmoother, HighPassFilter, LevelMeterProcessor, LevelSnapshot, MixMode, ModelSwitchPhase,
    NoiseGate, NoiseSuppressor, PostVocoderPolish, ResamplerQuality, SoftKneeLimiter,
    StreamingResampler, VocalAutoLeveler, VocalPolishProfile, LIMITER_CEILING_LINEAR, MIN_DB,
};
pub use engine::{
    AudioEngine, AudioEngineOptions, ModelLoaderFn, DEFAULT_VIRTUAL_MIC_DISPLAY_NAME,
    DEFAULT_VIRTUAL_MIC_SINK,
};
pub use pipeline::{
    preset_buffer_targets_ms, preset_resampler_quality, AudioPipeline, BlockMetrics,
    INTERNAL_BLOCK_SAMPLES, INTERNAL_SAMPLE_RATE,
};
pub use qa_offline::{process_buffer_for_qa, OfflineAudioPipeline, QaProcessResult};
