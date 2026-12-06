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

#[cfg(test)]
mod offline_tests {
    use super::*;
    use nextvc_core::{AudioConfig, ConversionParams, Result, StreamingVoiceConverter};
    use std::f32::consts::TAU;

    struct PassthroughBeatriceMock;

    impl StreamingVoiceConverter for PassthroughBeatriceMock {
        fn process_hop(
            &mut self,
            input: &[f32],
            _params: &ConversionParams,
            output: &mut [f32],
        ) -> Result<()> {
            for (i, out) in output.iter_mut().enumerate() {
                let pos = (i as f32) * (160.0 / 240.0);
                let idx = (pos as usize).min(158);
                let frac = pos - idx as f32;
                *out = input[idx] * (1.0 - frac) + input[idx + 1] * frac;
            }
            Ok(())
        }
        fn reset(&mut self) {}
        fn input_sample_rate(&self) -> u32 {
            16_000
        }
        fn output_sample_rate(&self) -> u32 {
            24_000
        }
        fn input_hop_samples(&self) -> usize {
            160
        }
        fn output_hop_samples(&self) -> usize {
            240
        }
        fn active_backend_name(&self) -> &str {
            "OfflineMock"
        }
    }

    fn rms(xs: &[f32]) -> f32 {
        (xs.iter().map(|s| s * s).sum::<f32>() / xs.len().max(1) as f32).sqrt()
    }

    #[test]
    fn default_polish_is_bit_exact_transparent_passthrough() {
        let mut polish = PostVocoderPolish::new(48_000);
        assert_eq!(polish.profile(), VocalPolishProfile::Transparent);
        let original: Vec<f32> = (0..4800)
            .map(|i| 0.25 * (TAU * 220.0 * i as f32 / 48_000.0).sin() + 0.001 * ((i % 7) as f32))
            .collect();
        let mut buf = original.clone();
        polish.process_in_place(&mut buf, false, true);
        assert_eq!(buf, original, "Transparent polish must be 100% bit-exact pass-through");
        assert_eq!(polish.current_expander_gain(), 1.0);
    }

    #[test]
    fn hpf_default_60hz_preserves_warm_voice_fundamentals() {
        assert_eq!(HighPassFilter::DEFAULT_CUTOFF_HZ, 60.0);
        let mut hpf = HighPassFilter::new(48_000, HighPassFilter::DEFAULT_CUTOFF_HZ);

        // 25 Hz sub-bass rumble attenuated strongly (> 13 dB)
        let mut rumble: Vec<f32> = (0..48_000)
            .map(|i| 0.5 * (TAU * 25.0 * i as f32 / 48_000.0).sin())
            .collect();
        let in_r = rms(&rumble[16_000..]);
        hpf.process_in_place(&mut rumble);
        let atten_db = 20.0 * (rms(&rumble[16_000..]) / in_r).log10();
        assert!(atten_db < -13.0, "25 Hz rumble attenuation={atten_db:.2} dB");

        // 120 Hz male voice fundamental preserved warmly (> -0.6 dB)
        hpf.reset();
        let mut voice: Vec<f32> = (0..24_000)
            .map(|i| 0.5 * (TAU * 120.0 * i as f32 / 48_000.0).sin())
            .collect();
        let in_v = rms(&voice[8_000..]);
        hpf.process_in_place(&mut voice);
        let gain_db = 20.0 * (rms(&voice[8_000..]) / in_v).log10();
        assert!(gain_db > -0.6, "120 Hz fundamental gain={gain_db:.2} dB");
    }

    #[test]
    fn pipeline_default_auto_leveler_disabled_preserves_natural_dynamics() {
        let cfg = AudioConfig {
            noise_suppression: false,
            noise_gate_enabled: false,
            conversion_enabled: true,
            ..AudioConfig::default()
        };
        // Feed quiet -32 dBFS tone; with AGC disabled by default, output RMS must stay near -32 dBFS (no pumping!)
        let amp = db_to_linear(-32.0) * std::f32::consts::SQRT_2;
        let input: Vec<f32> = (0..48_000)
            .map(|i| amp * (TAU * 300.0 * i as f32 / 48_000.0).sin())
            .collect();
        let res = process_buffer_for_qa(
            &input,
            48_000,
            48_000,
            &cfg,
            &ConversionParams::default(),
            Some(Box::new(PassthroughBeatriceMock)),
        )
        .expect("offline qa");
        assert_eq!(res.non_finite_count, 0);
        assert!(res.peak_abs <= LIMITER_CEILING_LINEAR + 1e-5);
        let out_rms_db = linear_to_db(rms(&res.output[4800..]));
        assert!(
            (-34.0..=-30.0).contains(&out_rms_db),
            "With AGC disabled by default, -32 dBFS input should stay un-pumped near -32 dBFS, got {out_rms_db:.2} dBFS"
        );
    }

    #[test]
    fn headless_engine_clean_switch_without_audio_hardware() {
        let mut engine = AudioEngine::start(AudioEngineOptions {
            start_audio_io: false,
            ..AudioEngineOptions::default()
        })
        .expect("headless engine");
        engine
            .switch_model("OfflineVoice", Box::new(|| Ok(Box::new(PassthroughBeatriceMock))))
            .expect("switch");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while engine.status() != nextvc_core::EngineStatus::Converting {
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        engine.shutdown();
    }
}
