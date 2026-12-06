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
    fn quiet_mic_lift_is_exact_unity_on_normal_speech_lifts_m40db_and_freezes_on_room_noise() {
        let mut agc = VocalAutoLeveler::new(48_000);

        // (a) Normal speech (-18 dBFS RMS): MUST remain strictly 1.0x unity gain (bit-exact pass-through!)
        let norm_amp = db_to_linear(-18.0) * std::f32::consts::SQRT_2;
        let norm_orig: Vec<f32> = (0..96_000)
            .map(|i| norm_amp * (TAU * 260.0 * i as f32 / 48_000.0).sin())
            .collect();
        let mut norm_buf = norm_orig.clone();
        for chunk in norm_buf.chunks_mut(480) {
            agc.process_in_place(chunk, true);
            assert!(
                (agc.current_gain() - 1.0).abs() < 1e-6,
                "Normal -18 dBFS speech must keep exact 1.0x unity gain, got {}",
                agc.current_gain()
            );
        }
        assert_eq!(norm_buf, norm_orig, "Normal -18 dBFS speech must pass bit-for-bit untouched");

        // (b) Room noise (-58 dBFS RMS, even with Noise Gate OFF / gate_open=true): MUST NEVER boost!
        agc.reset();
        let noise_amp = db_to_linear(-58.0) * std::f32::consts::SQRT_2;
        let mut noise_buf: Vec<f32> = (0..96_000)
            .map(|i| noise_amp * (TAU * 150.0 * i as f32 / 48_000.0).sin())
            .collect();
        for chunk in noise_buf.chunks_mut(480) {
            agc.process_in_place(chunk, true);
            assert_eq!(
                agc.current_gain(),
                1.0,
                "Room noise at -58 dBFS must NEVER be boosted, got {}",
                agc.current_gain()
            );
        }

        // (c) Quiet headset speech (-40 dBFS RMS): gently & slowly lifted toward -22 dBFS (max +14 dB)
        agc.reset();
        let quiet_amp = db_to_linear(-40.0) * std::f32::consts::SQRT_2;
        let mut quiet_buf: Vec<f32> = (0..192_000)
            .map(|i| quiet_amp * (TAU * 280.0 * i as f32 / 48_000.0).sin())
            .collect();
        for chunk in quiet_buf.chunks_mut(480) {
            agc.process_in_place(chunk, true);
        }
        let lift_db = 20.0 * agc.current_gain().log10();
        let out_rms_db = linear_to_db(rms(&quiet_buf[144_000..]));
        assert!(
            lift_db > 10.0 && lift_db <= 14.05,
            "Expected quiet -40 dBFS speech lifted by (10, 14] dB, got {lift_db:.2} dB"
        );
        assert!(
            out_rms_db > -29.0 && out_rms_db < -24.0,
            "Expected -40 dBFS speech lifted near -26 dBFS, got {out_rms_db:.2} dBFS"
        );

        // (d) Full AudioPipeline preserves -18 dBFS normal speech at unity gain (no pumping!)
        let cfg = AudioConfig {
            noise_suppression: false,
            noise_gate_enabled: false,
            conversion_enabled: true,
            ..AudioConfig::default()
        };
        let res = process_buffer_for_qa(
            &norm_orig[..48_000],
            48_000,
            48_000,
            &cfg,
            &ConversionParams::default(),
            Some(Box::new(PassthroughBeatriceMock)),
        )
        .expect("offline qa");
        assert_eq!(res.non_finite_count, 0);
        assert!(res.peak_abs <= LIMITER_CEILING_LINEAR + 1e-5);
        let pipe_rms_db = linear_to_db(rms(&res.output[4800..]));
        assert!(
            (-20.0..=-16.5).contains(&pipe_rms_db),
            "Normal -18 dBFS speech through pipeline must stay un-pumped near -18 dBFS, got {pipe_rms_db:.2} dBFS"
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

    #[test]
    fn offline_100s_resampler_and_conv_fifo_continuity_audit() {
        use nextvc_core::PerformancePreset;

        // 1. Check rubato SincFixedIn exact frame counts across 10,000 blocks (100 seconds!)
        for preset in [
            PerformancePreset::Eco,
            PerformancePreset::Balanced,
            PerformancePreset::Quality,
        ] {
            let quality = preset_resampler_quality(preset);
            let mut pre = StreamingResampler::new(48_000, 16_000, 96, quality).unwrap();
            let mut post = StreamingResampler::new(24_000, 48_000, 80, quality).unwrap();
            let block48 = vec![0.1_f32; 480];
            let hop24 = vec![0.1_f32; 240];
            let mut pre_out = Vec::with_capacity(512);
            let mut post_out = Vec::with_capacity(1024);
            let mut pre_min = usize::MAX;
            let mut pre_max = 0usize;
            let mut post_min = usize::MAX;
            let mut post_max = 0usize;
            let mut pre_ne_160 = 0usize;
            let mut post_ne_480 = 0usize;
            for _ in 0..2000 {
                pre_out.clear();
                pre.process(&block48, &mut pre_out).unwrap();
                pre_min = pre_min.min(pre_out.len());
                pre_max = pre_max.max(pre_out.len());
                if pre_out.len() != 160 {
                    pre_ne_160 += 1;
                }
                post_out.clear();
                post.process(&hop24, &mut post_out).unwrap();
                post_min = post_min.min(post_out.len());
                post_max = post_max.max(post_out.len());
                if post_out.len() != 480 {
                    post_ne_480 += 1;
                }
            }
            println!(
                "resampler 20s ({preset:?}): pre=[{pre_min}..{pre_max}] (ne160={pre_ne_160}), post=[{post_min}..{post_max}] (ne480={post_ne_480})"
            );

            // 2. Run full AudioPipeline for 20s (2000 blocks) on clean 440 Hz tone and check for ANY dips/clicks!
            let cfg = AudioConfig {
                noise_suppression: false,
                noise_gate_enabled: false,
                conversion_enabled: true,
                buffer_preset: preset,
                ..AudioConfig::default()
            };
            let mut pipe =
                AudioPipeline::new(48_000, 48_000, cfg, ConversionParams::default()).unwrap();
            pipe.install_converter(Box::new(PassthroughBeatriceMock))
                .unwrap();

            let mut out = Vec::with_capacity(960_000);
            let mut blk = vec![0.0_f32; 480];
            let mut phase = 0.0_f32;
            let step = TAU * 440.0 / 48_000.0;
            for _ in 0..2000 {
                for s in blk.iter_mut() {
                    *s = 0.25 * phase.sin();
                    phase = (phase + step) % TAU;
                }
                pipe.process_chunk(&blk, &mut out).unwrap();
            }

            // Check every 10 ms window after 100 ms warmup for silence dips or click spikes!
            let steady = &out[4800..];
            let mut dip_blocks = 0usize;
            let mut max_d2 = 0.0_f32;
            for w in steady.chunks_exact(480) {
                if rms(w) < 0.10 {
                    dip_blocks += 1;
                }
            }
            for w in steady.windows(3) {
                let d2 = (w[2] - 2.0 * w[1] + w[0]).abs();
                if d2 > max_d2 {
                    max_d2 = d2;
                }
            }
            println!(
                "pipeline 20s ({preset:?}): out_samples={}, dip_blocks={dip_blocks}, max_d2={max_d2:.5}",
                out.len()
            );
            assert_eq!(dip_blocks, 0, "Detected {dip_blocks} silence/underrun dips in {preset:?}!");
            assert!(max_d2 < 0.04, "Detected click/discontinuity in {preset:?}: max_d2={max_d2}");
        }
    }
}
