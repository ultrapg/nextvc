//! `nextvc-infer-cpu` — Clean-room native Rust Beatrice v2 (`2.0.0-rc.0`)
//! model loader, parser, validator, reusable DSP modules, and AVX2+FMA+F16C /
//! scalar streaming CPU voice conversion engine.

pub mod dsp;
pub mod f16;
pub mod kernels;
pub mod model;
pub mod pipeline;
pub mod pool;

pub use dsp::{
    decode_raw_pitch, sample_pitch, shift_sampled_pitch, AutoPitchTracker, BeatriceSynthesizer,
    PitchFeatureExtractor, SampledPitch, DEFAULT_F0_SMOOTH_ALPHA, DEFAULT_F0_SMOOTH_MAX_BINS,
    FEMALE_NATURAL_TARGET_OFFSET_ST, M2F_INTONATION_SCALE, M2F_SOFT_CEILING_BINS,
    M2F_SOFT_CEILING_SPAN_BINS, PITCH_HIST_LEN, PITCH_HIST_MIN_BIN,
};
pub use f16::{f16_lut, f16_slice_to_f32, f16_slice_to_f32_vec, f16_to_f32, f32_to_f16};
pub use kernels::SimdMode;
pub use model::{
    BeatriceManifest, BeatriceModel, BeatriceModelSlices, BeatriceVoiceInfo, Conv1dWeights,
    ConvNeXtBlockWeights, ConvNeXtStackWeights, CrossAttentionKvBlockWeights,
    CrossAttentionQOutWeights, EmbeddingSetterWeights, LayerNormWeights, LinearWeights,
    PhoneExtractorWeights, PitchEstimatorWeights, SelfAttentionWeights, SharedBaseWeights,
    SpeakerEmbeddingsWeights, WaveformGeneratorWeights, BEATRICE_VERSION, EMBEDDING_SETTER_BYTES,
    HIDDEN_CHANNELS, IN_HOP_LENGTH, IN_SAMPLE_RATE, KV_SPEAKER_CHANNELS, KV_SPEAKER_LEN,
    OUT_HOP_LENGTH, OUT_SAMPLE_RATE, PHONE_CHANNELS, PHONE_EXTRACTOR_BYTES, PITCH_BINS,
    PITCH_ESTIMATOR_BYTES, PRENET_BLOCKS, PRENET_HEADS, SPEAKER_EMBEDDINGS_BASE_BYTES,
    SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES, VQ_CODEBOOK_SIZE, WAVEFORM_GENERATOR_BYTES,
};
pub use pipeline::{
    CpuConverter, DEFAULT_VOICED_AP_SCALE, DEFAULT_VQ_TOPK, PHONE_SELF_ATTN_KV_LEN,
    SILENCE_HANGOVER_HOPS, WAKE_FADE_SAMPLES,
};
pub use pool::set_current_thread_affinity;

#[cfg(test)]
mod tests {
    use super::*;
    use nextvc_core::{ConversionParams, CpuConfig, StreamingVoiceConverter};
    use std::sync::Arc;
    use std::time::Instant;

    #[test]
    fn synthetic_model_avx2_vs_scalar_parity_and_streaming_health() {
        let model = Arc::new(BeatriceModel::synthetic_for_testing(2));
        assert_eq!(model.speaker_count(), 2);
        assert_eq!(model.manifest.version, BEATRICE_VERSION);

        let mut avx_conv = CpuConverter::new(
            Arc::clone(&model),
            CpuConfig {
                threads: 2,
                core_affinity: None,
                avx2_available: true,
                force_scalar: false,
            },
        )
        .unwrap();
        let mut sca_conv = CpuConverter::new(
            Arc::clone(&model),
            CpuConfig {
                threads: 1,
                core_affinity: None,
                avx2_available: false,
                force_scalar: true,
            },
        )
        .unwrap();

        avx_conv.set_silence_optimization(false);
        sca_conv.set_silence_optimization(false);
        avx_conv.reset_with_seed(12345);
        sca_conv.reset_with_seed(12345);

        let params = ConversionParams {
            pitch_semitones: 3.0,
            auto_pitch: false,
            formant_shift: 0.5,
            conversion_strength: 1.0,
            speaker_id: 1,
            silence_gate_active: false,
        };

        let mut max_diff = 0.0f32;
        let mut hop_in = [0.0f32; IN_HOP_LENGTH];
        let mut out_avx = [0.0f32; OUT_HOP_LENGTH];
        let mut out_sca = [0.0f32; OUT_HOP_LENGTH];

        for h in 0..15 {
            for i in 0..IN_HOP_LENGTH {
                let t = (h * IN_HOP_LENGTH + i) as f32 / 16000.0;
                hop_in[i] = 0.25 * (2.0 * std::f32::consts::PI * 180.0 * t).sin()
                    + 0.1 * (2.0 * std::f32::consts::PI * 540.0 * t).sin();
            }
            avx_conv.process_hop(&hop_in, &params, &mut out_avx).unwrap();
            sca_conv.process_hop(&hop_in, &params, &mut out_sca).unwrap();

            for (&a, &s) in out_avx.iter().zip(out_sca.iter()) {
                assert!(a.is_finite(), "AVX2 produced non-finite sample");
                assert!(s.is_finite(), "Scalar produced non-finite sample");
                max_diff = max_diff.max((a - s).abs());
            }
        }

        assert!(
            max_diff < 5e-3,
            "AVX2 vs Scalar max_diff too large: {max_diff}"
        );
    }

    #[test]
    fn silence_optimization_enters_sleep_and_wakes_smoothly() {
        let model = Arc::new(BeatriceModel::synthetic_for_testing(1));
        let mut conv = CpuConverter::new(
            model,
            CpuConfig {
                threads: 2,
                core_affinity: None,
                avx2_available: true,
                force_scalar: false,
            },
        )
        .unwrap();

        let silent_in = [0.0f32; IN_HOP_LENGTH];
        let mut out = [0.0f32; OUT_HOP_LENGTH];
        let silent_params = ConversionParams {
            silence_gate_active: true,
            ..Default::default()
        };

        // Short conversational pause (50 hops = 500 ms) must keep Beatrice 100% warm (not asleep!)
        for _ in 0..50 {
            conv.process_hop(&silent_in, &silent_params, &mut out)
                .unwrap();
        }
        assert!(
            !conv.is_in_silence_sleep(),
            "Beatrice must stay warm across short conversational pauses"
        );

        // Sustained silence (> 150 hops = 1.5 s) cleanly enters deep-sleep at exact 0.0
        for _ in 50..160 {
            conv.process_hop(&silent_in, &silent_params, &mut out)
                .unwrap();
        }
        assert!(conv.is_in_silence_sleep());
        assert!(out.iter().all(|&v| v == 0.0));

        // Wake up on speech input
        let mut speech_in = [0.0f32; IN_HOP_LENGTH];
        for (i, s) in speech_in.iter_mut().enumerate() {
            *s = 0.2 * (2.0 * std::f32::consts::PI * 200.0 * i as f32 / 16000.0).sin();
        }
        let active_params = ConversionParams::default();
        conv.process_hop(&speech_in, &active_params, &mut out)
            .unwrap();
        assert!(!conv.is_in_silence_sleep());
        // First sample after wake fade-in starts smoothly at 0.0 (zero onset pop!)
        assert_eq!(out[0], 0.0);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn corrupted_and_truncated_models_are_rejected_cleanly() {
        let bad = vec![0u8; 1024];
        let err = BeatriceModel::load_from_slices(BeatriceModelSlices {
            phone_extractor: &bad,
            pitch_estimator: &bad,
            waveform_generator: &bad,
            embedding_setter: &bad,
            speaker_embeddings: &bad,
            manifest_toml: None,
        });
        assert!(err.is_err());

        // Non-finite f16 payload rejection
        let mut nan_setter = vec![0u8; EMBEDDING_SETTER_BYTES];
        nan_setter[0] = 0x00;
        nan_setter[1] = 0x7E; // NaN in IEEE f16
        assert!(model::parse_embedding_setter(&nan_setter).is_err());

        // Bad TOML version rejection
        let bad_toml = r#"
[model]
version = "1.0.0"
name = "Old"
[voice.0]
name = "A"
average_pitch = 60.0
"#;
        assert!(model::parse_manifest_toml(bad_toml).is_err());
    }

    #[test]
    fn directory_and_zip_roundtrip_loading() {
        let tmp = std::env::temp_dir().join(format!(
            "nextvc_beatrice_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let make_zeros = |len: usize| vec![0u8; len];
        std::fs::write(tmp.join("phone_extractor.bin"), make_zeros(PHONE_EXTRACTOR_BYTES)).unwrap();
        std::fs::write(tmp.join("pitch_estimator.bin"), make_zeros(PITCH_ESTIMATOR_BYTES)).unwrap();
        std::fs::write(
            tmp.join("waveform_generator.bin"),
            make_zeros(WAVEFORM_GENERATOR_BYTES),
        )
        .unwrap();
        std::fs::write(
            tmp.join("embedding_setter.bin"),
            make_zeros(EMBEDDING_SETTER_BYTES),
        )
        .unwrap();
        std::fs::write(
            tmp.join("speaker_embeddings.bin"),
            make_zeros(SPEAKER_EMBEDDINGS_BASE_BYTES + SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES),
        )
        .unwrap();
        std::fs::write(
            tmp.join("beatrice_paraphernalia_test.toml"),
            r#"
[model]
version = "2.0.0-rc.0"
name = "Test Voice"
description = "Roundtrip test"

[voice.0]
name = "Voice Zero"
description = "Clean voice"
average_pitch = 62.5
"#,
        )
        .unwrap();

        let inspected = BeatriceModel::inspect_dir(&tmp).unwrap();
        assert_eq!(inspected.name, "Test Voice");
        assert_eq!(inspected.voices.len(), 1);

        let loaded = BeatriceModel::load_from_path(&tmp).unwrap();
        assert_eq!(loaded.speaker_count(), 1);
        assert_eq!(loaded.manifest.voices[0].average_pitch, 62.5);

        // Also test .zip archive loading with nested folder layout
        let zip_path = tmp.join("test_voice.zip");
        {
            use std::io::Write;
            let file = std::fs::File::create(&zip_path).unwrap();
            let mut writer = zip::ZipWriter::new(file);
            let opts = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored);
            for fname in [
                "phone_extractor.bin",
                "pitch_estimator.bin",
                "waveform_generator.bin",
                "embedding_setter.bin",
                "speaker_embeddings.bin",
                "beatrice_paraphernalia_test.toml",
            ] {
                writer.start_file(format!("nested_voice/{fname}"), opts).unwrap();
                writer.write_all(&std::fs::read(tmp.join(fname)).unwrap()).unwrap();
            }
            writer.finish().unwrap();
        }
        let from_zip = BeatriceModel::load_from_path(&zip_path).unwrap();
        assert_eq!(from_zip.manifest.name, "Test Voice");
        assert_eq!(from_zip.speaker_count(), 1);

        // Also test SharedBaseWeights loading
        let base = SharedBaseWeights::from_slices(
            &std::fs::read(tmp.join("phone_extractor.bin")).unwrap(),
            &std::fs::read(tmp.join("pitch_estimator.bin")).unwrap(),
            &std::fs::read(tmp.join("waveform_generator.bin")).unwrap(),
            &std::fs::read(tmp.join("embedding_setter.bin")).unwrap(),
        )
        .unwrap();
        let from_shared = BeatriceModel::load_with_shared_base(
            &base,
            &std::fs::read(tmp.join("speaker_embeddings.bin")).unwrap(),
            Some(&std::fs::read_to_string(tmp.join("beatrice_paraphernalia_test.toml")).unwrap()),
        )
        .unwrap();
        assert_eq!(from_shared.manifest.name, "Test Voice");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cpu_core_affinity_and_reset_determinism() {
        let model = Arc::new(BeatriceModel::synthetic_for_testing(1));
        let mut conv = CpuConverter::new(
            model,
            CpuConfig {
                threads: 2,
                core_affinity: Some(vec![0, 1]),
                avx2_available: true,
                force_scalar: false,
            },
        )
        .unwrap();
        conv.set_silence_optimization(false);

        let input = [0.15f32; IN_HOP_LENGTH];
        let params = ConversionParams::default();
        let mut out_a = [0.0f32; OUT_HOP_LENGTH];
        let mut out_b = [0.0f32; OUT_HOP_LENGTH];

        conv.reset_with_seed(999);
        conv.process_hop(&input, &params, &mut out_a).unwrap();
        conv.reset_with_seed(999);
        conv.process_hop(&input, &params, &mut out_b).unwrap();
        assert_eq!(out_a, out_b, "reset_with_seed must be deterministic");
    }

    #[test]
    fn auto_pitch_tracker_adapts_cross_gender_and_ignores_silence() {
        let mut tracker = AutoPitchTracker::new();
        // Unvoiced/silent frames must not pull the estimate
        let st_unvoiced = tracker.compute_effective_shift_semitones(200, 0.9, -1.5, 60.0, 0.0, true);
        assert_eq!(st_unvoiced, 0.0);
        assert!(tracker.tracked_source_f0_hz().is_none());

        // Male speaker (~110 Hz = MIDI 45 = bin 96) targeting Claire (MIDI 57 -> natural 55 = bin 176) -> +10 st
        let mut st = 0.0;
        for _ in 0..20 {
            st = tracker.compute_effective_shift_semitones(96, 0.05, 0.2, 57.0, 0.0, true);
        }
        assert!((st - 10.0).abs() < 0.2, "expected ~+10 st, got {st}");

        // Manual offset adds cleanly on top of auto-pitch
        let st_plus2 = tracker.compute_effective_shift_semitones(96, 0.05, 0.2, 57.0, 2.0, true);
        assert!((st_plus2 - 12.0).abs() < 0.2);

        // Upward M2F shift is capped at +11.0 st (never chipmunk +16 st!)
        let mut bass_tracker = AutoPitchTracker::new();
        let mut bass_st = 0.0;
        for _ in 0..10 {
            bass_st = bass_tracker.compute_effective_shift_semitones(42, 0.05, 0.2, 57.0, 0.0, true);
        }
        assert!((bass_st - 11.0).abs() < 0.01, "expected +11 st cap, got {bass_st}");

        // When auto_pitch is disabled, returns only manual offset
        let st_manual = tracker.compute_effective_shift_semitones(96, 0.05, 0.2, 57.0, -3.0, false);
        assert_eq!(st_manual, -3.0);

        // Female speaker (~220 Hz = MIDI 57 = bin 192) targeting Marcus (MIDI 45 = bin 96) -> -12 st
        tracker.reset();
        for _ in 0..20 {
            st = tracker.compute_effective_shift_semitones(192, 0.05, 0.2, 45.0, 0.0, true);
        }
        assert!((st - (-12.0)).abs() < 0.2, "expected ~-12 st, got {st}");

        // Quiet mic speech (-52 dBFS -> energy ~ -1.38) must still lock on cleanly
        let mut quiet_tracker = AutoPitchTracker::new();
        let mut qst = 0.0;
        for _ in 0..10 {
            qst = quiet_tracker.compute_effective_shift_semitones(96, 0.05, -1.38, 57.0, 0.0, true);
        }
        assert!((qst - 10.0).abs() < 0.2, "quiet mic auto-pitch failed: {qst}");

        // Instant first-syllable provisional lock + click/pop immunity
        let mut fast_tracker = AutoPitchTracker::new();
        // Leading 1-frame high-pitched mic click (bin 310 ~516 Hz) MUST NOT poison 110 Hz male speech
        let _click = fast_tracker.compute_effective_shift_semitones(310, 0.35, -0.5, 57.0, 0.0, true);
        let first_st = fast_tracker.compute_effective_shift_semitones(104, 0.35, -0.5, 57.0, 0.0, true);
        let second_st = fast_tracker.compute_effective_shift_semitones(104, 0.10, -0.5, 57.0, 0.0, true);
        assert!(first_st > 8.0 && second_st > 8.0, "click poisoned baseline: {first_st}, {second_st}");

        // Soft-knee pitch ceiling prevents squeaky falsetto spikes on emphasized syllables
        let mut ceiling_tracker = AutoPitchTracker::new();
        let mut steady_logits = [-10.0f32; PITCH_BINS];
        steady_logits[104] = 10.0; // ~116 Hz male baseline
        let params = ConversionParams {
            pitch_semitones: 0.0,
            auto_pitch: true,
            ..Default::default()
        };
        for _ in 0..10 {
            let _ = ceiling_tracker.sample_pitch_with_auto(&steady_logits, 0.0, 57.0, &params);
        }
        let mut high_logits = [-10.0f32; PITCH_BINS];
        high_logits[168] = 10.0; // +8 st emphasized spike (~185 Hz male)
        let capped = ceiling_tracker.sample_pitch_with_auto(&high_logits, 0.0, 57.0, &params);
        assert!(
            capped.f0_hz < 285.0,
            "soft-knee ceiling failed to tame falsetto spike: {} Hz",
            capped.f0_hz
        );

        // Automatic subtle neural formant shift for cross-gender vs same-gender
        assert_eq!(AutoPitchTracker::auto_formant_shift_semitones(2.0), 0.0);
        let m2f_fmt = AutoPitchTracker::auto_formant_shift_semitones(10.0);
        assert!((0.45..=0.55).contains(&m2f_fmt), "unexpected M2F auto formant: {m2f_fmt}");
        let f2m_fmt = AutoPitchTracker::auto_formant_shift_semitones(-10.0);
        assert!((-0.40..=-0.25).contains(&f2m_fmt), "unexpected F2M auto formant: {f2m_fmt}");

        // 1-frame octave glitch suppression + 2-frame real leap acceptance
        tracker.reset();
        let steady = SampledPitch {
            quantized_pitch: 120,
            f0_hz: 130.8,
            unvoiced_proba: 0.05,
            half_pitch_proba: 0.02,
            double_pitch_proba: 0.02,
        };
        assert_eq!(tracker.stabilize_raw_pitch(steady, 0.1).quantized_pitch, 120);

        let glitch = SampledPitch {
            quantized_pitch: 216, // +96 bins (+1 octave)
            f0_hz: 261.6,
            unvoiced_proba: 0.05,
            half_pitch_proba: 0.35,
            double_pitch_proba: 0.02,
        };
        // Frame 1 of ambiguous octave jump is suppressed (holds 120)
        assert_eq!(tracker.stabilize_raw_pitch(glitch, 0.1).quantized_pitch, 120);
        // Frame 2 sustained jump is accepted immediately (216)
        assert_eq!(tracker.stabilize_raw_pitch(glitch, 0.1).quantized_pitch, 216);
    }

    #[test]
    fn quick_smoke_timing() {
        let model = Arc::new(BeatriceModel::synthetic_for_testing(1));
        let mut conv = CpuConverter::new(
            model,
            CpuConfig {
                threads: 2,
                core_affinity: None,
                avx2_available: true,
                force_scalar: false,
            },
        )
        .unwrap();
        conv.set_silence_optimization(false);
        let input = [0.1f32; IN_HOP_LENGTH];
        let mut out = [0.0f32; OUT_HOP_LENGTH];
        let params = ConversionParams::default();

        // Warmup
        for _ in 0..3 {
            conv.process_hop(&input, &params, &mut out).unwrap();
        }
        let t0 = Instant::now();
        let hops = 10;
        for _ in 0..hops {
            conv.process_hop(&input, &params, &mut out).unwrap();
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[smoke] {} avg = {:.2} ms/hop",
            conv.active_backend_name(),
            elapsed_ms / hops as f64
        );
    }
}
