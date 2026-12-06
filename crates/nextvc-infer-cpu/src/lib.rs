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
    M2F_SOFT_CEILING_SPAN_BINS, PITCH_HIST_LEN, PITCH_HIST_MIN_BIN, VOICED_CONF_HIST_MIN,
    VOICED_CONF_STABILIZE_MIN, VOICED_ENERGY_MIN,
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
    CpuConverter, DEFAULT_VOICED_AP_SCALE, DEFAULT_VQ_TOPK, IDLE_NOISE_HANGOVER_HOPS,
    IDLE_NOISE_RMS_THRESHOLD, PHONE_SELF_ATTN_KV_LEN, PHONE_SELF_ATTN_SINKS,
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
        let st_unvoiced =
            tracker.compute_effective_shift_semitones(200, 0.9, 0.9, -1.5, 60.0, 0.0, true);
        assert_eq!(st_unvoiced, 0.0);
        assert!(tracker.tracked_source_f0_hz().is_none());

        // Low voiced_confidence (unvoiced consonant with probs[0]==0.0!) must NOT pollute histogram
        let st_consonant =
            tracker.compute_effective_shift_semitones(260, 0.0, 0.25, -0.2, 57.0, 0.0, true);
        assert_eq!(st_consonant, 0.0);
        assert!(tracker.tracked_source_f0_hz().is_none());

        // Quiet room-hum pause (high voiced_confidence, energy <= -1.25) must NOT pollute histogram
        let st_hum =
            tracker.compute_effective_shift_semitones(220, 0.0, 0.85, -1.35, 57.0, 0.0, true);
        assert_eq!(st_hum, 0.0);
        assert!(tracker.tracked_source_f0_hz().is_none());

        // Male speaker (~110 Hz = MIDI 45 = bin 96) targeting Claire (MIDI 57 -> natural 55 = bin 176) -> +10 st
        let mut st = 0.0;
        for _ in 0..20 {
            st = tracker.compute_effective_shift_semitones(96, 0.0, 0.92, 0.2, 57.0, 0.0, true);
        }
        assert!((st - 10.0).abs() < 0.2, "expected ~+10 st, got {st}");

        // Manual offset adds cleanly on top of auto-pitch
        let st_plus2 =
            tracker.compute_effective_shift_semitones(96, 0.0, 0.92, 0.2, 57.0, 2.0, true);
        assert!((st_plus2 - 12.0).abs() < 0.2);

        // Upward M2F shift is capped at +11.0 st (never chipmunk +16 st!)
        let mut bass_tracker = AutoPitchTracker::new();
        let mut bass_st = 0.0;
        for _ in 0..10 {
            bass_st =
                bass_tracker.compute_effective_shift_semitones(42, 0.0, 0.90, 0.2, 57.0, 0.0, true);
        }
        assert!(
            (bass_st - 11.0).abs() < 0.01,
            "expected +11 st cap, got {bass_st}"
        );

        // When auto_pitch is disabled, returns only manual offset
        let st_manual =
            tracker.compute_effective_shift_semitones(96, 0.0, 0.92, 0.2, 57.0, -3.0, false);
        assert_eq!(st_manual, -3.0);

        // Female speaker (~220 Hz = MIDI 57 = bin 192) targeting Marcus (MIDI 45 = bin 96) -> -12 st
        tracker.reset();
        for _ in 0..20 {
            st = tracker.compute_effective_shift_semitones(192, 0.0, 0.92, 0.2, 45.0, 0.0, true);
        }
        assert!((st - (-12.0)).abs() < 0.2, "expected ~-12 st, got {st}");

        // Quiet speech (~-45 dBFS -> energy ~ -1.10 > -1.25) with strong voiced confidence locks cleanly
        let mut quiet_tracker = AutoPitchTracker::new();
        let mut qst = 0.0;
        for _ in 0..10 {
            qst = quiet_tracker.compute_effective_shift_semitones(
                96, 0.0, 0.85, -1.10, 57.0, 0.0, true,
            );
        }
        assert!(
            (qst - 10.0).abs() < 0.2,
            "quiet mic auto-pitch failed: {qst}"
        );

        // Instant first-syllable provisional lock + click/pop immunity
        let mut fast_tracker = AutoPitchTracker::new();
        // Leading 1-frame high-pitched mic click (bin 310 ~516 Hz) MUST NOT poison 110 Hz male speech
        let _click =
            fast_tracker.compute_effective_shift_semitones(310, 0.0, 0.80, -0.5, 57.0, 0.0, true);
        let first_st =
            fast_tracker.compute_effective_shift_semitones(104, 0.0, 0.85, -0.5, 57.0, 0.0, true);
        let second_st =
            fast_tracker.compute_effective_shift_semitones(104, 0.0, 0.90, -0.5, 57.0, 0.0, true);
        assert!(
            first_st > 8.0 && second_st > 8.0,
            "click poisoned baseline: {first_st}, {second_st}"
        );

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
        assert!(
            (0.45..=0.55).contains(&m2f_fmt),
            "unexpected M2F auto formant: {m2f_fmt}"
        );
        let f2m_fmt = AutoPitchTracker::auto_formant_shift_semitones(-10.0);
        assert!(
            (-0.40..=-0.25).contains(&f2m_fmt),
            "unexpected F2M auto formant: {f2m_fmt}"
        );

        // 1-frame octave glitch suppression + 2-frame real leap acceptance + unvoiced pass-through
        tracker.reset();
        let steady = SampledPitch {
            quantized_pitch: 120,
            f0_hz: 130.8,
            unvoiced_proba: 0.0,
            half_pitch_proba: 0.02,
            double_pitch_proba: 0.02,
            voiced_confidence: 0.90,
        };
        assert_eq!(
            tracker.stabilize_raw_pitch(steady, 0.1).quantized_pitch,
            120
        );

        // Unvoiced consonant (low voiced_confidence = 0.20) must NOT hold stale vowel pitch!
        let consonant = SampledPitch {
            quantized_pitch: 240,
            f0_hz: 311.1,
            unvoiced_proba: 0.0,
            half_pitch_proba: 0.40,
            double_pitch_proba: 0.02,
            voiced_confidence: 0.20,
        };
        assert_eq!(
            tracker.stabilize_raw_pitch(consonant, 0.1).quantized_pitch,
            240
        );

        // Re-lock on voiced vowel then verify 1-frame ambiguous octave glitch is suppressed
        assert_eq!(
            tracker.stabilize_raw_pitch(steady, 0.1).quantized_pitch,
            120
        );
        let glitch = SampledPitch {
            quantized_pitch: 216, // +96 bins (+1 octave)
            f0_hz: 261.6,
            unvoiced_proba: 0.0,
            half_pitch_proba: 0.35,
            double_pitch_proba: 0.02,
            voiced_confidence: 0.85,
        };
        // Frame 1 of ambiguous octave jump is suppressed (holds 120)
        assert_eq!(
            tracker.stabilize_raw_pitch(glitch, 0.1).quantized_pitch,
            120
        );
        // Frame 2 sustained jump is accepted immediately (216)
        assert_eq!(
            tracker.stabilize_raw_pitch(glitch, 0.1).quantized_pitch,
            216
        );
    }

    #[test]
    fn real_model_idle_room_noise_kv_hygiene_and_long_stream_parity() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let claire_dir = root.join("assets/voices/claire");
        let de_wav = root.join("qa/fixtures/german_male_speech_16k.wav");
        let male_wav = root.join("qa/fixtures/male_speech_16k.wav");
        let ref_phone_path = root.join("qa/outputs/ref_pytorch_claire_dump/phone_raw.bin");
        if !claire_dir.is_dir() || !de_wav.is_file() {
            return;
        }

        let read_pcm16 = |path: &std::path::Path| -> Vec<f32> {
            let bytes = std::fs::read(path).unwrap();
            let mut off = 12usize;
            while off + 8 <= bytes.len() {
                let id = &bytes[off..off + 4];
                let sz = u32::from_le_bytes([
                    bytes[off + 4],
                    bytes[off + 5],
                    bytes[off + 6],
                    bytes[off + 7],
                ]) as usize;
                if id == b"data" {
                    let data = &bytes[off + 8..(off + 8 + sz).min(bytes.len())];
                    return data
                        .chunks_exact(2)
                        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                        .collect();
                }
                off += 8 + sz + (sz & 1);
            }
            Vec::new()
        };
        let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
        };

        let model = Arc::new(BeatriceModel::load_from_dir(&claire_dir).unwrap());
        let mut conv = CpuConverter::new(
            Arc::clone(&model),
            CpuConfig {
                threads: 2,
                core_affinity: None,
                avx2_available: true,
                force_scalar: false,
            },
        )
        .unwrap();
        let params = ConversionParams::default();

        // 1. Verify 6 s of -55 dBFS idle room noise behaves identically to pure digital silence
        //    before German speech (zero KV-cache or dw_ring noise poisoning!)
        let de = read_pcm16(&de_wav);
        let first_speech_hop = (0..(de.len() / IN_HOP_LENGTH))
            .find(|&h| {
                let sl = &de[h * IN_HOP_LENGTH..(h + 1) * IN_HOP_LENGTH];
                (sl.iter().map(|v| v * v).sum::<f32>() / IN_HOP_LENGTH as f32).sqrt()
                    >= IDLE_NOISE_RMS_THRESHOLD
            })
            .unwrap_or(0);
        let speech = &de[first_speech_hop * IN_HOP_LENGTH..];
        let n_hops = (speech.len() / IN_HOP_LENGTH).min(250);
        let zero_hop = [0.0f32; IN_HOP_LENGTH];
        let mut hop_out = [0.0f32; OUT_HOP_LENGTH];

        // Baseline: 200 hops of pure digital silence (with deep-sleep off so PhoneExtractor settles
        // on clean 0.0 silence sinks) followed by German speech.
        conv.set_silence_optimization(false);
        conv.reset();
        for _ in 0..200 {
            conv.process_hop(&zero_hop, &params, &mut hop_out).unwrap();
        }
        let mut clean_pn = Vec::with_capacity(n_hops);
        for h in 0..n_hops {
            conv.process_hop(
                &speech[h * IN_HOP_LENGTH..(h + 1) * IN_HOP_LENGTH],
                &params,
                &mut hop_out,
            )
            .unwrap();
            clean_pn.push(*conv.last_phone_norm());
        }

        // Test: 600 hops (6 s) of -55 dBFS white room noise (RMS ~ 1.73e-3, above -80 dBFS deep sleep!)
        // followed by the exact same German speech.
        conv.set_silence_optimization(true);
        conv.reset();
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut noise_hop = [0.0f32; IN_HOP_LENGTH];
        for _ in 0..600 {
            for s in &mut noise_hop {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((rng >> 40) as f32) / 16_777_216.0 - 0.5;
                *s = u * 0.006; // ~-55 dBFS RMS
            }
            conv.process_hop(&noise_hop, &params, &mut hop_out).unwrap();
        }
        let mut noisy_cos_sum = 0.0f64;
        let mut active_cnt = 0usize;
        for h in 0..n_hops {
            let slice = &speech[h * IN_HOP_LENGTH..(h + 1) * IN_HOP_LENGTH];
            conv.process_hop(slice, &params, &mut hop_out).unwrap();
            let rms = (slice.iter().map(|v| v * v).sum::<f32>() / IN_HOP_LENGTH as f32).sqrt();
            if rms >= IDLE_NOISE_RMS_THRESHOLD {
                noisy_cos_sum += cos_sim(conv.last_phone_norm(), &clean_pn[h]) as f64;
                active_cnt += 1;
            }
        }
        let mean_after_noise = noisy_cos_sum / active_cnt.max(1) as f64;
        assert!(
            mean_after_noise >= 0.99,
            "6s -55 dBFS idle room noise diverged from clean-silence baseline: cos={mean_after_noise:.5} (< 0.99)"
        );

        // 2. Verify > 5.12 s (frames 512..800) PyTorch parity with cap=256, sinks=4
        if male_wav.is_file() && ref_phone_path.is_file() {
            let male = read_pcm16(&male_wav);
            let ref_bytes = std::fs::read(&ref_phone_path).unwrap();
            let ref_phone: Vec<f32> = ref_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            conv.set_silence_optimization(false);
            conv.set_kv_noise_guard(false);
            conv.reset();
            let mut sum_512_800 = 0.0f64;
            let mut min_512_800 = 1.0f32;
            let mut hop_in = [0.0f32; IN_HOP_LENGTH];
            for h in 0..800 {
                for i in 0..IN_HOP_LENGTH {
                    let idx = h * IN_HOP_LENGTH + i + 40;
                    hop_in[i] = if idx < male.len() { male[idx] } else { 0.0 };
                }
                conv.process_hop(&hop_in, &params, &mut hop_out).unwrap();
                if h >= 512 {
                    let mut rp = [0.0f32; PHONE_CHANNELS];
                    for c in 0..PHONE_CHANNELS {
                        rp[c] = ref_phone[c * 800 + h];
                    }
                    let cs = cos_sim(conv.last_phone_raw(), &rp);
                    sum_512_800 += cs as f64;
                    min_512_800 = min_512_800.min(cs);
                }
            }
            let mean_512_800 = sum_512_800 / 288.0;
            assert!(
                mean_512_800 >= 0.999 && min_512_800 >= 0.995,
                "post-5.12s PyTorch phone_raw parity regressed: mean={mean_512_800:.5}, min={min_512_800:.5}"
            );
        }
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
