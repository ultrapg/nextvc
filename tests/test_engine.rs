use std::path::Path;
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

static NEURAL_TEST_LOCK: Mutex<()> = Mutex::new(());

use nextvc::audio::AudioControls;
use nextvc::dsp::{
    estimate_pitch_hz, AllPass1, Biquad, InputVoice, NeuralDenoiser, TargetVoice, VoiceParams,
    VoiceStyle,
};
use nextvc::engine::{
    FormantVoiceEngine, PassthroughEngine, VoiceEngine, DEFAULT_CHUNK_SIZE, SAMPLE_RATE,
};
use nextvc::inference::{
    extract_lpc_formants, goertzel_magnitude, levinson_durbin_lpc, lpc_band_energy_db,
};
use nextvc::neural::{EngineMode, PresetEmbeddings, SwiftF0Session};

fn generate_harmonic_voice(f0_hz: f32, duration_secs: f32, sample_rate: u32) -> Vec<f32> {
    let total = (sample_rate as f32 * duration_secs) as usize;
    let sr = sample_rate as f32;
    (0..total)
        .map(|i| {
            let t = i as f32 / sr;
            let mut sum = 0.0f32;
            for h in 1..=8 {
                let amp = 1.0 / (h as f32).powf(1.25);
                sum += amp * (2.0 * std::f32::consts::PI * f0_hz * (h as f32) * t).sin();
            }
            sum * 0.25
        })
        .collect()
}

fn pseudo_noise(len: usize, seed: u32, amp: f32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (((state as f32) / (u32::MAX as f32)) * 2.0 - 1.0) * amp
        })
        .collect()
}

#[test]
fn test_passthrough_engine_preserves_audio() {
    let mut engine = PassthroughEngine::new();
    assert_eq!(engine.name(), "Passthrough");

    let total_samples = (SAMPLE_RATE as f32 * 0.5) as usize;
    let input_audio: Vec<f32> = (0..total_samples)
        .map(|i| {
            let t = i as f32 / SAMPLE_RATE as f32;
            (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.5
        })
        .collect();

    let mut output_audio = Vec::with_capacity(total_samples);
    for chunk in input_audio.chunks(DEFAULT_CHUNK_SIZE) {
        let out = engine.process_chunk(chunk).expect("Passthrough failed");
        assert_eq!(out, chunk);
        output_audio.extend_from_slice(&out);
    }

    assert_eq!(output_audio, input_audio);
    assert!(engine.last_process_time_ms() >= 0.0);

    engine.reset();
    assert_eq!(engine.last_process_time_ms(), 0.0);
}

#[test]
fn test_passthrough_handles_empty_and_odd_chunks() {
    let mut engine = PassthroughEngine::new();

    let empty: Vec<f32> = Vec::new();
    assert_eq!(engine.process_chunk(&empty).unwrap(), empty);

    let odd = vec![0.1, -0.25, 0.75];
    assert_eq!(engine.process_chunk(&odd).unwrap(), odd);
}

#[test]
fn test_audio_controls_defaults_and_updates() {
    let controls = AudioControls::default();
    assert!(controls.is_enabled());
    assert!(!controls.is_muted());
    assert_eq!(controls.input_gain(), 1.0);
    assert_eq!(controls.output_volume(), 1.0);
    assert_eq!(controls.input_rms(), 0.0);
    assert_eq!(controls.output_rms(), 0.0);
    assert_eq!(controls.latency_ms(), 0.0);
    assert_eq!(controls.detected_f0(), 0.0);
    assert_eq!(controls.target_f0(), 0.0);
    assert_eq!(controls.speaker_base_f0(), 0.0);
    assert_eq!(controls.h1_h2_db(), 0.0);
    assert_eq!(controls.formants_hz(), (0.0, 0.0, 0.0));
    assert_eq!(controls.vad_prob(), 0.0);
    assert_eq!(controls.noise_gate_db(), -58.0, "noise gate should be on by default");

    controls.set_enabled(false);
    controls.set_muted(true);
    controls.set_input_gain(1.75);
    controls.set_output_volume(0.5);
    controls.set_input_rms(0.12);
    controls.set_output_rms(0.08);
    controls.set_latency_ms(0.42);
    controls.set_detected_f0(125.0);
    controls.set_target_f0(193.0);
    controls.set_speaker_base_f0(118.0);
    controls.set_h1_h2_db(2.4);
    controls.set_formants_hz(540.0, 1520.0, 2610.0);
    controls.set_vad_prob(0.87);
    controls.set_noise_gate_db(-45.0);

    assert!(!controls.is_enabled());
    assert!(controls.is_muted());
    assert_eq!(controls.input_gain(), 1.75);
    assert_eq!(controls.output_volume(), 0.5);
    assert_eq!(controls.input_rms(), 0.12);
    assert_eq!(controls.output_rms(), 0.08);
    assert_eq!(controls.latency_ms(), 0.42);
    assert_eq!(controls.detected_f0(), 125.0);
    assert_eq!(controls.target_f0(), 193.0);
    assert_eq!(controls.speaker_base_f0(), 118.0);
    assert_eq!(controls.h1_h2_db(), 2.4);
    assert_eq!(controls.formants_hz(), (540.0, 1520.0, 2610.0));
    assert_eq!(controls.vad_prob(), 0.87);
    assert_eq!(controls.noise_gate_db(), -45.0);
}

#[test]
fn test_static_male_to_female_and_female_to_male_pitch() {
    let mut mf_params = VoiceParams::from_config(InputVoice::Male, TargetVoice::Female);
    mf_params.realism = 0.0;
    mf_params.denoise_strength = 0.0;
    let mut engine = FormantVoiceEngine::new(mf_params);

    let input_f0 = 120.0f32;
    let input = generate_harmonic_voice(input_f0, 0.8, SAMPLE_RATE);
    let mut output = Vec::with_capacity(input.len());
    for chunk in input.chunks(DEFAULT_CHUNK_SIZE) {
        let out = engine.process_chunk(chunk).expect("M->F static DSP failed");
        assert_eq!(out.len(), chunk.len());
        output.extend_from_slice(&out);
    }

    let tail = &output[output.len() / 2..];
    let (measured_out_f0, aper) =
        estimate_pitch_hz(tail, SAMPLE_RATE as f32, 65.0, 430.0)
            .expect("Static M->F output should be periodic");
    let expected_out_f0 = input_f0 * 2.0_f32.powf(mf_params.pitch_semitones / 12.0);
    assert!(
        (measured_out_f0 - expected_out_f0).abs() / expected_out_f0 < 0.10,
        "Expected static M->F F0 near {expected_out_f0:.1} Hz, got {measured_out_f0:.1} Hz (aper={aper:.3})"
    );

    let mut fm_params = VoiceParams::from_config(InputVoice::Female, TargetVoice::Male);
    fm_params.realism = 0.0;
    fm_params.denoise_strength = 0.0;
    let mut fm_engine = FormantVoiceEngine::new(fm_params);
    let f_in_f0 = 220.0f32;
    let f_input = generate_harmonic_voice(f_in_f0, 0.8, SAMPLE_RATE);
    let mut f_output = Vec::with_capacity(f_input.len());
    for chunk in f_input.chunks(DEFAULT_CHUNK_SIZE) {
        f_output.extend_from_slice(&fm_engine.process_chunk(chunk).unwrap());
    }
    let f_tail = &f_output[f_output.len() / 2..];
    let (f_out_f0, f_aper) =
        estimate_pitch_hz(f_tail, SAMPLE_RATE as f32, 65.0, 430.0)
            .expect("Static F->M output should be periodic");
    let f_expected = f_in_f0 * 2.0_f32.powf(fm_params.pitch_semitones / 12.0);
    assert!(
        (f_out_f0 - f_expected).abs() / f_expected < 0.10,
        "Expected static F->M F0 near {f_expected:.1} Hz, got {f_out_f0:.1} Hz (aper={f_aper:.3})"
    );
}

#[test]
fn test_adaptive_calibration_for_deep_and_high_male_voices() {
    let mut params = VoiceParams::from_config(InputVoice::Male, TargetVoice::Female);
    assert!(params.realism.abs() < 1e-6, "Adaptive Realism should be off by default");
    assert!(params.denoise_strength.abs() < 1e-6, "Neural Denoise should be off by default");
    params.realism = 1.0;

    for &male_f0 in &[95.0f32, 145.0f32] {
        let mut engine = FormantVoiceEngine::new(params);
        let input = generate_harmonic_voice(male_f0, 1.5, SAMPLE_RATE);
        let mut output = Vec::with_capacity(input.len());

        for chunk in input.chunks(DEFAULT_CHUNK_SIZE) {
            let out = engine.process_chunk(chunk).expect("Adaptive M->F failed");
            for &s in &out {
                assert!(s.is_finite(), "Non-finite sample");
                assert!(s.abs() <= 1.0, "Sample out of bounds: {s}");
            }
            output.extend_from_slice(&out);
        }

        let tail = &output[output.len() * 2 / 3..];
        let rms = (tail.iter().map(|s| s * s).sum::<f32>() / tail.len() as f32).sqrt();
        assert!(rms > 0.05, "Adaptive output RMS too low for {male_f0} Hz: {rms}");

        let (out_f0, aper) =
            estimate_pitch_hz(tail, SAMPLE_RATE as f32, 65.0, 430.0)
                .expect("Adaptive output should be periodic");
        assert!(
            (175.0..=235.0).contains(&out_f0),
            "Input {male_f0} Hz converged to {out_f0:.1} Hz (expected 175..=235 Hz, aper={aper:.3})"
        );
    }
}

#[test]
fn test_goertzel_and_lpc_inference_accuracy() {
    let sr = SAMPLE_RATE as f32;
    let f0 = 150.0f32;
    let len = 1024usize;

    let strong_h1: Vec<f32> = (0..len)
        .map(|i| {
            let t = i as f32 / sr;
            0.8 * (2.0 * std::f32::consts::PI * f0 * t).sin()
                + 0.2 * (2.0 * std::f32::consts::PI * 2.0 * f0 * t).sin()
        })
        .collect();
    let strong_h2: Vec<f32> = (0..len)
        .map(|i| {
            let t = i as f32 / sr;
            0.2 * (2.0 * std::f32::consts::PI * f0 * t).sin()
                + 0.8 * (2.0 * std::f32::consts::PI * 2.0 * f0 * t).sin()
        })
        .collect();

    let h1_a = goertzel_magnitude(&strong_h1, sr, f0);
    let h2_a = goertzel_magnitude(&strong_h1, sr, f0 * 2.0);
    assert!(h1_a > h2_a * 2.5);

    let h1_b = goertzel_magnitude(&strong_h2, sr, f0);
    let h2_b = goertzel_magnitude(&strong_h2, sr, f0 * 2.0);
    assert!(h2_b > h1_b * 2.5);

    let mut bp_mid = Biquad::band_pass(sr, 1200.0, 3.0);
    let mut bp_high = Biquad::band_pass(sr, 2500.0, 3.0);
    let noise = pseudo_noise(1024, 0x1357_9BDF, 1.0);
    let mid_sig: Vec<f32> = noise.iter().map(|&x| bp_mid.process(x)).collect();
    let high_sig: Vec<f32> = noise.iter().map(|&x| bp_high.process(x)).collect();

    let lpc_mid = levinson_durbin_lpc(&mid_sig, 14);
    let lpc_high = levinson_durbin_lpc(&high_sig, 14);
    let dec_sr = sr / 3.0;

    let mid_in_mid = lpc_band_energy_db(&lpc_mid, dec_sr, 950.0, 1450.0, 10);
    let mid_in_high = lpc_band_energy_db(&lpc_mid, dec_sr, 2200.0, 2800.0, 10);
    assert!(mid_in_mid > mid_in_high + 4.0);

    let high_in_mid = lpc_band_energy_db(&lpc_high, dec_sr, 950.0, 1450.0, 10);
    let high_in_high = lpc_band_energy_db(&lpc_high, dec_sr, 2200.0, 2800.0, 10);
    assert!(high_in_high > high_in_mid + 4.0);
}

#[test]
fn test_lpc_formant_extraction_f1_f2_f3() {
    let sr = SAMPLE_RATE as f32;
    let mut bp1 = Biquad::band_pass(sr, 600.0, 6.0);
    let mut bp2 = Biquad::band_pass(sr, 1500.0, 6.0);
    let mut bp3 = Biquad::band_pass(sr, 2700.0, 6.0);

    // Realistic glottal harmonic source (-12 dB/octave rolloff) through 3 vocal-tract formants
    let total = 3072usize;
    let mut glottal = Vec::with_capacity(total);
    for i in 0..total {
        let t = i as f32 / sr;
        let mut s = 0.0f32;
        for h in 1..=35 {
            let f = 120.0 * h as f32;
            if f >= 7500.0 {
                break;
            }
            s += (1.0 / (h as f32).powf(1.5)) * (2.0 * std::f32::consts::PI * f * t).sin();
        }
        glottal.push(s * 0.4);
    }

    let vowel_like: Vec<f32> = glottal
        .iter()
        .map(|&x| bp1.process(x) * 1.6 + bp2.process(x) * 1.1 + bp3.process(x) * 0.8)
        .collect();

    let lpc_a = levinson_durbin_lpc(&vowel_like[1536..], 14);
    let (f1, f2, f3) = extract_lpc_formants(&lpc_a, sr / 3.0);

    assert!((450.0..=780.0).contains(&f1), "Unexpected F1: {f1}");
    assert!((1200.0..=1800.0).contains(&f2), "Unexpected F2: {f2}");
    assert!((2300.0..=3100.0).contains(&f3), "Unexpected F3: {f3}");
}

#[test]
fn test_allpass_phase_dispersion_unity_gain() {
    let sr = SAMPLE_RATE as f32;
    let mut ap = [AllPass1::default(), AllPass1::default(), AllPass1::default()];
    let freqs = [550.0, 1250.0, 2400.0];
    for (i, &f) in freqs.iter().enumerate() {
        ap[i].set_freq_amount(sr, f, 0.85);
    }

    let input = generate_harmonic_voice(140.0, 0.5, SAMPLE_RATE);
    let output: Vec<f32> = input
        .iter()
        .map(|&x| {
            let mut y = x;
            for stage in &mut ap {
                y = stage.process(y);
            }
            assert!(y.is_finite());
            y
        })
        .collect();

    let in_rms = (input[4096..].iter().map(|s| s * s).sum::<f32>() / (input.len() - 4096) as f32).sqrt();
    let out_rms =
        (output[4096..].iter().map(|s| s * s).sum::<f32>() / (output.len() - 4096) as f32).sqrt();
    assert!(
        (out_rms - in_rms).abs() / in_rms < 0.02,
        "AllPass should preserve RMS energy (in={in_rms:.4}, out={out_rms:.4})"
    );
}

#[test]
fn test_neural_denoiser_attenuates_noise_and_finite() {
    let mut denoiser = NeuralDenoiser::new();
    // Realistic low-frequency room/fan noise (LPF 1200 Hz)
    let mut lp = Biquad::low_pass(SAMPLE_RATE as f32, 1200.0, 0.707);
    let raw_noise = pseudo_noise(SAMPLE_RATE as usize, 0xABCD_1234, 0.04);
    let noise: Vec<f32> = raw_noise.into_iter().map(|s| lp.process(s)).collect();
    let mut out = Vec::with_capacity(noise.len());

    for chunk in noise.chunks(DEFAULT_CHUNK_SIZE) {
        let cleaned = denoiser.process_chunk(chunk, 1.0);
        assert_eq!(cleaned.len(), chunk.len());
        for &s in &cleaned {
            assert!(s.is_finite());
            assert!(s.abs() <= 1.0);
        }
        out.extend_from_slice(&cleaned);
    }

    let tail_start = noise.len() / 2;
    let in_rms = (noise[tail_start..]
        .iter()
        .map(|s| s * s)
        .sum::<f32>()
        / (noise.len() - tail_start) as f32)
        .sqrt();
    let out_rms = (out[tail_start..]
        .iter()
        .map(|s| s * s)
        .sum::<f32>()
        / (out.len() - tail_start) as f32)
        .sqrt();
    let noise_vad = denoiser.vad_prob();
    assert!(
        out_rms < in_rms * 0.5,
        "Expected RNNoise to attenuate fan/room noise (in={in_rms:.4}, out={out_rms:.4}, vad={noise_vad:.2})"
    );
    assert!(
        noise_vad < 0.35,
        "Expected low VAD on pure noise, got {noise_vad:.2}"
    );

    // Feed voiced speech and verify RNNoise preserves it with higher VAD
    denoiser.reset();
    let speech = generate_harmonic_voice(150.0, 0.8, SAMPLE_RATE);
    let mut speech_out = Vec::with_capacity(speech.len());
    for chunk in speech.chunks(DEFAULT_CHUNK_SIZE) {
        speech_out.extend_from_slice(&denoiser.process_chunk(chunk, 1.0));
    }
    let s_tail = speech.len() / 2;
    let s_in_rms = (speech[s_tail..].iter().map(|s| s * s).sum::<f32>()
        / (speech.len() - s_tail) as f32)
        .sqrt();
    let s_out_rms = (speech_out[s_tail..].iter().map(|s| s * s).sum::<f32>()
        / (speech_out.len() - s_tail) as f32)
        .sqrt();
    assert!(
        s_out_rms > s_in_rms * 0.5,
        "Expected RNNoise to preserve voiced speech (in={s_in_rms:.4}, out={s_out_rms:.4})"
    );
}

#[test]
fn test_full_pipeline_with_all_upgrades_enabled() {
    let params = VoiceParams::from_style(InputVoice::Male, VoiceStyle::SoftFemale);
    let mut engine = FormantVoiceEngine::new(params);

    // Alternating voiced speech (125 Hz) + vocal fry dip (52 Hz) + sibilant burst
    let sr = SAMPLE_RATE as f32;
    let total = (sr * 1.2) as usize;
    let mut hp = Biquad::high_pass(sr, 5500.0, 0.707);
    let mut state = 0xDEAD_BEEFu32;
    let mut input = Vec::with_capacity(total);
    for i in 0..total {
        let t = i as f32 / sr;
        let s = if t < 0.65 {
            let mut sum = 0.0f32;
            for h in 1..=8 {
                sum += (1.0 / (h as f32).powf(1.2))
                    * (2.0 * std::f32::consts::PI * 125.0 * h as f32 * t).sin();
            }
            sum * 0.30
        } else if t < 0.90 {
            let mut sum = 0.0f32;
            for h in 1..=6 {
                sum += (1.0 / (h as f32).powf(1.2))
                    * (2.0 * std::f32::consts::PI * 52.0 * h as f32 * t).sin();
            }
            sum * 0.22
        } else {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            hp.process((((state as f32) / (u32::MAX as f32)) * 2.0 - 1.0) * 0.25)
        };
        input.push(s);
    }

    let mut output = Vec::with_capacity(total);
    for chunk in input.chunks(DEFAULT_CHUNK_SIZE) {
        let out = engine.process_chunk(chunk).expect("Full pipeline failed");
        assert_eq!(out.len(), chunk.len());
        for &s in &out {
            assert!(s.is_finite());
            assert!(s.abs() <= 1.0);
        }
        output.extend_from_slice(&out);
    }

    let rms = (output[4096..].iter().map(|s| s * s).sum::<f32>() / (output.len() - 4096) as f32).sqrt();
    assert!(rms > 0.03, "Full pipeline output RMS too low: {rms}");

    let (f1, f2, f3) = engine.formants_hz();
    assert!(f1 > 100.0 && f2 > f1 && f3 > f2, "Expected valid formants, got ({f1}, {f2}, {f3})");
}

#[test]
fn test_hysteresis_and_sibilance_deesser() {
    let mut params = VoiceParams::from_config(InputVoice::Male, TargetVoice::Female);
    params.denoise_strength = 0.0;
    let mut engine = FormantVoiceEngine::new(params);

    let mut hp = Biquad::high_pass(SAMPLE_RATE as f32, 5500.0, 0.707);
    let noise = pseudo_noise((SAMPLE_RATE as f32 * 0.4) as usize, 0xCAFE_BABE, 0.35);
    let input: Vec<f32> = noise.into_iter().map(|s| hp.process(s)).collect();

    let mut output = Vec::with_capacity(input.len());
    for chunk in input.chunks(DEFAULT_CHUNK_SIZE) {
        let out = engine.process_chunk(chunk).expect("Sibilance DSP failed");
        for &s in &out {
            assert!(s.is_finite());
            assert!(s.abs() <= 1.0);
        }
        output.extend_from_slice(&out);
    }

    assert_eq!(engine.detected_f0_hz(), 0.0);
    let tail = &output[output.len() / 2..];
    let rms = (tail.iter().map(|s| s * s).sum::<f32>() / tail.len() as f32).sqrt();
    assert!(rms > 0.01 && rms < 0.5);
}

#[test]
fn test_styles_mix_recalibrate_and_natural_passthrough() {
    let soft_f = VoiceParams::from_style(InputVoice::Male, VoiceStyle::SoftFemale);
    assert_eq!(soft_f.target_voice, TargetVoice::Female);
    assert!(soft_f.breathiness > 0.05);

    let deep_m = VoiceParams::from_style(InputVoice::Female, VoiceStyle::DeepMale);
    assert_eq!(deep_m.target_voice, TargetVoice::Male);
    assert!(deep_m.pitch_semitones < -8.0);

    let mut dry_params = soft_f;
    dry_params.mix = 0.0;
    let mut engine = FormantVoiceEngine::new(dry_params);
    let input = generate_harmonic_voice(125.0, 0.25, SAMPLE_RATE);
    for chunk in input.chunks(DEFAULT_CHUNK_SIZE) {
        let out = engine.process_chunk(chunk).unwrap();
        assert_eq!(out.len(), chunk.len());
        for &s in &out {
            assert!(s.is_finite() && s.abs() <= 1.0);
        }
    }
    engine.recalibrate_base_f0();
    assert!(engine.speaker_base_f0_hz() >= 0.0);

    let nat = VoiceParams::from_config(InputVoice::Auto, TargetVoice::Natural);
    assert!(nat.is_neutral());
    let mut nat_engine = FormantVoiceEngine::new(nat);
    let mut nat_out = Vec::with_capacity(input.len());
    for chunk in input.chunks(DEFAULT_CHUNK_SIZE) {
        nat_out.extend_from_slice(&nat_engine.process_chunk(chunk).unwrap());
    }
    assert_eq!(nat_out, input);
    nat_engine.reset();
    assert_eq!(nat_engine.detected_f0_hz(), 0.0);
    assert_eq!(nat_engine.target_f0_hz(), 0.0);
    assert_eq!(nat_engine.last_process_time_ms(), 0.0);
}

#[test]
fn test_neural_denoiser_zero_echo_time_alignment() {
    let mut denoiser_wet = NeuralDenoiser::new();
    let mut denoiser_blend = NeuralDenoiser::new();

    // Multi-harmonic speech-like burst surrounded by silence so correlation lag is unambiguous
    let total = 24_000usize;
    let mut input = vec![0.0f32; total];
    let mut env_biquad = Biquad::high_pass(SAMPLE_RATE as f32, 120.0, 0.707);
    for (i, slot) in input.iter_mut().enumerate().take(16_000).skip(2_000) {
        let t = i as f32 / SAMPLE_RATE as f32;
        let f0 = 140.0 + 30.0 * (2.0 * std::f32::consts::PI * 1.5 * t).sin();
        let mut s = 0.0f32;
        for h in 1..=8 {
            s += (1.0 / (h as f32).powf(1.2))
                * (2.0 * std::f32::consts::PI * f0 * h as f32 * t).sin();
        }
        let fade = ((i - 2_000) as f32 / 1200.0).min(1.0)
            * ((16_000 - i) as f32 / 1200.0).min(1.0);
        *slot = env_biquad.process(s * 0.25 * fade);
    }

    let mut out_wet = Vec::with_capacity(total);
    let mut out_blend = Vec::with_capacity(total);
    for chunk in input.chunks(DEFAULT_CHUNK_SIZE) {
        out_wet.extend_from_slice(&denoiser_wet.process_chunk(chunk, 1.0));
        out_blend.extend_from_slice(&denoiser_blend.process_chunk(chunk, 0.5));
    }

    // Measure normalized cross-correlation lag between input and denoised output
    let corr_at_lag = |sig_b: &[f32], lag: usize| -> f32 {
        let start = 4_000usize;
        let end = 14_000usize;
        let mut dot = 0.0f32;
        let mut ea = 0.0f32;
        let mut eb = 0.0f32;
        for idx in start..end {
            let a = input[idx];
            let b = sig_b[idx + lag];
            dot += a * b;
            ea += a * a;
            eb += b * b;
        }
        dot / (ea.sqrt() * eb.sqrt() + 1e-12)
    };

    let mut best_lag = 0usize;
    let mut best_corr = f32::NEG_INFINITY;
    for lag in 900..=1020 {
        let c = corr_at_lag(&out_wet, lag).abs();
        if c > best_corr {
            best_corr = c;
            best_lag = lag;
        }
    }
    assert!(
        (best_lag as i32 - 960).abs() <= 4,
        "Expected RNNoise latency lag ~960 samples, got {best_lag} (corr={best_corr:.3})"
    );

    // At 50% mix, check that dry+wet sum has NO secondary slapback cancellation vs pure wet
    let blend_energy: f32 = out_blend[4960..14960].iter().map(|s| s * s).sum();
    let wet_energy: f32 = out_wet[4960..14960].iter().map(|s| s * s).sum();
    assert!(
        blend_energy > wet_energy * 0.70,
        "Expected coherent 50% dry/wet mix without comb cancellation (blend={blend_energy:.2}, wet={wet_energy:.2})"
    );
}

#[test]
fn test_pitch_down_no_amplitude_tremolo() {
    let mut params = VoiceParams::from_config(InputVoice::Female, TargetVoice::Male);
    params.humanize = 0.0;
    params.breathiness = 0.0;
    let mut engine = FormantVoiceEngine::new(params);

    let input = generate_harmonic_voice(210.0, 0.9, SAMPLE_RATE);
    let mut output = Vec::with_capacity(input.len());
    for chunk in input.chunks(DEFAULT_CHUNK_SIZE) {
        output.extend_from_slice(&engine.process_chunk(chunk).unwrap());
    }

    let steady = &output[14_000..output.len() - 2_048];
    let mut min_rms = f32::INFINITY;
    let mut max_rms = 0.0f32;
    for block in steady.chunks_exact(256) {
        let rms = (block.iter().map(|s| s * s).sum::<f32>() / block.len() as f32).sqrt();
        min_rms = min_rms.min(rms);
        max_rms = max_rms.max(rms);
    }
    let ratio = min_rms / max_rms.max(1e-6);
    assert!(
        ratio > 0.65,
        "Expected smooth pitch-down amplitude without OLA tremolo (min={min_rms:.4}, max={max_rms:.4}, ratio={ratio:.2})"
    );
}

#[test]
fn test_smooth_transitions_and_live_slider_modulation() {
    let mut params = VoiceParams::from_config(InputVoice::Male, TargetVoice::Female);
    let mut engine = FormantVoiceEngine::new(params);

    let sr = SAMPLE_RATE as f32;
    let total = (sr * 1.5) as usize;
    let mut hp = Biquad::high_pass(sr, 5500.0, 0.707);
    let mut rng = 0x1357_9BDFu32;
    let mut input = Vec::with_capacity(total);
    let mut phase = 0.0f32;

    for i in 0..total {
        let t = i as f32 / sr;
        let s = if t < 0.55 {
            // Voiced vowel with smooth pitch glide 110 -> 165 Hz
            let f0 = 110.0 + (t / 0.55) * 55.0;
            phase += 2.0 * std::f32::consts::PI * f0 / sr;
            let mut sum = 0.0f32;
            for h in 1..=8 {
                sum += (1.0 / (h as f32).powf(1.3)) * (phase * h as f32).sin();
            }
            let env = (t / 0.03).min(1.0);
            sum * 0.25 * env
        } else if t < 0.75 {
            // Silence gap
            0.0
        } else if t < 1.05 {
            // Sibilant consonant burst with smooth edges
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let raw = ((rng as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
            let env = ((t - 0.75) / 0.015).min(1.0) * ((1.05 - t) / 0.015).min(1.0);
            hp.process(raw * 0.14 * env)
        } else {
            // Second voiced phrase
            phase += 2.0 * std::f32::consts::PI * 132.0 / sr;
            let mut sum = 0.0f32;
            for h in 1..=8 {
                sum += (1.0 / (h as f32).powf(1.3)) * (phase * h as f32).sin();
            }
            let env = ((t - 1.05) / 0.025).min(1.0);
            sum * 0.25 * env
        };
        input.push(s);
    }

    let mut output = Vec::with_capacity(total);
    for (idx, chunk) in input.chunks(DEFAULT_CHUNK_SIZE).enumerate() {
        // Sweep pitch, formant, timbre, air_preserve, and style live mid-stream
        if idx % 10 == 5 {
            params.pitch_semitones = 6.0 + ((idx % 40) as f32) * 0.1;
            params.formant_ratio = 1.12 + ((idx % 30) as f32) * 0.004;
            params.timbre = -0.1 + ((idx % 20) as f32) * 0.03;
            params.air_preserve = 0.2 + ((idx % 25) as f32) * 0.025;
            engine.update_params(params);
        }
        let out = engine.process_chunk(chunk).unwrap();
        assert_eq!(out.len(), chunk.len());
        output.extend_from_slice(&out);
    }

    let rms = (output.iter().map(|s| s * s).sum::<f32>() / output.len() as f32).sqrt();
    assert!(rms > 0.03, "Expected active speech output, got RMS={rms}");

    let mut max_delta = 0.0f32;
    for w in output.windows(2) {
        assert!(w[0].is_finite() && w[1].is_finite());
        assert!(w[0].abs() <= 1.0 && w[1].abs() <= 1.0);
        max_delta = max_delta.max((w[1] - w[0]).abs());
    }
    assert!(
        max_delta < 0.35,
        "Expected click-free transitions & slider sweeps, got max sample delta {max_delta:.4}"
    );
}

#[test]
fn test_swift_f0_neural_pitch_accuracy() {
    let model_path = Path::new("models/swift_f0.onnx");
    assert!(model_path.is_file(), "Missing models/swift_f0.onnx");

    let mut swift = SwiftF0Session::load(model_path).expect("Failed to load SwiftF0Session");

    let male = generate_harmonic_voice(120.0, 0.25, SAMPLE_RATE);
    let (p_male, a_male) = swift
        .estimate_48k(&male[..4096], 65.0, 260.0)
        .expect("SwiftF0 should detect 120 Hz male voice");
    let f0_male = SAMPLE_RATE as f32 / p_male;
    assert!(
        (f0_male - 120.0).abs() <= 6.0 && a_male < 0.25,
        "Expected ~120 Hz low-aperiodicity male F0, got {f0_male:.2} Hz (aper={a_male:.3})"
    );

    let fem = generate_harmonic_voice(220.0, 0.25, SAMPLE_RATE);
    let (p_fem, a_fem) = swift
        .estimate_48k(&fem[..4096], 120.0, 420.0)
        .expect("SwiftF0 should detect 220 Hz female voice");
    let f0_fem = SAMPLE_RATE as f32 / p_fem;
    assert!(
        (f0_fem - 220.0).abs() <= 8.0 && a_fem < 0.25,
        "Expected ~220 Hz low-aperiodicity female F0, got {f0_fem:.2} Hz (aper={a_fem:.3})"
    );

    let silence = vec![0.0f32; 4096];
    if let Some((_, a_sil)) = swift.estimate_48k(&silence, 65.0, 420.0) {
        assert!(
            a_sil >= 0.42,
            "Expected high aperiodicity on silence, got {a_sil:.3}"
        );
    }
}

#[test]
fn test_openvoice_v2_neural_vc_and_presets() {
    let _guard = NEURAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let models_dir = Path::new("models");
    let presets = PresetEmbeddings::load_from_dir(models_dir).expect("Load presets/*.emb");
    for (name, emb) in [
        ("soft_female", presets.soft_female),
        ("clear_female", presets.clear_female),
        ("androgynous", presets.androgynous),
        ("warm_male", presets.warm_male),
        ("deep_male", presets.deep_male),
    ] {
        let norm: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(norm > 5.0 && norm < 25.0, "Unexpected norm for {name}: {norm}");
    }

    let mut params = VoiceParams::from_config(InputVoice::Male, TargetVoice::Female);
    params.engine_mode = EngineMode::NeuralAi;
    params.ai_silence_skip = false;

    let mut engine = FormantVoiceEngine::new_with_models(params, Some(models_dir));
    assert!(engine.neural_ready(), "OpenVoice V2 neural engine should be ready");

    // Stream 1.6s of QUIET laptop-mic-level male speech (RMS ~0.025, 115 Hz) paced ~real-time
    let raw_input = generate_harmonic_voice(115.0, 1.6, SAMPLE_RATE);
    let in_rms = (raw_input.iter().map(|s| s * s).sum::<f32>() / raw_input.len() as f32).sqrt();
    let mic_scale = 0.025 / in_rms.max(1e-6);
    let input: Vec<f32> = raw_input.into_iter().map(|s| s * mic_scale).collect();
    let mut output = Vec::with_capacity(input.len());
    for chunk in input.chunks(DEFAULT_CHUNK_SIZE) {
        let out = engine.process_chunk(chunk).expect("Neural VC chunk failed");
        assert_eq!(out.len(), chunk.len());
        output.extend_from_slice(&out);
        thread::sleep(Duration::from_millis(5));
    }

    // Wait briefly and drain one more chunk so late neural hops flush cleanly
    thread::sleep(Duration::from_millis(120));
    let tail_in = vec![0.0f32; DEFAULT_CHUNK_SIZE];
    output.extend_from_slice(&engine.process_chunk(&tail_in).unwrap());

    let active_tail = &output[(SAMPLE_RATE as usize) * 8 / 10..];
    let rms = (active_tail.iter().map(|s| s * s).sum::<f32>() / active_tail.len() as f32).sqrt();
    assert!(
        rms >= 0.06,
        "Expected full studio loudness from quiet mic input (got RMS={rms:.4})"
    );

    let mut max_delta = 0.0f32;
    for w in output.windows(2) {
        assert!(w[0].is_finite() && w[1].is_finite());
        assert!(w[0].abs() <= 1.0 && w[1].abs() <= 1.0);
        max_delta = max_delta.max((w[1] - w[0]).abs());
    }
    assert!(
        max_delta < 0.45,
        "Expected smooth SOLA crossfades in Neural VC, got max delta {max_delta:.4}"
    );
    assert!(
        engine.neural_infer_ms() > 0.0 && engine.neural_rtf() > 0.0,
        "Expected neural inference telemetry to populate"
    );
}

#[test]
fn test_default_startup_neural_male_to_female_no_slider_touch() {
    let _guard = NEURAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let models_dir = Path::new("models");
    let mut engine = FormantVoiceEngine::new_with_models(VoiceParams::default(), Some(models_dir));
    assert!(
        engine.neural_ready(),
        "Default startup should load Neural AI when models exist"
    );

    // Stream 3.2s of quiet (-32 dBFS, 0.025 RMS) 115 Hz male speech with ZERO update_params calls
    let raw_input = generate_harmonic_voice(115.0, 3.2, SAMPLE_RATE);
    let in_rms = (raw_input.iter().map(|s| s * s).sum::<f32>() / raw_input.len() as f32).sqrt();
    let mic_scale = 0.025 / in_rms.max(1e-6);
    let input: Vec<f32> = raw_input.into_iter().map(|s| s * mic_scale).collect();

    let mut output = Vec::with_capacity(input.len());
    for chunk in input.chunks(DEFAULT_CHUNK_SIZE) {
        let out = engine
            .process_chunk(chunk)
            .expect("Default startup process_chunk failed");
        assert_eq!(out.len(), chunk.len());
        output.extend_from_slice(&out);
        thread::sleep(Duration::from_millis(5));
    }

    // Drain any in-flight hop cleanly
    thread::sleep(Duration::from_millis(120));
    let tail_zero = vec![0.0f32; DEFAULT_CHUNK_SIZE];
    output.extend_from_slice(&engine.process_chunk(&tail_zero).unwrap());

    let secs_1_to_3 = &output[SAMPLE_RATE as usize..];
    let rms_1_3 =
        (secs_1_to_3.iter().map(|s| s * s).sum::<f32>() / secs_1_to_3.len() as f32).sqrt();
    assert!(
        rms_1_3 >= 0.08,
        "Expected full studio loudness (>= 0.08 RMS) from 0.025 mic input, got {rms_1_3:.4}"
    );

    let mut swift = SwiftF0Session::load(&models_dir.join("swift_f0.onnx"))
        .expect("Failed to load SwiftF0Session");

    let early = &output[(SAMPLE_RATE as usize) * 8 / 10..(SAMPLE_RATE as usize) * 16 / 10];
    let late = &output[(SAMPLE_RATE as usize) * 20 / 10..(SAMPLE_RATE as usize) * 31 / 10];
    for (label, slice) in [("early (0.8..1.6s)", early), ("post-calib (2.0..3.1s)", late)] {
        for (sub_idx, win) in [&slice[..4800.min(slice.len())], &slice[9600..14400.min(slice.len())]]
            .iter()
            .enumerate()
        {
            let (p_sw, a_sw) = swift
                .estimate_48k(win, 65.0, 420.0)
                .unwrap_or_else(|| panic!("SwiftF0 failed on {label} win {sub_idx}"));
            let f0_sw = SAMPLE_RATE as f32 / p_sw;
            assert!(
                (175.0..=255.0).contains(&f0_sw) && a_sw < 0.25,
                "SwiftF0 {label} win {sub_idx}: expected female 175..=255 Hz (aper < 0.25), got {f0_sw:.1} Hz (aper={a_sw:.3})"
            );
        }

        let mut lp = Biquad::low_pass(SAMPLE_RATE as f32, 700.0, 0.707);
        let lp_slice: Vec<f32> = slice.iter().map(|&s| lp.process(s)).collect();
        let (f0_yin, a_yin) =
            estimate_pitch_hz(&lp_slice[4096..12288], SAMPLE_RATE as f32, 65.0, 420.0)
                .unwrap_or_else(|| panic!("YIN failed on {label}"));
        assert!(
            (175.0..=255.0).contains(&f0_yin) && a_yin < 0.35,
            "YIN {label}: expected female 175..=255 Hz (aper < 0.35), got {f0_yin:.1} Hz (aper={a_yin:.3})"
        );
    }

    assert!(
        engine.source_calibrated(),
        "Expected live voiced source calibration to complete automatically"
    );
    assert!(
        engine.neural_rtf() > 0.0 && engine.neural_rtf() < 1.25,
        "Expected real-time class RTF < 1.25x on CPU under concurrent test load, got {:.2}x",
        engine.neural_rtf()
    );
}

#[test]
fn test_neural_vc_silence_skip_fifo_no_stutter() {
    let _guard = NEURAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let models_dir = Path::new("models");
    let mut params = VoiceParams::default();
    params.ai_silence_skip = true;

    let mut engine = FormantVoiceEngine::new_with_models(params, Some(models_dir));
    assert!(engine.neural_ready());

    // Stream alternating 1.1s speech -> 1.0s silence -> 1.6s speech at real-time pacing
    let s1 = generate_harmonic_voice(115.0, 1.1, SAMPLE_RATE);
    let sil = vec![0.0f32; SAMPLE_RATE as usize];
    let s2 = generate_harmonic_voice(120.0, 1.6, SAMPLE_RATE);
    let rms1 = (s1.iter().map(|s| s * s).sum::<f32>() / s1.len() as f32).sqrt();
    let scale = 0.05 / rms1.max(1e-6);

    let mut input = Vec::with_capacity(s1.len() + sil.len() + s2.len());
    input.extend(s1.into_iter().map(|s| s * scale));
    input.extend_from_slice(&sil);
    input.extend(s2.into_iter().map(|s| s * scale));

    let mut output = Vec::with_capacity(input.len());
    for chunk in input.chunks(DEFAULT_CHUNK_SIZE) {
        let out = engine.process_chunk(chunk).expect("Silence-skip chunk failed");
        assert_eq!(out.len(), chunk.len());
        output.extend_from_slice(&out);
        thread::sleep(Duration::from_micros(5333));
    }
    thread::sleep(Duration::from_millis(120));
    let tail_zero = vec![0.0f32; DEFAULT_CHUNK_SIZE];
    output.extend_from_slice(&engine.process_chunk(&tail_zero).unwrap());

    let seg1 = &output[(SAMPLE_RATE as usize) * 9 / 10..(SAMPLE_RATE as usize) * 16 / 10];
    let gap = &output[(SAMPLE_RATE as usize) * 21 / 10..(SAMPLE_RATE as usize) * 25 / 10];
    let seg2 = &output[(SAMPLE_RATE as usize) * 30 / 10..(SAMPLE_RATE as usize) * 35 / 10];

    let seg1_rms = (seg1.iter().map(|s| s * s).sum::<f32>() / seg1.len() as f32).sqrt();
    let gap_rms = (gap.iter().map(|s| s * s).sum::<f32>() / gap.len() as f32).sqrt();
    let seg2_rms = (seg2.iter().map(|s| s * s).sum::<f32>() / seg2.len() as f32).sqrt();

    assert!(
        seg1_rms >= 0.06,
        "First speech burst should convert cleanly (got RMS={seg1_rms:.4})"
    );
    assert!(
        gap_rms < 0.03,
        "Silence gap should stay quiet without out-of-order speech bleed (got RMS={gap_rms:.4})"
    );
    assert!(
        seg2_rms >= 0.06,
        "Resumed speech after silence should convert cleanly in FIFO order (got RMS={seg2_rms:.4})"
    );

    let mut max_delta = 0.0f32;
    for w in output.windows(2) {
        assert!(w[0].is_finite() && w[1].is_finite());
        assert!(w[0].abs() <= 1.0 && w[1].abs() <= 1.0);
        max_delta = max_delta.max((w[1] - w[0]).abs());
    }
    assert!(
        max_delta < 0.45,
        "Expected smooth transitions across silence/speech boundaries, got max delta {max_delta:.4}"
    );
}

#[test]
fn test_gender_intensity_femaleness_and_maleness() {
    let mut mf = VoiceParams::from_config(InputVoice::Male, TargetVoice::Female);
    assert!((mf.gender_intensity - 1.0).abs() < 1e-6);
    assert!(mf.realism.abs() < 1e-6);
    assert!(mf.denoise_strength.abs() < 1e-6);
    assert!(mf.pitch_semitones >= 9.5);
    assert!((1.16..=1.22).contains(&mf.formant_ratio));

    let default_pitch = mf.pitch_semitones;
    let default_formant = mf.formant_ratio;
    let default_timbre = mf.timbre;
    let default_f2 = mf.f2_shift;

    mf.apply_gender_intensity(0.0);
    assert!(mf.gender_intensity.abs() < 1e-6);
    assert!(mf.pitch_semitones.abs() < 1e-6);
    assert!((mf.formant_ratio - 1.0).abs() < 1e-6);
    assert!(mf.timbre.abs() < 1e-6);

    mf.apply_gender_intensity(1.0);
    assert!((mf.pitch_semitones - default_pitch).abs() < 1e-5);
    assert!((mf.formant_ratio - default_formant).abs() < 1e-5);
    assert!((mf.timbre - default_timbre).abs() < 1e-5);

    mf.apply_gender_intensity(1.5);
    assert!((mf.gender_intensity - 1.5).abs() < 1e-6);
    assert!(mf.pitch_semitones > default_pitch);
    assert!(mf.formant_ratio > default_formant);
    assert!(mf.timbre > default_timbre);
    assert!(mf.f2_shift > default_f2);

    let mut fm = VoiceParams::from_config(InputVoice::Female, TargetVoice::Male);
    assert!((fm.gender_intensity - 1.0).abs() < 1e-6);
    let fm_def_pitch = fm.pitch_semitones;
    let fm_def_formant = fm.formant_ratio;
    let fm_def_timbre = fm.timbre;

    fm.apply_gender_intensity(0.0);
    assert!(fm.pitch_semitones.abs() < 1e-6);
    assert!((fm.formant_ratio - 1.0).abs() < 1e-6);
    assert!(fm.timbre.abs() < 1e-6);

    fm.apply_gender_intensity(1.0);
    assert!((fm.pitch_semitones - fm_def_pitch).abs() < 1e-5);
    assert!((fm.formant_ratio - fm_def_formant).abs() < 1e-5);

    fm.apply_gender_intensity(1.5);
    assert!(fm.pitch_semitones < fm_def_pitch);
    assert!(fm.formant_ratio < fm_def_formant);
    assert!(fm.timbre < fm_def_timbre);

    let input = generate_harmonic_voice(115.0, 0.8, SAMPLE_RATE);
    let mut measured_f0s = Vec::new();
    for &level in &[0.0f32, 1.0, 1.5] {
        let mut p = VoiceParams::from_config(InputVoice::Male, TargetVoice::Female);
        p.apply_gender_intensity(level);
        let mut engine = FormantVoiceEngine::new(p);
        let mut out = Vec::with_capacity(input.len());
        for chunk in input.chunks(DEFAULT_CHUNK_SIZE) {
            let y = engine.process_chunk(chunk).expect("Femaleness DSP run failed");
            for &s in &y {
                assert!(s.is_finite() && s.abs() <= 1.0);
            }
            out.extend_from_slice(&y);
        }
        let tail = &out[out.len() / 2..];
        let (f0, _) = estimate_pitch_hz(tail, SAMPLE_RATE as f32, 65.0, 430.0)
            .expect("Expected periodic pitch at Femaleness level");
        measured_f0s.push(f0);
    }

    assert!(
        (measured_f0s[0] - 115.0).abs() < 15.0,
        "Femaleness 0% should stay near source ~115 Hz, got {:.1} Hz",
        measured_f0s[0]
    );
    assert!(
        measured_f0s[1] > 190.0,
        "Femaleness 100% should raise F0 > 190 Hz, got {:.1} Hz",
        measured_f0s[1]
    );
    assert!(
        measured_f0s[2] > measured_f0s[1] + 10.0,
        "Femaleness 150% ({:.1} Hz) should be higher than 100% ({:.1} Hz)",
        measured_f0s[2],
        measured_f0s[1]
    );
}
