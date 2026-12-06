//! NextVC QA & Audio Evaluation Library (`nextvc-qa`).

pub mod clicks;
pub mod fixtures;
pub mod health;
pub mod pitch;
pub mod profiler;
pub mod spectral;
pub mod wav;

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioAnalysisReport {
    pub path: String,
    pub health: health::WaveformHealth,
    pub clicks: clicks::ClickReport,
    pub pitch: pitch::PitchReport,
    pub spectral: spectral::SpectralReport,
}

/// Run full objective audio analysis on a WAV file.
pub fn analyze_wav_file(path: impl AsRef<Path>, hop_size: usize) -> Result<AudioAnalysisReport, String> {
    let p = path.as_ref();
    let wav = wav::WavAudio::read_file(p)?;
    let health = health::analyze_health(&wav.samples, wav.sample_rate);
    let clicks = clicks::detect_clicks(&wav.samples, hop_size);
    let pitch = pitch::analyze_pitch(&wav.samples, wav.sample_rate);
    let spectral = spectral::analyze_spectral(&wav.samples, wav.sample_rate);
    Ok(AudioAnalysisReport {
        path: p.display().to_string(),
        health,
        clicks,
        pitch,
        spectral,
    })
}

/// Compare two WAV files for numerical & spectral parity (e.g. CPU vs GPU, AVX2 vs Scalar).
pub fn compare_wav_files(
    ref_path: impl AsRef<Path>,
    cand_path: impl AsRef<Path>,
) -> Result<spectral::ParityReport, String> {
    let a = wav::WavAudio::read_file(ref_path)?;
    let b = wav::WavAudio::read_file(cand_path)?;
    if a.sample_rate != b.sample_rate {
        return Err(format!(
            "sample rate mismatch: {} Hz vs {} Hz",
            a.sample_rate, b.sample_rate
        ));
    }
    Ok(spectral::compare_parity(&a.samples, &b.samples))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn test_health_and_clipping_detection() {
        let mut s = vec![0.25f32; 1600];
        s[10] = 1.0;
        s[20] = f32::NAN;
        let h = health::analyze_health(&s, 16_000);
        assert_eq!(h.clipped_samples, 1);
        assert_eq!(h.nan_or_inf_count, 1);
        assert!((h.dc_offset - 0.25).abs() < 0.01);
    }

    #[test]
    fn test_click_detector_catches_hop_boundary_glitches() {
        let sr = 16_000usize;
        let hop = 160usize;
        let mut clean: Vec<f32> = (0..sr)
            .map(|i| 0.3 * (2.0 * PI * 200.0 * i as f32 / sr as f32).sin())
            .collect();
        let rep_clean = clicks::detect_clicks(&clean, hop);
        assert_eq!(rep_clean.boundary_click_spikes, 0);
        assert!(rep_clean.hop_boundary_ratio < 1.5);

        // Inject periodic phase-jump clicks at hop boundaries
        for k in (hop..sr).step_by(hop) {
            clean[k] += 0.4;
        }
        let rep_dirty = clicks::detect_clicks(&clean, hop);
        assert!(rep_dirty.boundary_click_spikes >= 50);
        assert!(rep_dirty.hop_boundary_ratio > 3.0);
    }

    #[test]
    fn test_yin_pitch_and_semitone_shift() {
        let sr = 16_000u32;
        let make_tone = |f0: f32| -> Vec<f32> {
            (0..sr as usize)
                .map(|i| {
                    let t = i as f32 / sr as f32;
                    0.4 * (2.0 * PI * f0 * t).sin() + 0.2 * (2.0 * PI * 2.0 * f0 * t).sin()
                })
                .collect()
        };
        let p_130 = pitch::analyze_pitch(&make_tone(130.0), sr);
        let p_260 = pitch::analyze_pitch(&make_tone(260.0), sr);
        assert!((p_130.median_f0_hz - 130.0).abs() < 2.0, "got {}", p_130.median_f0_hz);
        assert!((p_260.median_f0_hz - 260.0).abs() < 3.0, "got {}", p_260.median_f0_hz);
        let st = pitch::semitone_shift(p_130.median_f0_hz, p_260.median_f0_hz);
        assert!((st - 12.0).abs() < 0.2, "expected +12 st, got {st}");
        assert!(p_130.octave_jump_rate < 0.01);
    }

    #[test]
    fn test_parity_identical_and_noisy() {
        let sig: Vec<f32> = (0..8192)
            .map(|i| 0.5 * (2.0 * PI * 220.0 * i as f32 / 16000.0).sin())
            .collect();
        let identical = spectral::compare_parity(&sig, &sig);
        assert!(identical.snr_db >= 119.0);
        assert!(identical.max_abs_error < 1e-6);
        assert!(identical.pearson_correlation > 0.9999);

        let noisy: Vec<f32> = sig.iter().enumerate().map(|(i, &x)| x + if i % 2 == 0 { 0.01 } else { -0.01 }).collect();
        let rep = spectral::compare_parity(&sig, &noisy);
        assert!(rep.snr_db > 25.0 && rep.snr_db < 40.0);
        assert!(rep.max_abs_error < 0.011);
    }

    #[test]
    fn test_proc_self_memory_read() {
        let pid = std::process::id();
        let (rss, hwm) = profiler::read_proc_memory_mb(pid).expect("read /proc/self/status");
        assert!(rss > 0.0 && hwm >= rss);
        let ticks = profiler::read_proc_cpu_ticks(pid).expect("read /proc/self/stat");
        let _ = ticks;
    }
}
