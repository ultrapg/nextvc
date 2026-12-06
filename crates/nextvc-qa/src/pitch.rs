//! YIN fundamental frequency (F0) and voicing analyzer.
//! Verifies pitch shift accuracy, male<->female target range, and octave-jump stability.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PitchReport {
    pub total_frames: usize,
    pub voiced_frames: usize,
    pub voiced_ratio: f32,
    pub median_f0_hz: f32,
    pub mean_f0_hz: f32,
    pub p10_f0_hz: f32,
    pub p90_f0_hz: f32,
    /// Fraction of consecutive voiced frames with an abrupt >9 semitone jump.
    pub octave_jump_rate: f32,
}

/// Compute pitch shift in semitones between input and output F0.
pub fn semitone_shift(f0_in: f32, f0_out: f32) -> f32 {
    if f0_in <= 0.0 || f0_out <= 0.0 {
        return 0.0;
    }
    12.0 * (f0_out / f0_in).log2()
}

/// Estimate F0 of a single frame using the YIN algorithm (de Cheveigne & Kawahara 2002).
pub fn yin_frame_f0(frame: &[f32], sample_rate: u32, min_f0: f32, max_f0: f32, threshold: f32) -> Option<f32> {
    let n = frame.len();
    let max_tau = ((sample_rate as f32 / min_f0).ceil() as usize).min(n / 2);
    let min_tau = ((sample_rate as f32 / max_f0).floor() as usize).max(2);
    if min_tau >= max_tau || max_tau * 2 > n {
        return None;
    }

    // Energy gate: skip near-silent frames (< -45 dBFS)
    let energy: f32 = frame.iter().map(|&x| x * x).sum::<f32>() / n as f32;
    if energy < 3e-5 {
        return None;
    }

    let half = n / 2;
    let mut diff = vec![0.0f32; max_tau + 1];
    for tau in 1..=max_tau {
        let mut s = 0.0f32;
        for j in 0..half {
            let d = frame[j] - frame[j + tau];
            s += d * d;
        }
        diff[tau] = s;
    }

    // Cumulative mean normalized difference function (CMNDF)
    let mut cmndf = vec![1.0f32; max_tau + 1];
    let mut running_sum = 0.0f32;
    for tau in 1..=max_tau {
        running_sum += diff[tau];
        if running_sum > 1e-12 {
            cmndf[tau] = diff[tau] * tau as f32 / running_sum;
        }
    }

    // First local minimum below threshold
    let mut best_tau: Option<usize> = None;
    let mut tau = min_tau;
    while tau < max_tau {
        if cmndf[tau] < threshold {
            while tau + 1 < max_tau && cmndf[tau + 1] < cmndf[tau] {
                tau += 1;
            }
            best_tau = Some(tau);
            break;
        }
        tau += 1;
    }

    let tau = best_tau?;

    // Parabolic interpolation around best_tau
    let refined_tau = if tau > min_tau && tau + 1 <= max_tau {
        let s0 = cmndf[tau - 1];
        let s1 = cmndf[tau];
        let s2 = cmndf[tau + 1];
        let denom = 2.0 * (2.0 * s1 - s2 - s0);
        if denom.abs() > 1e-9 {
            tau as f32 + (s2 - s0) / denom
        } else {
            tau as f32
        }
    } else {
        tau as f32
    };

    if refined_tau <= 0.0 {
        return None;
    }
    let f0 = sample_rate as f32 / refined_tau;
    if f0 >= min_f0 && f0 <= max_f0 {
        Some(f0)
    } else {
        None
    }
}

pub fn analyze_pitch(samples: &[f32], sample_rate: u32) -> PitchReport {
    let frame_len = ((sample_rate as usize) * 40 / 1000).max(512); // 40ms window
    let hop = ((sample_rate as usize) * 10 / 1000).max(160); // 10ms hop
    if samples.len() < frame_len {
        return PitchReport {
            total_frames: 0,
            voiced_frames: 0,
            voiced_ratio: 0.0,
            median_f0_hz: 0.0,
            mean_f0_hz: 0.0,
            p10_f0_hz: 0.0,
            p90_f0_hz: 0.0,
            octave_jump_rate: 0.0,
        };
    }

    let mut total = 0usize;
    let mut f0s = Vec::new();
    let mut prev_voiced: Option<f32> = None;
    let mut consecutive_pairs = 0usize;
    let mut octave_jumps = 0usize;

    let mut pos = 0usize;
    while pos + frame_len <= samples.len() {
        total += 1;
        let frame = &samples[pos..pos + frame_len];
        if let Some(f0) = yin_frame_f0(frame, sample_rate, 60.0, 500.0, 0.15) {
            if let Some(prev) = prev_voiced {
                consecutive_pairs += 1;
                if semitone_shift(prev, f0).abs() > 9.0 {
                    octave_jumps += 1;
                }
            }
            prev_voiced = Some(f0);
            f0s.push(f0);
        } else {
            prev_voiced = None;
        }
        pos += hop;
    }

    let voiced = f0s.len();
    if voiced == 0 {
        return PitchReport {
            total_frames: total,
            voiced_frames: 0,
            voiced_ratio: 0.0,
            median_f0_hz: 0.0,
            mean_f0_hz: 0.0,
            p10_f0_hz: 0.0,
            p90_f0_hz: 0.0,
            octave_jump_rate: 0.0,
        };
    }

    let mean = f0s.iter().sum::<f32>() / voiced as f32;
    f0s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = f0s[voiced / 2];
    let p10 = f0s[(voiced / 10).min(voiced - 1)];
    let p90 = f0s[((voiced * 9) / 10).min(voiced - 1)];

    PitchReport {
        total_frames: total,
        voiced_frames: voiced,
        voiced_ratio: voiced as f32 / total.max(1) as f32,
        median_f0_hz: median,
        mean_f0_hz: mean,
        p10_f0_hz: p10,
        p90_f0_hz: p90,
        octave_jump_rate: if consecutive_pairs > 0 {
            octave_jumps as f32 / consecutive_pairs as f32
        } else {
            0.0
        },
    }
}
