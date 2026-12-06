//! Waveform health metrics: Peak/RMS dBFS, crest factor, DC offset, clipping, NaN/Inf, silence floor.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaveformHealth {
    pub num_samples: usize,
    pub sample_rate: u32,
    pub duration_secs: f64,
    pub peak_linear: f32,
    pub peak_dbfs: f32,
    pub rms_linear: f32,
    pub rms_dbfs: f32,
    pub crest_factor_db: f32,
    pub dc_offset: f32,
    pub clipped_samples: usize,
    pub nan_or_inf_count: usize,
    pub silence_floor_dbfs: f32,
    pub active_speech_ratio: f32,
}

pub fn linear_to_dbfs(v: f32) -> f32 {
    if v <= 1e-10 {
        -120.0
    } else {
        20.0 * v.log10()
    }
}

pub fn analyze_health(samples: &[f32], sample_rate: u32) -> WaveformHealth {
    let n = samples.len();
    if n == 0 {
        return WaveformHealth {
            num_samples: 0,
            sample_rate,
            duration_secs: 0.0,
            peak_linear: 0.0,
            peak_dbfs: -120.0,
            rms_linear: 0.0,
            rms_dbfs: -120.0,
            crest_factor_db: 0.0,
            dc_offset: 0.0,
            clipped_samples: 0,
            nan_or_inf_count: 0,
            silence_floor_dbfs: -120.0,
            active_speech_ratio: 0.0,
        };
    }

    let mut peak = 0.0f32;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut clipped = 0usize;
    let mut non_finite = 0usize;

    for &s in samples {
        if !s.is_finite() {
            non_finite += 1;
            continue;
        }
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        if a >= 0.9999 {
            clipped += 1;
        }
        sum += s as f64;
        sum_sq += (s as f64) * (s as f64);
    }

    let valid = (n - non_finite).max(1) as f64;
    let dc_offset = (sum / valid) as f32;
    let rms = (sum_sq / valid).sqrt() as f32;
    let peak_dbfs = linear_to_dbfs(peak);
    let rms_dbfs = linear_to_dbfs(rms);
    let crest_factor_db = if rms > 1e-10 { peak_dbfs - rms_dbfs } else { 0.0 };

    // Short-time 20ms frame RMS for silence floor & active speech ratio
    let frame_len = ((sample_rate as usize) / 50).max(16);
    let mut frame_db = Vec::new();
    let mut active_frames = 0usize;
    for chunk in samples.chunks(frame_len) {
        let mut f_sq = 0.0f64;
        let mut cnt = 0usize;
        for &s in chunk {
            if s.is_finite() {
                f_sq += (s as f64) * (s as f64);
                cnt += 1;
            }
        }
        let f_rms = if cnt > 0 { (f_sq / cnt as f64).sqrt() as f32 } else { 0.0 };
        let db = linear_to_dbfs(f_rms);
        if db > -40.0 {
            active_frames += 1;
        }
        frame_db.push(db);
    }

    frame_db.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let silence_floor_dbfs = if frame_db.is_empty() {
        -120.0
    } else {
        let p10_idx = (frame_db.len() / 10).min(frame_db.len() - 1);
        frame_db[p10_idx]
    };
    let active_speech_ratio = if frame_db.is_empty() {
        0.0
    } else {
        active_frames as f32 / frame_db.len() as f32
    };

    WaveformHealth {
        num_samples: n,
        sample_rate,
        duration_secs: if sample_rate > 0 { n as f64 / sample_rate as f64 } else { 0.0 },
        peak_linear: peak,
        peak_dbfs,
        rms_linear: rms,
        rms_dbfs,
        crest_factor_db,
        dc_offset,
        clipped_samples: clipped,
        nan_or_inf_count: non_finite,
        silence_floor_dbfs,
        active_speech_ratio,
    }
}
