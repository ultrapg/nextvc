//! Discontinuity and hop-boundary click detector.
//! Catches streaming state bugs, phase jumps, and crossfade glitches at hop boundaries.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClickReport {
    pub hop_size: usize,
    pub max_first_diff: f32,
    pub max_second_diff: f32,
    pub total_click_spikes: usize,
    pub boundary_click_spikes: usize,
    /// Ratio of mean |d2| on hop boundaries vs interior samples.
    /// Values > 2.5 indicate periodic frame-boundary discontinuities.
    pub hop_boundary_ratio: f32,
    /// Worst spike locations (sample indices), up to 10.
    pub worst_spike_indices: Vec<usize>,
}

pub fn detect_clicks(samples: &[f32], hop_size: usize) -> ClickReport {
    let n = samples.len();
    if n < 4 || hop_size == 0 {
        return ClickReport {
            hop_size,
            max_first_diff: 0.0,
            max_second_diff: 0.0,
            total_click_spikes: 0,
            boundary_click_spikes: 0,
            hop_boundary_ratio: 1.0,
            worst_spike_indices: Vec::new(),
        };
    }

    let mut d1_max = 0.0f32;
    let mut d2_max = 0.0f32;
    let mut d2 = vec![0.0f32; n];

    for i in 1..n {
        if samples[i].is_finite() && samples[i - 1].is_finite() {
            let v1 = (samples[i] - samples[i - 1]).abs();
            if v1 > d1_max {
                d1_max = v1;
            }
        }
    }

    for i in 1..(n - 1) {
        if samples[i - 1].is_finite() && samples[i].is_finite() && samples[i + 1].is_finite() {
            let v2 = (samples[i + 1] - 2.0 * samples[i] + samples[i - 1]).abs();
            d2[i] = v2;
            if v2 > d2_max {
                d2_max = v2;
            }
        }
    }

    // Compute local RMS of d2 in 128-sample windows and compare boundary vs interior
    let mut boundary_sum = 0.0f64;
    let mut boundary_cnt = 0usize;
    let mut interior_sum = 0.0f64;
    let mut interior_cnt = 0usize;

    for i in 1..(n - 1) {
        let rem = i % hop_size;
        let is_boundary = rem == 0 || rem == hop_size - 1 || rem == 1;
        if is_boundary {
            boundary_sum += d2[i] as f64;
            boundary_cnt += 1;
        } else {
            interior_sum += d2[i] as f64;
            interior_cnt += 1;
        }
    }

    let boundary_mean = if boundary_cnt > 0 { boundary_sum / boundary_cnt as f64 } else { 0.0 };
    let interior_mean = if interior_cnt > 0 { interior_sum / interior_cnt as f64 } else { 0.0 };
    let hop_boundary_ratio = if interior_mean > 1e-9 {
        (boundary_mean / interior_mean) as f32
    } else if boundary_mean > 1e-9 {
        10.0
    } else {
        1.0
    };

    // Detect localized clicks: d2[i] > max(0.08, 8.0 * local_mean)
    let win = 64usize;
    let mut spikes: Vec<(usize, f32)> = Vec::new();
    let mut boundary_spikes = 0usize;

    for i in win..(n - win) {
        // Compute surrounding mean excluding immediate +-2 samples around i
        let mut s = 0.0f32;
        let mut c = 0usize;
        for j in (i - win)..(i - 2) {
            s += d2[j];
            c += 1;
        }
        for j in (i + 3)..=(i + win) {
            s += d2[j];
            c += 1;
        }
        let local_mean = if c > 0 { s / c as f32 } else { 0.0 };
        let thresh = (local_mean * 8.0).max(0.08);
        if d2[i] > thresh {
            // Only count local peak within +-4 samples to avoid double-counting one click
            let is_local_peak = (i.saturating_sub(4)..=(i + 4).min(n - 1))
                .all(|k| d2[i] >= d2[k]);
            if is_local_peak {
                spikes.push((i, d2[i]));
                let rem = i % hop_size;
                if rem <= 2 || rem >= hop_size.saturating_sub(2) {
                    boundary_spikes += 1;
                }
            }
        }
    }

    spikes.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let worst_spike_indices = spikes.iter().take(10).map(|(idx, _)| *idx).collect();

    ClickReport {
        hop_size,
        max_first_diff: d1_max,
        max_second_diff: d2_max,
        total_click_spikes: spikes.len(),
        boundary_click_spikes: boundary_spikes,
        hop_boundary_ratio,
        worst_spike_indices,
    }
}
