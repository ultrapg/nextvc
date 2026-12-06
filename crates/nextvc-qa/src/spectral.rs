//! Spectral quality metrics (STFT, spectral convergence, log-spectral distance, HNR)
//! and deterministic CPU vs GPU / AVX2 vs Scalar parity comparator.

use serde::{Deserialize, Serialize};
use std::f32::consts::PI;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpectralReport {
    pub hnr_db: f32,
    pub spectral_centroid_hz: f32,
    pub high_freq_energy_ratio: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParityReport {
    pub compared_samples: usize,
    pub snr_db: f32,
    pub max_abs_error: f32,
    pub rms_error: f32,
    pub pearson_correlation: f32,
    pub spectral_convergence: f32,
    pub log_spectral_distance_db: f32,
}

/// In-place radix-2 Cooley-Tukey FFT (length must be power of two).
fn fft_in_place(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = -2.0 * PI / len as f32;
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        let mut i = 0;
        while i < n {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
            i += len;
        }
        len <<= 1;
    }
}

fn stft_magnitudes(samples: &[f32], n_fft: usize, hop: usize) -> Vec<Vec<f32>> {
    if samples.len() < n_fft {
        return Vec::new();
    }
    let window: Vec<f32> = (0..n_fft)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / (n_fft - 1) as f32).cos()))
        .collect();
    let bins = n_fft / 2 + 1;
    let mut frames = Vec::new();
    let mut re = vec![0.0f32; n_fft];
    let mut im = vec![0.0f32; n_fft];

    let mut pos = 0;
    while pos + n_fft <= samples.len() {
        for i in 0..n_fft {
            let s = samples[pos + i];
            re[i] = if s.is_finite() { s * window[i] } else { 0.0 };
            im[i] = 0.0;
        }
        fft_in_place(&mut re, &mut im);
        let mut mag = Vec::with_capacity(bins);
        for k in 0..bins {
            mag.push((re[k] * re[k] + im[k] * im[k]).sqrt());
        }
        frames.push(mag);
        pos += hop;
    }
    frames
}

/// Analyze spectral centroid, high-frequency energy ratio, and autocorrelation HNR (dB).
pub fn analyze_spectral(samples: &[f32], sample_rate: u32) -> SpectralReport {
    let n_fft = 1024usize;
    let hop = 256usize;
    let mags = stft_magnitudes(samples, n_fft, hop);

    let mut centroid_sum = 0.0f64;
    let mut centroid_frames = 0usize;
    let mut high_energy = 0.0f64;
    let mut total_energy = 0.0f64;
    let bin_hz = sample_rate as f64 / n_fft as f64;
    let hf_bin = ((4000.0 / bin_hz) as usize).min(n_fft / 2);

    for frame in &mags {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (k, &m) in frame.iter().enumerate() {
            let e = (m as f64) * (m as f64);
            total_energy += e;
            if k >= hf_bin {
                high_energy += e;
            }
            num += (k as f64 * bin_hz) * (m as f64);
            den += m as f64;
        }
        if den > 1e-6 {
            centroid_sum += num / den;
            centroid_frames += 1;
        }
    }

    let spectral_centroid_hz = if centroid_frames > 0 {
        (centroid_sum / centroid_frames as f64) as f32
    } else {
        0.0
    };
    let high_freq_energy_ratio = if total_energy > 1e-12 {
        (high_energy / total_energy) as f32
    } else {
        0.0
    };

    // Autocorrelation-based Harmonic-to-Noise Ratio (HNR) on voiced 30ms frames
    let frame_len = ((sample_rate as usize) * 30 / 1000).max(256);
    let min_lag = ((sample_rate as usize) / 500).max(2);
    let max_lag = ((sample_rate as usize) / 65).min(frame_len / 2);
    let mut hnr_vals = Vec::new();
    let mut pos = 0;
    while pos + frame_len <= samples.len() {
        let f = &samples[pos..pos + frame_len];
        let r0: f32 = f.iter().map(|&x| x * x).sum();
        if r0 / frame_len as f32 > 1e-4 {
            let mut max_r = 0.0f32;
            for lag in min_lag..=max_lag {
                let mut r = 0.0f32;
                for i in 0..(frame_len - lag) {
                    r += f[i] * f[i + lag];
                }
                if r > max_r {
                    max_r = r;
                }
            }
            let ratio = (max_r / r0).clamp(0.0, 0.9999);
            if ratio > 0.3 {
                hnr_vals.push(10.0 * (ratio / (1.0 - ratio)).log10());
            }
        }
        pos += frame_len / 2;
    }

    let hnr_db = if hnr_vals.is_empty() {
        0.0
    } else {
        hnr_vals.iter().sum::<f32>() / hnr_vals.len() as f32
    };

    SpectralReport {
        hnr_db,
        spectral_centroid_hz,
        high_freq_energy_ratio,
    }
}

/// Compare two signals (e.g. CPU vs GPU output, or AVX2 vs Scalar output).
pub fn compare_parity(reference: &[f32], candidate: &[f32]) -> ParityReport {
    let n = reference.len().min(candidate.len());
    if n == 0 {
        return ParityReport {
            compared_samples: 0,
            snr_db: 0.0,
            max_abs_error: 0.0,
            rms_error: 0.0,
            pearson_correlation: 0.0,
            spectral_convergence: 0.0,
            log_spectral_distance_db: 0.0,
        };
    }

    let mut sig_pow = 0.0f64;
    let mut err_pow = 0.0f64;
    let mut max_err = 0.0f32;
    let mut mean_a = 0.0f64;
    let mut mean_b = 0.0f64;

    for i in 0..n {
        let a = reference[i] as f64;
        let b = candidate[i] as f64;
        let diff = (a - b).abs();
        if diff as f32 > max_err {
            max_err = diff as f32;
        }
        sig_pow += a * a;
        err_pow += diff * diff;
        mean_a += a;
        mean_b += b;
    }
    mean_a /= n as f64;
    mean_b /= n as f64;

    let mut cov = 0.0f64;
    let mut var_a = 0.0f64;
    let mut var_b = 0.0f64;
    for i in 0..n {
        let da = reference[i] as f64 - mean_a;
        let db = candidate[i] as f64 - mean_b;
        cov += da * db;
        var_a += da * da;
        var_b += db * db;
    }

    let pearson = if var_a > 1e-18 && var_b > 1e-18 {
        (cov / (var_a * var_b).sqrt()) as f32
    } else if err_pow < 1e-18 {
        1.0
    } else {
        0.0
    };

    let snr_db = if err_pow < 1e-18 {
        120.0
    } else if sig_pow < 1e-18 {
        0.0
    } else {
        (10.0 * (sig_pow / err_pow).log10()) as f32
    };
    let rms_error = (err_pow / n as f64).sqrt() as f32;

    // Spectral convergence & log-spectral distance
    let ref_stft = stft_magnitudes(&reference[..n], 1024, 256);
    let cand_stft = stft_magnitudes(&candidate[..n], 1024, 256);
    let nf = ref_stft.len().min(cand_stft.len());
    let mut num_sc = 0.0f64;
    let mut den_sc = 0.0f64;
    let mut lsd_sum = 0.0f64;

    for f in 0..nf {
        let mut frame_lsd = 0.0f64;
        let bins = ref_stft[f].len();
        for k in 0..bins {
            let r = ref_stft[f][k] as f64;
            let c = cand_stft[f][k] as f64;
            let d = r - c;
            num_sc += d * d;
            den_sc += r * r;
            let lr = 20.0 * (r + 1e-7).log10();
            let lc = 20.0 * (c + 1e-7).log10();
            frame_lsd += (lr - lc) * (lr - lc);
        }
        lsd_sum += (frame_lsd / bins.max(1) as f64).sqrt();
    }

    let spectral_convergence = if den_sc > 1e-12 {
        (num_sc.sqrt() / den_sc.sqrt()) as f32
    } else {
        0.0
    };
    let log_spectral_distance_db = if nf > 0 {
        (lsd_sum / nf as f64) as f32
    } else {
        0.0
    };

    ParityReport {
        compared_samples: n,
        snr_db,
        max_abs_error: max_err,
        rms_error,
        pearson_correlation: pearson,
        spectral_convergence,
        log_spectral_distance_db,
    }
}
