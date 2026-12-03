use std::f32::consts::PI;

use crate::dsp::{InputVoice, TargetVoice, VoiceParams};

#[derive(Debug, Clone, Copy)]
pub struct InferenceSnapshot {
    pub is_voiced: bool,
    pub fry_active: bool,
    pub voicing_score: f32,
    pub speaker_base_f0: f32,
    pub effective_pitch_ratio: f32,
    pub h1_h2_db: f32,
    pub h1_gain_db: f32,
    pub h2_gain_db: f32,
    pub pharynx_freq_hz: f32,
    pub pharynx_gain_db: f32,
    pub oral_freq_hz: f32,
    pub oral_gain_db: f32,
    pub f1_hz: f32,
    pub f2_hz: f32,
    pub f3_hz: f32,
    pub band_gains_db: [f32; 4],
}

impl Default for InferenceSnapshot {
    fn default() -> Self {
        Self {
            is_voiced: false,
            fry_active: false,
            voicing_score: 0.0,
            speaker_base_f0: 118.0,
            effective_pitch_ratio: 1.0,
            h1_h2_db: 0.0,
            h1_gain_db: 0.0,
            h2_gain_db: 0.0,
            pharynx_freq_hz: 1150.0,
            pharynx_gain_db: 0.0,
            oral_freq_hz: 2400.0,
            oral_gain_db: 0.0,
            f1_hz: 500.0,
            f2_hz: 1450.0,
            f3_hz: 2550.0,
            band_gains_db: [0.0; 4],
        }
    }
}

/// Hann-windowed single-bin Goertzel magnitude detector.
pub fn goertzel_magnitude(samples: &[f32], sample_rate: f32, target_hz: f32) -> f32 {
    let n = samples.len();
    if n < 8 || target_hz <= 0.0 || target_hz >= sample_rate * 0.5 {
        return 0.0;
    }
    let omega = 2.0 * PI * target_hz / sample_rate;
    let coeff = 2.0 * omega.cos();
    let denom = (n - 1).max(1) as f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    for (i, &x) in samples.iter().enumerate() {
        let win = 0.5 * (1.0 - (2.0 * PI * i as f32 / denom).cos());
        let s0 = x * win + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    let mag_sq = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0);
    mag_sq.sqrt() / (n as f32 * 0.5)
}

/// 3x-decimated pre-emphasized Levinson-Durbin LPC vocal-tract envelope estimator.
/// Returns `a[0..=order]` with `a[0] = 1.0`.
pub fn levinson_durbin_lpc(samples: &[f32], order: usize) -> Vec<f32> {
    if order == 0 {
        return vec![1.0];
    }
    let dec_len = samples.len() / 3;
    if dec_len <= order + 4 {
        let mut fallback = vec![0.0; order + 1];
        fallback[0] = 1.0;
        return fallback;
    }

    let mut pre = Vec::with_capacity(dec_len);
    let mut prev = 0.0f32;
    let denom = (dec_len - 1).max(1) as f32;
    for (i, chunk) in samples.chunks_exact(3).enumerate() {
        let x = (chunk[0] + chunk[1] + chunk[2]) * (1.0 / 3.0);
        let y = x - 0.95 * prev;
        prev = x;
        let win = 0.5 * (1.0 - (2.0 * PI * i as f32 / denom).cos());
        pre.push(y * win);
    }

    let mut r = vec![0.0f32; order + 1];
    for lag in 0..=order {
        let mut sum = 0.0f32;
        for i in 0..(dec_len - lag) {
            sum += pre[i] * pre[i + lag];
        }
        r[lag] = sum;
    }
    r[0] = r[0] * 1.0001 + 1e-12;

    let mut a = vec![0.0f32; order + 1];
    let mut a_prev = vec![0.0f32; order + 1];
    a[0] = 1.0;
    a_prev[0] = 1.0;
    let mut err = r[0];

    for i in 1..=order {
        let mut acc = r[i];
        for j in 1..i {
            acc += a_prev[j] * r[i - j];
        }
        let k = (-acc / err.max(1e-12)).clamp(-0.99, 0.99);
        a[i] = k;
        for j in 1..i {
            a[j] = a_prev[j] + k * a_prev[i - j];
        }
        err *= 1.0 - k * k;
        if err <= 1e-12 {
            break;
        }
        a_prev.copy_from_slice(&a);
    }

    a
}

#[inline]
fn eval_lpc_db(lpc_a: &[f32], dec_sr: f32, freq: f32) -> f32 {
    let w = 2.0 * PI * freq / dec_sr;
    let mut re = 0.0f32;
    let mut im = 0.0f32;
    for (k, &ak) in lpc_a.iter().enumerate() {
        let kw = k as f32 * w;
        re += ak * kw.cos();
        im -= ak * kw.sin();
    }
    let denom_sq = (re * re + im * im).max(1e-10);
    -10.0 * denom_sq.log10()
}

/// Evaluates average LPC spectral magnitude `1 / |A(e^{jw})|^2` in dB across `[f_low, f_high]`.
pub fn lpc_band_energy_db(
    lpc_a: &[f32],
    dec_sr: f32,
    f_low: f32,
    f_high: f32,
    steps: usize,
) -> f32 {
    if lpc_a.is_empty() || steps == 0 || f_high <= f_low || dec_sr <= 0.0 {
        return 0.0;
    }
    let log_lo = f_low.max(20.0).ln();
    let log_hi = f_high.min(dec_sr * 0.48).ln();
    if log_hi <= log_lo {
        return 0.0;
    }

    let mut total_db = 0.0f32;
    for s in 0..steps {
        let frac = if steps > 1 {
            s as f32 / (steps - 1) as f32
        } else {
            0.5
        };
        let freq = (log_lo + frac * (log_hi - log_lo)).exp();
        total_db += eval_lpc_db(lpc_a, dec_sr, freq);
    }
    total_db / steps as f32
}

/// Extracts dominant vocal-tract formants `(F1, F2, F3)` in Hz from a 14th-order LPC envelope.
pub fn extract_lpc_formants(lpc_a: &[f32], dec_sr: f32) -> (f32, f32, f32) {
    if lpc_a.len() < 4 || dec_sr <= 0.0 {
        return (500.0, 1450.0, 2550.0);
    }
    const N_GRID: usize = 64;
    let log_lo = 220.0f32.ln();
    let log_hi = 4200.0f32.min(dec_sr * 0.48).ln();
    if log_hi <= log_lo {
        return (500.0, 1450.0, 2550.0);
    }

    let mut freqs = [0.0f32; N_GRID];
    let mut mags = [0.0f32; N_GRID];
    for i in 0..N_GRID {
        let frac = i as f32 / (N_GRID - 1) as f32;
        let f = (log_lo + frac * (log_hi - log_lo)).exp();
        freqs[i] = f;
        mags[i] = eval_lpc_db(lpc_a, dec_sr, f);
    }

    let pick_band_peak = |lo_hz: f32, hi_hz: f32, fallback: f32| -> f32 {
        let mut best_peak_f = None;
        let mut best_peak_db = f32::NEG_INFINITY;
        let mut max_f = fallback;
        let mut max_db = f32::NEG_INFINITY;

        for i in 0..N_GRID {
            let f = freqs[i];
            if f < lo_hz || f > hi_hz {
                continue;
            }
            if mags[i] > max_db {
                max_db = mags[i];
                max_f = f;
            }
            if i > 0 && i + 1 < N_GRID && mags[i] > mags[i - 1] && mags[i] >= mags[i + 1] {
                if mags[i] > best_peak_db {
                    best_peak_db = mags[i];
                    best_peak_f = Some(f);
                }
            }
        }
        best_peak_f.unwrap_or(max_f)
    };

    let f1 = pick_band_peak(250.0, 950.0, 500.0);
    let f2_lo = (f1 + 250.0).max(900.0);
    let f2 = pick_band_peak(f2_lo, 2500.0, 1450.0);
    let f3_lo = (f2 + 350.0).max(2100.0);
    let f3 = pick_band_peak(f3_lo, 3800.0, 2550.0);
    (f1, f2, f3)
}

/// Lightweight adaptive acoustic inference engine.
pub struct AcousticInference {
    sample_rate: f32,
    is_voiced: bool,
    voiced_hold_frames: u32,
    speaker_f0_ema: f32,
    smooth_pitch_ratio: f32,
    smooth_h1_h2_db: f32,
    smooth_pharynx_gain: f32,
    smooth_oral_gain: f32,
    smooth_f1: f32,
    smooth_f2: f32,
    smooth_f3: f32,
    smooth_band_gains: [f32; 4],
    last_input_voice: InputVoice,
}

impl AcousticInference {
    pub fn new(sample_rate: f32, input_voice: InputVoice) -> Self {
        Self {
            sample_rate,
            is_voiced: false,
            voiced_hold_frames: 0,
            speaker_f0_ema: default_base_f0(input_voice),
            smooth_pitch_ratio: 1.0,
            smooth_h1_h2_db: 0.0,
            smooth_pharynx_gain: 0.0,
            smooth_oral_gain: 0.0,
            smooth_f1: 500.0,
            smooth_f2: 1450.0,
            smooth_f3: 2550.0,
            smooth_band_gains: [0.0; 4],
            last_input_voice: input_voice,
        }
    }

    pub fn reset(&mut self, input_voice: InputVoice) {
        self.is_voiced = false;
        self.voiced_hold_frames = 0;
        self.speaker_f0_ema = default_base_f0(input_voice);
        self.smooth_pitch_ratio = 1.0;
        self.smooth_h1_h2_db = 0.0;
        self.smooth_pharynx_gain = 0.0;
        self.smooth_oral_gain = 0.0;
        self.smooth_f1 = 500.0;
        self.smooth_f2 = 1450.0;
        self.smooth_f3 = 2550.0;
        self.smooth_band_gains = [0.0; 4];
        self.last_input_voice = input_voice;
    }

    pub fn recalibrate_base_f0(&mut self, input_voice: InputVoice) {
        self.speaker_f0_ema = default_base_f0(input_voice);
        self.last_input_voice = input_voice;
    }

    pub fn infer_frame(
        &mut self,
        in_win: &[f32],
        lp_win: &[f32],
        yin_res: Option<(f32, f32)>,
        vad_prob: Option<f32>,
        params: &VoiceParams,
    ) -> InferenceSnapshot {
        if params.input_voice != self.last_input_voice {
            self.speaker_f0_ema = default_base_f0(params.input_voice);
            self.last_input_voice = params.input_voice;
        }

        let n = in_win.len().max(1);
        let in_energy: f32 = in_win.iter().map(|s| s * s).sum();
        let lp_energy: f32 = lp_win.iter().map(|s| s * s).sum();
        let rms = (in_energy / n as f32).sqrt();
        let lf_ratio = (lp_energy / (in_energy + 1e-12)).clamp(0.0, 1.0);

        let mut crossings = 0usize;
        for w in in_win.windows(2) {
            if (w[0] >= 0.0 && w[1] < 0.0) || (w[0] < 0.0 && w[1] >= 0.0) {
                crossings += 1;
            }
        }
        let zcr = crossings as f32 / n as f32;

        let (detected_f0, yin_aper, yin_voiced_score) = match yin_res {
            Some((period, aper)) if period > 0.0 => {
                let f0 = self.sample_rate / period;
                let s = ((params.voicing_threshold.clamp(0.20, 0.65) - aper) / 0.30)
                    .clamp(0.0, 1.0);
                (f0, aper, s)
            }
            _ => (0.0, 1.0, 0.0),
        };

        let lf_score = ((lf_ratio - 0.15) / 0.55).clamp(0.0, 1.0);
        let zcr_score = (1.0 - (zcr - 0.04) / 0.14).clamp(0.0, 1.0);
        let mut voicing_score =
            (0.55 * yin_voiced_score + 0.30 * lf_score + 0.15 * zcr_score).clamp(0.0, 1.0);

        if let Some(vad) = vad_prob {
            if vad < 0.15 && rms < 0.01 {
                voicing_score *= 0.45;
            }
        }

        if self.is_voiced {
            if voicing_score < 0.32 || rms < 0.0008 {
                self.is_voiced = false;
            }
        } else if voicing_score > 0.46 && rms >= 0.0012 {
            self.is_voiced = true;
        }

        if self.is_voiced {
            self.voiced_hold_frames = 12;
        } else if self.voiced_hold_frames > 0 {
            self.voiced_hold_frames -= 1;
        }

        let (min_f0, max_f0) = params.input_voice.f0_bounds();
        if self.is_voiced
            && voicing_score > 0.65
            && detected_f0 >= min_f0
            && detected_f0 <= max_f0
        {
            self.speaker_f0_ema = self.speaker_f0_ema * 0.96 + detected_f0 * 0.04;
        }

        // Vocal-Fry / Creak Recovery: bridge low-frequency creak at phrase endings
        let fry_strength = params.fry_recovery.clamp(0.0, 1.0);
        let fry_candidate = fry_strength > 0.05
            && self.voiced_hold_frames > 0
            && rms >= 0.002
            && lf_ratio > 0.30
            && zcr < 0.09
            && ((!self.is_voiced && (0.25..=0.62).contains(&yin_aper))
                || (detected_f0 > 0.0 && detected_f0 < 0.65 * self.speaker_f0_ema));

        let bridged_voiced = self.is_voiced || fry_candidate;
        let eff_in_f0 = if fry_candidate {
            let safe_base = (0.85 * self.speaker_f0_ema).max(65.0);
            if detected_f0 > 0.0 {
                detected_f0 * (1.0 - fry_strength) + safe_base * fry_strength
            } else {
                safe_base
            }
        } else {
            detected_f0
        };

        let static_ratio = 2.0_f32.powf(params.pitch_semitones.clamp(-12.0, 12.0) / 12.0);
        let realism = params.realism.clamp(0.0, 1.0);
        let gender = params.gender_intensity.clamp(0.0, 1.5);

        let target_ratio = if realism > 0.005
            && bridged_voiced
            && eff_in_f0 > 0.0
            && matches!(params.target_voice, TargetVoice::Female | TargetVoice::Male)
        {
            let preset = VoiceParams::from_config(params.input_voice, params.target_voice);
            let offset_st = params.pitch_semitones - preset.pitch_semitones;
            let rel_st = (12.0 * (eff_in_f0 / self.speaker_f0_ema.max(40.0)).log2())
                .clamp(-10.0, 10.0);
            let inton = params.intonation.clamp(0.50, 1.50);
            let center_hz = params.target_center_hz.clamp(80.0, 280.0);
            let center = center_hz * 2.0_f32.powf(offset_st / 12.0);
            let raw_out = center * 2.0_f32.powf((rel_st * inton) / 12.0);

            let desired_out_f0 = match params.target_voice {
                TargetVoice::Female => soft_clamp_f0(raw_out, 162.0, 320.0),
                TargetVoice::Male => soft_clamp_f0(raw_out, 78.0, 175.0),
                TargetVoice::Natural => eff_in_f0,
            };

            let adaptive_ratio = (desired_out_f0 / eff_in_f0).clamp(0.45, 2.35);
            static_ratio * (1.0 - realism) + adaptive_ratio * realism
        } else {
            static_ratio
        };

        self.smooth_pitch_ratio = self.smooth_pitch_ratio * 0.84 + target_ratio * 0.16;

        // Goertzel H1 - H2 glottal open-quotient inference (only active when Adaptive Realism is on)
        let mut h1_gain_db = 0.0f32;
        let mut h2_gain_db = 0.0f32;
        if bridged_voiced && eff_in_f0 >= 55.0 && eff_in_f0 <= 440.0 {
            let h1 = goertzel_magnitude(in_win, self.sample_rate, eff_in_f0);
            let h2 = goertzel_magnitude(in_win, self.sample_rate, eff_in_f0 * 2.0);
            let inst_h1_h2 = 20.0 * ((h1 + 1e-6) / (h2 + 1e-6)).log10();
            self.smooth_h1_h2_db =
                self.smooth_h1_h2_db * 0.85 + inst_h1_h2.clamp(-18.0, 24.0) * 0.15;

            if realism > 0.005 {
                let gap = (params.glottal_softness.clamp(-6.0, 10.0) - self.smooth_h1_h2_db)
                    .clamp(-10.0, 10.0);
                h1_gain_db = (gap * 0.32 * realism).clamp(-3.0, 3.5);
                h2_gain_db = (-gap * 0.30 * realism).clamp(-3.5, 3.0);
            }
        }

        // 14th-order Levinson-Durbin LPC vocal-tract envelope, formants F1-F3 & 4-band contour
        let (pharynx_freq_hz, oral_freq_hz) = match params.target_voice {
            TargetVoice::Male => (520.0, 2700.0),
            _ => (1150.0, 2400.0),
        };

        let mut target_pharynx_gain = 0.0f32;
        let mut target_oral_gain = 0.0f32;
        let mut target_bands = [0.0f32; 4];
        let vt_strength = params.vocal_tract_strength.clamp(0.0, 1.5);

        if vt_strength > 0.01 && gender > 0.01 {
            match params.target_voice {
                TargetVoice::Female => {
                    let ltass_f = [0.0f32, -1.6, 1.4, 0.8];
                    for i in 0..4 {
                        target_bands[i] = (ltass_f[i] * gender * vt_strength).clamp(-2.8, 2.8);
                    }
                }
                TargetVoice::Male => {
                    let ltass_m = [1.8f32, 0.4, -1.2, -1.5];
                    for i in 0..4 {
                        target_bands[i] = (ltass_m[i] * gender * vt_strength).clamp(-2.8, 2.8);
                    }
                }
                TargetVoice::Natural => {}
            }
        }

        if bridged_voiced && rms >= 0.002 {
            let lpc_a = levinson_durbin_lpc(in_win, 14);
            let dec_sr = self.sample_rate / 3.0;
            let (f1, f2, f3) = extract_lpc_formants(&lpc_a, dec_sr);
            self.smooth_f1 = self.smooth_f1 * 0.80 + f1 * 0.20;
            self.smooth_f2 = self.smooth_f2 * 0.80 + f2 * 0.20;
            self.smooth_f3 = self.smooth_f3 * 0.80 + f3 * 0.20;

            if realism > 0.005 && vt_strength > 0.01 {
                let b0 = lpc_band_energy_db(&lpc_a, dec_sr, 220.0, 650.0, 10);
                let b1 = lpc_band_energy_db(&lpc_a, dec_sr, 650.0, 1500.0, 10);
                let b2 = lpc_band_energy_db(&lpc_a, dec_sr, 1500.0, 2800.0, 10);
                let b3 = lpc_band_energy_db(&lpc_a, dec_sr, 2800.0, 4800.0, 10);
                let mean_e = (b0 + b1 + b2 + b3) * 0.25;
                let rel = [b0 - mean_e, b1 - mean_e, b2 - mean_e, b3 - mean_e];

                let e_low = (b0 + b1) * 0.5;
                let e_mid = b1;
                let e_upper = b2;

                match params.target_voice {
                    TargetVoice::Female => {
                        let mid_excess = (e_mid - e_upper).clamp(-6.0, 14.0);
                        target_pharynx_gain = ((-(1.5 + 0.18 * mid_excess.max(0.0)))
                            .clamp(-4.0, -1.5)
                            * realism
                            * vt_strength)
                            .clamp(-5.5, 5.5);
                        let dark_gap = (((e_low + e_mid) * 0.5) - e_upper).clamp(0.0, 14.0);
                        target_oral_gain = ((1.2 + 0.16 * dark_gap).clamp(1.2, 3.5)
                            * realism
                            * vt_strength)
                            .clamp(-5.5, 5.5);

                        let ltass_f = [1.0f32, -1.5, 2.0, 1.5];
                        for i in 0..4 {
                            target_bands[i] = (target_bands[i] * (1.0 - realism)
                                + ((ltass_f[i] - rel[i] * 0.18) * vt_strength) * realism)
                                .clamp(-3.5, 3.5);
                        }
                    }
                    TargetVoice::Male => {
                        let thin_gap = (e_upper - e_low).clamp(-4.0, 12.0);
                        target_pharynx_gain = ((1.2 + 0.20 * thin_gap.max(0.0)).clamp(1.2, 3.5)
                            * realism
                            * vt_strength)
                            .clamp(-5.5, 5.5);
                        let bright_excess = (e_upper - e_mid).clamp(-4.0, 12.0);
                        target_oral_gain = ((-(1.0 + 0.18 * bright_excess.max(0.0)))
                            .clamp(-3.0, -1.0)
                            * realism
                            * vt_strength)
                            .clamp(-5.5, 5.5);

                        let ltass_m = [2.5f32, 0.5, -1.5, -2.0];
                        for i in 0..4 {
                            target_bands[i] = (target_bands[i] * (1.0 - realism)
                                + ((ltass_m[i] - rel[i] * 0.18) * vt_strength) * realism)
                                .clamp(-3.5, 3.5);
                        }
                    }
                    TargetVoice::Natural => {}
                }
            }
        }

        self.smooth_pharynx_gain = self.smooth_pharynx_gain * 0.85 + target_pharynx_gain * 0.15;
        self.smooth_oral_gain = self.smooth_oral_gain * 0.85 + target_oral_gain * 0.15;
        for i in 0..4 {
            self.smooth_band_gains[i] =
                self.smooth_band_gains[i] * 0.90 + target_bands[i] * 0.10;
        }

        InferenceSnapshot {
            is_voiced: bridged_voiced,
            fry_active: fry_candidate,
            voicing_score,
            speaker_base_f0: self.speaker_f0_ema,
            effective_pitch_ratio: self.smooth_pitch_ratio,
            h1_h2_db: self.smooth_h1_h2_db,
            h1_gain_db,
            h2_gain_db,
            pharynx_freq_hz,
            pharynx_gain_db: self.smooth_pharynx_gain,
            oral_freq_hz,
            oral_gain_db: self.smooth_oral_gain,
            f1_hz: self.smooth_f1,
            f2_hz: self.smooth_f2,
            f3_hz: self.smooth_f3,
            band_gains_db: self.smooth_band_gains,
        }
    }
}

fn default_base_f0(input_voice: InputVoice) -> f32 {
    match input_voice {
        InputVoice::Male => 118.0,
        InputVoice::Female => 210.0,
        InputVoice::Auto => 155.0,
    }
}

fn soft_clamp_f0(f0: f32, floor_hz: f32, ceil_hz: f32) -> f32 {
    if f0 < floor_hz {
        floor_hz - 12.0 * ((floor_hz - f0) / 12.0).tanh()
    } else if f0 > ceil_hz {
        ceil_hz + 20.0 * ((f0 - ceil_hz) / 20.0).tanh()
    } else {
        f0
    }
}
