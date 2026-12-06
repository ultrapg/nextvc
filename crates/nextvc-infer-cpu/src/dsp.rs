//! Reusable Beatrice v2 DSP modules shared by both CPU and GPU backends:
//! - [`PitchFeatureExtractor`]: 16 kHz `hop=160` -> `instfreq[192]`, `corr_diff[256]`, `energy`
//! - [`sample_pitch`]: 448-bin pitch probability decoding & semitone pitch shifting
//! - [`BeatriceSynthesizer`]: 24 kHz pitch-synchronous IR OLA + noise OLA + 768-pt FFT post-filter
//!
//! All scratch buffers and FFT plans are pre-allocated at construction time:
//! zero heap allocations occur during per-hop processing.

use std::f32::consts::{PI, TAU};
use std::sync::Arc;

use nextvc_core::ConversionParams;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::kernels::{corr_diff_560, softmax_inplace, SimdMode};
use crate::model::{IN_HOP_LENGTH, OUT_HOP_LENGTH, OUT_SAMPLE_RATE, PITCH_BINS, PITCH_BINS_PER_OCTAVE};

/// Decoded pitch result from [`sample_pitch`].
#[derive(Debug, Clone, Copy)]
pub struct SampledPitch {
    /// Quantized pitch bin in `1..=447` after applying `pitch_shift_semitones`.
    pub quantized_pitch: usize,
    /// Fundamental frequency in Hz (`55.0 * 2^(quantized_pitch / 96)`).
    pub f0_hz: f32,
    /// Unvoiced frame probability (`softmax(logits)[0]`; identically `0.0` in Beatrice `104_3`,
    /// preserved verbatim for `WaveformGenerator` `pfeat[1]` parity).
    pub unvoiced_proba: f32,
    /// Relative probability of half-pitch octave error.
    pub half_pitch_proba: f32,
    /// Relative probability of double-pitch octave error.
    pub double_pitch_proba: f32,
    /// 4-bin probability mass of the winning pitch band (`0.0..=1.0`).
    /// High (`~0.6–1.0`) on voiced vowels, low (`~0.03–0.35`) on unvoiced consonants/whispers.
    pub voiced_confidence: f32,
}

/// Decodes `PitchEstimator` 448-bin logits into raw (unshifted) quantized pitch, F0,
/// and 3 voicing/octave confidence features.
pub fn decode_raw_pitch(logits: &[f32; PITCH_BINS]) -> SampledPitch {
    const BAND_WIDTH: usize = 4;
    const NUM_BANDS: usize = PITCH_BINS - BAND_WIDTH + 1; // 445

    let mut probs = *logits;
    softmax_inplace(&mut probs);
    let unvoiced_proba = probs[0];
    probs[0] = -100.0;

    let mut band = [0.0f32; NUM_BANDS];
    let mut best_band = 1usize;
    let mut best_band_val = f32::NEG_INFINITY;
    for b in 0..NUM_BANDS {
        let s = probs[b] + probs[b + 1] + probs[b + 2] + probs[b + 3];
        band[b] = s;
        if s > best_band_val {
            best_band_val = s;
            best_band = b;
        }
    }

    let half_pitch_proba = if best_band <= PITCH_BINS_PER_OCTAVE {
        0.0
    } else {
        band[best_band - PITCH_BINS_PER_OCTAVE] / (best_band_val + 1e-6)
    };

    let double_pitch_proba = if best_band > NUM_BANDS - 1 - PITCH_BINS_PER_OCTAVE {
        0.0
    } else {
        band[best_band + PITCH_BINS_PER_OCTAVE] / (best_band_val + 1e-6)
    };

    let mut best_bin = best_band.max(1);
    let mut best_bin_p = f32::NEG_INFINITY;
    for bin in best_band..(best_band + BAND_WIDTH) {
        if probs[bin] > best_bin_p {
            best_bin_p = probs[bin];
            best_bin = bin;
        }
    }

    let quantized_pitch = best_bin.clamp(1, PITCH_BINS - 1);
    // Probability-weighted continuous sub-bin centroid inside the winning 4-bin band
    // eliminates 1/8-semitone (12.5-cent) discrete stair-stepping in overlap_add.
    let mut w_sum = 0.0f32;
    let mut b_sum = 0.0f32;
    for bin in best_band.max(1)..(best_band + BAND_WIDTH) {
        let p = probs[bin].max(0.0);
        w_sum += p;
        b_sum += (bin as f32) * p;
    }
    let cont_q = if w_sum > 1e-6 {
        (b_sum / w_sum).clamp(1.0, (PITCH_BINS - 1) as f32)
    } else {
        quantized_pitch as f32
    };
    let f0_hz = 55.0 * 2.0_f32.powf(cont_q / PITCH_BINS_PER_OCTAVE as f32);

    SampledPitch {
        quantized_pitch,
        f0_hz,
        unvoiced_proba,
        half_pitch_proba,
        double_pitch_proba,
        voiced_confidence: best_band_val.clamp(0.0, 1.0),
    }
}

/// Applies a semitone shift to a decoded [`SampledPitch`], preserving sub-bin continuous `f0_hz`.
#[inline]
pub fn shift_sampled_pitch(raw: SampledPitch, pitch_shift_semitones: f32) -> SampledPitch {
    if pitch_shift_semitones == 0.0 {
        return raw;
    }
    let raw_cont_bins =
        ((raw.f0_hz / 55.0).max(1.0).log2() * PITCH_BINS_PER_OCTAVE as f32).clamp(1.0, (PITCH_BINS - 1) as f32);
    let delta_bins = pitch_shift_semitones * (PITCH_BINS_PER_OCTAVE as f32 / 12.0);
    let shifted_cont = (raw_cont_bins + delta_bins).clamp(1.0, (PITCH_BINS - 1) as f32);
    let shifted = (shifted_cont.round() as usize).clamp(1, PITCH_BINS - 1);
    let f0_hz = 55.0 * 2.0_f32.powf(shifted_cont / PITCH_BINS_PER_OCTAVE as f32);
    SampledPitch {
        quantized_pitch: shifted,
        f0_hz,
        ..raw
    }
}

/// Decodes `PitchEstimator` 448-bin logits into a quantized pitch bin, F0 (Hz),
/// and 3 voicing/octave confidence features (`[unvoiced, half_pitch, double_pitch]`).
pub fn sample_pitch(logits: &[f32; PITCH_BINS], pitch_shift_semitones: f32) -> SampledPitch {
    shift_sampled_pitch(decode_raw_pitch(logits), pitch_shift_semitones)
}

/// Online source-pitch tracker and zero-latency causal octave-jump stabilizer
/// for automatic cross-gender pitch adaptation (`auto_pitch = true`).
///
/// Tracks the speaker's voiced speaking pitch in Beatrice pitch-bin units (`8` bins/semitone,
/// anchored at `55 Hz = MIDI 33`) using a fast initial running average (locking on within the
/// first voiced syllable) followed by a slow slew-limited EMA that preserves natural intonation.
/// Also suppresses isolated 1-frame octave glitches when `half_pitch_proba` or `double_pitch_proba`
/// indicates pitch-halving/doubling ambiguity (accepting real leaps sustained for 2+ frames).
///
/// Shared by both `nextvc-infer-cpu` and `nextvc-infer-gpu`.
/// Default voiced F0 micro-jitter smoothing weight (`0.85` current + `0.15` previous)
/// for tiny sustained-vowel micro-jitter (`|diff| <= 2.5` bins = `0.31 st`), preserving
/// natural human vocal micro-prosody.
pub const DEFAULT_F0_SMOOTH_ALPHA: f32 = 0.85;
/// Maximum bin delta (`2.5` bins = `0.31 st`) treated as sustained-vowel micro-jitter
/// (all real pitch glides and natural vibrato pass through untouched).
pub const DEFAULT_F0_SMOOTH_MAX_BINS: f32 = 2.5;

/// Histogram range for running voiced-pitch median (`bins 32..352`, ~69 Hz to ~698 Hz).
pub const PITCH_HIST_MIN_BIN: usize = 32;
pub const PITCH_HIST_LEN: usize = 320;
/// Natural conversational target pitch offset (`-2.0 st`) for high female manifests (`>= 56.0 MIDI`)
/// so Claire (`57.0 -> 55.0 / ~196 Hz`) and Elena (`56.5 -> 54.5 / ~190 Hz`) sit in a grounded adult register.
pub const FEMALE_NATURAL_TARGET_OFFSET_ST: f32 = 2.0;
/// Smooth soft-knee ceiling onset for upward M2F auto-pitch (`MIDI 59.5` = `bin 212.0` ≈ `254 Hz`).
pub const M2F_SOFT_CEILING_BINS: f32 = (59.5 - 33.0) * 8.0; // 212.0
/// Smooth soft-knee compression span (`16.0` bins = `2.0 st`, asymptotic cap `MIDI 61.5 ≈ 285 Hz`).
pub const M2F_SOFT_CEILING_SPAN_BINS: f32 = 16.0;
/// Gentle intonation scaling factor (`0.85x`) around speaker median on upward cross-gender shifts (`> +5 st`).
pub const M2F_INTONATION_SCALE: f32 = 0.85;
/// Minimum 4-bin winning pitch-band probability mass (`best_band_val`) to treat a frame as voiced
/// for octave-jump stabilization and F0 micro-jitter smoothing (since `104_3` `probs[0]` is `0.0`).
pub const VOICED_CONF_STABILIZE_MIN: f32 = 0.45;
/// Minimum 4-bin winning pitch-band probability mass (`best_band_val`) to update the speaker
/// voiced-pitch median histogram (excludes unvoiced consonants, plosives, and whispers).
pub const VOICED_CONF_HIST_MIN: f32 = 0.60;
/// Minimum cosine-windowed log10 frame energy for voiced pitch tracking and stabilization
/// (excludes quiet room-hum pauses while keeping `-46 dBFS` quiet speech active).
pub const VOICED_ENERGY_MIN: f32 = -1.25;

#[derive(Debug, Clone)]
pub struct AutoPitchTracker {
    /// Running voiced-pitch bin histogram over `PITCH_HIST_MIN_BIN..PITCH_HIST_MIN_BIN + PITCH_HIST_LEN`.
    hist: [u16; PITCH_HIST_LEN],
    hist_total: u32,
    src_median_bins: f32,
    pending_seed_q: Option<f32>,
    prev_voiced_q: Option<usize>,
    prev_voiced_cont_bins: Option<f32>,
    pending_jump_frames: u8,
    last_auto_shift_semitones: f32,
    f0_smooth_alpha: f32,
    f0_smooth_max_bins: f32,
}

impl AutoPitchTracker {
    pub fn new() -> Self {
        Self {
            hist: [0; PITCH_HIST_LEN],
            hist_total: 0,
            src_median_bins: 0.0,
            pending_seed_q: None,
            prev_voiced_q: None,
            prev_voiced_cont_bins: None,
            pending_jump_frames: 0,
            last_auto_shift_semitones: 0.0,
            f0_smooth_alpha: DEFAULT_F0_SMOOTH_ALPHA,
            f0_smooth_max_bins: DEFAULT_F0_SMOOTH_MAX_BINS,
        }
    }

    /// Configures sustained-vowel micro-jitter smoothing (`alpha` in `0.2..=1.0`, `max_bins` >= 0.0).
    pub fn set_f0_smoothing(&mut self, alpha: f32, max_bins: f32) {
        self.f0_smooth_alpha = alpha.clamp(0.2, 1.0);
        self.f0_smooth_max_bins = max_bins.max(0.0);
    }

    pub fn reset(&mut self) {
        self.hist.fill(0);
        self.hist_total = 0;
        self.src_median_bins = 0.0;
        self.pending_seed_q = None;
        self.prev_voiced_q = None;
        self.prev_voiced_cont_bins = None;
        self.pending_jump_frames = 0;
        self.last_auto_shift_semitones = 0.0;
    }

    /// Resets only the short-term octave-jump & micro-jitter history (e.g., on silence sleep entry)
    /// while keeping the learned speaker pitch median across brief conversational pauses.
    pub fn reset_short_term_history(&mut self) {
        self.pending_seed_q = None;
        self.prev_voiced_q = None;
        self.prev_voiced_cont_bins = None;
        self.pending_jump_frames = 0;
    }

    /// Converts a Beatrice manifest `average_pitch` (MIDI note, e.g., `57.0` = A3) into
    /// Beatrice quantized pitch bin units (`8.0` bins per semitone above A1 = MIDI 33 = 55 Hz).
    #[inline]
    pub fn midi_to_pitch_bins(average_pitch_midi: f32) -> f32 {
        ((average_pitch_midi - 33.0) * (PITCH_BINS_PER_OCTAVE as f32 / 12.0))
            .clamp(1.0, (PITCH_BINS - 1) as f32)
    }

    /// Computes grounded conversational target pitch in MIDI notes (`-2.0 st` on high female
    /// manifests `>= 56.0 MIDI` so adult female speech sits naturally around `190–200 Hz`).
    #[inline]
    pub fn natural_target_midi(manifest_avg_pitch_midi: f32) -> f32 {
        if manifest_avg_pitch_midi >= 56.0 {
            manifest_avg_pitch_midi - FEMALE_NATURAL_TARGET_OFFSET_ST
        } else {
            manifest_avg_pitch_midi
        }
    }

    /// Computes subtle automatic neural `embed_formant_shift` (in semitones) if explicitly enabled
    /// (disabled by default in `CpuConverter` so Beatrice's trained Cross-Attention stays uncolored).
    #[inline]
    pub fn auto_formant_shift_semitones(auto_pitch_shift_st: f32) -> f32 {
        if auto_pitch_shift_st > 4.0 {
            ((auto_pitch_shift_st - 4.0) * 0.085).clamp(0.0, 0.55)
        } else if auto_pitch_shift_st < -4.0 {
            ((auto_pitch_shift_st + 4.0) * 0.06).clamp(-0.35, 0.0)
        } else {
            0.0
        }
    }

    /// Returns the most recent automatic pitch shift (in semitones, excluding manual offset).
    #[inline]
    pub fn last_auto_shift_semitones(&self) -> f32 {
        self.last_auto_shift_semitones
    }

    /// Recomputes the exact 50th-percentile voiced pitch bin from the bounded histogram.
    #[inline]
    fn recompute_median(&mut self) {
        if self.hist_total == 0 {
            self.src_median_bins = 0.0;
            return;
        }
        let target = self.hist_total.div_ceil(2);
        let mut acc = 0u32;
        for (idx, &cnt) in self.hist.iter().enumerate() {
            acc += cnt as u32;
            if acc >= target {
                self.src_median_bins = (PITCH_HIST_MIN_BIN + idx) as f32;
                return;
            }
        }
    }

    /// Adds one confirmed voiced pitch bin to the histogram with slow aging (`>= 512` frames)
    /// so mid-sentence spikes cannot drift the median while speaker handoffs adapt cleanly.
    #[inline]
    fn push_hist_bin(&mut self, bin: usize) {
        if !(PITCH_HIST_MIN_BIN..PITCH_HIST_MIN_BIN + PITCH_HIST_LEN).contains(&bin) {
            return;
        }
        if self.hist_total >= 512 {
            let mut new_total = 0u32;
            for c in &mut self.hist {
                *c >>= 1;
                new_total += *c as u32;
            }
            self.hist_total = new_total;
        }
        self.hist[bin - PITCH_HIST_MIN_BIN] =
            self.hist[bin - PITCH_HIST_MIN_BIN].saturating_add(1);
        self.hist_total += 1;
        self.recompute_median();
    }

    /// Zero-latency 1-frame causal octave-jump stabilizer + light sustained-vowel F0 micro-jitter smoothing.
    /// Gates on BOTH `voiced_confidence >= VOICED_CONF_STABILIZE_MIN` (`0.45`) and
    /// `energy > VOICED_ENERGY_MIN` (`-1.25`) so unvoiced consonants, whispers, and room-hum pauses
    /// never hold stale vowel pitch or trigger false octave-jump locks.
    pub fn stabilize_raw_pitch(&mut self, raw: SampledPitch, energy: f32) -> SampledPitch {
        if raw.unvoiced_proba >= 0.55
            || raw.voiced_confidence < VOICED_CONF_STABILIZE_MIN
            || energy <= VOICED_ENERGY_MIN
        {
            self.pending_jump_frames = 0;
            self.prev_voiced_cont_bins = None;
            return raw;
        }

        let raw_cont_bins = ((raw.f0_hz / 55.0).max(1.0).log2() * PITCH_BINS_PER_OCTAVE as f32)
            .clamp(1.0, (PITCH_BINS - 1) as f32);

        if let Some(prev_q) = self.prev_voiced_q {
            let diff = raw.quantized_pitch.abs_diff(prev_q);
            let octave_ambiguous = raw.half_pitch_proba > 0.20 || raw.double_pitch_proba > 0.20;
            if diff > 64 && octave_ambiguous && self.pending_jump_frames == 0 {
                self.pending_jump_frames = 1;
                let held_cont = self.prev_voiced_cont_bins.unwrap_or(prev_q as f32);
                let f0_hz = 55.0 * 2.0_f32.powf(held_cont / PITCH_BINS_PER_OCTAVE as f32);
                return SampledPitch {
                    quantized_pitch: prev_q,
                    f0_hz,
                    ..raw
                };
            }
        }

        let smoothed_cont = if let Some(prev_cont) = self.prev_voiced_cont_bins {
            if (raw_cont_bins - prev_cont).abs() <= self.f0_smooth_max_bins {
                self.f0_smooth_alpha * raw_cont_bins + (1.0 - self.f0_smooth_alpha) * prev_cont
            } else {
                raw_cont_bins
            }
        } else {
            raw_cont_bins
        };

        self.pending_jump_frames = 0;
        self.prev_voiced_q = Some(raw.quantized_pitch);
        self.prev_voiced_cont_bins = Some(smoothed_cont);
        let f0_hz = 55.0 * 2.0_f32.powf(smoothed_cont / PITCH_BINS_PER_OCTAVE as f32);
        SampledPitch { f0_hz, ..raw }
    }

    /// Updates the running voiced-pitch median and returns the effective baseline shift
    /// in semitones (`auto_shift` clamped to `[-12.0, +11.0]` + manual offset).
    ///
    /// Gates histogram updates on BOTH `voiced_confidence >= VOICED_CONF_HIST_MIN` (`0.60`) and
    /// `energy > VOICED_ENERGY_MIN` (`-1.25`) so unvoiced consonants and quiet room-hum pauses
    /// never pollute the speaker pitch baseline.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_effective_shift_semitones(
        &mut self,
        raw_q_pitch: usize,
        unvoiced_proba: f32,
        voiced_confidence: f32,
        energy: f32,
        target_avg_pitch_midi: f32,
        manual_pitch_semitones: f32,
        auto_pitch_enabled: bool,
    ) -> f32 {
        let raw_f = raw_q_pitch as f32;
        if self.hist_total == 0 {
            if unvoiced_proba < 0.40
                && voiced_confidence >= VOICED_CONF_HIST_MIN
                && energy > VOICED_ENERGY_MIN
                && (32..=320).contains(&raw_q_pitch)
            {
                if let Some(seed) = self.pending_seed_q {
                    if (raw_f - seed).abs() <= 16.0 {
                        self.push_hist_bin(seed.round() as usize);
                        self.push_hist_bin(raw_q_pitch);
                        self.pending_seed_q = None;
                    } else {
                        self.pending_seed_q = Some(raw_f);
                    }
                } else {
                    self.pending_seed_q = Some(raw_f);
                }
            } else {
                self.pending_seed_q = None;
            }
        } else if unvoiced_proba < 0.25
            && voiced_confidence >= VOICED_CONF_HIST_MIN
            && energy > VOICED_ENERGY_MIN
            && (PITCH_HIST_MIN_BIN..PITCH_HIST_MIN_BIN + PITCH_HIST_LEN).contains(&raw_q_pitch)
        {
            self.push_hist_bin(raw_q_pitch);
        }

        let active_baseline = if self.hist_total > 0 {
            Some(self.src_median_bins)
        } else {
            self.pending_seed_q
        };

        let Some(baseline) = active_baseline else {
            self.last_auto_shift_semitones = 0.0;
            return manual_pitch_semitones;
        };

        if !auto_pitch_enabled {
            self.last_auto_shift_semitones = 0.0;
            return manual_pitch_semitones;
        }

        let target_midi = Self::natural_target_midi(target_avg_pitch_midi);
        let target_bins = Self::midi_to_pitch_bins(target_midi);
        let auto_st = ((target_bins - baseline) / (PITCH_BINS_PER_OCTAVE as f32 / 12.0))
            .clamp(-12.0, 11.0);
        self.last_auto_shift_semitones = auto_st;
        auto_st + manual_pitch_semitones
    }

    /// Decodes logits, applies octave-jump & light micro-jitter stabilization, updates the
    /// running voiced-pitch median, and computes the grounded target [`SampledPitch`]
    /// (with gentle `0.85x` intonation scaling and smooth soft-knee ceiling above `MIDI 59.5`
    /// on upward M2F shifts so emphasized syllables never shoot into squeaky falsetto).
    pub fn sample_pitch_with_auto(
        &mut self,
        logits: &[f32; PITCH_BINS],
        energy: f32,
        target_avg_pitch_midi: f32,
        params: &ConversionParams,
    ) -> SampledPitch {
        let raw = self.stabilize_raw_pitch(decode_raw_pitch(logits), energy);
        // Guard median histogram against octave-ambiguous frames
        let octave_ambiguous = raw.half_pitch_proba > 0.30 || raw.double_pitch_proba > 0.30;
        let eff_unvoiced = if octave_ambiguous {
            1.0
        } else {
            raw.unvoiced_proba
        };
        let eff_conf = if octave_ambiguous {
            0.0
        } else {
            raw.voiced_confidence
        };
        let eff_shift = self.compute_effective_shift_semitones(
            raw.quantized_pitch,
            eff_unvoiced,
            eff_conf,
            energy,
            target_avg_pitch_midi,
            params.pitch_semitones,
            params.auto_pitch,
        );

        let auto_st = self.last_auto_shift_semitones;
        if params.auto_pitch && auto_st > 5.0 {
            let baseline = if self.hist_total > 0 {
                self.src_median_bins
            } else {
                self.pending_seed_q.unwrap_or(raw.quantized_pitch as f32)
            };
            let raw_cont_bins = ((raw.f0_hz / 55.0).max(1.0).log2()
                * PITCH_BINS_PER_OCTAVE as f32)
                .clamp(1.0, (PITCH_BINS - 1) as f32);
            let dev_bins = raw_cont_bins - baseline;
            let shift_bins = eff_shift * (PITCH_BINS_PER_OCTAVE as f32 / 12.0);
            let mut out_cont = baseline + M2F_INTONATION_SCALE * dev_bins + shift_bins;

            // Smooth soft-knee ceiling above MIDI 59.5 (~254 Hz) to prevent squeaky falsetto spikes
            // (respects positive manual pitch offset if the user explicitly dials pitch higher)
            let knee = M2F_SOFT_CEILING_BINS
                + params.pitch_semitones.max(0.0) * (PITCH_BINS_PER_OCTAVE as f32 / 12.0);
            if out_cont > knee {
                let over = (out_cont - knee) / M2F_SOFT_CEILING_SPAN_BINS;
                out_cont = knee + M2F_SOFT_CEILING_SPAN_BINS * over.tanh();
            }

            let out_cont = out_cont.clamp(1.0, (PITCH_BINS - 1) as f32);
            let quantized_pitch = (out_cont.round() as usize).clamp(1, PITCH_BINS - 1);
            let f0_hz = 55.0 * 2.0_f32.powf(out_cont / PITCH_BINS_PER_OCTAVE as f32);
            SampledPitch {
                quantized_pitch,
                f0_hz,
                ..raw
            }
        } else {
            shift_sampled_pitch(raw, eff_shift)
        }
    }

    /// Returns the currently tracked source speaking pitch in Hz (if at least one voiced frame was seen).
    pub fn tracked_source_f0_hz(&self) -> Option<f32> {
        if self.hist_total == 0 {
            None
        } else {
            Some(55.0 * 2.0_f32.powf(self.src_median_bins / PITCH_BINS_PER_OCTAVE as f32))
        }
    }
}

impl Default for AutoPitchTracker {
    fn default() -> Self {
        Self::new()
    }
}

/// Streaming 16 kHz pitch feature extractor (`win=560, hop=160`).
///
/// Shared by both `nextvc-infer-cpu` and `nextvc-infer-gpu`.
pub struct PitchFeatureExtractor {
    frame_buf: [f32; 560],
    fft_in: [f32; 560],
    fft_out: Vec<Complex<f32>>, // len 281
    fft_scratch: Vec<Complex<f32>>,
    rfft_560: Arc<dyn RealToComplex<f32>>,
    prev_spec: [Complex<f32>; 64],
    has_prev: bool,
    cosine_win: [f32; 560],
}

impl PitchFeatureExtractor {
    pub fn new() -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let rfft_560 = planner.plan_fft_forward(560);
        let fft_out = rfft_560.make_output_vec();
        let fft_scratch = rfft_560.make_scratch_vec();

        let mut cosine_win = [0.0f32; 560];
        for (n, slot) in cosine_win.iter_mut().enumerate() {
            *slot = (PI * (n as f32 + 0.5) / 560.0).sin();
        }

        Self {
            frame_buf: [0.0; 560],
            fft_in: [0.0; 560],
            fft_out,
            fft_scratch,
            rfft_560,
            prev_spec: [Complex::new(0.0, 0.0); 64],
            has_prev: false,
            cosine_win,
        }
    }

    /// Resets internal frame history and previous phase spectrum.
    pub fn reset(&mut self) {
        self.frame_buf.fill(0.0);
        self.prev_spec.fill(Complex::new(0.0, 0.0));
        self.has_prev = false;
    }

    /// Advances the sliding 560-sample buffer by one 160-sample hop without computing FFT/corr
    /// (used during deep-sleep silence optimization).
    #[inline]
    pub fn push_silence_hop(&mut self, hop_160: &[f32]) {
        debug_assert_eq!(hop_160.len(), IN_HOP_LENGTH);
        self.frame_buf.copy_within(IN_HOP_LENGTH..560, 0);
        self.frame_buf[560 - IN_HOP_LENGTH..560].copy_from_slice(hop_160);
        self.prev_spec.fill(Complex::new(0.0, 0.0));
        self.has_prev = false;
    }

    /// Processes one 160-sample (10 ms @ 16 kHz) hop, writing `instfreq_out[192]` and
    /// `corr_diff_out[256]`, and returning the frame `energy` scalar.
    /// Zero heap allocations.
    pub fn process_hop(
        &mut self,
        mode: SimdMode,
        hop_160: &[f32],
        instfreq_out: &mut [f32; 192],
        corr_diff_out: &mut [f32; 256],
    ) -> f32 {
        debug_assert_eq!(hop_160.len(), IN_HOP_LENGTH);

        self.frame_buf.copy_within(IN_HOP_LENGTH..560, 0);
        self.frame_buf[560 - IN_HOP_LENGTH..560].copy_from_slice(hop_160);

        // 1. 560-pt RFFT -> first 64 bins for log-mag + normalized phase delta
        self.fft_in.copy_from_slice(&self.frame_buf);
        self.rfft_560
            .process_with_scratch(&mut self.fft_in, &mut self.fft_out, &mut self.fft_scratch)
            .expect("rfft_560 buffer lengths are fixed and valid");

        if !self.has_prev {
            for k in 0..64 {
                let s = self.fft_out[k];
                instfreq_out[k] = (s.norm() + 1e-5).log10();
                instfreq_out[64 + k] = 0.0;
                instfreq_out[128 + k] = 0.0;
                self.prev_spec[k] = s;
            }
            self.has_prev = true;
        } else {
            for k in 0..64 {
                let s = self.fft_out[k];
                instfreq_out[k] = (s.norm() + 1e-5).log10();
                let delta = s * self.prev_spec[k].conj();
                let inv = 1.0 / (delta.norm() + 1e-5);
                instfreq_out[64 + k] = delta.re * inv;
                instfreq_out[128 + k] = delta.im * inv;
                self.prev_spec[k] = s;
            }
        }

        // 2. Squared difference features (256 lags)
        corr_diff_560(mode, &self.frame_buf, corr_diff_out);

        // 3. Cosine-windowed frame energy
        let mut e_sq = 0.0f32;
        for i in 0..560 {
            let w = self.frame_buf[i] * self.cosine_win[i];
            e_sq += w * w;
        }
        0.5 * e_sq.max(1e-3).log10()
    }
}

impl Default for PitchFeatureExtractor {
    fn default() -> Self {
        Self::new()
    }
}

/// Streaming 24 kHz Beatrice v2 waveform synthesizer (pitch-synchronous IR OLA +
/// spectral-shaped noise OLA + 768-pt FFT linear-convolution post-filter).
///
/// Exposed publicly so `nextvc-infer-gpu` can run the exact same OLA synthesizer
/// against GPU-computed `ir[512]`, `ap[240]`, `pf[512]`, and `f0_hz`.
pub struct BeatriceSynthesizer {
    // Periodic IR OLA (512-pt IR, 240-sample hop)
    phase: f64,
    periodic_ola: [f32; OUT_HOP_LENGTH + 512], // 752
    irfft_512: Arc<dyn ComplexToReal<f32>>,
    spec_512: Vec<Complex<f32>>,    // 257
    time_512: Vec<f32>,             // 512
    scratch_512: Vec<Complex<f32>>,
    ir_amp: [f32; 257],
    ir_phase: [f32; 257],

    // Aperiodic noise OLA (480-pt FFT, 240-sample hop)
    rng_state: u64,
    noise_exc: [f32; 480],
    noise_ola: [f32; OUT_HOP_LENGTH],
    hann_480: [f32; 480],
    rfft_480: Arc<dyn RealToComplex<f32>>,
    irfft_480: Arc<dyn ComplexToReal<f32>>,
    time_480: Vec<f32>,
    spec_480: Vec<Complex<f32>>,
    scratch_480_fwd: Vec<Complex<f32>>,
    scratch_480_inv: Vec<Complex<f32>>,

    // Post-filter OLA (768-pt FFT, 240-sample hop, 512-tap FIR)
    post_ola: [f32; 768],
    rfft_768: Arc<dyn RealToComplex<f32>>,
    irfft_768: Arc<dyn ComplexToReal<f32>>,
    time_768_a: Vec<f32>,
    time_768_b: Vec<f32>,
    spec_768_a: Vec<Complex<f32>>,
    spec_768_b: Vec<Complex<f32>>,
    scratch_768_fwd: Vec<Complex<f32>>,
    scratch_768_inv: Vec<Complex<f32>>,
}

impl BeatriceSynthesizer {
    pub fn new() -> Self {
        Self::with_seed(0x4F50_454E_5741_5645) // "NEXTVC"
    }

    pub fn with_seed(seed: u64) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let irfft_512 = planner.plan_fft_inverse(512);
        let rfft_480 = planner.plan_fft_forward(480);
        let irfft_480 = planner.plan_fft_inverse(480);
        let rfft_768 = planner.plan_fft_forward(768);
        let irfft_768 = planner.plan_fft_inverse(768);

        // Periodic Hann window matching torch.hann_window(480)
        let mut hann_480 = [0.0f32; 480];
        for (n, slot) in hann_480.iter_mut().enumerate() {
            *slot = 0.5 * (1.0 - (TAU * n as f32 / 480.0).cos());
        }

        Self {
            phase: 0.0,
            periodic_ola: [0.0; OUT_HOP_LENGTH + 512],
            spec_512: irfft_512.make_input_vec(),
            time_512: irfft_512.make_output_vec(),
            scratch_512: irfft_512.make_scratch_vec(),
            irfft_512,
            ir_amp: [0.0; 257],
            ir_phase: [0.0; 257],

            rng_state: seed.max(1),
            noise_exc: [0.0; 480],
            noise_ola: [0.0; OUT_HOP_LENGTH],
            hann_480,
            time_480: rfft_480.make_input_vec(),
            spec_480: rfft_480.make_output_vec(),
            scratch_480_fwd: rfft_480.make_scratch_vec(),
            scratch_480_inv: irfft_480.make_scratch_vec(),
            rfft_480,
            irfft_480,

            post_ola: [0.0; 768],
            time_768_a: rfft_768.make_input_vec(),
            time_768_b: rfft_768.make_input_vec(),
            spec_768_a: rfft_768.make_output_vec(),
            spec_768_b: rfft_768.make_output_vec(),
            scratch_768_fwd: rfft_768.make_scratch_vec(),
            scratch_768_inv: irfft_768.make_scratch_vec(),
            rfft_768,
            irfft_768,
        }
    }

    /// Resets all overlap-add buffers and phase state (preserving deterministic RNG seed).
    pub fn reset(&mut self) {
        self.reset_with_seed(0x4F50_454E_5741_5645);
    }

    /// Resets all overlap-add buffers and sets a deterministic PRNG seed (useful for CPU/GPU parity).
    pub fn reset_with_seed(&mut self, seed: u64) {
        self.phase = 0.0;
        self.periodic_ola.fill(0.0);
        self.rng_state = seed.max(1);
        self.noise_exc.fill(0.0);
        self.noise_ola.fill(0.0);
        self.post_ola.fill(0.0);
    }

    /// Clears overlap-add tail buffers cleanly to zero (called upon entering deep-sleep
    /// right after a smooth cosine fade-out so silence stays exact 0.0 with zero jump).
    pub fn clear_ola_buffers(&mut self) {
        self.periodic_ola.fill(0.0);
        self.noise_ola.fill(0.0);
        self.post_ola.fill(0.0);
    }

    /// Drains any residual overlap-add energy cleanly to zero without running FFTs
    /// (called during sustained silence deep-sleep).
    pub fn drain_silence_hop(&mut self, out_240: &mut [f32; OUT_HOP_LENGTH]) {
        out_240.copy_from_slice(&self.post_ola[..OUT_HOP_LENGTH]);
        self.post_ola.copy_within(OUT_HOP_LENGTH..768, 0);
        self.post_ola[768 - OUT_HOP_LENGTH..768].fill(0.0);

        self.periodic_ola.copy_within(OUT_HOP_LENGTH..OUT_HOP_LENGTH + 512, 0);
        self.periodic_ola[512..OUT_HOP_LENGTH + 512].fill(0.0);
        self.noise_ola.fill(0.0);
    }

    #[inline]
    fn next_uniform_centered(&mut self) -> f32 {
        // SplitMix64 -> uniform in [-0.5, 0.5)
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Convert top 24 bits to [0.0, 1.0) - 0.5
        let u = ((z >> 40) as f32) * (1.0 / 16_777_216.0);
        u - 0.5
    }

    /// Synthesizes one 240-sample (10 ms @ 24 kHz) output hop from vocoder head predictions.
    /// Zero heap allocations.
    pub fn synthesize_hop(
        &mut self,
        ir_512: &[f32; 512],
        ir_window_512: &[f32; 512],
        ap_240: &[f32; OUT_HOP_LENGTH],
        pf_512: &[f32; 512],
        f0_hz: f32,
        out_240: &mut [f32; OUT_HOP_LENGTH],
    ) {
        // --- 1. Periodic pitch-synchronous IR overlap-add ---
        for k in 0..=256 {
            self.ir_amp[k] = ir_512[k].clamp(-20.0, 20.0).exp();
        }
        self.ir_phase[0] = 0.0;
        self.ir_phase[1..256].copy_from_slice(&ir_512[257..512]);
        self.ir_phase[256] = 0.0;
        let mut odd = 1;
        while odd < 256 {
            self.ir_phase[odd] += PI;
            odd += 2;
        }

        let norm_freq = (f0_hz.clamp(20.0, 4000.0) as f64) / (OUT_SAMPLE_RATE as f64);
        const INV_512: f32 = 1.0 / 512.0;
        const NEG_TAU_OVER_512: f32 = -TAU / 512.0;

        for s in 0..OUT_HOP_LENGTH {
            let prev = self.phase;
            let mut next = prev + norm_freq;
            if next >= 1.0 {
                next -= 1.0;
                let numer = 1.0 - prev;
                let frac = (numer / (numer + next).max(1e-12)) as f32;
                let step = NEG_TAU_OVER_512 * frac;

                self.spec_512[0] = Complex::new(self.ir_amp[0], 0.0);
                for k in 1..256 {
                    let ang = self.ir_phase[k] + step * (k as f32);
                    let (sin_a, cos_a) = ang.sin_cos();
                    let amp = self.ir_amp[k];
                    self.spec_512[k] = Complex::new(amp * cos_a, amp * sin_a);
                }
                // Nyquist bin must be strictly real for realfft ComplexToReal
                let nyq_ang = self.ir_phase[256] + step * 256.0;
                self.spec_512[256] = Complex::new(self.ir_amp[256] * nyq_ang.cos(), 0.0);

                self.irfft_512
                    .process_with_scratch(&mut self.spec_512, &mut self.time_512, &mut self.scratch_512)
                    .expect("irfft_512 input is Hermitian-valid");

                let dst = &mut self.periodic_ola[s..s + 512];
                for n in 0..512 {
                    dst[n] += self.time_512[n] * ir_window_512[n] * INV_512;
                }
            }
            self.phase = next;
        }

        // --- 2. Aperiodic spectral-shaped noise overlap-add ---
        self.noise_exc.copy_within(OUT_HOP_LENGTH..480, 0);
        for i in OUT_HOP_LENGTH..480 {
            self.noise_exc[i] = self.next_uniform_centered();
        }
        self.time_480.copy_from_slice(&self.noise_exc);
        self.rfft_480
            .process_with_scratch(&mut self.time_480, &mut self.spec_480, &mut self.scratch_480_fwd)
            .expect("rfft_480 fixed lengths");

        self.spec_480[0] = Complex::new(0.0, 0.0);
        for k in 1..=OUT_HOP_LENGTH {
            self.spec_480[k] *= ap_240[k - 1];
        }
        self.spec_480[OUT_HOP_LENGTH].im = 0.0;

        self.irfft_480
            .process_with_scratch(&mut self.spec_480, &mut self.time_480, &mut self.scratch_480_inv)
            .expect("irfft_480 Hermitian-valid");

        const INV_480: f32 = 1.0 / 480.0;

        // Combine periodic + aperiodic directly into post-filter FFT input buffer (linearity!)
        for n in 0..OUT_HOP_LENGTH {
            let ap_sample = self.noise_ola[n] + self.time_480[n] * self.hann_480[n] * INV_480;
            self.time_768_a[n] = self.periodic_ola[n] + ap_sample;
            self.noise_ola[n] = self.time_480[OUT_HOP_LENGTH + n] * self.hann_480[OUT_HOP_LENGTH + n] * INV_480;
        }
        self.time_768_a[OUT_HOP_LENGTH..768].fill(0.0);

        // Advance periodic OLA ring
        self.periodic_ola
            .copy_within(OUT_HOP_LENGTH..OUT_HOP_LENGTH + 512, 0);
        self.periodic_ola[512..OUT_HOP_LENGTH + 512].fill(0.0);

        // --- 3. 768-pt FFT linear-convolution post-filter OLA ---
        self.time_768_b[..512].copy_from_slice(pf_512);
        self.time_768_b[0] += 1.0;
        self.time_768_b[512..768].fill(0.0);

        self.rfft_768
            .process_with_scratch(
                &mut self.time_768_a,
                &mut self.spec_768_a,
                &mut self.scratch_768_fwd,
            )
            .expect("rfft_768 signal");
        self.rfft_768
            .process_with_scratch(
                &mut self.time_768_b,
                &mut self.spec_768_b,
                &mut self.scratch_768_fwd,
            )
            .expect("rfft_768 post-filter");

        for k in 0..=384 {
            self.spec_768_a[k] *= self.spec_768_b[k];
        }
        self.spec_768_a[0].im = 0.0;
        self.spec_768_a[384].im = 0.0;

        self.irfft_768
            .process_with_scratch(
                &mut self.spec_768_a,
                &mut self.time_768_a,
                &mut self.scratch_768_inv,
            )
            .expect("irfft_768 post-filter");

        const INV_768: f32 = 1.0 / 768.0;
        for n in 0..768 {
            self.post_ola[n] += self.time_768_a[n] * INV_768;
        }

        out_240.copy_from_slice(&self.post_ola[..OUT_HOP_LENGTH]);
        self.post_ola.copy_within(OUT_HOP_LENGTH..768, 0);
        self.post_ola[768 - OUT_HOP_LENGTH..768].fill(0.0);
    }
}

impl Default for BeatriceSynthesizer {
    fn default() -> Self {
        Self::new()
    }
}
