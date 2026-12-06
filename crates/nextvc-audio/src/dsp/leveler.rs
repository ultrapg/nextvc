use crate::dsp::db_to_linear;

/// Gentle Pre-Conversion Vocal Auto-Leveler (Soft Speech AGC).
///
/// Smoothly normalizes active speech RMS toward Beatrice v2's training sweet spot
/// (`~-18 dBFS`) with a gentle max boost of `+9 dB` and soft ceiling cut up to `-6 dB`.
///
/// **HARD NOISE-SAFETY INVARIANT**: Whenever `gate_open == false` OR the current speech
/// block RMS sits below `-48 dBFS`, both the RMS tracker and gain target are **strictly frozen**
/// so background room noise, keyboard clicks, or fan hum are NEVER amplified during pauses!
///
/// Zero heap allocations, zero added algorithmic latency.
#[derive(Debug, Clone)]
pub struct VocalAutoLeveler {
    sample_rate: f32,
    target_rms: f32,
    min_active_rms: f32,
    min_gain: f32,
    max_gain: f32,
    /// Running speech RMS estimate (frozen during silence/gate-closed).
    speech_rms: f32,
    /// Current applied linear gain (smoothly ramped sample-by-sample).
    current_gain: f32,
    /// Target linear gain computed during active speech (frozen during silence).
    target_gain: f32,
    /// Time constants for transparent broadcast leveling (no syllabic pumping).
    rms_alpha_sec: f32,
    attack_tau_sec: f32,
    release_tau_sec: f32,
}

impl VocalAutoLeveler {
    /// Target RMS in dBFS (-21 dBFS): leaves 4–6 dB of clean dynamic peak headroom for
    /// human speech (14–18 dB crest factor) so vowel peaks never slam into the limiter.
    pub const TARGET_RMS_DB: f32 = -21.0;
    /// Maximum gentle boost (+10 dB) so quiet headsets lift cleanly without pumping between syllables.
    pub const MAX_BOOST_DB: f32 = 10.0;
    /// Maximum gentle cut (-6 dB) to keep hot close-mic speech from saturating features.
    pub const MAX_CUT_DB: f32 = -6.0;
    /// Minimum block RMS (-42 dBFS) required to adapt leveler gain (strictly freezes during pauses
    /// even when Noise Gate is disabled so background room noise is NEVER amplified!).
    pub const MIN_ACTIVE_RMS_DB: f32 = -42.0;

    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(8000) as f32;
        let target_rms = db_to_linear(Self::TARGET_RMS_DB);
        Self {
            sample_rate: sr,
            target_rms,
            min_active_rms: db_to_linear(Self::MIN_ACTIVE_RMS_DB),
            min_gain: db_to_linear(Self::MAX_CUT_DB),
            max_gain: db_to_linear(Self::MAX_BOOST_DB),
            speech_rms: target_rms,
            current_gain: 1.0,
            target_gain: 1.0,
            rms_alpha_sec: 0.35,    // 350 ms smooth broadcast RMS tracker (zero syllabic pumping)
            attack_tau_sec: 0.12,   // 120 ms smooth cut when speech gets loud
            release_tau_sec: 0.60,  // 600 ms silky transparent boost without breathing
        }
    }

    /// Resets speech RMS estimate and gain back to unity (0 dB).
    pub fn reset(&mut self) {
        self.speech_rms = self.target_rms;
        self.current_gain = 1.0;
        self.target_gain = 1.0;
    }

    /// Returns the currently applied linear gain.
    #[inline]
    pub fn current_gain(&self) -> f32 {
        self.current_gain
    }

    /// Processes a mono audio block in place without allocating.
    ///
    /// When `gate_open == false`, the leveler freezes completely — neither updating its
    /// speech RMS estimate nor increasing gain!
    /// Also enforces peak-aware headroom (`<= -2.5 dBFS`) so sharp plosives (`/p/`, `/t/`,
    /// `/k/`) NEVER hard-clip before Beatrice's `PhoneExtractor` and `PitchEstimator`.
    pub fn process_in_place(&mut self, buf: &mut [f32], gate_open: bool) {
        if buf.is_empty() {
            return;
        }

        const PEAK_CEILING: f32 = 0.75; // -2.5 dBFS pre-Beatrice headroom (0 hard clipping!)
        let dt = buf.len() as f32 / self.sample_rate;

        let mut block_peak = 0.0_f32;
        let mut active_speech = false;
        if gate_open {
            let mut sum_sq = 0.0_f32;
            for &s in buf.iter() {
                if s.is_finite() {
                    let a = s.abs();
                    if a > block_peak {
                        block_peak = a;
                    }
                    sum_sq += s * s;
                }
            }
            let block_rms = (sum_sq / buf.len() as f32).sqrt();

            // Only update speech RMS & target gain when actual speech energy (>= -42 dBFS) is present;
            // strictly freeze during pauses even if Noise Gate is disabled!
            if block_rms >= self.min_active_rms {
                active_speech = true;
                let rms_alpha = 1.0 - (-dt / self.rms_alpha_sec).exp();
                self.speech_rms += rms_alpha * (block_rms - self.speech_rms);
                let mut desired = (self.target_rms / self.speech_rms.max(1e-5))
                    .clamp(self.min_gain, self.max_gain);
                // Cap target gain so this block's peaks never exceed PEAK_CEILING
                if block_peak > 1e-5 {
                    desired = desired.min((PEAK_CEILING / block_peak).max(self.min_gain));
                }
                self.target_gain = desired;
            }
        } else {
            for &s in buf.iter() {
                if s.is_finite() {
                    let a = s.abs();
                    if a > block_peak {
                        block_peak = a;
                    }
                }
            }
        }

        // Smoothly glide current_gain toward target_gain ONLY during active speech (>= -42 dBFS);
        // during pauses/silence (even with Noise Gate off), keep current_gain strictly frozen!
        let mut next_gain = if active_speech {
            let tau = if self.target_gain < self.current_gain {
                self.attack_tau_sec
            } else {
                self.release_tau_sec
            };
            let coeff = 1.0 - (-dt / tau).exp();
            self.current_gain + coeff * (self.target_gain - self.current_gain)
        } else {
            self.current_gain
        };

        // Instantaneous peak guard prevents plosive hard-clipping before PhoneExtractor
        if block_peak * next_gain > PEAK_CEILING && block_peak > 1e-5 {
            next_gain = (PEAK_CEILING / block_peak).min(next_gain);
        }

        // Per-sample linear interpolation across the block guarantees zero clicks,
        // plus transparent soft knee above 0.85 so no hard clip can ever occur.
        let start_gain = self.current_gain.min(if block_peak > 1e-5 {
            (0.85 / block_peak).max(self.min_gain)
        } else {
            self.current_gain
        });
        let step = (next_gain - start_gain) / (buf.len() as f32);
        let mut g = start_gain;
        for s in buf.iter_mut() {
            g += step;
            let y = *s * g;
            // Smooth soft saturation above 0.85 instead of harsh +/-1.0 hard clip
            *s = if y.abs() <= 0.85 {
                y
            } else {
                let sign = y.signum();
                let over = (y.abs() - 0.85) / 0.15;
                sign * (0.85 + 0.14 * (over / (1.0 + over)))
            };
        }
        self.current_gain = next_gain;
    }
}
