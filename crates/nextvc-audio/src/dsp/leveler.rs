use crate::dsp::{db_to_linear, linear_to_db};

/// Boost-Only, Noise-Frozen Quiet-Mic Input Leveler (Pre-Conversion).
///
/// Designed specifically for Beatrice v2 (`FeatureExtractor` trained on `[0.10, 0.999]` peak):
/// - **100% unity gain (`1.0x` / `0.0 dB` untouched)** on normal and loud speech (`>= -24 dBFS` RMS),
///   preserving natural dynamics and exact Beatrice `energy` contour with zero cut or pumping.
/// - Gently and slowly lifts genuinely quiet microphones (`-44..-26 dBFS` active speech) toward
///   `-22 dBFS` (`MAX_BOOST_DB = +14.0 dB`, `MAX_CUT_DB = 0.0 dB` boost-only).
/// - **Strictly frozen** on pauses and room noise (`block_rms < -54 dBFS` or `!gate_open`) so
///   background noise is NEVER amplified, with peak-aware `-2.5 dBFS` headroom preventing plosive
///   hard-clipping before `PhoneExtractor`.
///
/// Zero heap allocations, zero added algorithmic latency.
#[derive(Debug, Clone)]
pub struct VocalAutoLeveler {
    sample_rate: f32,
    target_rms_db: f32,
    engage_below_db: f32,
    min_active_rms: f32,
    min_gain: f32,
    max_gain: f32,
    /// Running active speech RMS estimate in dBFS (strictly frozen during pauses/noise).
    speech_rms_db: f32,
    initialized_speech: bool,
    /// Current applied linear gain (`>= 1.0`, smoothly ramped sample-by-sample).
    current_gain: f32,
    /// Target linear gain (`>= 1.0`, strictly frozen during pauses/noise).
    target_gain: f32,
    /// Very slow smooth time constants eliminating syllabic pumping.
    rms_alpha_sec: f32,
    attack_tau_sec: f32,
    release_tau_sec: f32,
}

impl VocalAutoLeveler {
    /// Target active speech RMS in dBFS for genuinely quiet microphones (-22 dBFS).
    pub const TARGET_RMS_DB: f32 = -22.0;
    /// Only engage quiet-mic boost when tracked active speech sits below -24 dBFS;
    /// normal/loud speech (>= -24 dBFS) stays strictly at 1.0x (0.0 dB) unity gain!
    pub const ENGAGE_BELOW_DB: f32 = -24.0;
    /// Maximum gentle boost (+14 dB) for very quiet headset microphones (-44..-36 dBFS).
    pub const MAX_BOOST_DB: f32 = 14.0;
    /// Boost-only: never cuts normal or loud speech (0 dB cut -> `min_gain = 1.0`).
    pub const MAX_CUT_DB: f32 = 0.0;
    /// Minimum block RMS (-54 dBFS) required to adapt gain (strictly freezes on room noise!).
    pub const MIN_ACTIVE_RMS_DB: f32 = -54.0;

    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(8000) as f32;
        Self {
            sample_rate: sr,
            target_rms_db: Self::TARGET_RMS_DB,
            engage_below_db: Self::ENGAGE_BELOW_DB,
            min_active_rms: db_to_linear(Self::MIN_ACTIVE_RMS_DB),
            min_gain: db_to_linear(Self::MAX_CUT_DB), // 1.0x boost-only!
            max_gain: db_to_linear(Self::MAX_BOOST_DB),
            speech_rms_db: Self::TARGET_RMS_DB,
            initialized_speech: false,
            current_gain: 1.0,
            target_gain: 1.0,
            rms_alpha_sec: 0.55,   // 550 ms slow speech RMS tracker (no syllable pumping)
            attack_tau_sec: 0.35,  // 350 ms smooth glide back down to 1.0x if speaker gets louder
            release_tau_sec: 0.85, // 850 ms silky boost lift for quiet headsets
        }
    }

    /// Resets speech RMS estimate and gain back to unity (1.0x / 0 dB).
    pub fn reset(&mut self) {
        self.speech_rms_db = self.target_rms_db;
        self.initialized_speech = false;
        self.current_gain = 1.0;
        self.target_gain = 1.0;
    }

    /// Returns the currently applied linear gain (`>= 1.0`).
    #[inline]
    pub fn current_gain(&self) -> f32 {
        self.current_gain
    }

    /// Processes a mono audio block in place without allocating.
    ///
    /// - Normal/loud speech (`>= -24 dBFS` active RMS): exact `1.0x` unity pass-through!
    /// - Quiet speech (`-54..-24 dBFS` active RMS): gently lifted toward `-22 dBFS` (max `+14 dB`).
    /// - Pauses / room noise (`< -54 dBFS` or `!gate_open`): strictly frozen!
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

            // Strictly freeze on room noise / pauses (< -54 dBFS) even when Noise Gate is off!
            if block_rms >= self.min_active_rms {
                active_speech = true;
                let block_rms_db = linear_to_db(block_rms);
                if !self.initialized_speech {
                    self.speech_rms_db = block_rms_db;
                    self.initialized_speech = true;
                } else {
                    let rms_alpha = 1.0 - (-dt / self.rms_alpha_sec).exp();
                    self.speech_rms_db += rms_alpha * (block_rms_db - self.speech_rms_db);
                }

                let mut desired = if self.speech_rms_db >= self.engage_below_db {
                    // Normal/loud speech (>= -24 dBFS): exact 1.0x unity gain!
                    1.0
                } else {
                    let needed_db = (self.target_rms_db - self.speech_rms_db).max(0.0);
                    db_to_linear(needed_db).clamp(self.min_gain, self.max_gain)
                };

                // Peak guard: never boost a block so hard that plosives exceed -2.5 dBFS
                if desired > 1.0 && block_peak > 1e-5 {
                    desired = desired.min((PEAK_CEILING / block_peak).max(1.0));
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

        // Smoothly glide current_gain toward target_gain ONLY during active speech (>= -54 dBFS)
        let mut next_gain = if active_speech {
            let tau = if self.target_gain < self.current_gain {
                self.attack_tau_sec
            } else {
                self.release_tau_sec
            };
            let coeff = 1.0 - (-dt / tau).exp();
            let g = self.current_gain + coeff * (self.target_gain - self.current_gain);
            if (g - self.target_gain).abs() < 1e-5 {
                self.target_gain
            } else {
                g
            }
        } else {
            self.current_gain
        };

        // Instantaneous peak guard only when boosting (> 1.0x); never touches 1.0x unity speech!
        if next_gain > 1.0 && block_peak * next_gain > PEAK_CEILING && block_peak > 1e-5 {
            next_gain = (PEAK_CEILING / block_peak).clamp(1.0, next_gain);
        }

        // Fast exact unity pass-through for normal/loud speech (zero modification, zero distortion!)
        if (self.current_gain - 1.0).abs() < 1e-6 && (next_gain - 1.0).abs() < 1e-6 {
            self.current_gain = 1.0;
            return;
        }

        let start_gain = if self.current_gain > 1.0 && block_peak > 1e-5 {
            self.current_gain.min((0.85 / block_peak).max(1.0))
        } else {
            self.current_gain
        };
        let step = (next_gain - start_gain) / (buf.len() as f32);
        let mut g = start_gain;
        for s in buf.iter_mut() {
            g += step;
            let y = *s * g;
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
