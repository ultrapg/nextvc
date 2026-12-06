use crate::dsp::{sanitize_sample, LIMITER_CEILING_LINEAR};

/// Transparent soft-knee peak limiter with short lookahead (2 ms) ensuring
/// zero clipping (`<= -0.1 dBFS`) and NaN/Inf safety.
///
/// Pre-allocates its delay line at construction; performs zero heap allocations
/// during audio processing.
#[derive(Debug, Clone)]
pub struct SoftKneeLimiter {
    enabled: bool,
    ceiling: f32,
    knee_start: f32,
    delay_line: Vec<f32>,
    delay_pos: usize,
    lookahead_samples: usize,
    gain: f32,
    attack_coeff: f32,
    release_coeff: f32,
}

impl SoftKneeLimiter {
    /// Creates a new soft-knee limiter with ~2 ms lookahead at `sample_rate`.
    pub fn new(sample_rate: u32, enabled: bool) -> Self {
        let sr = sample_rate.max(8000) as f32;
        let lookahead_samples = ((0.002 * sr).round() as usize).clamp(8, 256);
        Self {
            enabled,
            ceiling: LIMITER_CEILING_LINEAR,
            knee_start: LIMITER_CEILING_LINEAR * 0.74, // ~ -3.1 dBFS gentle soft-knee onset
            delay_line: vec![0.0; lookahead_samples],
            delay_pos: 0,
            lookahead_samples,
            gain: 1.0,
            attack_coeff: 1.0 - (-1.0 / (0.0005 * sr)).exp(), // ~0.5 ms fast attack inside 2 ms lookahead
            release_coeff: 1.0 - (-1.0 / (0.060 * sr)).exp(), // ~60 ms smooth release
        }
    }

    /// Enables or disables the limiter.
    /// Note: even when disabled, output is still NaN/Inf sanitized and soft-clamped
    /// to prevent catastrophic digital clipping.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Returns whether the limiter is active.
    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Returns the algorithmic lookahead latency in samples.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        if self.enabled {
            self.lookahead_samples
        } else {
            0
        }
    }

    /// Resets delay line and gain reduction state.
    pub fn reset(&mut self) {
        self.delay_line.fill(0.0);
        self.delay_pos = 0;
        self.gain = 1.0;
    }

    /// Computes target gain for an observed peak magnitude using a smooth soft-knee curve.
    #[inline]
    fn compute_target_gain(&self, peak: f32) -> f32 {
        if peak <= self.knee_start {
            1.0
        } else if peak <= self.ceiling {
            // Smooth quadratic soft-knee transition between knee_start and ceiling
            let knee_width = self.ceiling - self.knee_start;
            let overshoot = peak - self.knee_start;
            let t = overshoot / knee_width; // 0..1
            // Gently compress up to ~0.95*ceiling at input=ceiling
            let compressed = self.knee_start + knee_width * (t - 0.15 * t * t);
            (compressed / peak).min(1.0)
        } else {
            (self.ceiling / peak).min(1.0)
        }
    }

    /// Processes a buffer of mono float32 samples in place without allocating.
    pub fn process_in_place(&mut self, buf: &mut [f32]) {
        if !self.enabled {
            for s in buf.iter_mut() {
                *s = sanitize_sample(*s).clamp(-1.0, 1.0);
            }
            return;
        }

        let len = self.delay_line.len();
        for s in buf.iter_mut() {
            let x = sanitize_sample(*s);

            // Pop oldest delayed sample and push current sample
            let delayed = self.delay_line[self.delay_pos];
            self.delay_line[self.delay_pos] = x;
            self.delay_pos += 1;
            if self.delay_pos >= len {
                self.delay_pos = 0;
            }

            // Scan lookahead window peak (<= 96 samples at 48 kHz -> L1-resident & ultra-fast)
            let mut window_peak = delayed.abs();
            for &v in &self.delay_line {
                let a = v.abs();
                if a > window_peak {
                    window_peak = a;
                }
            }

            let target_gain = self.compute_target_gain(window_peak);
            if target_gain < self.gain {
                self.gain += self.attack_coeff * (target_gain - self.gain);
            } else {
                self.gain += self.release_coeff * (target_gain - self.gain);
            }

            // Apply smoothed gain reduction and enforce hard ceiling guarantee (<= -0.1 dBFS)
            let y = delayed * self.gain;
            *s = y.clamp(-self.ceiling, self.ceiling);
        }
    }
}
