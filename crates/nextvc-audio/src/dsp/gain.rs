use crate::dsp::db_to_linear;

/// Minimum allowed gain in dB (-24 dB).
pub const MIN_GAIN_DB: f32 = -24.0;
/// Maximum allowed gain in dB (+24 dB).
pub const MAX_GAIN_DB: f32 = 24.0;

/// Click-free smoothly ramped dB gain stage (-24 dB to +24 dB).
///
/// Uses a linear per-sample ramp over `ramp_ms` (~10 ms) so live slider
/// adjustments produce zero zipper noise or clicks. Zero heap allocations.
#[derive(Debug, Clone)]
pub struct GainSmoother {
    current: f32,
    target: f32,
    step: f32,
    remaining_steps: usize,
    ramp_samples: usize,
}

impl GainSmoother {
    /// Creates a new gain smoother for the given sample rate and ramp duration in ms.
    pub fn new(sample_rate: u32, ramp_ms: f32, initial_db: f32) -> Self {
        let clamped_db = initial_db.clamp(MIN_GAIN_DB, MAX_GAIN_DB);
        let initial = db_to_linear(clamped_db);
        let ramp_samples = ((sample_rate as f32 * ramp_ms.max(0.5)) / 1000.0).round() as usize;
        Self {
            current: initial,
            target: initial,
            step: 0.0,
            remaining_steps: 0,
            ramp_samples: ramp_samples.max(1),
        }
    }

    /// Updates the target gain in dB (clamped to `[-24.0, +24.0]`).
    pub fn set_target_db(&mut self, gain_db: f32) {
        let clamped = if gain_db.is_finite() {
            gain_db.clamp(MIN_GAIN_DB, MAX_GAIN_DB)
        } else {
            0.0
        };
        let new_target = db_to_linear(clamped);
        if (new_target - self.target).abs() < 1e-6 {
            return;
        }
        self.target = new_target;
        self.remaining_steps = self.ramp_samples;
        self.step = (self.target - self.current) / (self.remaining_steps as f32);
    }

    /// Immediately snaps gain to the target dB without ramping (used on reset/init).
    pub fn set_immediate_db(&mut self, gain_db: f32) {
        let clamped = if gain_db.is_finite() {
            gain_db.clamp(MIN_GAIN_DB, MAX_GAIN_DB)
        } else {
            0.0
        };
        let lin = db_to_linear(clamped);
        self.current = lin;
        self.target = lin;
        self.step = 0.0;
        self.remaining_steps = 0;
    }

    /// Returns the current linear gain value.
    #[inline]
    pub fn current_linear(&self) -> f32 {
        self.current
    }

    /// Processes one sample and advances the ramp.
    #[inline]
    pub fn process_sample(&mut self, sample: f32) -> f32 {
        if self.remaining_steps > 0 {
            self.current += self.step;
            self.remaining_steps -= 1;
            if self.remaining_steps == 0 {
                self.current = self.target;
            }
        }
        sample * self.current
    }

    /// Processes a slice of samples in place.
    #[inline]
    pub fn process_in_place(&mut self, buf: &mut [f32]) {
        if self.remaining_steps == 0 {
            if (self.current - 1.0).abs() < 1e-6 {
                return;
            }
            let g = self.current;
            for s in buf.iter_mut() {
                *s *= g;
            }
        } else {
            for s in buf.iter_mut() {
                *s = self.process_sample(*s);
            }
        }
    }
}
