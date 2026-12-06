use std::f64::consts::TAU;

use crate::dsp::sanitize_sample;

/// Precision 2nd-order IIR biquad filter using Direct Form II Transposed in `f64`
/// to prevent low-frequency coefficient quantization noise and subnormal denormal stalls.
///
/// Zero heap allocations, zero added algorithmic latency.
#[derive(Debug, Clone)]
pub struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    /// Unity pass-through biquad.
    pub fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// 2nd-order Butterworth High-Pass Filter (`Q = 1/sqrt(2)`).
    pub fn butterworth_highpass(sample_rate: u32, freq_hz: f64) -> Self {
        let fs = (sample_rate.max(8000)) as f64;
        let f0 = freq_hz.clamp(10.0, fs * 0.45);
        let w0 = TAU * f0 / fs;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let q = std::f64::consts::FRAC_1_SQRT_2;
        let alpha = sin_w0 / (2.0 * q);

        let a0 = 1.0 + alpha;
        let b0 = ((1.0 + cos_w0) * 0.5) / a0;
        let b1 = (-(1.0 + cos_w0)) / a0;
        let b2 = ((1.0 + cos_w0) * 0.5) / a0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;

        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// 2nd-order Butterworth Low-Pass Filter (`Q = 1/sqrt(2)`).
    pub fn butterworth_lowpass(sample_rate: u32, freq_hz: f64) -> Self {
        let fs = (sample_rate.max(8000)) as f64;
        let f0 = freq_hz.clamp(100.0, fs * 0.48);
        let w0 = TAU * f0 / fs;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let q = std::f64::consts::FRAC_1_SQRT_2;
        let alpha = sin_w0 / (2.0 * q);

        let a0 = 1.0 + alpha;
        let b0 = ((1.0 - cos_w0) * 0.5) / a0;
        let b1 = (1.0 - cos_w0) / a0;
        let b2 = ((1.0 - cos_w0) * 0.5) / a0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;

        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Audio EQ Cookbook peaking bell filter (`gain_db` boost/cut at `freq_hz` with quality `q`).
    pub fn peaking_eq(sample_rate: u32, freq_hz: f64, q: f64, gain_db: f64) -> Self {
        if gain_db.abs() < 1e-4 {
            return Self::identity();
        }
        let fs = (sample_rate.max(8000)) as f64;
        let f0 = freq_hz.clamp(20.0, fs * 0.45);
        let q = q.clamp(0.2, 12.0);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = TAU * f0 / fs;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q);

        let a0 = 1.0 + alpha / a;
        let b0 = (1.0 + alpha * a) / a0;
        let b1 = (-2.0 * cos_w0) / a0;
        let b2 = (1.0 - alpha * a) / a0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha / a) / a0;

        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Audio EQ Cookbook high-shelf filter (`gain_db` boost/cut above `freq_hz`).
    /// Use `q = FRAC_1_SQRT_2` (~0.7071) for a maximally flat Butterworth shelf.
    pub fn high_shelf(sample_rate: u32, freq_hz: f64, q: f64, gain_db: f64) -> Self {
        if gain_db.abs() < 1e-4 {
            return Self::identity();
        }
        let fs = (sample_rate.max(8000)) as f64;
        let f0 = freq_hz.clamp(100.0, fs * 0.45);
        let q = q.clamp(0.2, 4.0);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = TAU * f0 / fs;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q);
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let b0 = (a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) / a0;
        let b1 = (-2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)) / a0;
        let b2 = (a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) / a0;
        let a1 = (2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)) / a0;
        let a2 = ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha) / a0;

        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Resets internal filter state to zero.
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    /// Processes a single sample through Direct Form II Transposed biquad.
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let x = sanitize_sample(input) as f64;
        let y = self.b0 * x + self.z1;
        let mut next_z1 = self.b1 * x - self.a1 * y + self.z2;
        let mut next_z2 = self.b2 * x - self.a2 * y;

        // Flush tiny denormals to zero
        if next_z1.abs() < 1e-30 {
            next_z1 = 0.0;
        }
        if next_z2.abs() < 1e-30 {
            next_z2 = 0.0;
        }
        self.z1 = next_z1;
        self.z2 = next_z2;

        sanitize_sample(y as f32)
    }

    /// Processes a mono buffer in place without allocating.
    #[inline]
    pub fn process_in_place(&mut self, buf: &mut [f32]) {
        for s in buf.iter_mut() {
            *s = self.process_sample(*s);
        }
    }
}

/// 60 Hz 2nd-order Butterworth High-Pass Filter stripping sub-bass microphone rumble
/// and desk bumps while preserving warm voice fundamentals completely untouched.
#[derive(Debug, Clone)]
pub struct HighPassFilter {
    biquad: Biquad,
    cutoff_hz: f64,
}

impl HighPassFilter {
    /// Default transparent sub-bass rumble cutoff (60 Hz).
    pub const DEFAULT_CUTOFF_HZ: f64 = 60.0;

    pub fn new(sample_rate: u32, cutoff_hz: f64) -> Self {
        Self {
            biquad: Biquad::butterworth_highpass(sample_rate, cutoff_hz),
            cutoff_hz,
        }
    }

    #[inline]
    pub fn cutoff_hz(&self) -> f64 {
        self.cutoff_hz
    }

    pub fn reset(&mut self) {
        self.biquad.reset();
    }

    #[inline]
    pub fn process_in_place(&mut self, buf: &mut [f32]) {
        self.biquad.process_in_place(buf);
    }
}
