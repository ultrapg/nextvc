use crate::dsp::{db_to_linear, Biquad};

/// Post-Vocoder De-Hiss & Studio Vocal Clarity Polish (48 kHz, converted path only).
///
/// Combines two zero-latency, zero-allocation stages right after Beatrice 24 kHz -> 48 kHz
/// upsampling and before the final output limiter:
///
/// 1. **Latency-Aware Post-Vocoder Silence/Breath Expander**:
///    Uses a 70 ms hold tail after the input noise gate closes (matching Beatrice v2 + resampler
///    latency so soft consonant endings like `s`/`t`/`f`/`h` are NEVER chopped!), then smoothly
///    attenuates residual vocoder aperiodic hiss during quiet pauses (`-24 dB`, deepening to
///    `-36 dB` during sustained silence) with instantaneous `2 ms` speech-onset wake-up.
/// 2. **Subtle Natural Studio Vocal Clarity EQ**:
///    - `11.2 kHz` 2nd-order Butterworth anti-imaging LPF (cleans 24 kHz vocoder top-edge fizz).
///    - `-1.2 dB` @ `240 Hz` (`Q = 1.1`) gentle low-mid mud cleanup.
///    - `+1.5 dB` @ `3.2 kHz` (`Q = 1.2`) subtle presence bell for crisp, natural articulation
///      (well below the 6–8 kHz sibilance band so it never sounds harsh or metallic).
#[derive(Debug, Clone)]
pub struct PostVocoderPolish {
    // Post-vocoder expander state
    env: f32,
    env_attack_coeff: f32,
    env_release_coeff: f32,
    expander_gain: f32,
    exp_attack_coeff: f32,
    exp_release_coeff: f32,
    /// Remaining samples of post-gate latency tail protection (70 ms @ 48 kHz = 3360 samples).
    tail_hold_samples: usize,
    tail_counter: usize,
    hiss_threshold_lin: f32,
    pause_floor_gain: f32,
    deep_silence_floor_gain: f32,

    // Studio vocal clarity EQ cascade (48 kHz, zero latency, f64 state)
    anti_imaging_lpf: Biquad,
    low_mid_clean: Biquad,
    presence_bell: Biquad,
}

impl PostVocoderPolish {
    /// Anti-imaging LPF cutoff (11.2 kHz, right below Beatrice's 12 kHz Nyquist).
    pub const ANTI_IMAGING_HZ: f64 = 11_200.0;
    /// Low-mid mud cleanup frequency & gain (-1.2 dB @ 240 Hz, Q=1.1).
    pub const LOW_MID_HZ: f64 = 240.0;
    pub const LOW_MID_GAIN_DB: f64 = -1.2;
    pub const LOW_MID_Q: f64 = 1.1;
    /// Subtle vocal presence frequency & gain (+1.5 dB @ 3.2 kHz, Q=1.2).
    pub const PRESENCE_HZ: f64 = 3_200.0;
    pub const PRESENCE_GAIN_DB: f64 = 1.5;
    pub const PRESENCE_Q: f64 = 1.2;

    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(8000) as f32;
        Self {
            env: 0.0,
            env_attack_coeff: 1.0 - (-1.0 / (0.002 * sr)).exp(),
            env_release_coeff: 1.0 - (-1.0 / (0.025 * sr)).exp(),
            expander_gain: 1.0,
            exp_attack_coeff: 1.0 - (-1.0 / (0.002 * sr)).exp(),  // 2 ms fast onset wake-up
            exp_release_coeff: 1.0 - (-1.0 / (0.065 * sr)).exp(), // 65 ms silky release
            tail_hold_samples: (0.110 * sr).round() as usize,     // 110 ms protects vocoder tail & quiet syllables
            tail_counter: 0,
            hiss_threshold_lin: db_to_linear(-50.0),
            pause_floor_gain: db_to_linear(-24.0),
            deep_silence_floor_gain: db_to_linear(-36.0),
            anti_imaging_lpf: Biquad::butterworth_lowpass(sample_rate, Self::ANTI_IMAGING_HZ),
            low_mid_clean: Biquad::peaking_eq(
                sample_rate,
                Self::LOW_MID_HZ,
                Self::LOW_MID_Q,
                Self::LOW_MID_GAIN_DB,
            ),
            presence_bell: Biquad::peaking_eq(
                sample_rate,
                Self::PRESENCE_HZ,
                Self::PRESENCE_Q,
                Self::PRESENCE_GAIN_DB,
            ),
        }
    }

    /// Resets expander envelope and EQ filter states.
    pub fn reset(&mut self) {
        self.env = 0.0;
        self.expander_gain = 1.0;
        self.tail_counter = 0;
        self.anti_imaging_lpf.reset();
        self.low_mid_clean.reset();
        self.presence_bell.reset();
    }

    /// Returns the current post-vocoder expander gain in `(0.0, 1.0]`.
    #[inline]
    pub fn current_expander_gain(&self) -> f32 {
        self.expander_gain
    }

    /// Applies subtle studio clarity EQ and latency-aware post-vocoder de-hiss in place.
    ///
    /// - `input_gate_open`: live state from input `NoiseGate::is_open()` (or `true` if gate disabled)
    /// - `input_silence_active`: live state from `NoiseGate::silence_gate_active()`
    pub fn process_in_place(
        &mut self,
        buf: &mut [f32],
        input_gate_open: bool,
        input_silence_active: bool,
    ) {
        for s in buf.iter_mut() {
            // 1. Subtle natural studio vocal clarity EQ (zero latency, f64 state)
            let mut y = self.anti_imaging_lpf.process_sample(*s);
            y = self.low_mid_clean.process_sample(y);
            y = self.presence_bell.process_sample(y);

            // 2. Post-vocoder envelope tracking
            let mag = y.abs();
            if mag > self.env {
                self.env += self.env_attack_coeff * (mag - self.env);
            } else {
                self.env += self.env_release_coeff * (mag - self.env);
            }

            // Hold tail open for 70 ms after input gate closes so Beatrice's algorithmic
            // latency + final consonant release never get clipped!
            if input_gate_open {
                self.tail_counter = self.tail_hold_samples;
            } else if self.tail_counter > 0 {
                self.tail_counter -= 1;
            }

            let target_gain = if input_gate_open
                || self.tail_counter > 0
                || self.env >= self.hiss_threshold_lin
            {
                // Active speech, consonant tail, or clearly voiced vocoder output -> unity gain
                1.0
            } else if input_silence_active {
                // Sustained silence past vocoder tail -> cleanly attenuate residual vocoder hiss
                self.deep_silence_floor_gain
            } else {
                // Brief pause -> smooth cubic expander knee between pause floor and 1.0
                let ratio = (self.env / self.hiss_threshold_lin).clamp(0.0, 1.0);
                let curve = ratio * ratio * ratio;
                self.pause_floor_gain + (1.0 - self.pause_floor_gain) * curve
            };

            if target_gain > self.expander_gain {
                self.expander_gain += self.exp_attack_coeff * (target_gain - self.expander_gain);
            } else {
                self.expander_gain += self.exp_release_coeff * (target_gain - self.expander_gain);
            }

            *s = y * self.expander_gain;
        }
    }
}
