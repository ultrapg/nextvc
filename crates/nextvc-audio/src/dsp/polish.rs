use crate::dsp::{db_to_linear, Biquad};

/// Studio post-vocoder tonal polish profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VocalPolishProfile {
    /// Pure 100% transparent pass-through (zero artificial EQ coloration, zero expander pumping,
    /// letting Beatrice v2's own trained 768-pt dynamic neural post-filter shine untouched).
    #[default]
    Transparent,
    /// Optional gentle studio polish (10.5 kHz LPF + -1.0 dB @ 135 Hz + -0.8 dB @ 2.8 kHz + gentle expander).
    StudioClean,
    /// Optional air-boosted polish (+1.2 dB @ 6.8 kHz shelf + 11.4 kHz LPF + gentle expander).
    StudioSilky,
}

/// Post-Vocoder De-Hiss & Studio Vocal Clarity Polish (48 kHz, converted path only).
///
/// Combines two zero-latency, zero-allocation stages right after Beatrice 24 kHz -> 48 kHz
/// upsampling and before the final output limiter:
///
/// 1. **Latency-Aware Post-Vocoder Silence/Breath Expander**:
///    Uses a 110 ms hold tail after the input noise gate closes (matching Beatrice v2 + resampler
///    latency so soft consonant endings like `s`/`t`/`f`/`h` are NEVER chopped!), then smoothly
///    attenuates residual vocoder aperiodic hiss during quiet pauses (`-24 dB`, deepening to
///    `-36 dB` during sustained silence) with instantaneous `2 ms` speech-onset wake-up.
/// 2. **Female-Friendly Studio Vocal Polish EQ**:
///    Avoids nasal `3 kHz` honk and avoids cutting female `200-240 Hz` fundamental warmth,
///    preserving silky natural studio condenser air and clean top-edge anti-imaging.
#[derive(Debug, Clone)]
pub struct PostVocoderPolish {
    profile: VocalPolishProfile,
    // Post-vocoder expander state
    env: f32,
    env_attack_coeff: f32,
    env_release_coeff: f32,
    expander_gain: f32,
    exp_attack_coeff: f32,
    exp_release_coeff: f32,
    /// Remaining samples of post-gate latency tail protection (110 ms @ 48 kHz = 5280 samples).
    tail_hold_samples: usize,
    tail_counter: usize,
    hiss_threshold_lin: f32,
    pause_floor_gain: f32,
    deep_silence_floor_gain: f32,

    // Studio vocal clarity EQ cascade (48 kHz, zero latency, f64 state)
    anti_imaging_lpf: Biquad,
    chest_trim: Biquad,
    de_honk: Biquad,
    silky_air_shelf: Biquad,
}

impl PostVocoderPolish {
    /// Clean neutral LPF cutoff (10.5 kHz) for `StudioClean` — tames vocoder HF fizz cleanly.
    pub const CLEAN_LPF_HZ: f64 = 10_500.0;
    /// Anti-imaging LPF cutoff (11.4 kHz) for `StudioSilky` / `Transparent`.
    pub const ANTI_IMAGING_HZ: f64 = 11_400.0;
    /// Sub-fundamental chest boom trim (-1.0 dB @ 135 Hz, Q=1.4; leaves 200-250 Hz female F0 untouched).
    pub const CHEST_TRIM_HZ: f64 = 135.0;
    pub const CHEST_TRIM_GAIN_DB: f64 = -1.0;
    pub const CHEST_TRIM_Q: f64 = 1.4;
    /// Gentle upper-mid de-honk (-0.8 dB @ 2.8 kHz, Q=1.5; removes metallic/telephonic vocoder edge).
    pub const DE_HONK_HZ: f64 = 2_800.0;
    pub const DE_HONK_GAIN_DB: f64 = -0.8;
    pub const DE_HONK_Q: f64 = 1.5;
    /// Silky studio vocal air high-shelf (+1.2 dB @ 6.8 kHz, Butterworth Q=0.7071, `StudioSilky` only).
    pub const AIR_SHELF_HZ: f64 = 6_800.0;
    pub const AIR_SHELF_GAIN_DB: f64 = 1.2;

    pub fn new(sample_rate: u32) -> Self {
        Self::with_profile(sample_rate, VocalPolishProfile::Transparent)
    }

    pub fn with_profile(sample_rate: u32, profile: VocalPolishProfile) -> Self {
        let sr = sample_rate.max(8000) as f32;
        let (anti_imaging_lpf, chest_trim, de_honk, silky_air_shelf) = match profile {
            VocalPolishProfile::Transparent => (
                Biquad::identity(),
                Biquad::identity(),
                Biquad::identity(),
                Biquad::identity(),
            ),
            VocalPolishProfile::StudioClean => (
                Biquad::butterworth_lowpass(sample_rate, Self::CLEAN_LPF_HZ),
                Biquad::peaking_eq(
                    sample_rate,
                    Self::CHEST_TRIM_HZ,
                    Self::CHEST_TRIM_Q,
                    Self::CHEST_TRIM_GAIN_DB,
                ),
                Biquad::peaking_eq(
                    sample_rate,
                    Self::DE_HONK_HZ,
                    Self::DE_HONK_Q,
                    Self::DE_HONK_GAIN_DB,
                ),
                Biquad::identity(), // Zero HF fizz boost!
            ),
            VocalPolishProfile::StudioSilky => (
                Biquad::butterworth_lowpass(sample_rate, Self::ANTI_IMAGING_HZ),
                Biquad::peaking_eq(
                    sample_rate,
                    Self::CHEST_TRIM_HZ,
                    Self::CHEST_TRIM_Q,
                    Self::CHEST_TRIM_GAIN_DB,
                ),
                Biquad::peaking_eq(
                    sample_rate,
                    Self::DE_HONK_HZ,
                    Self::DE_HONK_Q,
                    Self::DE_HONK_GAIN_DB,
                ),
                Biquad::high_shelf(
                    sample_rate,
                    Self::AIR_SHELF_HZ,
                    std::f64::consts::FRAC_1_SQRT_2,
                    Self::AIR_SHELF_GAIN_DB,
                ),
            ),
        };

        Self {
            profile,
            env: 0.0,
            env_attack_coeff: 1.0 - (-1.0 / (0.002 * sr)).exp(),
            env_release_coeff: 1.0 - (-1.0 / (0.025 * sr)).exp(),
            expander_gain: 1.0,
            exp_attack_coeff: 1.0 - (-1.0 / (0.002 * sr)).exp(),  // 2 ms fast onset wake-up
            exp_release_coeff: 1.0 - (-1.0 / (0.200 * sr)).exp(), // 200 ms silky non-pumping release
            tail_hold_samples: (0.220 * sr).round() as usize,     // 220 ms protects breaths & soft word tails
            tail_counter: 0,
            hiss_threshold_lin: db_to_linear(-50.0),
            pause_floor_gain: db_to_linear(-12.0),
            deep_silence_floor_gain: db_to_linear(-20.0),
            anti_imaging_lpf,
            chest_trim,
            de_honk,
            silky_air_shelf,
        }
    }

    #[inline]
    pub fn profile(&self) -> VocalPolishProfile {
        self.profile
    }

    /// Resets expander envelope and EQ filter states.
    pub fn reset(&mut self) {
        self.env = 0.0;
        self.expander_gain = 1.0;
        self.tail_counter = 0;
        self.anti_imaging_lpf.reset();
        self.chest_trim.reset();
        self.de_honk.reset();
        self.silky_air_shelf.reset();
    }

    /// Returns the current post-vocoder expander gain in `(0.0, 1.0]`.
    #[inline]
    pub fn current_expander_gain(&self) -> f32 {
        self.expander_gain
    }

    /// Applies female-friendly studio vocal polish EQ and latency-aware post-vocoder de-hiss in place.
    ///
    /// - `input_gate_open`: live state from input `NoiseGate::is_open()` (or `true` if gate disabled)
    /// - `input_silence_active`: live state from `NoiseGate::silence_gate_active()`
    pub fn process_in_place(
        &mut self,
        buf: &mut [f32],
        input_gate_open: bool,
        input_silence_active: bool,
    ) {
        // Pure 100% transparent pass-through: zero EQ coloration, zero expander pumping!
        if self.profile == VocalPolishProfile::Transparent {
            self.expander_gain = 1.0;
            return;
        }

        for s in buf.iter_mut() {
            // 1. Subtle natural studio vocal clarity EQ (zero latency, f64 state)
            let mut y = self.anti_imaging_lpf.process_sample(*s);
            y = self.chest_trim.process_sample(y);
            y = self.de_honk.process_sample(y);
            y = self.silky_air_shelf.process_sample(y);

            // 2. Post-vocoder envelope tracking
            let mag = y.abs();
            if mag > self.env {
                self.env += self.env_attack_coeff * (mag - self.env);
            } else {
                self.env += self.env_release_coeff * (mag - self.env);
            }

            // Hold tail open for 110 ms after input gate closes so Beatrice's algorithmic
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
