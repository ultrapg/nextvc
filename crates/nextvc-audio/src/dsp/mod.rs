pub mod crossfade;
pub mod denoise;
pub mod filter;
pub mod gain;
pub mod leveler;
pub mod limiter;
pub mod meter;
pub mod noise_gate;
pub mod polish;
pub mod resampler;

pub use crossfade::{CrossfadeController, MixMode, ModelSwitchPhase};
pub use denoise::NoiseSuppressor;
pub use filter::{Biquad, HighPassFilter};
pub use gain::GainSmoother;
pub use leveler::VocalAutoLeveler;
pub use limiter::SoftKneeLimiter;
pub use meter::{AtomicLevelMeter, LevelMeterProcessor, LevelSnapshot};
pub use noise_gate::NoiseGate;
pub use polish::PostVocoderPolish;
pub use resampler::{ResamplerQuality, StreamingResampler};

/// Minimum represented dB floor for meters and silence thresholds.
pub const MIN_DB: f32 = -96.0;

/// Maximum peak ceiling (-0.1 dBFS in linear amplitude: 10^(-0.1/20) ~= 0.988553).
/// We use 0.9885 to guarantee strictly <= -0.1 dBFS after float rounding.
pub const LIMITER_CEILING_LINEAR: f32 = 0.9885;

/// Converts decibels to linear amplitude gain.
#[inline]
pub fn db_to_linear(db: f32) -> f32 {
    if !db.is_finite() {
        return 1.0;
    }
    10.0_f32.powf(db * 0.05)
}

/// Converts a linear amplitude (>= 0.0) to dBFS clamped to `[MIN_DB, 0.0]`.
#[inline]
pub fn linear_to_db(linear: f32) -> f32 {
    if !linear.is_finite() || linear <= 1e-5 {
        return MIN_DB;
    }
    (20.0 * linear.log10()).clamp(MIN_DB, 0.0)
}

/// Replaces NaN / Inf / subnormal samples with 0.0.
#[inline]
pub fn sanitize_sample(x: f32) -> f32 {
    if x.is_finite() && x.abs() >= 1e-30 {
        x
    } else {
        0.0
    }
}
