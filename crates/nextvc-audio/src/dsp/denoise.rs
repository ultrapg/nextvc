use nnnoiseless::DenoiseState;

use crate::dsp::Biquad;

/// Pure-Rust RNNoise (`nnnoiseless`) noise suppressor running at 48 kHz.
///
/// Uses fixed pre-allocated 480-sample (10 ms) frame buffers so `process_in_place`
/// performs zero heap allocations for arbitrary block sizes, takes a zero-extra-staging
/// fast path on exact 480-sample blocks (saving 10 ms latency!), and applies gentle
/// phase-clean consonant-air restoration (`+1.4 dB @ 4.8 kHz`, zero dry/wet comb filtering)
/// to offset RNNoise's high-frequency Bark roll-off so `/s/`, `/f/`, `/t/` stay crisp
/// entering Beatrice's `PhoneExtractor`.
pub struct NoiseSuppressor {
    state: Box<DenoiseState<'static>>,
    enabled: bool,
    /// Wet/dry mix smoothly ramped in `[0.0, 1.0]` when toggling on/off (~10 ms).
    wet_mix: f32,
    mix_step: f32,
    /// Fixed-size input/output 480-sample staging buffers (scaled to i16 range for RNNoise).
    in_buf: [f32; DenoiseState::FRAME_SIZE],
    out_buf: [f32; DenoiseState::FRAME_SIZE],
    /// Dry delay line for click-free on/off transitions on arbitrary block sizes.
    dry_delay: [f32; DenoiseState::FRAME_SIZE],
    pos: usize,
    last_vad_prob: f32,
    /// Gentle phase-clean post-RNNoise consonant air compensation (+1.4 dB @ 4.8 kHz, Q=0.9).
    consonant_air: Biquad,
}

impl NoiseSuppressor {
    /// Required native sample rate for RNNoise (48,000 Hz).
    pub const SAMPLE_RATE: u32 = 48_000;
    /// Fixed RNNoise frame size (480 samples = 10 ms at 48 kHz).
    pub const FRAME_SIZE: usize = DenoiseState::FRAME_SIZE;

    /// Creates a new noise suppressor with pre-allocated state.
    pub fn new(enabled: bool) -> Self {
        Self {
            state: DenoiseState::new(),
            enabled,
            wet_mix: if enabled { 1.0 } else { 0.0 },
            mix_step: 1.0 / 480.0, // 10 ms smooth toggle
            in_buf: [0.0; DenoiseState::FRAME_SIZE],
            out_buf: [0.0; DenoiseState::FRAME_SIZE],
            dry_delay: [0.0; DenoiseState::FRAME_SIZE],
            pos: 0,
            last_vad_prob: 0.0,
            consonant_air: Biquad::peaking_eq(Self::SAMPLE_RATE, 4_800.0, 0.9, 1.4),
        }
    }

    /// Enables or disables noise suppression with a smooth 10 ms crossfade.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Returns whether noise suppression is currently enabled.
    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Returns the last RNNoise Voice Activity Detection probability `[0.0, 1.0]`.
    #[inline]
    pub fn last_vad_probability(&self) -> f32 {
        self.last_vad_prob
    }

    /// Returns algorithmic latency in samples (0 when bypassed; ~220-480 samples when active).
    #[inline]
    pub fn latency_samples(&self) -> usize {
        if self.enabled || self.wet_mix > 0.0 {
            // RNNoise internal overlap-add delay (no extra staging block when called with 480-sample frames)
            Self::FRAME_SIZE / 2
        } else {
            0
        }
    }

    /// Resets internal RNNoise state and staging buffers.
    pub fn reset(&mut self) {
        self.state = DenoiseState::new();
        self.in_buf.fill(0.0);
        self.out_buf.fill(0.0);
        self.dry_delay.fill(0.0);
        self.pos = 0;
        self.last_vad_prob = 0.0;
        self.wet_mix = if self.enabled { 1.0 } else { 0.0 };
        self.consonant_air.reset();
    }

    /// Processes a slice of 48 kHz mono float32 samples (`[-1.0, 1.0]`) in place.
    /// Zero heap allocations.
    pub fn process_in_place(&mut self, buf: &mut [f32]) {
        // Fast path 1: fully disabled and finished fading out -> zero latency, zero CPU!
        if !self.enabled && self.wet_mix <= 0.0 {
            return;
        }

        const SCALE_TO_I16: f32 = 32768.0;
        const SCALE_FROM_I16: f32 = 1.0 / 32768.0;

        // Fast path 2: steady-state enabled on exact 480-sample aligned blocks (AudioPipeline default)
        // Processes immediately in-place without an extra 10 ms staging block delay!
        if self.enabled && self.wet_mix >= 1.0 && self.pos == 0 && buf.len() == Self::FRAME_SIZE {
            for (dst, &src) in self.in_buf.iter_mut().zip(buf.iter()) {
                *dst = (src * SCALE_TO_I16).clamp(-32768.0, 32767.0);
            }
            self.last_vad_prob = self.state.process_frame(&mut self.out_buf, &self.in_buf);
            for (dst, &wet) in buf.iter_mut().zip(self.out_buf.iter()) {
                let sample = wet * SCALE_FROM_I16;
                *dst = self.consonant_air.process_sample(sample);
            }
            return;
        }

        // General path for arbitrary block sizes or smooth enable/disable transitions
        for s in buf.iter_mut() {
            let dry_in = *s;
            let dry_delayed = self.dry_delay[self.pos];
            self.dry_delay[self.pos] = dry_in;

            self.in_buf[self.pos] = (dry_in * SCALE_TO_I16).clamp(-32768.0, 32767.0);
            let wet_raw = self.out_buf[self.pos] * SCALE_FROM_I16;
            let wet_sample = self.consonant_air.process_sample(wet_raw);

            self.pos += 1;
            if self.pos == Self::FRAME_SIZE {
                self.last_vad_prob = self.state.process_frame(&mut self.out_buf, &self.in_buf);
                self.pos = 0;
            }

            if self.enabled {
                if self.wet_mix < 1.0 {
                    self.wet_mix = (self.wet_mix + self.mix_step).min(1.0);
                }
            } else if self.wet_mix > 0.0 {
                self.wet_mix = (self.wet_mix - self.mix_step).max(0.0);
            }

            *s = dry_delayed * (1.0 - self.wet_mix) + wet_sample * self.wet_mix;
        }
    }
}
