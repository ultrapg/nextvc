use crate::dsp::db_to_linear;

/// Hysteresis offset below open threshold (in dB) to prevent chattering on quiet consonants.
const HYSTERESIS_DB: f32 = 6.0;
/// Minimum sustained closed duration (ms) before signaling `silence_gate_active` to inference.
const SILENCE_INFERENCE_DELAY_MS: f32 = 350.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GateState {
    Closed,
    Open,
    Holding,
}

/// Smooth noise gate with attack/hold/release envelope and hysteresis.
///
/// Exports both `is_open()` (UI indicator) and `silence_gate_active()` (power-saving
/// silence hint for CPU/GPU inference that guarantees instant wake-up on speech onset).
#[derive(Debug, Clone)]
pub struct NoiseGate {
    sample_rate: u32,
    enabled: bool,
    open_threshold_lin: f32,
    close_threshold_lin: f32,

    // Envelope detector
    env: f32,
    env_attack_coeff: f32,
    env_release_coeff: f32,

    // Gain smoother
    gain: f32,
    gain_attack_coeff: f32,
    gain_release_coeff: f32,

    // State machine
    state: GateState,
    hold_samples: usize,
    hold_counter: usize,

    // Sustained silence tracking for inference power-saving
    closed_samples: usize,
    silence_delay_samples: usize,
}

impl NoiseGate {
    /// Creates a new noise gate configured for `sample_rate`.
    pub fn new(sample_rate: u32, enabled: bool, threshold_db: f32) -> Self {
        let sr = sample_rate.max(8000) as f32;
        let mut gate = Self {
            sample_rate: sample_rate.max(8000),
            enabled,
            open_threshold_lin: 0.0,
            close_threshold_lin: 0.0,
            env: 0.0,
            env_attack_coeff: 1.0 - (-1.0 / (0.001 * sr)).exp(),
            env_release_coeff: 1.0 - (-1.0 / (0.015 * sr)).exp(),
            gain: if enabled { 0.0 } else { 1.0 },
            gain_attack_coeff: 1.0 - (-1.0 / (0.008 * sr)).exp(), // ~8 ms silky broadcast attack
            gain_release_coeff: 1.0 - (-1.0 / (0.060 * sr)).exp(), // ~220 ms smooth broadcast fade (~-32 dB in 220 ms)
            state: if enabled {
                GateState::Closed
            } else {
                GateState::Open
            },
            hold_samples: (0.280 * sr).round() as usize, // 280 ms hold preserves breaths & word tails
            hold_counter: 0,
            closed_samples: 0,
            silence_delay_samples: ((SILENCE_INFERENCE_DELAY_MS / 1000.0) * sr).round() as usize,
        };
        gate.set_threshold_db(threshold_db);
        gate
    }

    /// Enables or disables the noise gate (smoothly ramps gain to 1.0 when disabled).
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.state = GateState::Open;
            self.closed_samples = 0;
        }
    }

    /// Sets the opening threshold in dBFS (clamped to `[-80.0, 0.0]`).
    /// The closing threshold is automatically placed 4 dB lower for hysteresis.
    pub fn set_threshold_db(&mut self, threshold_db: f32) {
        let clamped = if threshold_db.is_finite() {
            threshold_db.clamp(-80.0, 0.0)
        } else {
            -45.0
        };
        self.open_threshold_lin = db_to_linear(clamped);
        self.close_threshold_lin = db_to_linear((clamped - HYSTERESIS_DB).max(-96.0));
    }

    /// Resets envelope and gate state.
    pub fn reset(&mut self) {
        self.env = 0.0;
        self.hold_counter = 0;
        self.closed_samples = 0;
        if self.enabled {
            self.gain = 0.0;
            self.state = GateState::Closed;
        } else {
            self.gain = 1.0;
            self.state = GateState::Open;
        }
    }

    /// Returns true if the gate is currently open (passing audio).
    #[inline]
    pub fn is_open(&self) -> bool {
        !self.enabled || self.state != GateState::Closed || self.gain > 0.05
    }

    /// Returns true when the gate has been fully closed for a sustained quiet period,
    /// allowing CPU/GPU inference to safely engage silence power-saving mode.
    #[inline]
    pub fn silence_gate_active(&self) -> bool {
        self.enabled
            && self.state == GateState::Closed
            && self.gain < 0.002
            && self.closed_samples >= self.silence_delay_samples
    }

    /// Returns the current gate gain in `[0.0, 1.0]`.
    #[inline]
    pub fn current_gain(&self) -> f32 {
        self.gain
    }

    /// Returns configured sample rate.
    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Processes a mono audio buffer in place without allocating.
    pub fn process_in_place(&mut self, buf: &mut [f32]) {
        if !self.enabled {
            // Smoothly ramp back to unity gain if recently disabled.
            if self.gain < 0.9999 {
                for s in buf.iter_mut() {
                    self.gain += self.gain_attack_coeff * (1.0 - self.gain);
                    *s *= self.gain;
                }
            } else {
                self.gain = 1.0;
            }
            self.closed_samples = 0;
            return;
        }

        for s in buf.iter_mut() {
            let level = s.abs();
            // Fast-attack, smooth-release peak envelope follower
            if level > self.env {
                self.env += self.env_attack_coeff * (level - self.env);
            } else {
                self.env += self.env_release_coeff * (level - self.env);
            }

            match self.state {
                GateState::Closed => {
                    if self.env >= self.open_threshold_lin {
                        self.state = GateState::Open;
                        self.hold_counter = self.hold_samples;
                        self.closed_samples = 0;
                    } else if self.gain < 0.002 {
                        self.closed_samples = self.closed_samples.saturating_add(1);
                    }
                }
                GateState::Open => {
                    if self.env < self.close_threshold_lin {
                        self.state = GateState::Holding;
                        self.hold_counter = self.hold_samples;
                    }
                }
                GateState::Holding => {
                    if self.env >= self.close_threshold_lin {
                        self.state = GateState::Open;
                        self.hold_counter = self.hold_samples;
                    } else if self.hold_counter > 0 {
                        self.hold_counter -= 1;
                    } else {
                        self.state = GateState::Closed;
                        self.closed_samples = 0;
                    }
                }
            }

            let target = if self.state == GateState::Closed {
                0.0
            } else {
                1.0
            };

            if target > self.gain {
                self.gain += self.gain_attack_coeff * (target - self.gain);
            } else {
                self.gain += self.gain_release_coeff * (target - self.gain);
                if self.gain < 1e-6 {
                    self.gain = 0.0;
                }
            }

            *s *= self.gain;
        }
    }
}
