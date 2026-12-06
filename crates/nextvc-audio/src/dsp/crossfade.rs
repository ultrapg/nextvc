use std::f32::consts::FRAC_PI_2;

/// Desired signal routing mode between Bypass (clean full-bandwidth 48 kHz)
/// and Converted (neural voice conversion).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixMode {
    Bypass,
    Converted,
}

/// Safe model switching phase implementing Section 10 guarantees:
///
/// 1. `FadingOut`: Smoothly ramps converted output down to 0.0 (~10 ms).
/// 2. `SilentWaitingUnload`: Output is strictly 0.0; ready to drop old model off-thread.
/// 3. `SilentLoading`: Output stays strictly 0.0 while new model loads (**NEVER leaks raw mic!**).
/// 4. `FadingIn`: New model installed; smoothly ramps converted output up (~15 ms).
/// 5. `FailedMuted`: Model load failed; stays safely muted (`0.0`) unless user switches to Bypass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSwitchPhase {
    Normal,
    FadingOut,
    SilentWaitingUnload,
    SilentLoading,
    FadingIn,
    FailedMuted,
}

/// Click-free equal-power crossfader for Conversion <-> Bypass transitions AND
/// safe fade-out / silent-switch / fade-in model switching.
///
/// Hard safety invariant: While `switch_phase != Normal` and target mode is `Converted`,
/// raw unconverted microphone audio is NEVER mixed into the output.
#[derive(Debug, Clone)]
pub struct CrossfadeController {
    /// Crossfade position `t` in `[0.0, 1.0]`: `0.0` = Bypass, `1.0` = Converted.
    mode_t: f32,
    target_mode: MixMode,
    mode_step: f32,

    /// Switch envelope gain in `[0.0, 1.0]` applied to the converted path.
    switch_gain: f32,
    switch_phase: ModelSwitchPhase,
    fade_out_step: f32,
    fade_in_step: f32,
}

impl CrossfadeController {
    /// Creates a new crossfade controller for `sample_rate` (default 48 kHz).
    /// - Bypass <-> Conversion crossfade: 16 ms equal-power raised-cosine
    /// - Model switch fade-out: 10 ms
    /// - Model switch fade-in: 15 ms
    pub fn new(sample_rate: u32, initial_mode: MixMode) -> Self {
        let sr = sample_rate.max(8000) as f32;
        let mode_samples = (0.016 * sr).round().max(1.0);
        let fade_out_samples = (0.010 * sr).round().max(1.0);
        let fade_in_samples = (0.015 * sr).round().max(1.0);

        Self {
            mode_t: match initial_mode {
                MixMode::Bypass => 0.0,
                MixMode::Converted => 1.0,
            },
            target_mode: initial_mode,
            mode_step: 1.0 / mode_samples,
            switch_gain: 1.0,
            switch_phase: ModelSwitchPhase::Normal,
            fade_out_step: 1.0 / fade_out_samples,
            fade_in_step: 1.0 / fade_in_samples,
        }
    }

    #[inline]
    pub fn set_mode(&mut self, mode: MixMode) {
        self.target_mode = mode;
    }

    #[inline]
    pub fn target_mode(&self) -> MixMode {
        self.target_mode
    }

    #[inline]
    pub fn switch_phase(&self) -> ModelSwitchPhase {
        self.switch_phase
    }

    /// Initiates a safe model switch: begins smooth 10 ms fade-out to silence.
    pub fn begin_model_switch(&mut self) {
        if self.switch_gain <= 1e-5 {
            self.switch_gain = 0.0;
            self.switch_phase = ModelSwitchPhase::SilentWaitingUnload;
        } else {
            self.switch_phase = ModelSwitchPhase::FadingOut;
        }
    }

    /// Immediately enters silent unload/load phase (used when no model is currently loaded
    /// or if capture hardware is stalled past the fade-out timeout).
    pub fn begin_immediate_switch(&mut self) {
        self.switch_gain = 0.0;
        self.switch_phase = ModelSwitchPhase::SilentWaitingUnload;
    }

    /// Marks that the old model has been handed off for unloading and the new model is loading.
    pub fn mark_loading(&mut self) {
        self.switch_gain = 0.0;
        self.switch_phase = ModelSwitchPhase::SilentLoading;
    }

    /// Marks that the new model is loaded and initialized; begins smooth 15 ms fade-in.
    pub fn finish_model_switch_ok(&mut self) {
        self.switch_gain = 0.0;
        self.switch_phase = ModelSwitchPhase::FadingIn;
    }

    /// Marks that model loading failed; keeps converted path safely muted at 0.0.
    pub fn finish_model_switch_err(&mut self) {
        self.switch_gain = 0.0;
        self.switch_phase = ModelSwitchPhase::FailedMuted;
    }

    /// Returns true when fade-out has reached complete silence and old model can be unloaded.
    #[inline]
    pub fn ready_to_unload_old_model(&self) -> bool {
        self.switch_phase == ModelSwitchPhase::SilentWaitingUnload
    }

    /// Returns true if the inference converter should currently be paused (during silent switch/failure).
    #[inline]
    pub fn should_pause_inference(&self) -> bool {
        matches!(
            self.switch_phase,
            ModelSwitchPhase::SilentWaitingUnload
                | ModelSwitchPhase::SilentLoading
                | ModelSwitchPhase::FailedMuted
        )
    }

    /// Returns true while the converted audio path is audible or transitioning into/out of audibility.
    #[inline]
    pub fn is_converted_audible(&self) -> bool {
        self.mode_t > 0.0 || self.target_mode == MixMode::Converted
    }

    /// Mixes one sample from `bypass_sample` and `converted_sample`.
    ///
    /// Equal-power crossfade (`cos(t*pi/2)`, `sin(t*pi/2)`) prevents volume dips during
    /// Bypass <-> Conversion toggles, while `switch_gain` ensures zero raw-mic leakage
    /// during model switches (when `target_mode == Converted`, `mode_t` stays at `1.0`,
    /// so `bypass_gain = cos(pi/2) = 0.0` strictly!).
    #[inline]
    pub fn mix_sample(&mut self, bypass_sample: f32, converted_sample: f32) -> f32 {
        // Advance mode crossfade
        match self.target_mode {
            MixMode::Bypass => {
                if self.mode_t > 0.0 {
                    self.mode_t = (self.mode_t - self.mode_step).max(0.0);
                }
            }
            MixMode::Converted => {
                if self.mode_t < 1.0 {
                    self.mode_t = (self.mode_t + self.mode_step).min(1.0);
                }
            }
        }

        // Advance model switch envelope
        match self.switch_phase {
            ModelSwitchPhase::Normal => {
                self.switch_gain = 1.0;
            }
            ModelSwitchPhase::FadingOut => {
                self.switch_gain = (self.switch_gain - self.fade_out_step).max(0.0);
                if self.switch_gain <= 0.0 {
                    self.switch_gain = 0.0;
                    self.switch_phase = ModelSwitchPhase::SilentWaitingUnload;
                }
            }
            ModelSwitchPhase::SilentWaitingUnload
            | ModelSwitchPhase::SilentLoading
            | ModelSwitchPhase::FailedMuted => {
                self.switch_gain = 0.0;
            }
            ModelSwitchPhase::FadingIn => {
                self.switch_gain = (self.switch_gain + self.fade_in_step).min(1.0);
                if self.switch_gain >= 1.0 {
                    self.switch_gain = 1.0;
                    self.switch_phase = ModelSwitchPhase::Normal;
                }
            }
        }

        // Exact endpoints avoid trig rounding noise (e.g. cos(FRAC_PI_2) ~= -4e-8)
        let (bypass_gain, conv_gain) = if self.mode_t <= 0.0 {
            (1.0, 0.0)
        } else if self.mode_t >= 1.0 {
            (0.0, 1.0)
        } else {
            let angle = self.mode_t * FRAC_PI_2;
            (angle.cos(), angle.sin())
        };

        // Smooth raised-cosine shaping on switch envelope
        let shaped_switch = if self.switch_gain <= 0.0 {
            0.0
        } else if self.switch_gain >= 1.0 {
            1.0
        } else {
            0.5 - 0.5 * (self.switch_gain * std::f32::consts::PI).cos()
        };

        bypass_sample * bypass_gain + converted_sample * (conv_gain * shaped_switch)
    }

    /// Mixes `bypass` and `converted` slices into `output` (`len == min of all three`).
    pub fn mix_slices(&mut self, bypass: &[f32], converted: &[f32], output: &mut [f32]) {
        let n = bypass.len().min(converted.len()).min(output.len());
        for i in 0..n {
            output[i] = self.mix_sample(bypass[i], converted[i]);
        }
    }
}
