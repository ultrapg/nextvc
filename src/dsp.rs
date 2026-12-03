use std::collections::VecDeque;
use std::f32::consts::PI;

use nnnoiseless::DenoiseState;

use crate::inference::{AcousticInference, InferenceSnapshot};
use crate::neural::{AiBlockMode, EngineMode, SwiftF0Session};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputVoice {
    Male,
    Female,
    Auto,
}

impl InputVoice {
    pub fn f0_bounds(self) -> (f32, f32) {
        match self {
            InputVoice::Male => (65.0, 250.0),
            InputVoice::Female => (130.0, 430.0),
            InputVoice::Auto => (65.0, 430.0),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            InputVoice::Male => "Male",
            InputVoice::Female => "Female",
            InputVoice::Auto => "Auto",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetVoice {
    Male,
    Female,
    Natural,
}

impl TargetVoice {
    pub fn label(self) -> &'static str {
        match self {
            TargetVoice::Male => "Male",
            TargetVoice::Female => "Female",
            TargetVoice::Natural => "Natural",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceStyle {
    SoftFemale,
    ClearFemale,
    Androgynous,
    WarmMale,
    DeepMale,
}

impl VoiceStyle {
    pub fn label(self) -> &'static str {
        match self {
            VoiceStyle::SoftFemale => "Soft F",
            VoiceStyle::ClearFemale => "Clear F",
            VoiceStyle::Androgynous => "Androg.",
            VoiceStyle::WarmMale => "Warm M",
            VoiceStyle::DeepMale => "Deep M",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceParams {
    pub input_voice: InputVoice,
    pub target_voice: TargetVoice,
    pub pitch_semitones: f32,
    pub formant_ratio: f32,
    pub timbre: f32,
    pub breathiness: f32,
    pub realism: f32,
    pub gender_intensity: f32,
    pub target_center_hz: f32,
    pub intonation: f32,
    pub glottal_softness: f32,
    pub vocal_tract_strength: f32,
    pub chest_eq_db: f32,
    pub presence_eq_db: f32,
    pub deesser: f32,
    pub high_pass_hz: f32,
    pub voicing_threshold: f32,
    pub mix: f32,
    pub denoise_strength: f32,
    pub harmonic_split_hz: f32,
    pub air_preserve: f32,
    pub f1_shift: f32,
    pub f2_shift: f32,
    pub f3_shift: f32,
    pub formant_softness: f32,
    pub grain_interp: f32,
    pub glottal_phase: f32,
    pub humanize: f32,
    pub fry_recovery: f32,
    pub engine_mode: EngineMode,
    pub ai_block_mode: AiBlockMode,
    pub neural_strength: f32,
    pub use_swift_f0: bool,
    pub ai_silence_skip: bool,
    pub voice_style: Option<VoiceStyle>,
}

impl Default for VoiceParams {
    fn default() -> Self {
        Self::from_config(InputVoice::Male, TargetVoice::Female)
    }
}

impl VoiceParams {
    pub fn from_config(input: InputVoice, target: TargetVoice) -> Self {
        match (input, target) {
            (InputVoice::Male, TargetVoice::Female) => Self {
                input_voice: input,
                target_voice: target,
                pitch_semitones: 9.5,
                formant_ratio: 1.18,
                timbre: 0.38,
                breathiness: 0.07,
                realism: 0.0,
                gender_intensity: 1.0,
                target_center_hz: 212.0,
                intonation: 1.12,
                glottal_softness: 7.5,
                vocal_tract_strength: 1.0,
                chest_eq_db: 0.0,
                presence_eq_db: 0.0,
                deesser: 0.65,
                high_pass_hz: 80.0,
                voicing_threshold: 0.42,
                mix: 1.0,
                denoise_strength: 0.0,
                harmonic_split_hz: 4100.0,
                air_preserve: 0.72,
                f1_shift: -0.01,
                f2_shift: 0.05,
                f3_shift: 0.03,
                formant_softness: 0.45,
                grain_interp: 1.0,
                glottal_phase: 0.72,
                humanize: 0.35,
                fry_recovery: 0.45,
                engine_mode: EngineMode::NeuralAi,
                ai_block_mode: AiBlockMode::Balanced,
                neural_strength: 1.0,
                use_swift_f0: true,
                ai_silence_skip: true,
                voice_style: None,
            },
            (InputVoice::Female, TargetVoice::Male) => Self {
                input_voice: input,
                target_voice: target,
                pitch_semitones: -7.5,
                formant_ratio: 0.85,
                timbre: -0.36,
                breathiness: 0.0,
                realism: 0.0,
                gender_intensity: 1.0,
                target_center_hz: 115.0,
                intonation: 0.88,
                glottal_softness: -1.5,
                vocal_tract_strength: 1.0,
                chest_eq_db: 0.0,
                presence_eq_db: 0.0,
                deesser: 0.30,
                high_pass_hz: 80.0,
                voicing_threshold: 0.42,
                mix: 1.0,
                denoise_strength: 0.0,
                harmonic_split_hz: 3600.0,
                air_preserve: 0.65,
                f1_shift: 0.02,
                f2_shift: -0.04,
                f3_shift: -0.02,
                formant_softness: 0.10,
                grain_interp: 1.0,
                glottal_phase: 0.0,
                humanize: 0.35,
                fry_recovery: 0.40,
                engine_mode: EngineMode::NeuralAi,
                ai_block_mode: AiBlockMode::Balanced,
                neural_strength: 1.0,
                use_swift_f0: true,
                ai_silence_skip: true,
                voice_style: None,
            },
            (InputVoice::Auto, TargetVoice::Female) => Self {
                input_voice: input,
                target_voice: target,
                pitch_semitones: 8.5,
                formant_ratio: 1.16,
                timbre: 0.32,
                breathiness: 0.06,
                realism: 0.0,
                gender_intensity: 1.0,
                target_center_hz: 210.0,
                intonation: 1.12,
                glottal_softness: 7.0,
                vocal_tract_strength: 1.0,
                chest_eq_db: 0.0,
                presence_eq_db: 0.0,
                deesser: 0.65,
                high_pass_hz: 80.0,
                voicing_threshold: 0.42,
                mix: 1.0,
                denoise_strength: 0.0,
                harmonic_split_hz: 4100.0,
                air_preserve: 0.72,
                f1_shift: -0.01,
                f2_shift: 0.04,
                f3_shift: 0.02,
                formant_softness: 0.42,
                grain_interp: 1.0,
                glottal_phase: 0.70,
                humanize: 0.35,
                fry_recovery: 0.45,
                engine_mode: EngineMode::NeuralAi,
                ai_block_mode: AiBlockMode::Balanced,
                neural_strength: 1.0,
                use_swift_f0: true,
                ai_silence_skip: true,
                voice_style: None,
            },
            (InputVoice::Auto, TargetVoice::Male) => Self {
                input_voice: input,
                target_voice: target,
                pitch_semitones: -6.5,
                formant_ratio: 0.87,
                timbre: -0.28,
                breathiness: 0.0,
                realism: 0.0,
                gender_intensity: 1.0,
                target_center_hz: 115.0,
                intonation: 0.88,
                glottal_softness: -1.5,
                vocal_tract_strength: 1.0,
                chest_eq_db: 0.0,
                presence_eq_db: 0.0,
                deesser: 0.30,
                high_pass_hz: 80.0,
                voicing_threshold: 0.42,
                mix: 1.0,
                denoise_strength: 0.0,
                harmonic_split_hz: 3600.0,
                air_preserve: 0.65,
                f1_shift: 0.02,
                f2_shift: -0.04,
                f3_shift: -0.02,
                formant_softness: 0.10,
                grain_interp: 1.0,
                glottal_phase: 0.0,
                humanize: 0.35,
                fry_recovery: 0.40,
                engine_mode: EngineMode::NeuralAi,
                ai_block_mode: AiBlockMode::Balanced,
                neural_strength: 1.0,
                use_swift_f0: true,
                ai_silence_skip: true,
                voice_style: None,
            },
            (_, TargetVoice::Natural)
            | (InputVoice::Male, TargetVoice::Male)
            | (InputVoice::Female, TargetVoice::Female) => Self {
                input_voice: input,
                target_voice: target,
                pitch_semitones: 0.0,
                formant_ratio: 1.0,
                timbre: 0.0,
                breathiness: 0.0,
                realism: 0.0,
                gender_intensity: 0.0,
                target_center_hz: 155.0,
                intonation: 1.0,
                glottal_softness: 2.0,
                vocal_tract_strength: 1.0,
                chest_eq_db: 0.0,
                presence_eq_db: 0.0,
                deesser: 0.0,
                high_pass_hz: 80.0,
                voicing_threshold: 0.42,
                mix: 1.0,
                denoise_strength: 0.0,
                harmonic_split_hz: 3400.0,
                air_preserve: 0.0,
                f1_shift: 0.0,
                f2_shift: 0.0,
                f3_shift: 0.0,
                formant_softness: 0.0,
                grain_interp: 1.0,
                glottal_phase: 0.0,
                humanize: 0.0,
                fry_recovery: 0.0,
                engine_mode: EngineMode::NeuralAi,
                ai_block_mode: AiBlockMode::Balanced,
                neural_strength: 0.0,
                use_swift_f0: true,
                ai_silence_skip: true,
                voice_style: None,
            },
        }
    }

    pub fn from_style(input: InputVoice, style: VoiceStyle) -> Self {
        let mut p = match style {
            VoiceStyle::SoftFemale => {
                let mut p = Self::from_config(input, TargetVoice::Female);
                p.pitch_semitones = 10.0;
                p.formant_ratio = 1.20;
                p.timbre = 0.42;
                p.breathiness = 0.10;
                p.target_center_hz = 222.0;
                p.intonation = 1.18;
                p.glottal_softness = 8.5;
                p.vocal_tract_strength = 1.15;
                p.deesser = 0.70;
                p.air_preserve = 0.70;
                p.f1_shift = -0.02;
                p.f2_shift = 0.06;
                p.f3_shift = 0.03;
                p.formant_softness = 0.55;
                p.glottal_phase = 0.75;
                p.fry_recovery = 0.50;
                p.gender_intensity = 1.12;
                p
            }
            VoiceStyle::ClearFemale => {
                let mut p = Self::from_config(input, TargetVoice::Female);
                p.pitch_semitones = 9.2;
                p.formant_ratio = 1.17;
                p.timbre = 0.35;
                p.breathiness = 0.06;
                p.target_center_hz = 208.0;
                p.intonation = 1.10;
                p.glottal_softness = 6.5;
                p.vocal_tract_strength = 1.0;
                p.deesser = 0.65;
                p.air_preserve = 0.78;
                p.f1_shift = -0.01;
                p.f2_shift = 0.05;
                p.f3_shift = 0.03;
                p.formant_softness = 0.42;
                p.glottal_phase = 0.60;
                p.fry_recovery = 0.45;
                p.gender_intensity = 1.00;
                p
            }
            VoiceStyle::Androgynous => {
                let (target, pitch, formant) = match input {
                    InputVoice::Male => (TargetVoice::Female, 3.5, 1.08),
                    InputVoice::Female => (TargetVoice::Male, -3.5, 0.93),
                    InputVoice::Auto => (TargetVoice::Female, 2.0, 1.05),
                };
                let mut p = Self::from_config(input, target);
                p.pitch_semitones = pitch;
                p.formant_ratio = formant;
                p.timbre = 0.05;
                p.breathiness = 0.03;
                p.target_center_hz = 162.0;
                p.intonation = 1.02;
                p.glottal_softness = 3.5;
                p.vocal_tract_strength = 0.65;
                p.deesser = 0.35;
                p.harmonic_split_hz = 4000.0;
                p.air_preserve = 0.40;
                p.f1_shift = 0.0;
                p.f2_shift = 0.02;
                p.f3_shift = 0.0;
                p.formant_softness = 0.25;
                p.glottal_phase = 0.30;
                p.fry_recovery = 0.50;
                p.gender_intensity = 0.50;
                p
            }
            VoiceStyle::WarmMale => {
                let mut p = Self::from_config(input, TargetVoice::Male);
                p.pitch_semitones = -7.5;
                p.formant_ratio = 0.83;
                p.timbre = -0.38;
                p.breathiness = 0.0;
                p.target_center_hz = 120.0;
                p.intonation = 0.90;
                p.glottal_softness = -1.0;
                p.vocal_tract_strength = 1.0;
                p.deesser = 0.25;
                p.air_preserve = 0.35;
                p.f1_shift = 0.02;
                p.f2_shift = -0.05;
                p.f3_shift = -0.02;
                p.formant_softness = 0.10;
                p.glottal_phase = 0.0;
                p.fry_recovery = 0.40;
                p.gender_intensity = 1.00;
                p
            }
            VoiceStyle::DeepMale => {
                let mut p = Self::from_config(input, TargetVoice::Male);
                p.pitch_semitones = -9.5;
                p.formant_ratio = 0.78;
                p.timbre = -0.55;
                p.breathiness = 0.0;
                p.target_center_hz = 100.0;
                p.intonation = 0.82;
                p.glottal_softness = -3.0;
                p.vocal_tract_strength = 1.25;
                p.deesser = 0.20;
                p.air_preserve = 0.30;
                p.f1_shift = 0.04;
                p.f2_shift = -0.07;
                p.f3_shift = -0.04;
                p.formant_softness = 0.05;
                p.glottal_phase = 0.0;
                p.fry_recovery = 0.30;
                p.gender_intensity = 1.20;
                p
            }
        };
        p.voice_style = Some(style);
        p
    }

    /// Scales gender-characterizing acoustic parameters according to `Femaleness` / `Maleness`
    /// intensity in `[0.0, 1.5]` (`1.0` = target preset default).
    pub fn apply_gender_intensity(&mut self, intensity: f32) {
        let g = intensity.clamp(0.0, 1.5);
        self.gender_intensity = g;
        if self.target_voice == TargetVoice::Natural {
            return;
        }
        let (
            base_pitch,
            base_formant,
            base_timbre,
            base_breath,
            base_f1,
            base_f2,
            base_f3,
            base_f_soft,
            base_g_phase,
        ) = match (self.input_voice, self.target_voice) {
            (InputVoice::Female, TargetVoice::Female) => {
                (2.5, 1.08, 0.25, 0.07, -0.01, 0.05, 0.02, 0.35, 0.45)
            }
            (InputVoice::Male, TargetVoice::Male) => {
                (-3.0, 0.92, -0.25, 0.0, 0.01, -0.04, -0.02, 0.10, 0.0)
            }
            _ => {
                let b = Self::from_config(self.input_voice, self.target_voice);
                (
                    b.pitch_semitones,
                    b.formant_ratio,
                    b.timbre,
                    b.breathiness,
                    b.f1_shift,
                    b.f2_shift,
                    b.f3_shift,
                    b.formant_softness,
                    b.glottal_phase,
                )
            }
        };

        self.pitch_semitones = (base_pitch * g).clamp(-12.0, 12.0);
        self.formant_ratio = (1.0 + (base_formant - 1.0) * g).clamp(0.74, 1.26);
        self.timbre = (base_timbre * g).clamp(-1.0, 1.0);
        self.breathiness = (base_breath * g).clamp(0.0, 0.30);
        self.f1_shift = (base_f1 * g).clamp(-0.15, 0.15);
        self.f2_shift = (base_f2 * g).clamp(-0.15, 0.18);
        self.f3_shift = (base_f3 * g).clamp(-0.15, 0.15);
        self.formant_softness = (base_f_soft * g.min(1.25)).clamp(0.0, 1.0);
        self.glottal_phase = (base_g_phase * g.min(1.25)).clamp(0.0, 1.0);
    }

    pub fn is_neutral(&self) -> bool {
        self.pitch_semitones.abs() < 0.05
            && (self.formant_ratio - 1.0).abs() < 0.005
            && self.timbre.abs() < 0.01
            && self.breathiness < 0.005
            && self.chest_eq_db.abs() < 0.05
            && self.presence_eq_db.abs() < 0.05
            && self.deesser < 0.01
            && self.denoise_strength < 0.01
            && self.f1_shift.abs() < 0.005
            && self.f2_shift.abs() < 0.005
            && self.f3_shift.abs() < 0.005
            && self.neural_strength < 0.01
            && self.gender_intensity < 0.01
    }
}

/// Direct Form II Transposed Biquad filter.
/// Updating coefficients leaves filter state (`z1`, `z2`) intact for click-free modulation.
#[derive(Debug, Clone)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Default for Biquad {
    fn default() -> Self {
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
}

impl Biquad {
    pub fn high_pass(sample_rate: f32, freq: f32, q: f32) -> Self {
        let mut b = Self::default();
        b.set_high_pass(sample_rate, freq, q);
        b
    }

    pub fn low_pass(sample_rate: f32, freq: f32, q: f32) -> Self {
        let mut b = Self::default();
        b.set_low_pass(sample_rate, freq, q);
        b
    }

    pub fn low_shelf(sample_rate: f32, freq: f32, q: f32, db_gain: f32) -> Self {
        let mut b = Self::default();
        b.set_low_shelf(sample_rate, freq, q, db_gain);
        b
    }

    pub fn high_shelf(sample_rate: f32, freq: f32, q: f32, db_gain: f32) -> Self {
        let mut b = Self::default();
        b.set_high_shelf(sample_rate, freq, q, db_gain);
        b
    }

    pub fn band_pass(sample_rate: f32, freq: f32, q: f32) -> Self {
        let mut b = Self::default();
        b.set_band_pass(sample_rate, freq, q);
        b
    }

    pub fn peaking_eq(sample_rate: f32, freq: f32, q: f32, db_gain: f32) -> Self {
        let mut b = Self::default();
        b.set_peaking_eq(sample_rate, freq, q, db_gain);
        b
    }

    pub fn set_high_pass(&mut self, sample_rate: f32, freq: f32, q: f32) {
        let w0 = 2.0 * PI * (freq / sample_rate).clamp(0.0001, 0.49);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha;
        self.b0 = ((1.0 + cos_w0) * 0.5) / a0;
        self.b1 = -(1.0 + cos_w0) / a0;
        self.b2 = ((1.0 + cos_w0) * 0.5) / a0;
        self.a1 = (-2.0 * cos_w0) / a0;
        self.a2 = (1.0 - alpha) / a0;
    }

    pub fn set_low_pass(&mut self, sample_rate: f32, freq: f32, q: f32) {
        let w0 = 2.0 * PI * (freq / sample_rate).clamp(0.0001, 0.49);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha;
        self.b0 = ((1.0 - cos_w0) * 0.5) / a0;
        self.b1 = (1.0 - cos_w0) / a0;
        self.b2 = ((1.0 - cos_w0) * 0.5) / a0;
        self.a1 = (-2.0 * cos_w0) / a0;
        self.a2 = (1.0 - alpha) / a0;
    }

    pub fn set_band_pass(&mut self, sample_rate: f32, freq: f32, q: f32) {
        let w0 = 2.0 * PI * (freq / sample_rate).clamp(0.0001, 0.49);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha;
        self.b0 = alpha / a0;
        self.b1 = 0.0;
        self.b2 = -alpha / a0;
        self.a1 = (-2.0 * cos_w0) / a0;
        self.a2 = (1.0 - alpha) / a0;
    }

    pub fn set_low_shelf(&mut self, sample_rate: f32, freq: f32, q: f32, db_gain: f32) {
        if db_gain.abs() < 0.01 {
            self.set_unity();
            return;
        }
        let a = 10.0_f32.powf(db_gain / 40.0);
        let w0 = 2.0 * PI * (freq / sample_rate).clamp(0.0001, 0.49);
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q.max(0.1));
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        self.b0 = (a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) / a0;
        self.b1 = (2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0)) / a0;
        self.b2 = (a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) / a0;
        self.a1 = (-2.0 * ((a - 1.0) + (a + 1.0) * cos_w0)) / a0;
        self.a2 = ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha) / a0;
    }

    pub fn set_high_shelf(&mut self, sample_rate: f32, freq: f32, q: f32, db_gain: f32) {
        if db_gain.abs() < 0.01 {
            self.set_unity();
            return;
        }
        let a = 10.0_f32.powf(db_gain / 40.0);
        let w0 = 2.0 * PI * (freq / sample_rate).clamp(0.0001, 0.49);
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q.max(0.1));
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        self.b0 = (a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) / a0;
        self.b1 = (-2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)) / a0;
        self.b2 = (a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) / a0;
        self.a1 = (2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)) / a0;
        self.a2 = ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha) / a0;
    }

    pub fn set_peaking_eq(&mut self, sample_rate: f32, freq: f32, q: f32, db_gain: f32) {
        if db_gain.abs() < 0.01 {
            self.set_unity();
            return;
        }
        let a = 10.0_f32.powf(db_gain / 40.0);
        let w0 = 2.0 * PI * (freq / sample_rate).clamp(0.0001, 0.49);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha / a;
        self.b0 = (1.0 + alpha * a) / a0;
        self.b1 = (-2.0 * cos_w0) / a0;
        self.b2 = (1.0 - alpha * a) / a0;
        self.a1 = (-2.0 * cos_w0) / a0;
        self.a2 = (1.0 - alpha / a) / a0;
    }

    fn set_unity(&mut self) {
        self.b0 = 1.0;
        self.b1 = 0.0;
        self.b2 = 0.0;
        self.a1 = 0.0;
        self.a2 = 0.0;
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// Cytomic Topology-Preserving Transform (TPT) State Variable Filter.
/// Unconditionally stable and click-free under rapid frequency/Q/gain modulation.
#[derive(Debug, Clone)]
pub struct SvfFilter {
    a1: f32,
    a2: f32,
    a3: f32,
    m0: f32,
    m1: f32,
    m2: f32,
    ic1eq: f32,
    ic2eq: f32,
}

impl Default for SvfFilter {
    fn default() -> Self {
        Self {
            a1: 0.0,
            a2: 0.0,
            a3: 0.0,
            m0: 1.0,
            m1: 0.0,
            m2: 0.0,
            ic1eq: 0.0,
            ic2eq: 0.0,
        }
    }
}

impl SvfFilter {
    pub fn low_pass(sample_rate: f32, freq: f32, q: f32) -> Self {
        let mut f = Self::default();
        f.set_low_pass(sample_rate, freq, q);
        f
    }

    pub fn set_low_pass(&mut self, sample_rate: f32, freq: f32, q: f32) {
        let fc = freq.clamp(20.0, sample_rate * 0.45);
        let q = q.max(0.25);
        let g = (PI * fc / sample_rate).tan();
        let k = 1.0 / q;
        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
        self.m0 = 0.0;
        self.m1 = 0.0;
        self.m2 = 1.0;
    }

    pub fn set_high_pass(&mut self, sample_rate: f32, freq: f32, q: f32) {
        let fc = freq.clamp(20.0, sample_rate * 0.45);
        let q = q.max(0.25);
        let g = (PI * fc / sample_rate).tan();
        let k = 1.0 / q;
        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
        self.m0 = 1.0;
        self.m1 = -k;
        self.m2 = -1.0;
    }

    pub fn set_band_pass(&mut self, sample_rate: f32, freq: f32, q: f32) {
        let fc = freq.clamp(20.0, sample_rate * 0.45);
        let q = q.max(0.25);
        let g = (PI * fc / sample_rate).tan();
        let k = 1.0 / q;
        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
        self.m0 = 0.0;
        self.m1 = k;
        self.m2 = 0.0;
    }

    pub fn set_peaking_eq(&mut self, sample_rate: f32, freq: f32, q: f32, db_gain: f32) {
        if db_gain.abs() < 0.01 {
            let fc = freq.clamp(20.0, sample_rate * 0.45);
            let q = q.max(0.25);
            let g = (PI * fc / sample_rate).tan();
            let k = 1.0 / q;
            self.a1 = 1.0 / (1.0 + g * (g + k));
            self.a2 = g * self.a1;
            self.a3 = g * self.a2;
            self.m0 = 1.0;
            self.m1 = 0.0;
            self.m2 = 0.0;
            return;
        }
        let a = 10.0_f32.powf(db_gain / 40.0);
        let fc = freq.clamp(20.0, sample_rate * 0.45);
        let q = q.max(0.25);
        let g = (PI * fc / sample_rate).tan();
        let k = 1.0 / (q * a);
        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
        self.m0 = 1.0;
        self.m1 = k * (a * a - 1.0);
        self.m2 = 0.0;
    }

    pub fn set_low_shelf(&mut self, sample_rate: f32, freq: f32, q: f32, db_gain: f32) {
        if db_gain.abs() < 0.01 {
            self.set_peaking_eq(sample_rate, freq, q, 0.0);
            return;
        }
        let a = 10.0_f32.powf(db_gain / 40.0);
        let fc = freq.clamp(20.0, sample_rate * 0.45);
        let q = q.max(0.25);
        let g = (PI * fc / sample_rate).tan() / a.sqrt();
        let k = 1.0 / q;
        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
        self.m0 = 1.0;
        self.m1 = k * (a - 1.0);
        self.m2 = a * a - 1.0;
    }

    pub fn set_high_shelf(&mut self, sample_rate: f32, freq: f32, q: f32, db_gain: f32) {
        if db_gain.abs() < 0.01 {
            self.set_peaking_eq(sample_rate, freq, q, 0.0);
            return;
        }
        let a = 10.0_f32.powf(db_gain / 40.0);
        let fc = freq.clamp(20.0, sample_rate * 0.45);
        let q = q.max(0.25);
        let g = (PI * fc / sample_rate).tan() * a.sqrt();
        let k = 1.0 / q;
        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
        self.m0 = a * a;
        self.m1 = k * (1.0 - a) * a;
        self.m2 = 1.0 - a * a;
    }

    #[inline]
    pub fn process(&mut self, v0: f32) -> f32 {
        let v3 = v0 - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = 2.0 * v1 - self.ic1eq;
        self.ic2eq = 2.0 * v2 - self.ic2eq;
        self.m0 * v0 + self.m1 * v1 + self.m2 * v2
    }

    pub fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }
}

/// 1st-order All-Pass filter for flat-magnitude glottal phase dispersion.
#[derive(Debug, Clone)]
pub struct AllPass1 {
    c: f32,
    x1: f32,
    y1: f32,
    bypass: bool,
}

impl Default for AllPass1 {
    fn default() -> Self {
        Self {
            c: 0.98,
            x1: 0.0,
            y1: 0.0,
            bypass: true,
        }
    }
}

impl AllPass1 {
    pub fn set_freq_amount(&mut self, sample_rate: f32, freq_hz: f32, amount: f32) {
        let amt = amount.clamp(0.0, 1.0);
        if amt < 0.01 {
            self.bypass = true;
            return;
        }
        self.bypass = false;
        let t = (PI * (freq_hz / sample_rate).clamp(0.0005, 0.45)).tan();
        let c_target = (t - 1.0) / (t + 1.0);
        self.c = (0.98 + (c_target - 0.98) * amt).clamp(-0.98, 0.98);
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        if self.bypass {
            self.x1 = x;
            self.y1 = x;
            return x;
        }
        let y = self.c * x + self.x1 - self.c * self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }

    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }
}

/// CPU-only 48 kHz RNNoise neural speech denoiser & VAD wrapper (`nnnoiseless`).
pub struct NeuralDenoiser {
    state: Box<DenoiseState<'static>>,
    dry_hpf: Biquad,
    in_fifo: VecDeque<f32>,
    dry_fifo: VecDeque<f32>,
    out_fifo: VecDeque<f32>,
    last_vad_prob: f32,
}

impl Default for NeuralDenoiser {
    fn default() -> Self {
        Self::new()
    }
}

impl NeuralDenoiser {
    pub fn new() -> Self {
        let frame = DenoiseState::FRAME_SIZE;
        let mut dry_fifo = VecDeque::with_capacity(frame * 3);
        let mut out_fifo = VecDeque::with_capacity(frame * 2);
        // nnnoiseless holds 2 frames of latency (framing + overlap-add synthesis_mem)
        dry_fifo.resize(frame * 2, 0.0);
        out_fifo.resize(frame, 0.0);
        Self {
            state: DenoiseState::new(),
            dry_hpf: Biquad::high_pass(48000.0, 80.0, 0.707),
            in_fifo: VecDeque::with_capacity(frame * 2),
            dry_fifo,
            out_fifo,
            last_vad_prob: 0.0,
        }
    }

    pub fn vad_prob(&self) -> f32 {
        self.last_vad_prob
    }

    pub fn reset(&mut self) {
        let frame = DenoiseState::FRAME_SIZE;
        self.state = DenoiseState::new();
        self.dry_hpf.reset();
        self.in_fifo.clear();
        self.dry_fifo.clear();
        self.dry_fifo.resize(frame * 2, 0.0);
        self.out_fifo.clear();
        self.out_fifo.resize(frame, 0.0);
        self.last_vad_prob = 0.0;
    }

    pub fn process_chunk(&mut self, input: &[f32], strength: f32) -> Vec<f32> {
        let strength = strength.clamp(0.0, 1.0);
        if strength < 0.01 {
            self.last_vad_prob = 0.0;
            return input.to_vec();
        }

        let frame = DenoiseState::FRAME_SIZE;
        let mut in_frame = [0.0f32; DenoiseState::FRAME_SIZE];
        let mut out_frame = [0.0f32; DenoiseState::FRAME_SIZE];

        for &s in input {
            self.in_fifo.push_back(s);
            self.dry_fifo.push_back(self.dry_hpf.process(s));

            if self.in_fifo.len() >= frame {
                for slot in &mut in_frame {
                    *slot = self.in_fifo.pop_front().unwrap_or(0.0) * 32768.0;
                }
                self.last_vad_prob = self
                    .state
                    .process_frame(&mut out_frame, &in_frame)
                    .clamp(0.0, 1.0);
                for &out_s in &out_frame {
                    self.out_fifo.push_back(out_s / 32768.0);
                }
            }
        }

        let mut output = Vec::with_capacity(input.len());
        for _ in 0..input.len() {
            let dry = self.dry_fifo.pop_front().unwrap_or(0.0);
            let den = self.out_fifo.pop_front().unwrap_or(dry);
            output.push(dry * (1.0 - strength) + den * strength);
        }
        output
    }
}

/// 4x-decimated YIN pitch tracker with continuity bias and parabolic interpolation.
pub struct YinPitchTracker {
    sample_rate: f32,
    dec_buf: Vec<f32>,
    diff: Vec<f32>,
    cmndf: Vec<f32>,
    prev_lag: Option<usize>,
}

impl YinPitchTracker {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate,
            dec_buf: Vec::with_capacity(512),
            diff: Vec::with_capacity(256),
            cmndf: Vec::with_capacity(256),
            prev_lag: None,
        }
    }

    pub fn reset(&mut self) {
        self.prev_lag = None;
    }

    /// Analyze a slice at `self.sample_rate` and return `(period_samples, aperiodicity)`.
    pub fn estimate(
        &mut self,
        samples: &[f32],
        min_f0: f32,
        max_f0: f32,
    ) -> Option<(f32, f32)> {
        let decim = 4usize;
        let dec_len = samples.len() / decim;
        if dec_len < 64 {
            return None;
        }

        self.dec_buf.clear();
        for chunk in samples.chunks_exact(decim) {
            self.dec_buf
                .push((chunk[0] + chunk[1] + chunk[2] + chunk[3]) * 0.25);
        }

        let dec_sr = self.sample_rate / decim as f32;
        let w = ((dec_sr * 0.016).round() as usize).clamp(16, dec_len / 2);
        let min_lag = (dec_sr / max_f0).floor().max(2.0) as usize;
        let max_lag = ((dec_sr / min_f0).ceil() as usize).min(dec_len.saturating_sub(w + 2));
        if max_lag <= min_lag + 2 {
            return None;
        }

        self.diff.clear();
        self.diff.resize(max_lag + 1, 0.0);
        for tau in 1..=max_lag {
            let mut sum = 0.0f32;
            for j in 0..w {
                let d = self.dec_buf[j] - self.dec_buf[j + tau];
                sum += d * d;
            }
            self.diff[tau] = sum;
        }

        self.cmndf.clear();
        self.cmndf.resize(max_lag + 1, 1.0);
        let mut running_sum = 0.0f32;
        for tau in 1..=max_lag {
            running_sum += self.diff[tau];
            self.cmndf[tau] = if running_sum > 1e-12 {
                self.diff[tau] * (tau as f32) / running_sum
            } else {
                1.0
            };
        }

        // Global minimum within [min_lag..=max_lag]
        let mut global_tau = min_lag;
        let mut global_val = self.cmndf[min_lag];
        for tau in (min_lag + 1)..=max_lag {
            if self.cmndf[tau] < global_val {
                global_val = self.cmndf[tau];
                global_tau = tau;
            }
        }

        // First local minimum below YIN absolute threshold 0.18
        let mut first_tau = global_tau;
        let mut first_val = global_val;
        let mut tau = min_lag;
        while tau <= max_lag {
            if self.cmndf[tau] < 0.18 {
                while tau + 1 <= max_lag && self.cmndf[tau + 1] < self.cmndf[tau] {
                    tau += 1;
                }
                first_tau = tau;
                first_val = self.cmndf[tau];
                break;
            }
            tau += 1;
        }

        // Continuity bias toward previous frame's lag to avoid octave jumps
        let mut chosen_tau = first_tau;
        if let Some(prev) = self.prev_lag {
            if prev >= min_lag && prev <= max_lag {
                let lo = ((prev as f32 * 0.78).floor() as usize).max(min_lag);
                let hi = ((prev as f32 * 1.22).ceil() as usize).min(max_lag);
                let mut cont_tau = lo;
                let mut cont_val = self.cmndf[lo];
                for t in (lo + 1)..=hi {
                    if self.cmndf[t] < cont_val {
                        cont_val = self.cmndf[t];
                        cont_tau = t;
                    }
                }
                if cont_val < 0.28 && cont_val <= first_val * 1.6 + 0.05 {
                    chosen_tau = cont_tau;
                }
            }
        }

        let aperiodicity = self.cmndf[chosen_tau].clamp(0.0, 1.0);
        if aperiodicity < 0.35 {
            self.prev_lag = Some(chosen_tau);
        } else {
            self.prev_lag = None;
        }

        let delta = if chosen_tau > min_lag && chosen_tau < max_lag {
            let s0 = self.cmndf[chosen_tau - 1];
            let s1 = self.cmndf[chosen_tau];
            let s2 = self.cmndf[chosen_tau + 1];
            let denom = 2.0 * (2.0 * s1 - s0 - s2);
            if denom.abs() > 1e-12 {
                ((s2 - s0) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            }
        } else {
            0.0
        };

        let period_full = (chosen_tau as f32 + delta) * (decim as f32);
        Some((period_full, aperiodicity))
    }
}

/// Standalone pitch estimator for verification and analysis.
/// Returns `Some((f0_hz, aperiodicity))` when periodic signal is detected.
pub fn estimate_pitch_hz(
    samples: &[f32],
    sample_rate: f32,
    min_f0: f32,
    max_f0: f32,
) -> Option<(f32, f32)> {
    let mut tracker = YinPitchTracker::new(sample_rate);
    let (period, aper) = tracker.estimate(samples, min_f0, max_f0)?;
    if aper < 0.45 && period > 0.0 {
        Some((sample_rate / period, aper))
    } else {
        None
    }
}

const HISTORY_PAD: usize = 1024;
const IN_LOOKAHEAD: usize = 1600;
const SYN_AHEAD: usize = 600;
const INITIAL_PAD: usize = HISTORY_PAD + IN_LOOKAHEAD;
const OLA_LEN: usize = 4096;

/// Real-time Pitch-Synchronous Formant-Shifted TD-PSOLA + Timbre Sculpting DSP.
pub struct FormantPsolaDsp {
    sample_rate: f32,
    params: VoiceParams,

    in_buf: Vec<f32>,
    air_buf: Vec<f32>,
    lp_buf: Vec<f32>,
    peak_buf: Vec<f32>,
    buf_start: u64,
    total_in: u64,
    out_cursor: u64,
    next_syn_time: f64,

    ola_out: Vec<f32>,
    ola_weight: Vec<f32>,

    pitch_marks: VecDeque<f64>,
    last_mark: f64,
    current_period: f32,
    period_hist: [f32; 3],
    period_hist_idx: usize,
    voiced_onset_synced: bool,

    denoiser: NeuralDenoiser,
    yin: YinPitchTracker,
    swift_f0: Option<SwiftF0Session>,
    swift_f0_counter: u32,
    last_swift_f0: Option<(f32, f32)>,
    inference: AcousticInference,
    in_hpf: Biquad,
    ana_lpf: Biquad,
    peak_lp1: SvfFilter,
    peak_lp2: SvfFilter,
    lr4_lp1: Biquad,
    lr4_lp2: Biquad,
    lr4_hp1: Biquad,
    lr4_hp2: Biquad,
    chest_shelf: SvfFilter,
    presence_shelf: SvfFilter,
    f1_cut: SvfFilter,
    f1_boost: SvfFilter,
    f2_cut: SvfFilter,
    f2_boost: SvfFilter,
    f3_cut: SvfFilter,
    f3_boost: SvfFilter,
    vt_bands: [SvfFilter; 4],
    h1_peak: SvfFilter,
    h2_peak: SvfFilter,
    phase_ap: [AllPass1; 3],
    breath_bp: Biquad,
    deess_hp: Biquad,
    male_warmth_dc: Biquad,

    smooth_formant_ratio: f32,
    smooth_chest_db: f32,
    smooth_presence_db: f32,
    formant_state: [(f32, f32, f32); 3],
    smooth_h1_hz: f32,
    smooth_h1_db: f32,
    smooth_h2_db: f32,
    jitter_lp: f32,
    shimmer_lp: f32,

    rng_state: u32,
    voice_env: f32,
    voiced_prob: f32,
    deess_env: f32,

    detected_f0_hz: f32,
    target_f0_hz: f32,
    last_snapshot: InferenceSnapshot,
}

impl FormantPsolaDsp {
    pub fn new(sample_rate: f32, params: VoiceParams) -> Self {
        Self::with_swift_f0(sample_rate, params, None)
    }

    pub fn with_swift_f0(
        sample_rate: f32,
        params: VoiceParams,
        swift_f0: Option<SwiftF0Session>,
    ) -> Self {
        let init_period = sample_rate / 140.0;
        let timbre = params.timbre.clamp(-1.0, 1.0);
        let chest_db = (-timbre * 5.0 + params.chest_eq_db).clamp(-10.0, 10.0);
        let presence_db = (timbre * 4.5 + params.presence_eq_db).clamp(-10.0, 10.0);
        let mut dsp = Self {
            sample_rate,
            params,
            in_buf: vec![0.0; INITIAL_PAD],
            air_buf: vec![0.0; INITIAL_PAD],
            lp_buf: vec![0.0; INITIAL_PAD],
            peak_buf: vec![0.0; INITIAL_PAD],
            buf_start: 0,
            total_in: INITIAL_PAD as u64,
            out_cursor: HISTORY_PAD as u64,
            next_syn_time: HISTORY_PAD as f64,
            ola_out: vec![0.0; OLA_LEN],
            ola_weight: vec![0.0; OLA_LEN],
            pitch_marks: VecDeque::with_capacity(64),
            last_mark: HISTORY_PAD as f64,
            current_period: init_period,
            period_hist: [init_period; 3],
            period_hist_idx: 0,
            voiced_onset_synced: false,
            denoiser: NeuralDenoiser::new(),
            yin: YinPitchTracker::new(sample_rate),
            swift_f0,
            swift_f0_counter: 0,
            last_swift_f0: None,
            inference: AcousticInference::new(sample_rate, params.input_voice),
            in_hpf: Biquad::high_pass(sample_rate, params.high_pass_hz.clamp(40.0, 180.0), 0.707),
            ana_lpf: Biquad::low_pass(sample_rate, 800.0, 0.707),
            peak_lp1: SvfFilter::low_pass(sample_rate, 350.0, 0.707),
            peak_lp2: SvfFilter::low_pass(sample_rate, 350.0, 0.707),
            lr4_lp1: Biquad::default(),
            lr4_lp2: Biquad::default(),
            lr4_hp1: Biquad::default(),
            lr4_hp2: Biquad::default(),
            chest_shelf: SvfFilter::default(),
            presence_shelf: SvfFilter::default(),
            f1_cut: SvfFilter::default(),
            f1_boost: SvfFilter::default(),
            f2_cut: SvfFilter::default(),
            f2_boost: SvfFilter::default(),
            f3_cut: SvfFilter::default(),
            f3_boost: SvfFilter::default(),
            vt_bands: [
                SvfFilter::default(),
                SvfFilter::default(),
                SvfFilter::default(),
                SvfFilter::default(),
            ],
            h1_peak: SvfFilter::default(),
            h2_peak: SvfFilter::default(),
            phase_ap: [AllPass1::default(), AllPass1::default(), AllPass1::default()],
            breath_bp: Biquad::band_pass(sample_rate, 3800.0, 1.2),
            deess_hp: Biquad::high_pass(sample_rate, 5500.0, 0.707),
            male_warmth_dc: Biquad::high_pass(sample_rate, 60.0, 0.707),
            smooth_formant_ratio: params.formant_ratio.clamp(0.68, 1.36),
            smooth_chest_db: chest_db,
            smooth_presence_db: presence_db,
            formant_state: [(500.0, 500.0, 0.0), (1450.0, 1450.0, 0.0), (2550.0, 2550.0, 0.0)],
            smooth_h1_hz: 180.0,
            smooth_h1_db: 0.0,
            smooth_h2_db: 0.0,
            jitter_lp: 0.0,
            shimmer_lp: 0.0,
            rng_state: 0x1234_5678,
            voice_env: 0.0,
            voiced_prob: 0.0,
            deess_env: 0.0,
            detected_f0_hz: 0.0,
            target_f0_hz: 0.0,
            last_snapshot: InferenceSnapshot::default(),
        };
        dsp.update_timbre_filters();
        dsp
    }

    pub fn params(&self) -> VoiceParams {
        self.params
    }

    pub fn set_params(&mut self, params: VoiceParams) {
        let was_neutral = self.params.is_neutral();
        self.params = params;
        self.update_timbre_filters();
        if was_neutral && !params.is_neutral() {
            self.reset();
        }
    }

    pub fn recalibrate_base_f0(&mut self) {
        self.inference.recalibrate_base_f0(self.params.input_voice);
    }

    pub fn attach_swift_f0(&mut self, swift_f0: Option<SwiftF0Session>) {
        self.swift_f0 = swift_f0;
        self.last_swift_f0 = None;
        self.swift_f0_counter = 0;
    }

    pub fn has_swift_f0(&self) -> bool {
        self.swift_f0.is_some()
    }

    pub fn detected_f0_hz(&self) -> f32 {
        self.detected_f0_hz
    }

    pub fn target_f0_hz(&self) -> f32 {
        self.target_f0_hz
    }

    pub fn speaker_base_f0_hz(&self) -> f32 {
        self.last_snapshot.speaker_base_f0
    }

    pub fn h1_h2_db(&self) -> f32 {
        self.last_snapshot.h1_h2_db
    }

    pub fn formants_hz(&self) -> (f32, f32, f32) {
        (
            self.last_snapshot.f1_hz,
            self.last_snapshot.f2_hz,
            self.last_snapshot.f3_hz,
        )
    }

    pub fn vad_prob(&self) -> f32 {
        self.denoiser.vad_prob()
    }

    pub fn reset(&mut self) {
        let init_period = self.sample_rate / 140.0;
        self.in_buf.clear();
        self.in_buf.resize(INITIAL_PAD, 0.0);
        self.air_buf.clear();
        self.air_buf.resize(INITIAL_PAD, 0.0);
        self.lp_buf.clear();
        self.lp_buf.resize(INITIAL_PAD, 0.0);
        self.peak_buf.clear();
        self.peak_buf.resize(INITIAL_PAD, 0.0);
        self.buf_start = 0;
        self.total_in = INITIAL_PAD as u64;
        self.out_cursor = HISTORY_PAD as u64;
        self.next_syn_time = HISTORY_PAD as f64;
        self.ola_out.fill(0.0);
        self.ola_weight.fill(0.0);
        self.pitch_marks.clear();
        self.last_mark = HISTORY_PAD as f64;
        self.current_period = init_period;
        self.period_hist = [init_period; 3];
        self.period_hist_idx = 0;
        self.voiced_onset_synced = false;
        self.denoiser.reset();
        self.yin.reset();
        self.swift_f0_counter = 0;
        self.last_swift_f0 = None;
        self.inference.reset(self.params.input_voice);
        self.in_hpf.reset();
        self.ana_lpf.reset();
        self.peak_lp1.reset();
        self.peak_lp2.reset();
        self.lr4_lp1.reset();
        self.lr4_lp2.reset();
        self.lr4_hp1.reset();
        self.lr4_hp2.reset();
        self.chest_shelf.reset();
        self.presence_shelf.reset();
        self.f1_cut.reset();
        self.f1_boost.reset();
        self.f2_cut.reset();
        self.f2_boost.reset();
        self.f3_cut.reset();
        self.f3_boost.reset();
        for b in &mut self.vt_bands {
            b.reset();
        }
        self.h1_peak.reset();
        self.h2_peak.reset();
        for ap in &mut self.phase_ap {
            ap.reset();
        }
        self.breath_bp.reset();
        self.deess_hp.reset();
        self.male_warmth_dc.reset();
        self.smooth_formant_ratio = self.params.formant_ratio.clamp(0.68, 1.36);
        self.formant_state = [(500.0, 500.0, 0.0), (1450.0, 1450.0, 0.0), (2550.0, 2550.0, 0.0)];
        self.smooth_h1_hz = 180.0;
        self.smooth_h1_db = 0.0;
        self.smooth_h2_db = 0.0;
        self.jitter_lp = 0.0;
        self.shimmer_lp = 0.0;
        self.voice_env = 0.0;
        self.voiced_prob = 0.0;
        self.deess_env = 0.0;
        self.detected_f0_hz = 0.0;
        self.target_f0_hz = 0.0;
        self.last_snapshot = InferenceSnapshot::default();
    }

    fn update_timbre_filters(&mut self) {
        self.in_hpf.set_high_pass(
            self.sample_rate,
            self.params.high_pass_hz.clamp(40.0, 180.0),
            0.707,
        );
        let split_hz = self.params.harmonic_split_hz.clamp(1800.0, 6500.0);
        self.lr4_lp1.set_low_pass(self.sample_rate, split_hz, 0.707);
        self.lr4_lp2.set_low_pass(self.sample_rate, split_hz, 0.707);
        self.lr4_hp1.set_high_pass(self.sample_rate, split_hz, 0.707);
        self.lr4_hp2.set_high_pass(self.sample_rate, split_hz, 0.707);
    }

    #[inline]
    fn next_white_noise(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        ((x as f32) / (u32::MAX as f32)) * 2.0 - 1.0
    }

    #[inline]
    fn sample_cubic(buf: &[f32], buf_start: u64, global_pos: f64) -> f32 {
        if buf.is_empty() {
            return 0.0;
        }
        let local = global_pos - buf_start as f64;
        let max_idx = (buf.len() - 1) as isize;
        let idx1 = local.floor() as isize;
        let frac = (local - idx1 as f64) as f32;

        let p0 = buf[idx1.saturating_sub(1).clamp(0, max_idx) as usize];
        let p1 = buf[idx1.clamp(0, max_idx) as usize];
        let p2 = buf[(idx1 + 1).clamp(0, max_idx) as usize];
        let p3 = buf[(idx1 + 2).clamp(0, max_idx) as usize];

        // 4-point Catmull-Rom cubic interpolation
        let a0 = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
        let a1 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
        let a2 = -0.5 * p0 + 0.5 * p2;
        let a3 = p1;

        ((a0 * frac + a1) * frac + a2) * frac + a3
    }

    fn find_peak_global(&self, start_g: f64, end_g: f64) -> f64 {
        let start_l = (start_g.floor() as i64 - self.buf_start as i64)
            .clamp(0, (self.peak_buf.len() - 1) as i64) as usize;
        let end_l = (end_g.ceil() as i64 - self.buf_start as i64)
            .clamp(start_l as i64, (self.peak_buf.len() - 1) as i64) as usize;

        let mut best_idx = start_l;
        let mut best_val = f32::NEG_INFINITY;
        for i in start_l..=end_l {
            if self.peak_buf[i] > best_val {
                best_val = self.peak_buf[i];
                best_idx = i;
            }
        }
        let delta = if best_idx > start_l && best_idx < end_l {
            let y0 = self.peak_buf[best_idx - 1];
            let y1 = self.peak_buf[best_idx];
            let y2 = self.peak_buf[best_idx + 1];
            let denom = 2.0 * (2.0 * y1 - y0 - y2);
            if denom.abs() > 1e-12 {
                ((y2 - y0) / denom).clamp(-0.5, 0.5) as f64
            } else {
                0.0
            }
        } else {
            0.0
        };
        (self.buf_start as usize + best_idx) as f64 + delta
    }

    fn add_grain_scaled(
        &mut self,
        rel_center: f64,
        out_half: f64,
        ana_center: f64,
        eff_formant: f64,
        amp: f32,
    ) {
        if amp <= 0.0001 {
            return;
        }
        let k_start = (rel_center - out_half).ceil().max(0.0) as usize;
        let k_end = ((rel_center + out_half).floor() as usize).min(OLA_LEN - 1);
        if k_end < k_start {
            return;
        }

        let inv_half = std::f64::consts::PI / out_half.max(1.0);
        for k in k_start..=k_end {
            let d = k as f64 - rel_center;
            let win = (0.5 * (1.0 + (d * inv_half).cos())) as f32 * amp;
            let ana_pos = ana_center + d * eff_formant;
            let sample = Self::sample_cubic(&self.in_buf, self.buf_start, ana_pos);
            self.ola_out[k] += sample * win;
            self.ola_weight[k] += win;
        }
    }

    fn update_formant_pair(
        sample_rate: f32,
        cut: &mut SvfFilter,
        boost: &mut SvfFilter,
        state: &mut (f32, f32, f32),
        f_orig: f32,
        formant_ratio: f32,
        extra_shift: f32,
        softness: f32,
        active: bool,
    ) {
        let soft = softness.clamp(0.0, 1.0);
        let q_cut = 2.4;
        let q_boost = (2.4 - 0.9 * soft).max(1.3);

        if !active {
            // Freeze center frequencies and decay gain smoothly to avoid clicks on unvoiced edges
            state.2 *= 0.80;
            cut.set_peaking_eq(sample_rate, state.0, q_cut, -state.2);
            boost.set_peaking_eq(sample_rate, state.1, q_boost, state.2);
            return;
        }

        let f_base = (f_orig * formant_ratio).clamp(180.0, 4800.0);
        let (target_target_hz, target_gain) = if extra_shift.abs() > 0.005 {
            let f_t = (f_base * (1.0 + extra_shift)).clamp(180.0, 5200.0);
            let mag = (extra_shift.abs() / 0.15).min(1.0);
            (f_t, (2.2 * mag).clamp(0.0, 2.4))
        } else if soft > 0.05 {
            (f_base, (1.2 * soft).clamp(0.0, 1.5))
        } else {
            (f_base, 0.0)
        };

        state.0 = state.0 * 0.72 + f_base * 0.28;
        state.1 = state.1 * 0.72 + target_target_hz * 0.28;
        state.2 = state.2 * 0.75 + target_gain * 0.25;

        if extra_shift.abs() > 0.005 || !soft.gt(&0.05) {
            cut.set_peaking_eq(sample_rate, state.0, q_cut, -state.2);
            boost.set_peaking_eq(sample_rate, state.1, q_boost, state.2);
        } else {
            cut.set_peaking_eq(sample_rate, state.0, 2.4, -state.2 * 1.15);
            boost.set_peaking_eq(sample_rate, state.1, 1.35, state.2);
        }
    }

    /// Runs optional RNNoise denoiser only, without SwiftF0 ONNX or LPC overhead.
    pub fn denoise_only(&mut self, input: &[f32]) -> Vec<f32> {
        let denoise_amt = self.params.denoise_strength.clamp(0.0, 1.0);
        self.denoiser.process_chunk(input, denoise_amt)
    }

    /// Runs optional RNNoise denoiser and updates pitch/voicing/formant telemetry,
    /// returning the denoised 48 kHz slice (used by Neural AI synthesis mode).
    pub fn denoise_and_track_telemetry(&mut self, input: &[f32]) -> Vec<f32> {
        let n = input.len();
        if n == 0 {
            return Vec::new();
        }
        let denoise_amt = self.params.denoise_strength.clamp(0.0, 1.0);
        let cleaned = self.denoiser.process_chunk(input, denoise_amt);
        let vad = if denoise_amt > 0.01 {
            Some(self.denoiser.vad_prob())
        } else {
            None
        };
        let _ = self.analyze_chunk(&cleaned, vad);
        self.out_cursor += n as u64;
        self.next_syn_time = self.out_cursor as f64;
        self.compact_buffers();
        cleaned
    }

    fn analyze_chunk(&mut self, cleaned: &[f32], vad: Option<f32>) -> InferenceSnapshot {
        let n = cleaned.len();
        let peak_cut = (self.detected_f0_hz.max(180.0) * 1.45).clamp(260.0, 520.0);
        self.peak_lp1.set_low_pass(self.sample_rate, peak_cut, 0.707);
        self.peak_lp2.set_low_pass(self.sample_rate, peak_cut, 0.707);

        let air_amt = self.params.air_preserve.clamp(0.0, 1.0);
        // Phase-coherent LR4 Harmonic/Air crossover: in_buf + air_buf * air_amt == low + high
        for &raw in cleaned {
            let hp = self.in_hpf.process(raw);
            let low = self.lr4_lp2.process(self.lr4_lp1.process(hp));
            let high = self.lr4_hp2.process(self.lr4_hp1.process(hp));
            let lp = self.ana_lpf.process(hp);
            let pk = self.peak_lp2.process(self.peak_lp1.process(hp));
            self.in_buf.push(low + high * (1.0 - air_amt));
            self.air_buf.push(high);
            self.lp_buf.push(lp);
            self.peak_buf.push(pk);
        }
        self.total_in += n as u64;

        // Center analysis windows directly on out_cursor + n/2 for zero timing offset
        let center_local = (self.out_cursor - self.buf_start) as usize + n / 2;
        let yin_start = center_local.saturating_sub(896);
        let yin_end = (yin_start + 1792).min(self.lp_buf.len());
        let inf_start = center_local.saturating_sub(512);
        let inf_end = (inf_start + 1024).min(self.in_buf.len()).min(self.lp_buf.len());

        let (min_f0, max_f0) = self.params.input_voice.f0_bounds();
        let is_neural_mode = self.params.engine_mode == EngineMode::NeuralAi;
        let use_neural_f0 = self.params.use_swift_f0
            && self.params.engine_mode != EngineMode::PureDsp
            && self.swift_f0.is_some();

        let swift_stride = if is_neural_mode { 18 } else { 3 };
        if use_neural_f0 {
            if self.swift_f0_counter.is_multiple_of(swift_stride) {
                if let Some(ref mut swift) = self.swift_f0 {
                    let s_end = self.in_buf.len();
                    let sw_start = s_end.saturating_sub(4608);
                    if s_end > sw_start + 96 {
                        self.last_swift_f0 =
                            swift.estimate_48k(&self.in_buf[sw_start..s_end], min_f0, max_f0);
                    }
                }
            }
        } else {
            self.last_swift_f0 = None;
        }
        let run_full_analysis = !is_neural_mode || self.swift_f0_counter.is_multiple_of(6);
        self.swift_f0_counter = self.swift_f0_counter.wrapping_add(1);

        let pitch_res = if !run_full_analysis {
            self.last_swift_f0
        } else if use_neural_f0 {
            match self.last_swift_f0 {
                Some((p, a)) if a <= 0.28 => Some((p, a)),
                _ => self.yin.estimate(&self.lp_buf[yin_start..yin_end], min_f0, max_f0),
            }
        } else {
            self.yin.estimate(&self.lp_buf[yin_start..yin_end], min_f0, max_f0)
        };

        let snap = if run_full_analysis {
            let s = self.inference.infer_frame(
                &self.in_buf[inf_start..inf_end],
                &self.lp_buf[inf_start..inf_end],
                pitch_res,
                vad,
                &self.params,
            );
            self.last_snapshot = s;
            s
        } else {
            self.last_snapshot
        };

        if snap.is_voiced {
            if snap.fry_active {
                let bridged_period =
                    self.sample_rate / (0.85 * snap.speaker_base_f0).max(65.0);
                self.current_period = self.current_period * 0.65 + bridged_period * 0.35;
                self.detected_f0_hz = self.sample_rate / self.current_period;
            } else if let Some((period, _)) = pitch_res {
                let clamped_period =
                    period.clamp(self.sample_rate / 450.0, self.sample_rate / 60.0);
                if !self.voiced_onset_synced {
                    self.period_hist = [clamped_period; 3];
                    self.period_hist_idx = 0;
                    self.current_period = clamped_period;
                    self.voiced_onset_synced = true;
                } else {
                    self.period_hist[self.period_hist_idx] = clamped_period;
                    self.period_hist_idx = (self.period_hist_idx + 1) % 3;
                    let mut sorted = self.period_hist;
                    sorted.sort_by(|a, b| a.total_cmp(b));
                    let med_period = sorted[1];
                    self.current_period = self.current_period * 0.55 + med_period * 0.45;
                }
                self.detected_f0_hz = self.sample_rate / self.current_period;
            }
        } else {
            self.detected_f0_hz = 0.0;
            self.voiced_onset_synced = false;
        }

        let pitch_ratio = snap.effective_pitch_ratio.clamp(0.45, 2.35);
        self.target_f0_hz = if snap.is_voiced && self.detected_f0_hz > 0.0 {
            self.detected_f0_hz * pitch_ratio
        } else {
            0.0
        };

        snap
    }

    pub fn process_chunk(&mut self, input: &[f32]) -> Vec<f32> {
        let n = input.len();
        if n == 0 {
            return Vec::new();
        }

        let denoise_amt = if self.params.is_neutral() {
            0.0
        } else {
            self.params.denoise_strength.clamp(0.0, 1.0)
        };
        let cleaned = self.denoiser.process_chunk(input, denoise_amt);
        let vad = if denoise_amt > 0.01 {
            Some(self.denoiser.vad_prob())
        } else {
            None
        };

        let snap = self.analyze_chunk(&cleaned, vad);
        let air_amt = self.params.air_preserve.clamp(0.0, 1.0);
        let pitch_ratio = snap.effective_pitch_ratio.clamp(0.45, 2.35);
        let formant_ratio = self.params.formant_ratio.clamp(0.68, 1.36);
        self.smooth_formant_ratio = self.smooth_formant_ratio * 0.88 + formant_ratio * 0.12;

        // Fast-path neutral: maintain live F0/inference tracking above while outputting dry audio untouched
        if self.params.is_neutral() {
            self.out_cursor += n as u64;
            self.next_syn_time = self.out_cursor as f64;
            self.compact_buffers();
            return input.to_vec();
        }

        // Smoothly steer shelves, 4-band LPC contour, formants, H1/H2, and phase dispersion
        let timbre = self.params.timbre.clamp(-1.0, 1.0);
        let target_chest_db = (-timbre * 5.0 + self.params.chest_eq_db).clamp(-10.0, 10.0);
        let target_presence_db = (timbre * 4.5 + self.params.presence_eq_db).clamp(-10.0, 10.0);
        self.smooth_chest_db = self.smooth_chest_db * 0.85 + target_chest_db * 0.15;
        self.smooth_presence_db = self.smooth_presence_db * 0.85 + target_presence_db * 0.15;
        self.chest_shelf
            .set_low_shelf(self.sample_rate, 180.0, 0.707, self.smooth_chest_db);
        self.presence_shelf
            .set_high_shelf(self.sample_rate, 2600.0, 0.707, self.smooth_presence_db);

        let vt_freqs = [420.0f32, 1150.0, 2350.0, 3900.0];
        for (idx, &freq) in vt_freqs.iter().enumerate() {
            self.vt_bands[idx].set_peaking_eq(
                self.sample_rate,
                freq,
                0.85,
                snap.band_gains_db[idx],
            );
        }

        let eff_fr = self.smooth_formant_ratio;
        Self::update_formant_pair(
            self.sample_rate,
            &mut self.f1_cut,
            &mut self.f1_boost,
            &mut self.formant_state[0],
            snap.f1_hz,
            eff_fr,
            self.params.f1_shift,
            self.params.formant_softness,
            snap.is_voiced,
        );
        Self::update_formant_pair(
            self.sample_rate,
            &mut self.f2_cut,
            &mut self.f2_boost,
            &mut self.formant_state[1],
            snap.f2_hz,
            eff_fr,
            self.params.f2_shift,
            self.params.formant_softness,
            snap.is_voiced,
        );
        Self::update_formant_pair(
            self.sample_rate,
            &mut self.f3_cut,
            &mut self.f3_boost,
            &mut self.formant_state[2],
            snap.f3_hz,
            eff_fr,
            self.params.f3_shift,
            self.params.formant_softness,
            snap.is_voiced,
        );

        if snap.is_voiced && self.target_f0_hz >= 55.0 && self.target_f0_hz <= 500.0 {
            self.smooth_h1_hz = self.smooth_h1_hz * 0.90 + self.target_f0_hz * 0.10;
            self.smooth_h1_db = self.smooth_h1_db * 0.75 + snap.h1_gain_db * 0.25;
            self.smooth_h2_db = self.smooth_h2_db * 0.75 + snap.h2_gain_db * 0.25;
        } else {
            self.smooth_h1_db *= 0.80;
            self.smooth_h2_db *= 0.80;
        }
        self.h1_peak
            .set_peaking_eq(self.sample_rate, self.smooth_h1_hz, 1.4, self.smooth_h1_db);
        self.h2_peak.set_peaking_eq(
            self.sample_rate,
            (self.smooth_h1_hz * 2.0).clamp(110.0, 1000.0),
            1.6,
            self.smooth_h2_db,
        );

        let phase_amt = (self.params.glottal_phase.clamp(0.0, 1.0) * self.voiced_prob).clamp(0.0, 1.0);
        let ap_freqs = [550.0f32, 1250.0, 2400.0];
        for (idx, &freq) in ap_freqs.iter().enumerate() {
            self.phase_ap[idx].set_freq_amount(self.sample_rate, freq, phase_amt);
        }

        // Track glottal peak pitch marks when voiced
        if snap.is_voiced {
            let p = self.current_period as f64;
            let horizon = (self.total_in.saturating_sub(128)) as f64;
            if self.pitch_marks.is_empty() || self.last_mark < (self.out_cursor as f64 - p * 1.5)
            {
                self.pitch_marks.clear();
                let seed = self.find_peak_global(
                    self.out_cursor as f64 - 0.5 * p,
                    self.out_cursor as f64 + 0.5 * p,
                );
                self.pitch_marks.push_back(seed);
                self.last_mark = seed;
            }

            while self.last_mark + p < horizon {
                let mark =
                    self.find_peak_global(self.last_mark + 0.82 * p, self.last_mark + 1.18 * p);
                self.pitch_marks.push_back(mark);
                self.last_mark = mark;
            }
        }

        let prune_before = self.out_cursor.saturating_sub(2048) as f64;
        while let Some(&front) = self.pitch_marks.front() {
            if front < prune_before {
                self.pitch_marks.pop_front();
            } else {
                break;
            }
        }

        // Synthesize overlapping grains ONLY when voiced; unvoiced edges crossfade cleanly to in_buf
        let grain_interp = self.params.grain_interp.clamp(0.0, 1.0);
        let humanize = self.params.humanize.clamp(0.0, 1.0);
        let syn_limit = (self.out_cursor + n as u64 + SYN_AHEAD as u64) as f64;
        if snap.is_voiced {
            let period = self.current_period as f64;
            let base_syn_hop = (period / pitch_ratio as f64)
                .clamp(self.sample_rate as f64 / 600.0, self.sample_rate as f64 / 50.0);
            let base_out_half = (period / self.smooth_formant_ratio as f64)
                .max(base_syn_hop * 1.05)
                .clamp(48.0, 900.0);

            if self.next_syn_time < self.out_cursor as f64 {
                self.next_syn_time = self.out_cursor as f64;
                if self.ola_weight[0] < 0.25 {
                    let pre_time = self.out_cursor as f64 - base_syn_hop;
                    let pre_mark = self
                        .pitch_marks
                        .iter()
                        .copied()
                        .min_by(|a, b| (a - pre_time).abs().total_cmp(&(b - pre_time).abs()))
                        .unwrap_or(pre_time);
                    self.add_grain_scaled(
                        -base_syn_hop,
                        base_out_half,
                        pre_mark,
                        self.smooth_formant_ratio as f64,
                        1.0,
                    );
                }
            }

            while self.next_syn_time < syn_limit {
                let rel_center = self.next_syn_time - self.out_cursor as f64;
                let (jitter, shimmer) = if humanize > 0.01 {
                    let n1 = self.next_white_noise();
                    let n2 = self.next_white_noise();
                    self.jitter_lp = self.jitter_lp * 0.86 + n1 * 0.14;
                    self.shimmer_lp = self.shimmer_lp * 0.86 + n2 * 0.14;
                    (
                        1.0 + (self.jitter_lp as f64) * 0.005 * humanize as f64,
                        1.0 + self.shimmer_lp * 0.02 * humanize,
                    )
                } else {
                    (1.0, 1.0)
                };

                let syn_hop = ((period / pitch_ratio as f64) * jitter)
                    .clamp(self.sample_rate as f64 / 600.0, self.sample_rate as f64 / 50.0);
                let out_half = (period / self.smooth_formant_ratio as f64)
                    .max(syn_hop * 1.05)
                    .clamp(48.0, 900.0);

                // Locate bracketing pitch marks for dual-grain cross-interpolation
                let mut prev_mark = None;
                let mut next_mark = None;
                for &m in &self.pitch_marks {
                    if m <= self.next_syn_time {
                        prev_mark = Some(m);
                    } else {
                        next_mark = Some(m);
                        break;
                    }
                }

                match (prev_mark, next_mark) {
                    (Some(ma), Some(mb)) if grain_interp > 0.01 && mb > ma + 1.0 => {
                        let raw_alpha = ((self.next_syn_time - ma) / (mb - ma)).clamp(0.0, 1.0) as f32;
                        let snap_alpha = if raw_alpha < 0.5 { 0.0 } else { 1.0 };
                        let alpha = snap_alpha * (1.0 - grain_interp) + raw_alpha * grain_interp;
                        self.add_grain_scaled(
                            rel_center,
                            out_half,
                            ma,
                            self.smooth_formant_ratio as f64,
                            (1.0 - alpha) * shimmer,
                        );
                        self.add_grain_scaled(
                            rel_center,
                            out_half,
                            mb,
                            self.smooth_formant_ratio as f64,
                            alpha * shimmer,
                        );
                    }
                    (Some(ma), Some(mb)) => {
                        let chosen = if (self.next_syn_time - ma).abs() <= (mb - self.next_syn_time).abs() {
                            ma
                        } else {
                            mb
                        };
                        self.add_grain_scaled(
                            rel_center,
                            out_half,
                            chosen,
                            self.smooth_formant_ratio as f64,
                            shimmer,
                        );
                    }
                    (Some(m), None) | (None, Some(m)) => {
                        self.add_grain_scaled(
                            rel_center,
                            out_half,
                            m,
                            self.smooth_formant_ratio as f64,
                            shimmer,
                        );
                    }
                    (None, None) => {
                        self.add_grain_scaled(
                            rel_center,
                            out_half,
                            self.next_syn_time,
                            self.smooth_formant_ratio as f64,
                            shimmer,
                        );
                    }
                }

                self.next_syn_time += syn_hop;
            }
        }

        // Extract normalized chunk from OLA buffer and apply post-PSOLA acoustic shaping
        let mut output = Vec::with_capacity(n);
        let breath_amt = self.params.breathiness.clamp(0.0, 0.30);
        let realism = self.params.realism.clamp(0.0, 1.0);
        let deess_amt = self.params.deesser.clamp(0.0, 1.0);
        let mix = self.params.mix.clamp(0.0, 1.0);
        let target_voiced = if snap.is_voiced { 1.0f32 } else { 0.0f32 };
        let male_warmth_amt = if matches!(self.params.target_voice, TargetVoice::Male) {
            self.params.gender_intensity.clamp(0.0, 1.5).max(realism)
        } else {
            0.0
        };
        let dry_base = (self.out_cursor - self.buf_start) as usize;

        for i in 0..n {
            let clean_in = self.in_buf.get(dry_base + i).copied().unwrap_or(0.0);
            let raw_ola = if self.ola_weight[i] > 0.05 {
                self.ola_out[i] / self.ola_weight[i].max(0.55)
            } else {
                clean_in
            };

            self.voiced_prob = self.voiced_prob * 0.994 + target_voiced * 0.006;
            let core = clean_in * (1.0 - self.voiced_prob) + raw_ola * self.voiced_prob;

            // Envelope-gated voiced breathiness (zero idle hiss)
            let abs_s = core.abs();
            if abs_s > self.voice_env {
                self.voice_env = self.voice_env * 0.90 + abs_s * 0.10;
            } else {
                self.voice_env = self.voice_env * 0.995 + abs_s * 0.005;
            }

            let mut shaped = self.chest_shelf.process(core);
            shaped = self.presence_shelf.process(shaped);
            for b in &mut self.vt_bands {
                shaped = b.process(shaped);
            }
            shaped = self.f1_boost.process(self.f1_cut.process(shaped));
            shaped = self.f2_boost.process(self.f2_cut.process(shaped));
            shaped = self.f3_boost.process(self.f3_cut.process(shaped));
            shaped = self.h1_peak.process(shaped);
            shaped = self.h2_peak.process(shaped);
            for ap in &mut self.phase_ap {
                shaped = ap.process(shaped);
            }

            if male_warmth_amt > 0.05 {
                let harmonic = self.male_warmth_dc.process(shaped * shaped);
                shaped += 0.03 * male_warmth_amt * self.voiced_prob * harmonic;
            }

            if breath_amt > 0.001 {
                let noise = self.next_white_noise();
                let air = self.breath_bp.process(noise);
                shaped += air * self.voice_env * self.voiced_prob * breath_amt * 0.85;
            }

            // Recombine time-aligned high-band air & unvoiced consonants
            let air_sample = self.air_buf.get(dry_base + i).copied().unwrap_or(0.0);
            shaped += air_sample * air_amt;

            if deess_amt > 0.01 {
                let sib = self.deess_hp.process(shaped).abs();
                if sib > self.deess_env {
                    self.deess_env = self.deess_env * 0.70 + sib * 0.30;
                } else {
                    self.deess_env = self.deess_env * 0.99 + sib * 0.01;
                }
                if self.deess_env > 0.035 && (!snap.is_voiced || self.deess_env > 0.06) {
                    let excess = ((self.deess_env - 0.035) * 6.0).min(1.0);
                    let atten = 1.0 - excess * 0.37 * deess_amt;
                    shaped *= atten;
                }
            }

            let dry = clean_in + air_sample * air_amt;
            let base_makeup = match self.params.target_voice {
                TargetVoice::Female => 1.25,
                TargetVoice::Male => 1.10,
                TargetVoice::Natural => 1.0,
            };
            let makeup = 1.0 + (base_makeup - 1.0) * self.voiced_prob;
            let blended = dry * (1.0 - mix) + (shaped * makeup) * mix;
            output.push(soft_limit(blended));
        }

        // Shift OLA buffer left by n samples
        self.ola_out.copy_within(n.., 0);
        self.ola_out[OLA_LEN - n..].fill(0.0);
        self.ola_weight.copy_within(n.., 0);
        self.ola_weight[OLA_LEN - n..].fill(0.0);

        self.out_cursor += n as u64;
        self.compact_buffers();

        output
    }

    fn compact_buffers(&mut self) {
        let keep_before = 1536u64;
        if self.out_cursor > self.buf_start + 3072 {
            let drop_count = (self.out_cursor - keep_before - self.buf_start) as usize;
            if drop_count > 0 && drop_count < self.in_buf.len() {
                self.in_buf.drain(0..drop_count);
                self.air_buf.drain(0..drop_count);
                self.lp_buf.drain(0..drop_count);
                self.peak_buf.drain(0..drop_count);
                self.buf_start += drop_count as u64;
            }
        }
    }
}

#[inline]
pub fn soft_limit(x: f32) -> f32 {
    let ax = x.abs();
    if ax <= 0.85 {
        x
    } else {
        let sign = x.signum();
        let excess = ax - 0.85;
        sign * (0.85 + 0.145 * (excess / 0.145).tanh())
    }
}
