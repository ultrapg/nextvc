use std::path::{Path, PathBuf};
use std::time::Instant;
use anyhow::Result;

use crate::dsp::{soft_limit, Biquad, FormantPsolaDsp, SvfFilter, TargetVoice, VoiceParams};
use crate::neural::{
    EngineMode, ModelStatus, NeuralVcStream, PresetEmbeddings, SwiftF0Session,
};

pub const SAMPLE_RATE: u32 = 48000;

/// Chunk size (samples processed per engine call).
/// 256 samples @ 48kHz = 5.33ms per chunk.
pub const DEFAULT_CHUNK_SIZE: usize = 256;

#[derive(Debug)]
pub enum WorkerCommand {
    ResetEngine,
    RecalibrateBasePitch,
    UpdateVoiceParams(VoiceParams),
    LoadCustomTargetWav(PathBuf),
    ClearCustomTargetWav,
    ReloadModels(PathBuf),
    ReplaceBuffers {
        in_consumer: rtrb::Consumer<f32>,
        out_producer: rtrb::Producer<f32>,
    },
}

/// Pluggable voice processing engine interface.
pub trait VoiceEngine: Send {
    fn name(&self) -> &str;
    fn process_chunk(&mut self, input: &[f32]) -> Result<Vec<f32>>;
    fn reset(&mut self) {}
    fn last_process_time_ms(&self) -> f32;
    fn update_params(&mut self, _params: VoiceParams) {}
    fn recalibrate_base_f0(&mut self) {}
    fn detected_f0_hz(&self) -> f32 {
        0.0
    }
    fn target_f0_hz(&self) -> f32 {
        0.0
    }
    fn speaker_base_f0_hz(&self) -> f32 {
        0.0
    }

    fn h1_h2_db(&self) -> f32 {
        0.0
    }
    fn formants_hz(&self) -> (f32, f32, f32) {
        (0.0, 0.0, 0.0)
    }
    fn vad_prob(&self) -> f32 {
        0.0
    }
    fn neural_infer_ms(&self) -> f32 {
        0.0
    }
    fn neural_rtf(&self) -> f32 {
        0.0
    }
    fn neural_ready(&self) -> bool {
        false
    }
    fn source_calibrated(&self) -> bool {
        false
    }
    fn load_custom_target_wav(&mut self, _path: &Path) -> Result<()> {
        Ok(())
    }
    fn clear_custom_target_wav(&mut self) {}
    fn reload_models(&mut self, _dir: &Path) -> Result<()> {
        Ok(())
    }
}

/// Placeholder engine that passes microphone audio straight through untouched.
#[derive(Debug, Default)]
pub struct PassthroughEngine {
    last_process_time_ms: f32,
}

impl PassthroughEngine {
    pub fn new() -> Self {
        Self::default()
    }
}

impl VoiceEngine for PassthroughEngine {
    fn name(&self) -> &str {
        "Passthrough"
    }

    fn process_chunk(&mut self, input: &[f32]) -> Result<Vec<f32>> {
        let start = Instant::now();
        let output = input.to_vec();
        self.last_process_time_ms = start.elapsed().as_secs_f32() * 1000.0;
        Ok(output)
    }

    fn reset(&mut self) {
        self.last_process_time_ms = 0.0;
    }

    fn last_process_time_ms(&self) -> f32 {
        self.last_process_time_ms
    }
}

/// Hybrid Real-Time Voice Conversion Engine:
/// Supports `Neural AI` (OpenVoice V2 + SwiftF0 + RNNoise),
/// `Hybrid AI` (SwiftF0 + Formant-Shifted TD-PSOLA + Cytomic SVF),
/// and `Pure DSP` (zero-ONNX fallback).
pub struct FormantVoiceEngine {
    dsp: FormantPsolaDsp,
    neural_vc: Option<NeuralVcStream>,
    chest_shelf: SvfFilter,
    presence_shelf: SvfFilter,
    smooth_chest_db: f32,
    smooth_presence_db: f32,
    breath_bp: Biquad,
    voice_env: f32,
    rng_state: u32,
    deess_hp: Biquad,
    deess_hp2: Biquad,
    deess_lp: Biquad,
    deess_lp2: Biquad,
    deess_env: f32,
    deess_gain: f32,
    last_process_time_ms: f32,
}

impl FormantVoiceEngine {
    /// Creates an engine without loading ONNX files (Pure DSP / unit test mode).
    pub fn new(params: VoiceParams) -> Self {
        Self::new_with_models(params, None)
    }

    /// Creates an engine and attempts to load `SwiftF0` + `OpenVoice V2` from `models_dir`.
    pub fn new_with_models(params: VoiceParams, models_dir: Option<&Path>) -> Self {
        let dsp = FormantPsolaDsp::new(SAMPLE_RATE as f32, params);

        let mut engine = Self {
            dsp,
            neural_vc: None,
            chest_shelf: SvfFilter::default(),
            presence_shelf: SvfFilter::default(),
            smooth_chest_db: 0.0,
            smooth_presence_db: 0.0,
            breath_bp: Biquad::band_pass(SAMPLE_RATE as f32, 2600.0, 0.8),
            voice_env: 0.0,
            rng_state: 0x2468_ACE1,
            deess_hp: Biquad::high_pass(SAMPLE_RATE as f32, 5200.0, 0.707),
            deess_hp2: Biquad::high_pass(SAMPLE_RATE as f32, 5200.0, 0.707),
            deess_lp: Biquad::low_pass(SAMPLE_RATE as f32, 5200.0, 0.707),
            deess_lp2: Biquad::low_pass(SAMPLE_RATE as f32, 5200.0, 0.707),
            deess_env: 0.0,
            deess_gain: 1.0,
            last_process_time_ms: 0.0,
        };

        if let Some(dir) = models_dir {
            if let Err(e) = engine.load_models_from_dir(dir) {
                eprintln!("[NextVC] Optional AI models not active ({e}); running DSP fallback.");
            }
        }
        dsp_check(&mut engine.dsp);
        engine
    }

    fn load_models_from_dir(&mut self, dir: &Path) -> Result<()> {
        let status = ModelStatus::detect(dir);
        if status.has_swift_f0() {
            let swift_path = dir.join("swift_f0.onnx");
            match SwiftF0Session::load(&swift_path) {
                Ok(sess) => {
                    self.dsp.attach_swift_f0(Some(sess));
                }
                Err(e) => eprintln!("[NextVC] SwiftF0 load warning: {e}"),
            }
        }
        if status.has_full_neural_vc() {
            let presets = PresetEmbeddings::load_from_dir(dir).unwrap_or_default();
            let params = self.dsp.params();
            let vc = NeuralVcStream::start(dir, presets, params.input_voice, params.ai_block_mode)?;
            self.neural_vc = Some(vc);
        }
        Ok(())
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
}

#[inline]
fn dsp_check(_: &mut FormantPsolaDsp) {}

impl VoiceEngine for FormantVoiceEngine {
    fn name(&self) -> &str {
        if self.dsp.params().engine_mode == EngineMode::NeuralAi && self.neural_vc.is_some() {
            "Neural AI (OpenVoice V2 + SwiftF0)"
        } else if self.dsp.params().engine_mode != EngineMode::PureDsp && self.dsp.has_swift_f0() {
            "Hybrid AI (SwiftF0 + Formant DSP)"
        } else {
            "Pure Formant DSP"
        }
    }

    fn process_chunk(&mut self, input: &[f32]) -> Result<Vec<f32>> {
        let start = Instant::now();
        let params = self.dsp.params();
        let has_custom_tgt = self
            .neural_vc
            .as_ref()
            .and_then(|v| v.custom_target_name())
            .is_some();

        let use_neural = params.engine_mode == EngineMode::NeuralAi
            && self.neural_vc.is_some()
            && (!params.is_neutral() || has_custom_tgt);

        let output = if use_neural {
            // Clean, direct path: optional RNNoise denoising only (skip SwiftF0/YIN/LPC overhead
            // on the audio thread so OpenVoice V2 gets maximum CPU headroom on 2-core CPUs).
            let cleaned = self.dsp.denoise_only(input);
            let vc_input = cleaned.clone();

            let g = params.gender_intensity.clamp(0.0, 1.5);
            let g_map = if g <= 1.0 {
                0.82 * g
            } else {
                0.82 + (g - 1.0) * 0.72
            };
            let eff_neural_strength = match params.target_voice {
                TargetVoice::Female | TargetVoice::Male => {
                    (params.neural_strength * g_map).clamp(0.0, 1.25)
                }
                TargetVoice::Natural => params.neural_strength.clamp(0.0, 1.25),
            };
            let vc = self.neural_vc.as_mut().expect("checked is_some");
            let (neural_raw, aligned_dry) = vc.process_chunk(
                &vc_input,
                &cleaned,
                params.target_voice,
                params.voice_style,
                eff_neural_strength,
                params.air_preserve,
                params.ai_silence_skip,
            );

            // Studio post-neural shaping: preserve HiFi-GAN warmth by default, apply user EQ/Timbre deltas
            let sr = SAMPLE_RATE as f32;
            let ns = params.neural_strength.clamp(0.0, 1.25);
            let preset = VoiceParams::from_config(params.input_voice, params.target_voice);
            let timbre_delta = params.timbre - preset.timbre;
            let g_eq = g.min(1.35);
            let (base_chest_db, base_pres_db, chest_fc, pres_fc) = match params.target_voice {
                TargetVoice::Female => (-1.3 * ns * g_eq, 1.0 * ns * g_eq, 170.0, 3100.0),
                TargetVoice::Male => (1.4 * ns * g_eq, -0.8 * ns * g_eq, 160.0, 2800.0),
                TargetVoice::Natural => (0.0, 0.0, 180.0, 2800.0),
            };
            let target_chest =
                (base_chest_db + params.chest_eq_db + (-timbre_delta * 4.0)).clamp(-10.0, 10.0);
            let target_pres =
                (base_pres_db + params.presence_eq_db + (timbre_delta * 3.8)).clamp(-10.0, 10.0);
            self.smooth_chest_db = self.smooth_chest_db * 0.85 + target_chest * 0.15;
            self.smooth_presence_db = self.smooth_presence_db * 0.85 + target_pres * 0.15;
            self.chest_shelf
                .set_low_shelf(sr, chest_fc, 0.707, self.smooth_chest_db);
            self.presence_shelf
                .set_high_shelf(sr, pres_fc, 0.707, self.smooth_presence_db);

            let extra_breath = (params.breathiness - preset.breathiness)
                .max(0.0)
                .clamp(0.0, 0.25);
            let deess_amt = params.deesser.clamp(0.0, 1.0);
            let mix = params.mix.clamp(0.0, 1.0);
            let mut shaped_out = Vec::with_capacity(neural_raw.len());

            for (i, &s) in neural_raw.iter().enumerate() {
                let mut y = self.chest_shelf.process(s);
                y = self.presence_shelf.process(y);

                let abs_y = y.abs();
                if abs_y > self.voice_env {
                    self.voice_env = self.voice_env * 0.90 + abs_y * 0.10;
                } else {
                    self.voice_env = self.voice_env * 0.995 + abs_y * 0.005;
                }
                if extra_breath > 0.001 && self.voice_env > 0.006 {
                    let noise = self.next_white_noise();
                    let air = self.breath_bp.process(noise);
                    y += air * self.voice_env * extra_breath * 0.45;
                }

                if deess_amt > 0.01 {
                    // Split-band de-esser: attenuate ONLY the sibilant band (>5.2 kHz) when it
                    // exceeds a natural level, so fricatives stay clear but never harsh.
                    // LR4 crossover (LP + HP sum to a flat response), then scale only the HP band
                    let hf = self.deess_hp2.process(self.deess_hp.process(y));
                    let lf = self.deess_lp2.process(self.deess_lp.process(y));
                    let a = hf.abs();
                    if a > self.deess_env {
                        self.deess_env += (a - self.deess_env) * 0.30;
                    } else {
                        self.deess_env += (a - self.deess_env) * 0.008;
                    }
                    let thresh = 0.14 - 0.06 * deess_amt;
                    let target_g = if self.deess_env > thresh {
                        ((thresh / self.deess_env).powf(0.9)).max(0.45)
                    } else {
                        1.0
                    };
                    if target_g < self.deess_gain {
                        self.deess_gain += (target_g - self.deess_gain) * 0.25;
                    } else {
                        self.deess_gain += (target_g - self.deess_gain) * 0.002;
                    }
                    y = lf + hf * self.deess_gain;
                }
                let dry = aligned_dry.get(i).copied().unwrap_or(0.0);
                shaped_out.push(soft_limit(dry * (1.0 - mix) + y * mix));
            }
            shaped_out
        } else {
            self.dsp.process_chunk(input)
        };

        self.last_process_time_ms = start.elapsed().as_secs_f32() * 1000.0;
        Ok(output)
    }

    fn reset(&mut self) {
        self.dsp.reset();
        if let Some(ref mut vc) = self.neural_vc {
            vc.reset();
        }
        self.chest_shelf.reset();
        self.presence_shelf.reset();
        self.breath_bp.reset();
        self.voice_env = 0.0;
        self.deess_hp.reset();
        self.deess_hp2.reset();
        self.deess_lp.reset();
        self.deess_lp2.reset();
        self.deess_env = 0.0;
        self.deess_gain = 1.0;
        self.last_process_time_ms = 0.0;
    }

    fn last_process_time_ms(&self) -> f32 {
        self.last_process_time_ms
    }

    fn update_params(&mut self, params: VoiceParams) {
        let prev = self.dsp.params();
        self.dsp.set_params(params);
        if let Some(ref mut vc) = self.neural_vc {
            vc.set_input_voice(params.input_voice);
            vc.set_block_mode(params.ai_block_mode);
            if prev.input_voice != params.input_voice || prev.target_voice != params.target_voice {
                vc.recalibrate_source();
            }
            if prev.engine_mode != params.engine_mode && params.engine_mode == EngineMode::NeuralAi {
                vc.reset();
            }
        }
    }

    fn recalibrate_base_f0(&mut self) {
        self.dsp.recalibrate_base_f0();
        if let Some(ref mut vc) = self.neural_vc {
            vc.recalibrate_source();
        }
    }

    fn detected_f0_hz(&self) -> f32 {
        self.dsp.detected_f0_hz()
    }

    fn target_f0_hz(&self) -> f32 {
        let p = self.dsp.params();
        if p.engine_mode == EngineMode::NeuralAi && self.neural_vc.is_some() {
            let in_f0 = self.dsp.detected_f0_hz();
            if in_f0 > 0.0 {
                return match p.target_voice {
                    TargetVoice::Female => (in_f0 * 1.85).clamp(175.0, 255.0),
                    TargetVoice::Male => (in_f0 * 0.62).clamp(80.0, 150.0),
                    TargetVoice::Natural => in_f0,
                };
            }
        }
        self.dsp.target_f0_hz()
    }

    fn speaker_base_f0_hz(&self) -> f32 {
        self.dsp.speaker_base_f0_hz()
    }

    fn h1_h2_db(&self) -> f32 {
        self.dsp.h1_h2_db()
    }

    fn formants_hz(&self) -> (f32, f32, f32) {
        self.dsp.formants_hz()
    }

    fn vad_prob(&self) -> f32 {
        self.dsp.vad_prob()
    }

    fn neural_infer_ms(&self) -> f32 {
        self.neural_vc
            .as_ref()
            .map(|v| v.last_infer_ms())
            .unwrap_or(0.0)
    }

    fn neural_rtf(&self) -> f32 {
        self.neural_vc.as_ref().map(|v| v.last_rtf()).unwrap_or(0.0)
    }

    fn neural_ready(&self) -> bool {
        self.neural_vc
            .as_ref()
            .map(|v| v.is_ready())
            .unwrap_or(false)
    }

    fn source_calibrated(&self) -> bool {
        self.neural_vc
            .as_ref()
            .map(|v| v.source_calibrated())
            .unwrap_or(false)
    }

    fn load_custom_target_wav(&mut self, path: &Path) -> Result<()> {
        if let Some(ref mut vc) = self.neural_vc {
            vc.request_custom_target_wav(path)?;
        }
        Ok(())
    }

    fn clear_custom_target_wav(&mut self) {
        if let Some(ref mut vc) = self.neural_vc {
            vc.clear_custom_target();
        }
    }

    fn reload_models(&mut self, dir: &Path) -> Result<()> {
        self.neural_vc = None;
        self.load_models_from_dir(dir)
    }
}
