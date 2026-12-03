use std::collections::VecDeque;
use std::f32::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

use anyhow::{bail, Context, Result};
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use realfft::num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex};

use crate::dsp::{soft_limit, Biquad, InputVoice, TargetVoice, VoiceStyle};

pub const OPENVOICE_SAMPLE_RATE: f32 = 22050.0;
pub const OPENVOICE_N_FFT: usize = 1024;
pub const OPENVOICE_HOP: usize = 256;
pub const OPENVOICE_PAD: usize = 384;
pub const OPENVOICE_BINS: usize = 513;
pub const SWIFTF0_SAMPLE_RATE: f32 = 16000.0;

pub const SWIFT_F0_URL: &str =
    "https://huggingface.co/FredrikKarlssonSpeech/swift-f0-onnx/resolve/main/onnx/model.onnx";
pub const TONE_REF_ENCODER_URL: &str =
    "https://huggingface.co/voiceclonnx/openvoice-v2/resolve/main/tone_ref_encoder.onnx";
pub const TONE_CONVERTER_URL: &str =
    "https://huggingface.co/voiceclonnx/openvoice-v2/resolve/main/tone_converter.onnx";

pub type SpeakerEmbedding = [f32; 256];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineMode {
    NeuralAi,
    HybridAi,
    PureDsp,
}

impl EngineMode {
    pub fn label(self) -> &'static str {
        match self {
            EngineMode::NeuralAi => "Neural AI",
            EngineMode::HybridAi => "Hybrid AI",
            EngineMode::PureDsp => "Pure DSP",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AiBlockMode {
    Fast,
    Balanced,
    Smooth,
}

impl AiBlockMode {
    pub fn label(self) -> &'static str {
        match self {
            AiBlockMode::Fast => "Fast (~245ms)",
            AiBlockMode::Balanced => "Balanced (~315ms)",
            AiBlockMode::Smooth => "Smooth (~350ms)",
        }
    }

    pub fn spec_frames(self) -> (usize, usize, usize) {
        // (left_ctx_frames, hop_frames, right_ctx_frames)
        // Balanced (3, 27, 2) => T=32 (power-of-2 aligned, 313.5ms hop, 84.4% active efficiency);
        // right_ctx_frames >= 2 (512 samples) ensures room for the SOLA_X_FADE + SOLA_PHASE_SEARCH tail.
        match self {
            AiBlockMode::Fast => (3, 21, 2),     // T=26 (244ms hop)
            AiBlockMode::Balanced => (3, 27, 2), // T=32 (313.5ms hop)
            AiBlockMode::Smooth => (4, 30, 2),   // T=36 (348ms hop)
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelStatus {
    pub models_dir: PathBuf,
    pub swift_f0_present: bool,
    pub ref_encoder_present: bool,
    pub converter_present: bool,
    pub presets_present: bool,
}

impl ModelStatus {
    pub fn detect(dir: &Path) -> Self {
        let presets_dir = dir.join("presets");
        let presets_present = [
            "clear_female.emb",
            "soft_female.emb",
            "androgynous.emb",
            "warm_male.emb",
            "deep_male.emb",
        ]
        .iter()
        .all(|name| presets_dir.join(name).is_file());

        Self {
            models_dir: dir.to_path_buf(),
            swift_f0_present: dir.join("swift_f0.onnx").is_file(),
            ref_encoder_present: dir.join("tone_ref_encoder.onnx").is_file(),
            converter_present: dir.join("tone_converter.onnx").is_file(),
            presets_present,
        }
    }

    pub fn has_swift_f0(&self) -> bool {
        self.swift_f0_present
    }

    pub fn has_full_neural_vc(&self) -> bool {
        self.ref_encoder_present && self.converter_present
    }
}

pub fn resolve_models_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    let has_models = |d: &Path| {
        d.is_dir() && (d.join("tone_converter.onnx").is_file() || d.join("swift_f0.onnx").is_file())
    };
    let cwd = PathBuf::from("models");
    if has_models(&cwd) {
        return cwd;
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir0) = exe.parent() {
            for rel in ["models", "../models", "../../models"] {
                let candidate = dir0.join(rel);
                if has_models(&candidate) {
                    return candidate;
                }
            }
        }
    }
    let manifest_models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models");
    if has_models(&manifest_models) {
        return manifest_models;
    }
    cwd
}

pub fn download_models(models_dir: &Path) -> Result<()> {
    fs::create_dir_all(models_dir)
        .with_context(|| format!("Failed to create models directory {:?}", models_dir))?;

    let downloads = [
        ("swift_f0.onnx", SWIFT_F0_URL),
        ("tone_ref_encoder.onnx", TONE_REF_ENCODER_URL),
        ("tone_converter.onnx", TONE_CONVERTER_URL),
    ];

    for (filename, url) in downloads {
        let dest = models_dir.join(filename);
        if dest.is_file() && fs::metadata(&dest).map(|m| m.len() > 10_000).unwrap_or(false) {
            continue;
        }
        let tmp = models_dir.join(format!("{filename}.tmp"));
        println!("Downloading {filename} from {url} ...");
        let status = Command::new("curl")
            .args(["-fSL", "--retry", "2", "-o"])
            .arg(&tmp)
            .arg(url)
            .status()
            .context("Failed to execute curl to download AI models")?;
        if !status.success() {
            let _ = fs::remove_file(&tmp);
            bail!("curl failed while downloading {filename}");
        }
        fs::rename(&tmp, &dest)
            .with_context(|| format!("Failed to move {:?} into place", dest))?;
    }
    Ok(())
}

static ORT_INIT: OnceLock<std::result::Result<(), String>> = OnceLock::new();

/// Dynamically initialize ONNX Runtime from system `libonnxruntime.so`.
pub fn init_ort() -> Result<()> {
    let res = ORT_INIT.get_or_init(|| {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
            if !env_path.is_empty() {
                candidates.push(PathBuf::from(env_path));
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                candidates.push(parent.join("libonnxruntime.so"));
                candidates.push(parent.join("libonnxruntime.so.1.23"));
            }
        }
        for p in [
            "/usr/lib/x86_64-linux-gnu/libonnxruntime.so.1.23",
            "/usr/lib/x86_64-linux-gnu/libonnxruntime.so.1.23.2",
            "/usr/lib/x86_64-linux-gnu/libonnxruntime.so",
            "/usr/lib/libonnxruntime.so",
            "/usr/local/lib/libonnxruntime.so",
            "./libonnxruntime.so",
        ] {
            candidates.push(PathBuf::from(p));
        }

        let found = candidates.into_iter().find(|p| p.exists());
        let dylib_path = match found {
            Some(p) => p,
            None => {
                return Err(
                    "Could not find libonnxruntime.so (checked ORT_DYLIB_PATH and /usr/lib)"
                        .to_string(),
                )
            }
        };

        let builder = ort::init_from(&dylib_path)
            .map_err(|e| format!("ort::init_from({:?}) failed: {e}", dylib_path))?;
        let _ = builder.commit();
        Ok(())
    });

    match res {
        Ok(()) => Ok(()),
        Err(msg) => bail!("{msg}"),
    }
}

/// Physical-core count heuristic so ONNX Runtime avoids Hyper-Threading contention.
pub fn optimal_cpu_threads() -> usize {
    let logical = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    (logical / 2).clamp(1, 4)
}

pub fn load_embedding_file(path: &Path) -> Result<SpeakerEmbedding> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("Failed to read speaker embedding {:?}", path))?;
    let mut vals = Vec::with_capacity(256);
    for token in text.split_whitespace() {
        let v: f32 = token
            .parse()
            .with_context(|| format!("Invalid float token in {:?}", path))?;
        if !v.is_finite() {
            bail!("Non-finite embedding value in {:?}", path);
        }
        vals.push(v);
    }
    if vals.len() != 256 {
        bail!(
            "Expected 256 dims in {:?}, found {}",
            path,
            vals.len()
        );
    }
    let mut emb = [0.0f32; 256];
    emb.copy_from_slice(&vals);
    Ok(emb)
}

#[derive(Debug, Clone)]
pub struct PresetEmbeddings {
    pub soft_female: SpeakerEmbedding,
    pub clear_female: SpeakerEmbedding,
    pub androgynous: SpeakerEmbedding,
    pub warm_male: SpeakerEmbedding,
    pub deep_male: SpeakerEmbedding,
}

impl Default for PresetEmbeddings {
    fn default() -> Self {
        Self {
            soft_female: [0.0; 256],
            clear_female: [0.0; 256],
            androgynous: [0.0; 256],
            warm_male: [0.0; 256],
            deep_male: [0.0; 256],
        }
    }
}

fn blend_emb(a: &SpeakerEmbedding, b: &SpeakerEmbedding, w_a: f32) -> SpeakerEmbedding {
    let w_a = w_a.clamp(0.0, 1.0);
    let w_b = 1.0 - w_a;
    let norm_a = a.iter().map(|v| v * v).sum::<f32>().sqrt();
    let norm_b = b.iter().map(|v| v * v).sum::<f32>().sqrt();
    let target_norm = w_a * norm_a + w_b * norm_b;
    let mut out = [0.0f32; 256];
    let mut sum_sq = 0.0f32;
    for i in 0..256 {
        let v = w_a * a[i] + w_b * b[i];
        out[i] = v;
        sum_sq += v * v;
    }
    let norm = sum_sq.sqrt();
    if norm < 1e-6 {
        return [0.0; 256];
    }
    let scale = target_norm / norm;
    for v in &mut out {
        *v *= scale;
    }
    out
}

impl PresetEmbeddings {
    pub fn load_from_dir(models_dir: &Path) -> Result<Self> {
        let p = models_dir.join("presets");
        Ok(Self {
            soft_female: load_embedding_file(&p.join("soft_female.emb"))?,
            clear_female: load_embedding_file(&p.join("clear_female.emb"))?,
            androgynous: load_embedding_file(&p.join("androgynous.emb"))?,
            warm_male: load_embedding_file(&p.join("warm_male.emb"))?,
            deep_male: load_embedding_file(&p.join("deep_male.emb"))?,
        })
    }

    pub fn for_target(&self, target: TargetVoice, style: Option<VoiceStyle>) -> SpeakerEmbedding {
        if let Some(st) = style {
            return match st {
                VoiceStyle::SoftFemale => blend_emb(&self.clear_female, &self.soft_female, 0.30),
                VoiceStyle::ClearFemale => self.clear_female,
                VoiceStyle::Androgynous => self.androgynous,
                VoiceStyle::WarmMale => self.warm_male,
                VoiceStyle::DeepMale => self.deep_male,
            };
        }
        match target {
            TargetVoice::Female => blend_emb(&self.clear_female, &self.soft_female, 0.55),
            TargetVoice::Male => self.warm_male,
            TargetVoice::Natural => self.androgynous,
        }
    }

    pub fn default_source(&self, input: InputVoice) -> SpeakerEmbedding {
        match input {
            InputVoice::Male => self.warm_male,
            InputVoice::Female => self.clear_female,
            InputVoice::Auto => self.androgynous,
        }
    }

    #[allow(dead_code)]
    pub fn default_source_for_pair(
        &self,
        input: InputVoice,
        _target: TargetVoice,
    ) -> SpeakerEmbedding {
        self.default_source(input)
    }
}

#[inline]
fn ort_err<E: std::fmt::Display>(err: E) -> anyhow::Error {
    anyhow::anyhow!("{err}")
}

fn load_ort_session(model_path: &Path, threads: usize) -> Result<Session> {
    init_ort()?;
    let b = Session::builder().map_err(ort_err)?;
    let b = b
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(ort_err)?;
    let b = b.with_intra_threads(threads).map_err(ort_err)?;
    let mut b = b.with_inter_threads(1).map_err(ort_err)?;
    b.commit_from_file(model_path)
        .map_err(ort_err)
        .with_context(|| format!("Failed to load ONNX model {:?}", model_path))
}

/// Fast 2D-CNN neural pitch & voicing estimator (`swift_f0.onnx`, ~1.6ms CPU).
pub struct SwiftF0Session {
    session: Session,
    dec_buf: Vec<f32>,
}

impl SwiftF0Session {
    pub fn load(model_path: &Path) -> Result<Self> {
        let session = load_ort_session(model_path, 1)?;
        Ok(Self {
            session,
            dec_buf: Vec::with_capacity(1024),
        })
    }

    /// Estimates `(period_48k, aperiodicity)` from a 48 kHz analysis window.
    pub fn estimate_48k(
        &mut self,
        samples_48k: &[f32],
        min_f0: f32,
        max_f0: f32,
    ) -> Option<(f32, f32)> {
        if samples_48k.len() < 48 {
            return None;
        }
        self.dec_buf.clear();
        for ch in samples_48k.chunks_exact(3) {
            self.dec_buf.push((ch[0] + ch[1] + ch[2]) * (1.0 / 3.0));
        }
        // Normalize quiet mic input so SwiftF0 locks voicing cleanly at -40 dBFS as well as 0 dBFS
        if !self.dec_buf.is_empty() {
            let rms = (self.dec_buf.iter().map(|&s| s * s).sum::<f32>()
                / self.dec_buf.len() as f32)
                .sqrt();
            if rms > 0.001 && rms < 0.05 {
                let g = (0.08 / rms).min(20.0);
                for s in &mut self.dec_buf {
                    *s = (*s * g).clamp(-1.0, 1.0);
                }
            }
        }
        // Minimum required input for internal 1024-pt STFT is 256 samples; pad left if tiny.
        if self.dec_buf.len() < 320 {
            let pad = 320 - self.dec_buf.len();
            let mut padded = vec![0.0f32; pad];
            padded.extend_from_slice(&self.dec_buf);
            self.dec_buf = padded;
        }

        let len = self.dec_buf.len();
        let input_tensor = Tensor::from_array(([1usize, len], self.dec_buf.clone())).ok()?;
        let outputs = self
            .session
            .run(ort::inputs!["input_audio" => input_tensor])
            .ok()?;

        let (_, pitches) = outputs["pitch_hz"].try_extract_tensor::<f32>().ok()?;
        let (_, confs) = outputs["confidence"].try_extract_tensor::<f32>().ok()?;
        if pitches.is_empty() || confs.is_empty() {
            return None;
        }

        let n_frames = pitches.len().min(confs.len());
        let tail_start = n_frames.saturating_sub(2);
        let mut best_f0 = 0.0f32;
        let mut best_conf = -1.0f32;
        for idx in tail_start..n_frames {
            let f0 = pitches[idx];
            let c = confs[idx];
            if f0.is_finite() && c.is_finite() {
                if f0 >= min_f0 && f0 <= max_f0 {
                    if c > best_conf {
                        best_conf = c;
                        best_f0 = f0;
                    }
                } else if best_conf < 0.0 {
                    best_conf = c * 0.4;
                    best_f0 = f0;
                }
            }
        }

        if best_conf < 0.0 || best_f0 <= 1.0 {
            return None;
        }

        let conf = best_conf.clamp(0.0, 1.0);
        // Map SwiftF0 [0..1] confidence onto YIN aperiodicity scale where <=0.42 is voiced
        let aperiodicity = if conf >= 0.50 {
            (0.18 * (1.0 - conf) / 0.50).clamp(0.02, 0.18)
        } else {
            (0.45 + 0.55 * (1.0 - conf / 0.50)).clamp(0.45, 1.0)
        };
        let period_48k = 48000.0 / best_f0.clamp(45.0, 500.0);
        Some((period_48k, aperiodicity))
    }
}

/// Linear magnitude STFT matching OpenVoice V2 upstream `spectrogram_torch`.
pub struct OpenVoiceStft {
    hann: [f32; OPENVOICE_N_FFT],
    fft: Arc<dyn RealToComplex<f32>>,
    frame_in: Vec<f32>,
    spec_out: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
}

impl Default for OpenVoiceStft {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenVoiceStft {
    pub fn new() -> Self {
        let mut hann = [0.0f32; OPENVOICE_N_FFT];
        for (i, w) in hann.iter_mut().enumerate() {
            *w = 0.5 * (1.0 - (2.0 * PI * i as f32 / OPENVOICE_N_FFT as f32).cos());
        }
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(OPENVOICE_N_FFT);
        let spec_out = fft.make_output_vec();
        let scratch = fft.make_scratch_vec();
        Self {
            hann,
            fft,
            frame_in: vec![0.0; OPENVOICE_N_FFT],
            spec_out,
            scratch,
        }
    }

    /// Computes `(n_frames, data)` in row-major `[T, 513]` layout.
    pub fn compute_mag_t513(&mut self, audio_22k: &[f32]) -> (usize, Vec<f32>) {
        let len = audio_22k.len();
        if len < 4 {
            return (0, Vec::new());
        }
        let padded_len = len + 2 * OPENVOICE_PAD;
        let mut padded = Vec::with_capacity(padded_len);

        let reflect_idx = |pos: isize, n: usize| -> usize {
            if n <= 1 {
                return 0;
            }
            let max_i = (n - 1) as isize;
            let mut idx = pos;
            while idx < 0 || idx > max_i {
                if idx < 0 {
                    idx = -idx;
                }
                if idx > max_i {
                    idx = 2 * max_i - idx;
                }
            }
            idx as usize
        };

        for p in 0..OPENVOICE_PAD {
            let idx = reflect_idx(-(OPENVOICE_PAD as isize) + p as isize, len);
            padded.push(audio_22k[idx]);
        }
        padded.extend_from_slice(audio_22k);
        for p in 0..OPENVOICE_PAD {
            let idx = reflect_idx(len as isize + p as isize, len);
            padded.push(audio_22k[idx]);
        }

        let n_frames = 1 + (padded.len().saturating_sub(OPENVOICE_N_FFT)) / OPENVOICE_HOP;
        let mut out = Vec::with_capacity(n_frames * OPENVOICE_BINS);

        for f in 0..n_frames {
            let start = f * OPENVOICE_HOP;
            for i in 0..OPENVOICE_N_FFT {
                self.frame_in[i] = padded[start + i] * self.hann[i];
            }
            let _ = self.fft.process_with_scratch(
                &mut self.frame_in,
                &mut self.spec_out,
                &mut self.scratch,
            );
            for c in &self.spec_out {
                out.push((c.re * c.re + c.im * c.im + 1e-6).sqrt());
            }
        }
        (n_frames, out)
    }

    pub fn transpose_to_513_t(t_by_513: &[f32], n_frames: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; OPENVOICE_BINS * n_frames];
        for t in 0..n_frames {
            let row = &t_by_513[t * OPENVOICE_BINS..(t + 1) * OPENVOICE_BINS];
            for b in 0..OPENVOICE_BINS {
                out[b * n_frames + t] = row[b];
            }
        }
        out
    }
}

/// ONNX session pair for OpenVoice V2 (`tone_ref_encoder.onnx` + `tone_converter.onnx`).
pub struct OpenVoiceV2Session {
    ref_enc: Session,
    converter: Session,
    stft: OpenVoiceStft,
    voiced_spec_ring: VecDeque<[f32; OPENVOICE_BINS]>,
    live_src_g: Option<SpeakerEmbedding>,
    emb_updates: u32,
    hop_count: u32,
}

impl OpenVoiceV2Session {
    pub fn load(models_dir: &Path) -> Result<Self> {
        let threads = optimal_cpu_threads();
        let ref_enc = load_ort_session(&models_dir.join("tone_ref_encoder.onnx"), 1)?;
        let converter = load_ort_session(&models_dir.join("tone_converter.onnx"), threads)?;

        Ok(Self {
            ref_enc,
            converter,
            stft: OpenVoiceStft::new(),
            voiced_spec_ring: VecDeque::with_capacity(320),
            live_src_g: None,
            emb_updates: 0,
            hop_count: 0,
        })
    }

    pub fn reset_source_tracking(&mut self) {
        self.voiced_spec_ring.clear();
        self.live_src_g = None;
        self.emb_updates = 0;
        self.hop_count = 0;
    }

    fn extract_embedding_from_ring(
        &mut self,
        ring: &VecDeque<[f32; OPENVOICE_BINS]>,
    ) -> Result<SpeakerEmbedding> {
        let n_v = ring.len();
        let mut flat = Vec::with_capacity(n_v * OPENVOICE_BINS);
        for frame in ring {
            flat.extend_from_slice(frame);
        }
        self.extract_embedding_from_spec(n_v, flat)
    }

    fn extract_embedding_from_spec(
        &mut self,
        t: usize,
        mag_t_513: Vec<f32>,
    ) -> Result<SpeakerEmbedding> {
        if t == 0 {
            bail!("Reference audio too short for STFT");
        }
        let spec_tensor = Tensor::from_array(([1usize, t, OPENVOICE_BINS], mag_t_513)).map_err(ort_err)?;
        let outputs = self
            .ref_enc
            .run(ort::inputs!["spec" => spec_tensor])
            .map_err(ort_err)?;
        let (_, emb_slice) = outputs["tone_embedding"]
            .try_extract_tensor::<f32>()
            .map_err(ort_err)?;
        if emb_slice.len() < 256 {
            bail!("Unexpected embedding length: {}", emb_slice.len());
        }
        let mut emb = [0.0f32; 256];
        emb.copy_from_slice(&emb_slice[..256]);
        Ok(emb)
    }

    pub fn extract_embedding_22k(&mut self, audio_22k: &[f32]) -> Result<SpeakerEmbedding> {
        let (t, mag) = self.stft.compute_mag_t513(audio_22k);
        self.extract_embedding_from_spec(t, mag)
    }

    pub fn extract_embedding_from_wav(&mut self, wav_path: &Path) -> Result<SpeakerEmbedding> {
        let mut reader = hound::WavReader::open(wav_path)
            .with_context(|| format!("Failed to open WAV {:?}", wav_path))?;
        let spec = reader.spec();
        let ch = spec.channels.max(1) as usize;
        let in_sr = spec.sample_rate.max(8000);

        let raw_samples: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Float => reader
                .samples::<f32>()
                .filter_map(|s| s.ok())
                .collect(),
            hound::SampleFormat::Int => {
                let scale = 1.0 / ((1i64 << (spec.bits_per_sample.saturating_sub(1).min(30))) as f32);
                reader
                    .samples::<i32>()
                    .filter_map(|s| s.ok())
                    .map(|v| (v as f32) * scale)
                    .collect()
            }
        };

        let mut mono = Vec::with_capacity(raw_samples.len() / ch);
        for frame in raw_samples.chunks_exact(ch) {
            let sum: f32 = frame.iter().sum();
            mono.push(sum / ch as f32);
        }
        // Cap reference slice at 12 seconds for fast extraction
        let max_in = (in_sr as usize) * 12;
        if mono.len() > max_in {
            mono.truncate(max_in);
        }
        if mono.len() < in_sr as usize / 4 {
            bail!("Reference WAV is too short (< 0.25s)");
        }

        let audio_22k = if in_sr == 22050 {
            mono
        } else {
            resample_linear_antialiased(&mono, in_sr as f32, OPENVOICE_SAMPLE_RATE)
        };
        self.extract_embedding_22k(&audio_22k)
    }

    fn run_converter(
        &mut self,
        t: usize,
        spec_ct: Vec<f32>,
        src_g: &SpeakerEmbedding,
        tgt_g: &SpeakerEmbedding,
    ) -> Result<Vec<f32>> {
        let spec_tensor =
            Tensor::from_array(([1usize, OPENVOICE_BINS, t], spec_ct)).map_err(ort_err)?;
        let len_tensor = Tensor::from_array(([1usize], vec![t as i64])).map_err(ort_err)?;
        let src_tensor = Tensor::from_array(([1usize, 256, 1], src_g.to_vec())).map_err(ort_err)?;
        let tgt_tensor = Tensor::from_array(([1usize, 256, 1], tgt_g.to_vec())).map_err(ort_err)?;

        let outputs = self
            .converter
            .run(ort::inputs![
                "spec" => spec_tensor,
                "spec_lengths" => len_tensor,
                "src_g" => src_tensor,
                "tgt_g" => tgt_tensor
            ])
            .map_err(ort_err)?;
        let (_, audio_slice) = outputs["audio"]
            .try_extract_tensor::<f32>()
            .map_err(ort_err)?;
        Ok(audio_slice.to_vec())
    }

    pub fn convert_window_22k(
        &mut self,
        audio_22k: &[f32],
        src_g: &SpeakerEmbedding,
        tgt_g: &SpeakerEmbedding,
    ) -> Result<Vec<f32>> {
        let (t, mag_t_513) = self.stft.compute_mag_t513(audio_22k);
        if t == 0 {
            return Ok(Vec::new());
        }
        let spec_ct = OpenVoiceStft::transpose_to_513_t(&mag_t_513, t);
        self.run_converter(t, spec_ct, src_g, tgt_g)
    }

    /// Streams a hop window with pre-shifted voiced-STFT speaker tracking (`100% vc_emb`)
    /// and norm-preserving spherical manifold interpolation.
    #[allow(clippy::too_many_arguments)]
    pub fn convert_streaming_hop(
        &mut self,
        audio_22k: &[f32],
        left_frames: usize,
        hop_frames: usize,
        fallback_src_g: &SpeakerEmbedding,
        base_tgt_g: &SpeakerEmbedding,
        morph_strength: f32,
    ) -> Result<(Vec<f32>, bool)> {
        let (t, mag_t_513) = self.stft.compute_mag_t513(audio_22k);
        if t == 0 {
            return Ok((Vec::new(), self.live_src_g.is_some()));
        }

        // Collect active speech frames from the hop matching `audio_22k`
        let active_start = left_frames.min(t);
        let active_end = (left_frames + hop_frames).min(t);
        for f in active_start..active_end {
            let row_vc = &mag_t_513[f * OPENVOICE_BINS..(f + 1) * OPENVOICE_BINS];
            let mean_vc = row_vc.iter().sum::<f32>() / OPENVOICE_BINS as f32;
            if mean_vc > 0.015 {
                let mut fr_vc = [0.0f32; OPENVOICE_BINS];
                fr_vc.copy_from_slice(row_vc);
                if self.voiced_spec_ring.len() >= 320 {
                    self.voiced_spec_ring.pop_front();
                }
                self.voiced_spec_ring.push_back(fr_vc);
            }
        }

        let should_extract = (self.live_src_g.is_none() && self.voiced_spec_ring.len() >= 4)
            || (self.voiced_spec_ring.len() >= 18
                && ((self.emb_updates < 6 && self.hop_count.is_multiple_of(4))
                    || (self.emb_updates >= 6 && self.hop_count.is_multiple_of(20))));
        if should_extract {
            let vc_ring = std::mem::take(&mut self.voiced_spec_ring);
            let vc_res = self.extract_embedding_from_ring(&vc_ring);
            self.voiced_spec_ring = vc_ring;

            if let Ok(vc_emb) = vc_res {
                self.emb_updates = self.emb_updates.saturating_add(1);
                let a = (1.0 / self.emb_updates as f32).max(0.10);
                match self.live_src_g {
                    None => {
                        self.live_src_g = Some(vc_emb);
                    }
                    Some(ref mut curr) => {
                        for i in 0..256 {
                            curr[i] = curr[i] * (1.0 - a) + vc_emb[i] * a;
                        }
                    }
                }
            }
        }
        self.hop_count = self.hop_count.wrapping_add(1);

        let active_src = self.live_src_g.unwrap_or(*fallback_src_g);
        let eff_tgt = if morph_strength <= 0.005 {
            active_src
        } else {
            // alpha = 1.0 lands exactly on the target voice (no extrapolation artifacts)
            let alpha = morph_strength;
            let mut raw_tgt = [0.0f32; 256];
            let mut sum_raw_sq = 0.0f32;
            let mut sum_base_sq = 0.0f32;
            for i in 0..256 {
                let v = active_src[i] + (base_tgt_g[i] - active_src[i]) * alpha;
                raw_tgt[i] = v;
                sum_raw_sq += v * v;
                sum_base_sq += base_tgt_g[i] * base_tgt_g[i];
            }
            let norm_raw = sum_raw_sq.sqrt().max(1e-6);
            let norm_base = sum_base_sq.sqrt().max(1e-6);
            if morph_strength > 0.05 {
                let target_scale = norm_base / norm_raw;
                let w = morph_strength.min(1.0);
                let scale = 1.0 + (target_scale - 1.0) * w;
                for v in &mut raw_tgt {
                    *v *= scale;
                }
            }
            raw_tgt
        };

        let spec_ct = OpenVoiceStft::transpose_to_513_t(&mag_t_513, t);
        let mut audio = self.run_converter(t, spec_ct, &active_src, &eff_tgt)?;
        if morph_strength > 0.02 && !audio.is_empty() {
            let n_len = audio.len().min(audio_22k.len()).max(1);
            let vc_rms =
                (audio[..n_len].iter().map(|s| s * s).sum::<f32>() / n_len as f32).sqrt();
            let dry_rms =
                (audio_22k[..n_len].iter().map(|s| s * s).sum::<f32>() / n_len as f32).sqrt();
            let rms_ratio = if dry_rms > 1e-4 {
                (vc_rms / dry_rms).clamp(0.35, 1.20)
            } else {
                0.75
            };
            let mut vc_lp1 = Biquad::low_pass(OPENVOICE_SAMPLE_RATE, 3600.0, 0.7071);
            let mut vc_lp2 = Biquad::low_pass(OPENVOICE_SAMPLE_RATE, 3600.0, 0.7071);
            let mut vc_hp1 = Biquad::high_pass(OPENVOICE_SAMPLE_RATE, 3600.0, 0.7071);
            let mut vc_hp2 = Biquad::high_pass(OPENVOICE_SAMPLE_RATE, 3600.0, 0.7071);
            let mut dry_hp1 = Biquad::high_pass(OPENVOICE_SAMPLE_RATE, 3600.0, 0.7071);
            let mut dry_hp2 = Biquad::high_pass(OPENVOICE_SAMPLE_RATE, 3600.0, 0.7071);
            let cons_w = (morph_strength / 0.35).clamp(0.0, 1.0) * 0.36;
            let vc_hf_keep = 1.0 - cons_w * 0.80;
            let dry_hf_gain = cons_w * rms_ratio;
            for (i, sample) in audio.iter_mut().enumerate() {
                let v = *sample;
                let dry_s = audio_22k.get(i).copied().unwrap_or(0.0);
                let lf_vc = vc_lp2.process(vc_lp1.process(v));
                let hf_vc = vc_hp2.process(vc_hp1.process(v));
                let hf_dry = dry_hp2.process(dry_hp1.process(dry_s));
                *sample = lf_vc + hf_vc * vc_hf_keep + hf_dry * dry_hf_gain;
            }
        }
        Ok((audio, self.live_src_g.is_some()))
    }
}

fn resample_linear_antialiased(input: &[f32], in_sr: f32, out_sr: f32) -> Vec<f32> {
    if input.is_empty() || (in_sr - out_sr).abs() < 1.0 {
        return input.to_vec();
    }
    let cutoff = (in_sr.min(out_sr) * 0.43).clamp(1000.0, 20000.0);
    let mut lpf = Biquad::low_pass(in_sr, cutoff, 0.707);
    let filtered: Vec<f32> = input.iter().map(|&s| lpf.process(s)).collect();

    let out_len = ((filtered.len() as f64) * (out_sr as f64) / (in_sr as f64)).round() as usize;
    let mut out = Vec::with_capacity(out_len);
    let step = (filtered.len().saturating_sub(1) as f64) / (out_len.saturating_sub(1).max(1) as f64);
    for i in 0..out_len {
        let pos = i as f64 * step;
        let idx = (pos.floor() as usize).min(filtered.len().saturating_sub(1));
        let next = (idx + 1).min(filtered.len().saturating_sub(1));
        let frac = (pos - idx as f64) as f32;
        out.push(filtered[idx] + (filtered[next] - filtered[idx]) * frac);
    }
    out
}

/// Modified Bessel function of the first kind, order 0 (for the Kaiser window).
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let q = x * x / 4.0;
    for k in 1..40 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < 1e-12 * sum {
            break;
        }
    }
    sum
}

const RESAMPLE_PHASES: usize = 512;

/// High-quality streaming windowed-sinc (Kaiser, beta 9) resampler. The cutoff sits at
/// 47% of the lower Nyquist-limited rate, so aliasing/imaging stays below about -70 dB;
/// the old biquad + cubic path let HF aliasing/images through as audible buzz.
struct StreamingResampler {
    step: f64,
    half: usize,
    table: Vec<f32>,
    buf: Vec<f32>,
    t: f64,
}

impl StreamingResampler {
    fn new(in_sr: f32, out_sr: f32) -> Self {
        let in_sr = in_sr as f64;
        let out_sr = out_sr as f64;
        let down = in_sr > out_sr;
        let fcn = 0.47 * in_sr.min(out_sr) / in_sr; // cycles per input sample
        let half: usize = if down { 40 } else { 20 };
        let taps = 2 * half;
        let beta = 9.0f64;
        let i0b = bessel_i0(beta);
        let mut table = vec![0.0f32; (RESAMPLE_PHASES + 1) * taps];
        for ph in 0..=RESAMPLE_PHASES {
            let frac = ph as f64 / RESAMPLE_PHASES as f64;
            let mut row = vec![0.0f64; taps];
            let mut sum = 0.0f64;
            for (k, r) in row.iter_mut().enumerate() {
                let d = (k as f64 - (half as f64 - 1.0)) - frac;
                let x = 2.0 * fcn * d;
                let sinc = if x.abs() < 1e-9 {
                    1.0
                } else {
                    (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
                };
                let u = d / half as f64;
                let win = if u.abs() < 1.0 {
                    bessel_i0(beta * (1.0 - u * u).sqrt()) / i0b
                } else {
                    0.0
                };
                *r = 2.0 * fcn * sinc * win;
                sum += *r;
            }
            for (k, r) in row.iter().enumerate() {
                table[ph * taps + k] = (*r / sum) as f32;
            }
        }
        Self {
            step: in_sr / out_sr,
            half,
            table,
            buf: vec![0.0; half],
            t: half as f64,
        }
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.buf.resize(self.half, 0.0);
        self.t = self.half as f64;
    }

    fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        let half = self.half;
        let taps = 2 * half;
        self.buf.extend_from_slice(input);
        loop {
            let i0 = self.t.floor() as usize;
            if i0 + half >= self.buf.len() {
                break;
            }
            let frac = self.t - i0 as f64;
            let pos = frac * RESAMPLE_PHASES as f64;
            let ph = pos.floor() as usize;
            let w = (pos - ph as f64) as f32;
            let r0 = &self.table[ph * taps..(ph + 1) * taps];
            let r1 = &self.table[(ph + 1) * taps..(ph + 2) * taps];
            let seg = &self.buf[i0 + 1 - half..i0 + 1 + half];
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            for k in 0..taps {
                acc0 += seg[k] * r0[k];
                acc1 += seg[k] * r1[k];
            }
            out.push(acc0 + (acc1 - acc0) * w);
            self.t += self.step;
        }
        let drop = (self.t.floor() as usize).saturating_sub(half);
        if drop > 0 {
            self.buf.drain(..drop);
            self.t -= drop as f64;
        }
    }
}

enum NeuralJob {
    ProcessHop {
        window_22k: Vec<f32>,
        left_frames: usize,
        hop_frames: usize,
        fallback_src_g: SpeakerEmbedding,
        base_tgt_g: SpeakerEmbedding,
        morph_strength: f32,
        target_out_rms: f32,
    },
    Silence {
        hop_len: usize,
    },
    ResetSource,
    LoadCustomTarget {
        path: PathBuf,
    },
    Shutdown,
}

fn linear_agc_window(
    window: &[f32],
    left_ctx: usize,
    hop_len: usize,
    smooth_gain: &mut f32,
) -> (Vec<f32>, f32) {
    let act_end = (left_ctx + hop_len).min(window.len());
    let act_start = left_ctx.min(act_end);
    let act = &window[act_start..act_end];
    let hop_rms = if act.is_empty() {
        0.0
    } else {
        (act.iter().map(|s| s * s).sum::<f32>() / act.len() as f32).sqrt()
    };
    if hop_rms >= 0.006 {
        let target_in_gain = (0.135 / hop_rms).clamp(0.85, 5.5);
        let ratio = target_in_gain / smooth_gain.max(1e-3);
        let rate = if !(0.55..=1.8).contains(&ratio) { 0.5 } else { 0.15 };
        *smooth_gain = *smooth_gain * (1.0 - rate) + target_in_gain * rate;
    }
    let peak = window.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    let eff_gain = if peak * *smooth_gain > 0.92 {
        0.92 / peak.max(1e-6)
    } else {
        *smooth_gain
    };
    (window.iter().map(|&s| s * eff_gain).collect(), hop_rms)
}

enum NeuralResult {
    Audio {
        samples_22k: Vec<f32>,
        target_out_rms: f32,
        source_calibrated: bool,
    },
    Silence {
        hop_len: usize,
    },
    CustomTarget {
        emb: SpeakerEmbedding,
        name: String,
    },
    Error(String),
}

pub struct NeuralTelemetry {
    pub last_infer_ms_bits: AtomicU32,
    pub last_hop_ms_bits: AtomicU32,
    pub source_calibrated: AtomicBool,
    pub ready: AtomicBool,
    pub pending_jobs: AtomicUsize,
}

impl Default for NeuralTelemetry {
    fn default() -> Self {
        Self {
            last_infer_ms_bits: AtomicU32::new(0.0f32.to_bits()),
            last_hop_ms_bits: AtomicU32::new(313.5f32.to_bits()),
            source_calibrated: AtomicBool::new(false),
            ready: AtomicBool::new(false),
            pending_jobs: AtomicUsize::new(0),
        }
    }
}

/// Asynchronous non-blocking streaming OpenVoice V2 voice converter with SOLA stitching.
pub struct NeuralVcStream {
    job_tx: mpsc::Sender<NeuralJob>,
    res_rx: mpsc::Receiver<NeuralResult>,
    worker: Option<JoinHandle<()>>,
    telemetry: Arc<NeuralTelemetry>,

    presets: PresetEmbeddings,
    custom_tgt: Option<(SpeakerEmbedding, String)>,

    block_mode: AiBlockMode,
    input_voice: InputVoice,

    resamp_down: StreamingResampler,
    resamp_up: StreamingResampler,
    in_22k: Vec<f32>,
    out_fifo_48k: VecDeque<f32>,
    up_scratch: Vec<f32>,
    down_scratch: Vec<f32>,

    prev_tail_22k: Vec<f32>,
    last_out_48k: f32,

    smooth_in_gain: f32,
    smooth_out_gain: f32,
    applied_out_gain: f32,
    silent_hop_streak: u32,
    in_underrun: bool,
    underrun_fade_rem: usize,
    dc_x1: f32,
    dc_y1: f32,
    air_hp1: Biquad,
    air_hp2: Biquad,
    air_delay_48k: VecDeque<f32>,
    dry_delay_48k: VecDeque<f32>,
}

const SOLA_X_FADE: usize = 320; // ~14.5 ms @ 22.05 kHz (needs right ctx >= 320 + 56)
const SOLA_PHASE_SEARCH: usize = 56; // +-2.5 ms micro phase alignment @ 22.05 kHz

impl NeuralVcStream {
    pub fn start(
        models_dir: &Path,
        presets: PresetEmbeddings,
        input_voice: InputVoice,
        block_mode: AiBlockMode,
    ) -> Result<Self> {
        let mut session = OpenVoiceV2Session::load(models_dir)?;
        // Warm up ORT memory arenas with non-zero audio on the exact runtime frame count
        let (warm_l, warm_h, warm_r) = block_mode.spec_frames();
        let warm: Vec<f32> = (0..OPENVOICE_HOP * (warm_l + warm_h + warm_r))
            .map(|i| (i as f32 * 0.03).sin() * 0.02)
            .collect();
        let zero_g = [0.0f32; 256];
        let _ = session.convert_window_22k(&warm, &zero_g, &zero_g);

        let telemetry = Arc::new(NeuralTelemetry::default());
        telemetry.ready.store(true, Ordering::Relaxed);

        let (job_tx, job_rx) = mpsc::channel::<NeuralJob>();
        let (res_tx, res_rx) = mpsc::channel::<NeuralResult>();
        let worker_tel = Arc::clone(&telemetry);

        let (_, init_hop_frames, _) = block_mode.spec_frames();
        let worker = thread::Builder::new()
            .name("nextvc-neural-vc".to_string())
            .spawn(move || {
                let init_hop_ms =
                    ((init_hop_frames * OPENVOICE_HOP) as f32 / OPENVOICE_SAMPLE_RATE) * 1000.0;
                while let Ok(job) = job_rx.recv() {
                    match job {
                        NeuralJob::Shutdown => break,
                        NeuralJob::ResetSource => {
                            session.reset_source_tracking();
                        }
                        NeuralJob::Silence { hop_len } => {
                            let _ = res_tx.send(NeuralResult::Silence { hop_len });
                        }
                        NeuralJob::ProcessHop {
                            window_22k,
                            left_frames,
                            hop_frames,
                            fallback_src_g,
                            base_tgt_g,
                            morph_strength,
                            target_out_rms,
                        } => {
                            let t0 = std::time::Instant::now();
                            let win_hop_ms =
                                ((hop_frames * OPENVOICE_HOP) as f32 / OPENVOICE_SAMPLE_RATE)
                                    * 1000.0;
                            let res = session.convert_streaming_hop(
                                &window_22k,
                                left_frames,
                                hop_frames,
                                &fallback_src_g,
                                &base_tgt_g,
                                morph_strength,
                            );
                            let infer_ms = t0.elapsed().as_secs_f32() * 1000.0;
                            worker_tel.pending_jobs.fetch_sub(1, Ordering::Relaxed);
                            let prev =
                                f32::from_bits(worker_tel.last_infer_ms_bits.load(Ordering::Relaxed));
                            let smooth_ms = if prev <= 0.1 {
                                infer_ms
                            } else {
                                prev * 0.65 + infer_ms * 0.35
                            };
                            worker_tel
                                .last_infer_ms_bits
                                .store(smooth_ms.to_bits(), Ordering::Relaxed);
                            worker_tel
                                .last_hop_ms_bits
                                .store(win_hop_ms.max(init_hop_ms).to_bits(), Ordering::Relaxed);
                            match res {
                                Ok((full_wav, source_calibrated)) => {
                                    let _ = res_tx.send(NeuralResult::Audio {
                                        samples_22k: full_wav,
                                        target_out_rms,
                                        source_calibrated,
                                    });
                                }
                                Err(e) => {
                                    let _ = res_tx.send(NeuralResult::Error(format!("{e}")));
                                }
                            }
                        }
                        NeuralJob::LoadCustomTarget { path } => {
                            match session.extract_embedding_from_wav(&path) {
                                Ok(emb) => {
                                    let name = path
                                        .file_name()
                                        .and_then(|s| s.to_str())
                                        .unwrap_or("custom.wav")
                                        .to_string();
                                    let _ = res_tx.send(NeuralResult::CustomTarget { emb, name });
                                }
                                Err(e) => {
                                    let _ = res_tx.send(NeuralResult::Error(format!(
                                        "WAV load error: {e}"
                                    )));
                                }
                            }
                        }
                    }
                }
            })
            .context("Failed to spawn neural VC worker thread")?;

        let (left_frames, hop_frames, right_frames) = block_mode.spec_frames();
        let left_ctx = left_frames * OPENVOICE_HOP;
        let hop_48k = ((hop_frames * OPENVOICE_HOP) as f64 * (48000.0 / OPENVOICE_SAMPLE_RATE as f64))
            .round() as usize;
        let right_48k =
            ((right_frames * OPENVOICE_HOP) as f64 * (48000.0 / OPENVOICE_SAMPLE_RATE as f64))
                .round() as usize;
        let prime_len = hop_48k + right_48k + (hop_48k * 9) / 10;
        let mut out_fifo_48k = VecDeque::with_capacity(hop_48k * 5);
        let mut air_delay_48k = VecDeque::with_capacity(hop_48k * 5);
        let mut dry_delay_48k = VecDeque::with_capacity(hop_48k * 5);
        out_fifo_48k.resize(prime_len, 0.0);
        air_delay_48k.resize(prime_len, 0.0);
        dry_delay_48k.resize(prime_len, 0.0);

        let mut in_22k = Vec::with_capacity(16384);
        in_22k.resize(left_ctx, 0.0);

        Ok(Self {
            job_tx,
            res_rx,
            worker: Some(worker),
            telemetry,
            presets,
            custom_tgt: None,
            block_mode,
            input_voice,
            resamp_down: StreamingResampler::new(48000.0, OPENVOICE_SAMPLE_RATE),
            resamp_up: StreamingResampler::new(OPENVOICE_SAMPLE_RATE, 48000.0),
            in_22k,
            out_fifo_48k,
            up_scratch: Vec::with_capacity(16384),
            down_scratch: Vec::with_capacity(2048),
            prev_tail_22k: vec![0.0; SOLA_X_FADE],
            last_out_48k: 0.0,
            smooth_in_gain: 1.0,
            smooth_out_gain: 1.0,
            applied_out_gain: 1.0,
            silent_hop_streak: 0,
            in_underrun: false,
            underrun_fade_rem: 0,
            dc_x1: 0.0,
            dc_y1: 0.0,
            air_hp1: Biquad::high_pass(48000.0, 11200.0, 0.707),
            air_hp2: Biquad::high_pass(48000.0, 11200.0, 0.707),
            air_delay_48k,
            dry_delay_48k,
        })
    }

    pub fn set_block_mode(&mut self, mode: AiBlockMode) {
        if self.block_mode != mode {
            self.block_mode = mode;
            self.reset();
        }
    }

    pub fn set_input_voice(&mut self, input_voice: InputVoice) {
        if self.input_voice != input_voice {
            self.input_voice = input_voice;
        }
    }

    pub fn recalibrate_source(&mut self) {
        let _ = self.job_tx.send(NeuralJob::ResetSource);
        self.telemetry
            .source_calibrated
            .store(false, Ordering::Relaxed);
    }

    pub fn request_custom_target_wav(&mut self, path: &Path) -> Result<()> {
        if !path.is_file() {
            bail!("Target WAV file does not exist: {:?}", path);
        }
        let _ = self.job_tx.send(NeuralJob::LoadCustomTarget {
            path: path.to_path_buf(),
        });
        Ok(())
    }

    pub fn clear_custom_target(&mut self) {
        self.custom_tgt = None;
    }

    pub fn custom_target_name(&self) -> Option<&str> {
        self.custom_tgt.as_ref().map(|(_, n)| n.as_str())
    }

    pub fn is_ready(&self) -> bool {
        self.telemetry.ready.load(Ordering::Relaxed)
    }

    pub fn last_infer_ms(&self) -> f32 {
        f32::from_bits(self.telemetry.last_infer_ms_bits.load(Ordering::Relaxed))
    }

    pub fn last_rtf(&self) -> f32 {
        let hop = f32::from_bits(self.telemetry.last_hop_ms_bits.load(Ordering::Relaxed)).max(1.0);
        self.last_infer_ms() / hop
    }

    pub fn source_calibrated(&self) -> bool {
        self.telemetry.source_calibrated.load(Ordering::Relaxed)
    }

    pub fn reset(&mut self) {
        while self.res_rx.try_recv().is_ok() {}
        self.resamp_down.reset();
        self.resamp_up.reset();
        let (left_frames, hop_frames, right_frames) = self.block_mode.spec_frames();
        let left_ctx = left_frames * OPENVOICE_HOP;
        self.in_22k.clear();
        self.in_22k.resize(left_ctx, 0.0);
        let hop_48k = ((hop_frames * OPENVOICE_HOP) as f64 * (48000.0 / OPENVOICE_SAMPLE_RATE as f64))
            .round() as usize;
        let right_48k =
            ((right_frames * OPENVOICE_HOP) as f64 * (48000.0 / OPENVOICE_SAMPLE_RATE as f64))
                .round() as usize;
        let prime_len = hop_48k + right_48k + (hop_48k * 9) / 10;
        self.out_fifo_48k.clear();
        self.out_fifo_48k.resize(prime_len, 0.0);
        self.air_hp1.reset();
        self.air_hp2.reset();
        self.air_delay_48k.clear();
        self.air_delay_48k.resize(prime_len, 0.0);
        self.dry_delay_48k.clear();
        self.dry_delay_48k.resize(prime_len, 0.0);
        self.prev_tail_22k.fill(0.0);
        self.last_out_48k = 0.0;
        self.smooth_in_gain = 1.0;
        self.smooth_out_gain = 1.0;
        self.applied_out_gain = 1.0;
        self.silent_hop_streak = 0;
        self.in_underrun = false;
        self.underrun_fade_rem = 0;
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
    }

    fn drain_results(&mut self) {
        let (left_frames, hop_frames, _) = self.block_mode.spec_frames();
        let left_ctx = left_frames * OPENVOICE_HOP;
        let hop_len = hop_frames * OPENVOICE_HOP;

        while let Ok(res) = self.res_rx.try_recv() {
            match res {
                NeuralResult::Audio {
                    samples_22k,
                    target_out_rms,
                    source_calibrated,
                } => {
                    self.telemetry
                        .source_calibrated
                        .store(source_calibrated, Ordering::Relaxed);
                    if samples_22k.len() >= left_ctx + hop_len {
                        let mut stitched = Self::sola_stitch(
                            &samples_22k,
                            left_ctx,
                            hop_len,
                            &mut self.prev_tail_22k,
                        );
                        let stitched_rms = (stitched.iter().map(|s| s * s).sum::<f32>()
                            / stitched.len().max(1) as f32)
                            .sqrt();
                        // Level only from voiced (low-frequency dominant) hops, and slowly. Updating
                        // on fricative hops would boost quiet "s/sh/f" sounds to vowel loudness,
                        // which is what makes converted speech sound harsh and glitchy.
                        let mut lp = 0.0f32;
                        let mut e_lf = 0.0f32;
                        for &v in &stitched {
                            lp += 0.29 * (v - lp);
                            e_lf += lp * lp;
                        }
                        let lf_rms = (e_lf / stitched.len().max(1) as f32).sqrt();
                        let voiced = lf_rms > 0.55 * stitched_rms;
                        if stitched_rms > 0.003 && voiced {
                            let target_mk = (target_out_rms / stitched_rms).clamp(0.80, 5.0);
                            self.smooth_out_gain = self.smooth_out_gain * 0.80 + target_mk * 0.20;
                        }
                        // Remove any sub-Hz DC offset and ramp gain linearly across the hop
                        let g0 = self.applied_out_gain;
                        let g1 = self.smooth_out_gain;
                        let n = stitched.len().max(1) as f32;
                        for (i, s) in stitched.iter_mut().enumerate() {
                            let x = *s;
                            let dc_clean = x - self.dc_x1 + 0.995 * self.dc_y1;
                            self.dc_x1 = x;
                            self.dc_y1 = dc_clean;
                            let g = g0 + (g1 - g0) * ((i + 1) as f32 / n);
                            *s = soft_limit(dc_clean * g);
                        }
                        self.applied_out_gain = g1;
                        self.up_scratch.clear();
                        self.resamp_up.process(&stitched, &mut self.up_scratch);
                        self.out_fifo_48k.extend(self.up_scratch.iter().copied());
                    }
                }
                NeuralResult::Silence { hop_len: sil_hop } => {
                    let xf = SOLA_X_FADE.min(sil_hop);
                    let mut faded = Vec::with_capacity(sil_hop);
                    for k in 0..xf {
                        let t = 0.5 * (1.0 - (PI * k as f32 / xf as f32).cos());
                        faded.push(self.prev_tail_22k[k] * (1.0 - t));
                    }
                    faded.resize(sil_hop, 0.0);
                    self.prev_tail_22k.fill(0.0);
                    self.up_scratch.clear();
                    self.resamp_up.process(&faded, &mut self.up_scratch);
                    self.out_fifo_48k.extend(self.up_scratch.iter().copied());
                }
                NeuralResult::CustomTarget { emb, name } => {
                    self.custom_tgt = Some((emb, name));
                }
                NeuralResult::Error(msg) => {
                    eprintln!("[NeuralVC] {msg}");
                }
            }
        }
    }

    /// Micro-phase-aligned correlation-adaptive crossfade stitch: searches `±SOLA_PHASE_SEARCH`
    /// samples around `nominal_start` to prevent phase-cancellation flutter dips, then blends
    /// between raised-cosine linear (coherent voiced) and equal-power (unvoiced) weights.
    fn sola_stitch(
        full_wav: &[f32],
        nominal_start: usize,
        hop_len: usize,
        prev_tail: &mut [f32],
    ) -> Vec<f32> {
        let xf = SOLA_X_FADE.min(hop_len).min(prev_tail.len());
        let max_start = full_wav.len().saturating_sub(hop_len + xf);
        let nom = nominal_start.min(max_start);

        let tail_energy: f32 = prev_tail[..xf].iter().map(|s| s * s).sum();
        let mut out = Vec::with_capacity(hop_len);
        if tail_energy < 1e-6 {
            let seg = &full_wav[nom..nom + hop_len + xf];
            let fade = 96.min(hop_len);
            for (k, &v) in seg.iter().take(hop_len).enumerate() {
                let g = if k < fade {
                    0.5 * (1.0 - (PI * k as f32 / fade as f32).cos())
                } else {
                    1.0
                };
                out.push(v * g);
            }
            prev_tail.fill(0.0);
            prev_tail[..xf].copy_from_slice(&seg[hop_len..hop_len + xf]);
            return out;
        }

        let lo = nom.saturating_sub(SOLA_PHASE_SEARCH).min(max_start);
        let hi = (nom + SOLA_PHASE_SEARCH).min(max_start);
        let mut best_pos = nom;
        let mut best_score = f32::NEG_INFINITY;
        let mut best_r = 0.0f32;
        for pos in lo..=hi {
            let cand = &full_wav[pos..pos + xf];
            let mut dot = 0.0f32;
            let mut e_cand = 0.0f32;
            for k in 0..xf {
                let c = cand[k];
                dot += prev_tail[k] * c;
                e_cand += c * c;
            }
            let r = dot / ((tail_energy * e_cand).sqrt() + 1e-9);
            let dist = (pos as isize - nom as isize).abs() as f32;
            let score = r - 0.0005 * dist;
            if score > best_score {
                best_score = score;
                best_r = r;
                best_pos = pos;
            }
        }

        let seg = &full_wav[best_pos..best_pos + hop_len + xf];
        let coh = ((best_r - 0.25) / 0.45).clamp(0.0, 1.0);
        for k in 0..xf {
            let u = k as f32 / xf as f32;
            let lin_b = 0.5 * (1.0 - (PI * u).cos());
            let lin_a = 1.0 - lin_b;
            let ep_b = (0.5 * PI * u).sin();
            let ep_a = (0.5 * PI * u).cos();
            let w_a = coh * lin_a + (1.0 - coh) * ep_a;
            let w_b = coh * lin_b + (1.0 - coh) * ep_b;
            out.push(prev_tail[k] * w_a + seg[k] * w_b);
        }
        out.extend_from_slice(&seg[xf..hop_len]);

        prev_tail.fill(0.0);
        prev_tail[..xf].copy_from_slice(&seg[hop_len..hop_len + xf]);
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn process_chunk(
        &mut self,
        vc_in_48k: &[f32],
        raw_48k: &[f32],
        target_voice: TargetVoice,
        style: Option<VoiceStyle>,
        strength: f32,
        air_preserve: f32,
        silence_skip: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        self.drain_results();

        for &raw_s in raw_48k {
            let hp = self.air_hp2.process(self.air_hp1.process(raw_s));
            self.air_delay_48k.push_back(hp);
            self.dry_delay_48k.push_back(raw_s);
        }

        self.down_scratch.clear();
        self.resamp_down.process(vc_in_48k, &mut self.down_scratch);
        self.in_22k.extend_from_slice(&self.down_scratch);

        let (left_frames, hop_frames, right_frames) = self.block_mode.spec_frames();
        let left_ctx = left_frames * OPENVOICE_HOP;
        let hop_len = hop_frames * OPENVOICE_HOP;
        let right_ctx = right_frames * OPENVOICE_HOP;
        let needed = left_ctx + hop_len + right_ctx;

        if self.in_22k.len() >= needed {
            let window = self.in_22k[..needed].to_vec();
            self.in_22k.drain(0..hop_len);

            let (norm_window, hop_rms) =
                linear_agc_window(&window, left_ctx, hop_len, &mut self.smooth_in_gain);

            if hop_rms < 0.0012 {
                self.silent_hop_streak = self.silent_hop_streak.saturating_add(1);
            } else {
                self.silent_hop_streak = 0;
            }

            if silence_skip && self.silent_hop_streak >= 2 {
                let _ = self.job_tx.send(NeuralJob::Silence { hop_len });
            } else {
                let target_out_rms = (hop_rms * 3.0).clamp(0.12, 0.18);
                if self.telemetry.pending_jobs.load(Ordering::Relaxed) < 4 {
                    // Until the live speaker embedding locks in (first few voiced frames), assume
                    // a typical voice of the selected input gender.
                    let fallback_src_g = self.presets.default_source(self.input_voice);
                    let base_tgt_g = if let Some((emb, _)) = &self.custom_tgt {
                        *emb
                    } else {
                        self.presets.for_target(target_voice, style)
                    };
                    let morph_strength = strength.clamp(0.0, 1.50);

                    self.telemetry.pending_jobs.fetch_add(1, Ordering::Relaxed);
                    if self
                        .job_tx
                        .send(NeuralJob::ProcessHop {
                            window_22k: norm_window,
                            left_frames,
                            hop_frames,
                            fallback_src_g,
                            base_tgt_g,
                            morph_strength,
                            target_out_rms,
                        })
                        .is_err()
                    {
                        self.telemetry.pending_jobs.fetch_sub(1, Ordering::Relaxed);
                    }
                } else {
                    // CPU momentarily saturated: enqueue silent hop in strict FIFO order
                    let _ = self.job_tx.send(NeuralJob::Silence { hop_len });
                }
            }
        }

        self.drain_results();

        let hop_48k = ((hop_frames * OPENVOICE_HOP) as f64 * (48000.0 / OPENVOICE_SAMPLE_RATE as f64))
            .round() as usize;
        if self.out_fifo_48k.len() > hop_48k * 3 {
            let excess = self.out_fifo_48k.len() - hop_48k * 2;
            self.out_fifo_48k.drain(0..excess);
            let air_drop = excess.min(self.air_delay_48k.len());
            self.air_delay_48k.drain(0..air_drop);
            let dry_drop = excess.min(self.dry_delay_48k.len());
            self.dry_delay_48k.drain(0..dry_drop);
        }

        let air_amt = air_preserve.clamp(0.0, 1.0);
        let mut output = Vec::with_capacity(vc_in_48k.len());
        let mut aligned_dry = Vec::with_capacity(vc_in_48k.len());
        for i in 0..vc_in_48k.len() {
            let s = match self.out_fifo_48k.pop_front() {
                Some(mut v) => {
                    if self.in_underrun {
                        self.in_underrun = false;
                        self.underrun_fade_rem = 64;
                    }
                    if self.underrun_fade_rem > 0 {
                        let k = 64 - self.underrun_fade_rem;
                        let ramp = 0.5 * (1.0 - (PI * k as f32 / 64.0).cos());
                        v *= ramp;
                        self.underrun_fade_rem -= 1;
                    }
                    self.last_out_48k = v;
                    v
                }
                None => {
                    self.in_underrun = true;
                    self.last_out_48k *= 0.992;
                    self.last_out_48k
                }
            };
            let ultra_air = self.air_delay_48k.pop_front().unwrap_or(0.0);
            let dry_s = self
                .dry_delay_48k
                .pop_front()
                .unwrap_or_else(|| raw_48k.get(i).copied().unwrap_or(0.0));
            output.push(soft_limit(s + ultra_air * (0.02 * air_amt)));
            aligned_dry.push(dry_s);
        }
        (output, aligned_dry)
    }
}

impl Drop for NeuralVcStream {
    fn drop(&mut self) {
        let _ = self.job_tx.send(NeuralJob::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Helper Mutex-free shared status snapshot passed back to caller if needed later.
#[allow(dead_code)]
pub fn _check_send_sync() {
    fn assert_send<T: Send>() {}
    assert_send::<SwiftF0Session>();
    assert_send::<OpenVoiceV2Session>();
    assert_send::<NeuralVcStream>();
    assert_send::<Mutex<()>>();
}

#[cfg(test)]
mod resampler_tests {
    use super::StreamingResampler;

    fn tone(sr: f32, hz: f32, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * hz * i as f32 / sr).sin() * 0.5)
            .collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|s| s * s).sum::<f32>() / x.len().max(1) as f32).sqrt()
    }

    #[test]
    fn test_streaming_resampler_passband_and_alias_rejection() {
        // 48 kHz -> 22.05 kHz, fed in awkward chunk sizes like the real engine does
        let mut down = StreamingResampler::new(48000.0, 22050.0);
        let run = |r: &mut StreamingResampler, x: &[f32]| {
            let mut out = Vec::new();
            for ch in x.chunks(509) {
                r.process(ch, &mut out);
            }
            out
        };
        let pass = run(&mut down, &tone(48000.0, 1000.0, 48000));
        let passband_rms = rms(&pass[2000..]);
        assert!(
            (passband_rms - 0.3536).abs() < 0.01,
            "1 kHz passband gain should be unity, got rms {passband_rms:.4}"
        );
        assert!((pass.len() as i32 - 22050).abs() < 30, "wrong output length {}", pass.len());

        // 14 kHz is above the 11.025 kHz target Nyquist: must be rejected, not aliased
        let mut down2 = StreamingResampler::new(48000.0, 22050.0);
        let alias = run(&mut down2, &tone(48000.0, 14000.0, 48000));
        let alias_db = 20.0 * (rms(&alias[2000..]) / 0.3536).max(1e-9).log10();
        assert!(alias_db < -50.0, "aliasing only {alias_db:.1} dB down");

        // 22.05 kHz -> 48 kHz: passband unity, image above 11 kHz suppressed
        let mut up = StreamingResampler::new(22050.0, 48000.0);
        let up_out = run(&mut up, &tone(22050.0, 3000.0, 22050));
        let up_rms = rms(&up_out[4000..]);
        assert!((up_rms - 0.3536).abs() < 0.01, "upsampler gain off: {up_rms:.4}");
    }
}
