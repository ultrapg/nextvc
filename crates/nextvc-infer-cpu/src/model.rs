//! Canonical Beatrice v2 (`2.0.0-rc.0`) model loader, parser, and validator.
//!
//! Directly loads Beatrice v2 paraphernalia directories, `.zip` archives, and
//! in-memory `&[u8]` slices (for bundled voices) with strict byte-size,
//! finite-f16, and TOML manifest validation. Exposes clean read-only parsed
//! weights so both `nextvc-infer-cpu` and `nextvc-infer-gpu` run against
//! the exact same validated tensors.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use nextvc_core::{ModelFormatInfo, ModelMetadata, NextVCError, Result, VoiceGender, VoiceId};
use serde::Deserialize;

use crate::f16::{f16_slice_to_f32_vec, f32_to_f16, parse_f16_le_bytes};

/// Supported Beatrice v2 paraphernalia version string.
pub const BEATRICE_VERSION: &str = "2.0.0-rc.0";

/// Native Beatrice v2 input sample rate (Hz).
pub const IN_SAMPLE_RATE: u32 = 16_000;
/// Native Beatrice v2 output sample rate (Hz).
pub const OUT_SAMPLE_RATE: u32 = 24_000;
/// Native Beatrice v2 input hop size (10 ms at 16 kHz).
pub const IN_HOP_LENGTH: usize = 160;
/// Native Beatrice v2 output hop size (10 ms at 24 kHz).
pub const OUT_HOP_LENGTH: usize = 240;

pub const PHONE_CHANNELS: usize = 128;
pub const PITCH_BINS: usize = 448;
pub const PITCH_BINS_PER_OCTAVE: usize = 96;
pub const HIDDEN_CHANNELS: usize = 256;
pub const VQ_CODEBOOK_SIZE: usize = 512;
pub const VQ_TOPK: usize = 4;
pub const KV_SPEAKER_LEN: usize = 384;
pub const KV_SPEAKER_CHANNELS: usize = 128;
pub const PRENET_BLOCKS: usize = 4;
pub const PRENET_HEADS: usize = 4;
pub const FORMANT_BINS: usize = 9;
pub const MAX_SPEAKERS: usize = 256;

/// Exact verified `.bin` file sizes in bytes for Beatrice `2.0.0-rc.0`.
pub const PHONE_EXTRACTOR_BYTES: usize = 7_244_608;
pub const PITCH_ESTIMATOR_BYTES: usize = 3_499_136;
pub const WAVEFORM_GENERATOR_BYTES: usize = 7_921_664;
pub const EMBEDDING_SETTER_BYTES: usize = 264_192;
pub const SPEAKER_EMBEDDINGS_BASE_BYTES: usize = FORMANT_BINS * HIDDEN_CHANNELS * 2; // 4,608
pub const SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES: usize =
    (VQ_CODEBOOK_SIZE * PHONE_CHANNELS + HIDDEN_CHANNELS + KV_SPEAKER_LEN * KV_SPEAKER_CHANNELS)
        * 2; // 229,888

/// In-memory byte slices for loading a Beatrice v2 model without touching disk.
#[derive(Debug, Clone, Copy)]
pub struct BeatriceModelSlices<'a> {
    pub phone_extractor: &'a [u8],
    pub pitch_estimator: &'a [u8],
    pub waveform_generator: &'a [u8],
    pub embedding_setter: &'a [u8],
    pub speaker_embeddings: &'a [u8],
    pub manifest_toml: Option<&'a str>,
}

/// Parsed speaker voice entry from `beatrice_paraphernalia_*.toml`.
#[derive(Debug, Clone, PartialEq)]
pub struct BeatriceVoiceInfo {
    pub speaker_id: u32,
    pub name: String,
    pub description: String,
    pub average_pitch: f32,
    pub portrait_path: Option<String>,
}

/// Parsed manifest from `beatrice_paraphernalia_*.toml`.
#[derive(Debug, Clone, PartialEq)]
pub struct BeatriceManifest {
    pub version: String,
    pub name: String,
    pub description: String,
    pub author: String,
    pub license: String,
    pub voices: Vec<BeatriceVoiceInfo>,
}

#[derive(Debug, Deserialize)]
struct RawTomlManifest {
    model: RawTomlModel,
    #[serde(default)]
    voice: BTreeMap<String, RawTomlVoice>,
}

#[derive(Debug, Deserialize)]
struct RawTomlModel {
    version: String,
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    author: Option<String>,
    #[serde(default)]
    license: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawTomlVoice {
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default = "default_average_pitch")]
    average_pitch: f32,
    #[serde(default)]
    portrait: Option<RawTomlPortrait>,
}

#[derive(Debug, Deserialize)]
struct RawTomlPortrait {
    #[serde(default)]
    path: String,
}

fn default_average_pitch() -> f32 {
    60.0
}

/// Parses and validates a Beatrice v2 paraphernalia TOML manifest string.
pub fn parse_manifest_toml(toml_str: &str) -> Result<BeatriceManifest> {
    let raw: RawTomlManifest = toml::from_str(toml_str).map_err(|e| {
        NextVCError::InvalidModel(format!("Failed to parse Beatrice TOML manifest: {e}"))
    })?;

    if raw.model.version != BEATRICE_VERSION {
        return Err(NextVCError::InvalidModel(format!(
            "Unsupported Beatrice model version '{}'; expected '{}'",
            raw.model.version, BEATRICE_VERSION
        )));
    }

    let mut indexed: BTreeMap<u32, BeatriceVoiceInfo> = BTreeMap::new();
    for (k, v) in raw.voice {
        let id: u32 = k.parse().map_err(|_| {
            NextVCError::InvalidModel(format!(
                "Invalid voice key '[voice.{k}]' in manifest (expected non-negative integer)"
            ))
        })?;
        if !v.average_pitch.is_finite() || !(0.0..=128.0).contains(&v.average_pitch) {
            return Err(NextVCError::InvalidModel(format!(
                "Voice {id} has invalid average_pitch {} (expected finite value in 0..=128)",
                v.average_pitch
            )));
        }
        indexed.insert(
            id,
            BeatriceVoiceInfo {
                speaker_id: id,
                name: v.name,
                description: v.description.trim().to_string(),
                average_pitch: v.average_pitch,
                portrait_path: v
                    .portrait
                    .map(|p| p.path)
                    .filter(|s| !s.trim().is_empty()),
            },
        );
    }

    if indexed.is_empty() {
        return Err(NextVCError::InvalidModel(
            "Beatrice manifest defines zero voices ([voice.0] required)".into(),
        ));
    }

    // Verify contiguous 0..n_speakers
    let mut voices = Vec::with_capacity(indexed.len());
    for (expected, (id, info)) in indexed.into_iter().enumerate() {
        if id != expected as u32 {
            return Err(NextVCError::InvalidModel(format!(
                "Voice IDs in manifest must be contiguous starting at 0 (expected {expected}, found {id})"
            )));
        }
        voices.push(info);
    }

    Ok(BeatriceManifest {
        version: raw.model.version,
        name: raw.model.name,
        description: raw.model.description.trim().to_string(),
        author: raw
            .model
            .author
            .unwrap_or_else(|| "Project Beatrice / Community".into()),
        license: raw.model.license.unwrap_or_else(|| "MIT".into()),
        voices,
    })
}

/// Linear layer weights (`weight: [out_features, in_features]`, optional `bias: [out_features]`).
#[derive(Debug, Clone)]
pub struct LinearWeights {
    pub out_features: usize,
    pub in_features: usize,
    pub weight: Vec<u16>,
    pub bias: Option<Vec<u16>>,
}

/// 1D Convolution weights (`weight: [out_channels, in_channels/groups, kernel_size]`, optional `bias: [out_channels]`).
#[derive(Debug, Clone)]
pub struct Conv1dWeights {
    pub out_channels: usize,
    pub in_channels: usize,
    pub kernel_size: usize,
    pub groups: usize,
    pub weight: Vec<u16>,
    pub bias: Option<Vec<u16>>,
}

/// Affine LayerNorm parameters (`weight: [channels]`, `bias: [channels]`).
#[derive(Debug, Clone)]
pub struct LayerNormWeights {
    pub channels: usize,
    pub weight: Vec<u16>,
    pub bias: Vec<u16>,
}

/// Self-attention weights for `PhoneExtractor` (`in_proj_weight: [num_heads, 3, head_dim, embed_dim]`).
/// Q and K projections are already pre-scaled by `head_dim^(-1/4)` with `attn_norm` merged.
#[derive(Debug, Clone)]
pub struct SelfAttentionWeights {
    pub embed_dim: usize,
    pub num_heads: usize,
    pub in_proj_weight: Vec<u16>,
    pub in_proj_bias: Vec<u16>,
    pub out_proj: LinearWeights,
}

/// Cross-attention Q and output projection weights (from `waveform_generator.bin`).
/// Q projection is already pre-scaled by `head_qk^(-1/4)` with `attn_norm` merged.
#[derive(Debug, Clone)]
pub struct CrossAttentionQOutWeights {
    pub in_q_channels: usize,
    pub qk_channels: usize,
    pub vo_channels: usize,
    pub out_channels: usize,
    pub num_heads: usize,
    pub q_proj: LinearWeights,
    pub out_proj: LinearWeights,
}

/// Cross-attention K/V projection weights for one prenet block (from `embedding_setter.bin`).
/// K projection is already pre-scaled by `head_qk^(-1/4)`.
#[derive(Debug, Clone)]
pub struct CrossAttentionKvBlockWeights {
    pub num_heads: usize,
    pub head_qk: usize,
    pub head_vo: usize,
    pub in_kv_channels: usize,
    /// Per head `[head_qk, in_kv_channels]`
    pub k_weights: Vec<Vec<u16>>,
    /// Per head `[head_vo, in_kv_channels]`
    pub v_weights: Vec<Vec<u16>>,
    /// Per head `[head_qk]`
    pub k_biases: Vec<Vec<u16>>,
    /// Per head `[head_vo]`
    pub v_biases: Vec<Vec<u16>>,
}

/// Single ConvNeXt block weights (with optional self-attention or cross-attention).
#[derive(Debug, Clone)]
pub struct ConvNeXtBlockWeights {
    pub self_attn: Option<SelfAttentionWeights>,
    pub cross_attn: Option<CrossAttentionQOutWeights>,
    pub dwconv: Conv1dWeights,
    pub pwconv1: LinearWeights,
    pub pwconv2: LinearWeights,
}

/// Stack of ConvNeXt blocks (`embed` -> optional `norm` -> `blocks` -> optional `final_norm`).
#[derive(Debug, Clone)]
pub struct ConvNeXtStackWeights {
    pub embed: Conv1dWeights,
    pub norm: Option<LayerNormWeights>,
    pub blocks: Vec<ConvNeXtBlockWeights>,
    pub final_norm: Option<LayerNormWeights>,
    pub delay: usize,
    pub use_ws: bool,
}

/// Parsed `phone_extractor.bin` weights.
#[derive(Debug, Clone)]
pub struct PhoneExtractorWeights {
    pub conv0: Conv1dWeights,
    pub conv1: Conv1dWeights,
    pub conv2: Conv1dWeights,
    pub conv3: Conv1dWeights,
    pub conv4: Conv1dWeights,
    pub conv5: Conv1dWeights,
    pub backbone: ConvNeXtStackWeights,
    pub head: Conv1dWeights,
}

/// Parsed `pitch_estimator.bin` weights.
#[derive(Debug, Clone)]
pub struct PitchEstimatorWeights {
    pub instfreq_embed_0: Conv1dWeights,
    pub instfreq_embed_1: Conv1dWeights,
    pub corr_embed_0: Conv1dWeights,
    pub corr_embed_1: Conv1dWeights,
    pub backbone: ConvNeXtStackWeights,
    pub head: Conv1dWeights,
}

/// Parsed `waveform_generator.bin` weights.
#[derive(Debug, Clone)]
pub struct WaveformGeneratorWeights {
    pub embed_phone: Conv1dWeights,
    /// `[448, 256]`
    pub embed_quantized_pitch: Vec<u16>,
    pub embed_pitch_features: Conv1dWeights,
    pub prenet: ConvNeXtStackWeights,
    pub ir_generator: ConvNeXtStackWeights,
    pub ir_generator_post: Conv1dWeights,
    /// `[512]`
    pub ir_window: Vec<u16>,
    pub aperiodicity_generator: ConvNeXtStackWeights,
    pub aperiodicity_generator_post: Conv1dWeights,
    pub post_filter_generator: ConvNeXtStackWeights,
    pub post_filter_generator_post: Conv1dWeights,
}

/// Parsed `embedding_setter.bin` weights (4 blocks of cross-attention K/V projections).
#[derive(Debug, Clone)]
pub struct EmbeddingSetterWeights {
    pub blocks: Vec<CrossAttentionKvBlockWeights>,
}

/// Parsed `speaker_embeddings.bin` weights.
#[derive(Debug, Clone)]
pub struct SpeakerEmbeddingsWeights {
    pub n_speakers: usize,
    /// `[n_speakers, 512, 128]`
    pub vq_codebooks: Vec<u16>,
    /// `[n_speakers, 256]`
    pub embed_speaker: Vec<u16>,
    /// `[9, 256]`
    pub embed_formant_shift: Vec<u16>,
    /// `[n_speakers, 384, 128]`
    pub key_value_speaker_embedding: Vec<u16>,
}

impl SpeakerEmbeddingsWeights {
    /// Returns `[512 * 128]` f16 codebook slice for `speaker_id`.
    #[inline]
    pub fn vq_codebook(&self, speaker_id: usize) -> &[u16] {
        let stride = VQ_CODEBOOK_SIZE * PHONE_CHANNELS;
        let start = speaker_id * stride;
        &self.vq_codebooks[start..start + stride]
    }

    /// Returns `[256]` f16 additive speaker embedding for `speaker_id`.
    #[inline]
    pub fn speaker_embed(&self, speaker_id: usize) -> &[u16] {
        let start = speaker_id * HIDDEN_CHANNELS;
        &self.embed_speaker[start..start + HIDDEN_CHANNELS]
    }

    /// Returns `[256]` f16 formant shift embedding for bin index `0..9`.
    #[inline]
    pub fn formant_embed(&self, bin: usize) -> &[u16] {
        let start = bin * HIDDEN_CHANNELS;
        &self.embed_formant_shift[start..start + HIDDEN_CHANNELS]
    }

    /// Returns `[384 * 128]` f16 cross-attention speaker KV embedding for `speaker_id`.
    #[inline]
    pub fn kv_speaker_embed(&self, speaker_id: usize) -> &[u16] {
        let stride = KV_SPEAKER_LEN * KV_SPEAKER_CHANNELS;
        let start = speaker_id * stride;
        &self.key_value_speaker_embedding[start..start + stride]
    }

    /// Checks whether the speaker's VQ codebook contains any non-zero entries.
    pub fn has_populated_vq(&self, speaker_id: usize) -> bool {
        self.vq_codebook(speaker_id)
            .iter()
            .any(|&b| (b & 0x7FFF) != 0)
    }
}

/// Shared immutable base weights (`phone_extractor` + `pitch_estimator` + optionally
/// `waveform_generator` + `embedding_setter`) so bundled voices never duplicate 19 MB in RAM.
#[derive(Debug)]
pub struct SharedBaseWeights {
    pub phone_extractor: Arc<PhoneExtractorWeights>,
    pub pitch_estimator: Arc<PitchEstimatorWeights>,
    pub waveform_generator: Arc<WaveformGeneratorWeights>,
    pub embedding_setter: Arc<EmbeddingSetterWeights>,
}

impl SharedBaseWeights {
    /// Parses the 4 constant `2.0.0-rc.0` base `.bin` slices once.
    pub fn from_slices(
        phone_extractor: &[u8],
        pitch_estimator: &[u8],
        waveform_generator: &[u8],
        embedding_setter: &[u8],
    ) -> Result<Self> {
        Ok(Self {
            phone_extractor: Arc::new(parse_phone_extractor(phone_extractor)?),
            pitch_estimator: Arc::new(parse_pitch_estimator(pitch_estimator)?),
            waveform_generator: Arc::new(parse_waveform_generator(waveform_generator)?),
            embedding_setter: Arc::new(parse_embedding_setter(embedding_setter)?),
        })
    }
}

/// Complete validated Beatrice v2 (`2.0.0-rc.0`) voice conversion model.
///
/// All weights are stored in compact canonical IEEE-754 `f16` (`u16`) row-major
/// order (~19.1 MB total) and shared via `Arc` for cheap reuse across CPU and GPU
/// backends.
#[derive(Debug, Clone)]
pub struct BeatriceModel {
    pub manifest: BeatriceManifest,
    pub phone_extractor: Arc<PhoneExtractorWeights>,
    pub pitch_estimator: Arc<PitchEstimatorWeights>,
    pub waveform_generator: Arc<WaveformGeneratorWeights>,
    pub embedding_setter: Arc<EmbeddingSetterWeights>,
    pub speaker_embeddings: Arc<SpeakerEmbeddingsWeights>,
}

impl BeatriceModel {
    /// Returns format metadata describing Beatrice v2 (`2.0.0-rc.0`).
    pub fn format_info() -> ModelFormatInfo {
        ModelFormatInfo {
            format_name: "Beatrice v2 Paraphernalia".into(),
            version: BEATRICE_VERSION.into(),
            architecture: "Beatrice-v2 ConvNeXt+CrossAttn+PitchSyncOLA".into(),
            file_extension: "bin/toml".into(),
        }
    }

    /// Loads a Beatrice v2 model from a path (paraphernalia directory, `.zip` archive,
    /// or `.toml` file inside a paraphernalia directory).
    pub fn load_from_path(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Err(NextVCError::ModelNotFound(path.display().to_string()));
        }
        if path.is_dir() {
            return Self::load_from_dir(path);
        }
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "zip" => Self::load_from_zip(path),
            "toml" => {
                let parent = path.parent().ok_or_else(|| {
                    NextVCError::InvalidModel(format!(
                        "Cannot resolve parent directory of {}",
                        path.display()
                    ))
                })?;
                Self::load_from_dir(parent)
            }
            _ => Err(NextVCError::InvalidModel(format!(
                "Unsupported Beatrice model path '{}': expected paraphernalia directory, .toml manifest, or .zip archive",
                path.display()
            ))),
        }
    }

    /// Loads a Beatrice v2 model directly from a paraphernalia directory on disk.
    pub fn load_from_dir(dir: &Path) -> Result<Self> {
        if !dir.is_dir() {
            return Err(NextVCError::ModelNotFound(format!(
                "Model directory does not exist: {}",
                dir.display()
            )));
        }

        let phone_bytes = read_base_bin(dir, "phone_extractor.bin")?;
        let pitch_bytes = read_base_bin(dir, "pitch_estimator.bin")?;
        let wave_bytes = read_base_bin(dir, "waveform_generator.bin")?;
        let setter_bytes = read_base_bin(dir, "embedding_setter.bin")?;
        let spk_bytes = read_required_bin(dir, "speaker_embeddings.bin")?;

        let toml_str = find_and_read_manifest_in_dir(dir)?;

        Self::load_from_slices(BeatriceModelSlices {
            phone_extractor: &phone_bytes,
            pitch_estimator: &pitch_bytes,
            waveform_generator: &wave_bytes,
            embedding_setter: &setter_bytes,
            speaker_embeddings: &spk_bytes,
            manifest_toml: toml_str.as_deref(),
        })
    }

    /// Loads a Beatrice v2 model directly from a `.zip` archive (flat or single nested folder).
    pub fn load_from_zip(zip_path: &Path) -> Result<Self> {
        let file = fs::File::open(zip_path)?;
        let mut archive = zip::ZipArchive::new(file).map_err(|e| {
            NextVCError::InvalidModel(format!(
                "Failed to open Beatrice .zip archive '{}': {e}",
                zip_path.display()
            ))
        })?;

        let mut phone_bytes = None;
        let mut pitch_bytes = None;
        let mut wave_bytes = None;
        let mut setter_bytes = None;
        let mut spk_bytes = None;
        let mut manifest_toml = None;

        for i in 0..archive.len() {
            let mut entry = archive.by_index(i).map_err(|e| {
                NextVCError::InvalidModel(format!("Corrupted zip entry #{i}: {e}"))
            })?;
            if entry.is_dir() {
                continue;
            }
            let file_name = Path::new(entry.name())
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();

            let read_all = |e: &mut zip::read::ZipFile<'_, fs::File>| -> Result<Vec<u8>> {
                let mut buf = Vec::with_capacity(e.size() as usize);
                e.read_to_end(&mut buf)?;
                Ok(buf)
            };

            match file_name.as_str() {
                "phone_extractor.bin" => phone_bytes = Some(read_all(&mut entry)?),
                "pitch_estimator.bin" => pitch_bytes = Some(read_all(&mut entry)?),
                "waveform_generator.bin" => wave_bytes = Some(read_all(&mut entry)?),
                "embedding_setter.bin" => setter_bytes = Some(read_all(&mut entry)?),
                "speaker_embeddings.bin" => spk_bytes = Some(read_all(&mut entry)?),
                name if name.ends_with(".toml") && manifest_toml.is_none() => {
                    let bytes = read_all(&mut entry)?;
                    let s = String::from_utf8(bytes).map_err(|e| {
                        NextVCError::InvalidModel(format!(
                            "TOML manifest '{name}' in zip is not valid UTF-8: {e}"
                        ))
                    })?;
                    manifest_toml = Some(s);
                }
                _ => {}
            }
        }

        let missing = |name: &str| {
            NextVCError::InvalidModel(format!(
                "Beatrice .zip archive '{}' is missing required file '{name}'",
                zip_path.display()
            ))
        };

        Self::load_from_slices(BeatriceModelSlices {
            phone_extractor: &phone_bytes.ok_or_else(|| missing("phone_extractor.bin"))?,
            pitch_estimator: &pitch_bytes.ok_or_else(|| missing("pitch_estimator.bin"))?,
            waveform_generator: &wave_bytes.ok_or_else(|| missing("waveform_generator.bin"))?,
            embedding_setter: &setter_bytes.ok_or_else(|| missing("embedding_setter.bin"))?,
            speaker_embeddings: &spk_bytes.ok_or_else(|| missing("speaker_embeddings.bin"))?,
            manifest_toml: manifest_toml.as_deref(),
        })
    }

    /// Loads a Beatrice v2 model directly from in-memory byte slices (`include_bytes!`).
    pub fn load_from_slices(slices: BeatriceModelSlices<'_>) -> Result<Self> {
        let phone_extractor = Arc::new(parse_phone_extractor(slices.phone_extractor)?);
        let pitch_estimator = Arc::new(parse_pitch_estimator(slices.pitch_estimator)?);
        let waveform_generator = Arc::new(parse_waveform_generator(slices.waveform_generator)?);
        let embedding_setter = Arc::new(parse_embedding_setter(slices.embedding_setter)?);
        let speaker_embeddings = Arc::new(parse_speaker_embeddings(slices.speaker_embeddings)?);

        let manifest = resolve_and_validate_manifest(slices.manifest_toml, speaker_embeddings.n_speakers)?;

        Ok(Self {
            manifest,
            phone_extractor,
            pitch_estimator,
            waveform_generator,
            embedding_setter,
            speaker_embeddings,
        })
    }

    /// Builds a `BeatriceModel` sharing the 4 constant base `.bin` weights while
    /// loading only the per-voice `speaker_embeddings.bin` and optional manifest.
    pub fn load_with_shared_base(
        base: &SharedBaseWeights,
        speaker_embeddings_bytes: &[u8],
        manifest_toml: Option<&str>,
    ) -> Result<Self> {
        let speaker_embeddings = Arc::new(parse_speaker_embeddings(speaker_embeddings_bytes)?);
        let manifest =
            resolve_and_validate_manifest(manifest_toml, speaker_embeddings.n_speakers)?;
        Ok(Self {
            manifest,
            phone_extractor: Arc::clone(&base.phone_extractor),
            pitch_estimator: Arc::clone(&base.pitch_estimator),
            waveform_generator: Arc::clone(&base.waveform_generator),
            embedding_setter: Arc::clone(&base.embedding_setter),
            speaker_embeddings,
        })
    }

    /// Fast validation of a paraphernalia directory without loading 19 MB weights into RAM.
    pub fn inspect_dir(dir: &Path) -> Result<BeatriceManifest> {
        if !dir.is_dir() {
            return Err(NextVCError::ModelNotFound(format!(
                "Model directory does not exist: {}",
                dir.display()
            )));
        }
        check_file_exact_size(dir, "phone_extractor.bin", PHONE_EXTRACTOR_BYTES)?;
        check_file_exact_size(dir, "pitch_estimator.bin", PITCH_ESTIMATOR_BYTES)?;
        check_file_exact_size(dir, "waveform_generator.bin", WAVEFORM_GENERATOR_BYTES)?;
        check_file_exact_size(dir, "embedding_setter.bin", EMBEDDING_SETTER_BYTES)?;

        let spk_path = dir.join("speaker_embeddings.bin");
        let spk_len = fs::metadata(&spk_path)
            .map_err(|_| {
                NextVCError::InvalidModel(format!(
                    "Missing required file 'speaker_embeddings.bin' in {}",
                    dir.display()
                ))
            })?
            .len() as usize;
        let n_speakers = validate_speaker_embeddings_size(spk_len)?;
        let toml_str = find_and_read_manifest_in_dir(dir)?;
        resolve_and_validate_manifest(toml_str.as_deref(), n_speakers)
    }

    /// Number of speakers embedded in this model.
    #[inline]
    pub fn speaker_count(&self) -> usize {
        self.speaker_embeddings.n_speakers
    }

    /// Converts this loaded model's manifest into `nextvc_core::ModelMetadata`.
    pub fn to_metadata(
        &self,
        id: VoiceId,
        gender: VoiceGender,
        built_in: bool,
    ) -> ModelMetadata {
        ModelMetadata {
            id,
            name: self.manifest.name.clone(),
            gender,
            description: self.manifest.description.clone(),
            author: self.manifest.author.clone(),
            license: self.manifest.license.clone(),
            sample_rate_in: IN_SAMPLE_RATE,
            sample_rate_out: OUT_SAMPLE_RATE,
            hop_size: IN_HOP_LENGTH,
            speaker_count: self.speaker_count() as u32,
            built_in,
        }
    }

    /// Approximate heap memory occupied by raw f16 weights (in bytes).
    pub fn weight_bytes(&self) -> usize {
        PHONE_EXTRACTOR_BYTES
            + PITCH_ESTIMATOR_BYTES
            + WAVEFORM_GENERATOR_BYTES
            + EMBEDDING_SETTER_BYTES
            + SPEAKER_EMBEDDINGS_BASE_BYTES
            + self.speaker_count() * SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES
    }

    /// Convenience helper for GPU/diagnostic callers: expands `ir_window` to `[f32; 512]`.
    pub fn ir_window_f32(&self) -> Vec<f32> {
        f16_slice_to_f32_vec(&self.waveform_generator.ir_window)
    }

    /// Builds a deterministic, valid synthetic Beatrice `2.0.0-rc.0` model in memory
    /// for unit tests, CPU-vs-GPU numerical parity tests, and synthetic benchmarks.
    pub fn synthetic_for_testing(n_speakers: usize) -> Self {
        let n_speakers = n_speakers.clamp(1, MAX_SPEAKERS);

        let make_bytes = |byte_len: usize, seed: u64, scale: f32| -> Vec<u8> {
            let count = byte_len / 2;
            let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut out = Vec::with_capacity(byte_len);
            for _ in 0..count {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((state >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
                let h = f32_to_f16(u * scale);
                out.extend_from_slice(&h.to_le_bytes());
            }
            out
        };

        let phone_bytes = make_bytes(PHONE_EXTRACTOR_BYTES, 1, 0.05);
        let pitch_bytes = make_bytes(PITCH_ESTIMATOR_BYTES, 2, 0.05);
        let mut wave_bytes = make_bytes(WAVEFORM_GENERATOR_BYTES, 3, 0.03);
        // Set ir_window to 1.0 so periodic synthesis isn't attenuated arbitrarily
        // ir_window sits right after embed_phone + embed_qpitch + embed_pfeat + prenet + ir_gen + ir_post
        let ir_window_offset_f16 = 33_024 + 114_688 + 1_280 + 1_810_176 + 740_096 + 131_584;
        let one_f16 = f32_to_f16(1.0).to_le_bytes();
        for i in 0..512 {
            let b = (ir_window_offset_f16 + i) * 2;
            wave_bytes[b] = one_f16[0];
            wave_bytes[b + 1] = one_f16[1];
        }
        let setter_bytes = make_bytes(EMBEDDING_SETTER_BYTES, 4, 0.05);
        let spk_len =
            SPEAKER_EMBEDDINGS_BASE_BYTES + n_speakers * SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES;
        let spk_bytes = make_bytes(spk_len, 5, 0.05);

        Self::load_from_slices(BeatriceModelSlices {
            phone_extractor: &phone_bytes,
            pitch_estimator: &pitch_bytes,
            waveform_generator: &wave_bytes,
            embedding_setter: &setter_bytes,
            speaker_embeddings: &spk_bytes,
            manifest_toml: None,
        })
        .expect("synthetic Beatrice v2 model must be valid")
    }
}

fn read_base_bin(dir: &Path, filename: &str) -> Result<Vec<u8>> {
    let local = dir.join(filename);
    if local.is_file() {
        return Ok(fs::read(&local)?);
    }
    if let Some(shared) = dir.parent().map(|p| p.join("shared").join(filename)) {
        if shared.is_file() {
            return Ok(fs::read(&shared)?);
        }
    }
    Err(NextVCError::InvalidModel(format!(
        "Missing required Beatrice v2 weight file '{filename}' in {}",
        dir.display()
    )))
}

fn read_required_bin(dir: &Path, filename: &str) -> Result<Vec<u8>> {
    let p = dir.join(filename);
    if !p.is_file() {
        return Err(NextVCError::InvalidModel(format!(
            "Missing required Beatrice v2 weight file '{filename}' in {}",
            dir.display()
        )));
    }
    Ok(fs::read(&p)?)
}

fn check_file_exact_size(dir: &Path, filename: &str, expected: usize) -> Result<()> {
    let p = dir.join(filename);
    let actual = fs::metadata(&p)
        .map_err(|_| {
            NextVCError::InvalidModel(format!(
                "Missing required Beatrice v2 weight file '{filename}' in {}",
                dir.display()
            ))
        })?
        .len() as usize;
    if actual != expected {
        return Err(NextVCError::InvalidModel(format!(
            "Invalid size for '{filename}': expected {expected} bytes (Beatrice {BEATRICE_VERSION}), got {actual} bytes"
        )));
    }
    Ok(())
}

fn find_and_read_manifest_in_dir(dir: &Path) -> Result<Option<String>> {
    let mut toml_files: Vec<_> = fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .map(|ext| ext.eq_ignore_ascii_case("toml"))
                    .unwrap_or(false)
        })
        .collect();
    toml_files.sort();
    // Prefer beatrice_paraphernalia_*.toml if multiple exist
    let chosen = toml_files
        .iter()
        .find(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .map(|n| n.starts_with("beatrice_paraphernalia"))
                .unwrap_or(false)
        })
        .or_else(|| toml_files.first());

    match chosen {
        Some(path) => {
            let content = fs::read_to_string(path).map_err(|e| {
                NextVCError::InvalidModel(format!(
                    "Failed to read Beatrice manifest '{}': {e}",
                    path.display()
                ))
            })?;
            Ok(Some(content))
        }
        None => Ok(None),
    }
}

fn resolve_and_validate_manifest(
    manifest_toml: Option<&str>,
    n_speakers: usize,
) -> Result<BeatriceManifest> {
    if let Some(toml_str) = manifest_toml {
        let manifest = parse_manifest_toml(toml_str)?;
        if manifest.voices.len() != n_speakers {
            return Err(NextVCError::InvalidModel(format!(
                "Manifest defines {} voice(s), but speaker_embeddings.bin contains {} speaker(s)",
                manifest.voices.len(),
                n_speakers
            )));
        }
        Ok(manifest)
    } else {
        let voices = (0..n_speakers)
            .map(|i| BeatriceVoiceInfo {
                speaker_id: i as u32,
                name: format!("Speaker {i}"),
                description: String::new(),
                average_pitch: 60.0,
                portrait_path: None,
            })
            .collect();
        Ok(BeatriceManifest {
            version: BEATRICE_VERSION.into(),
            name: "Beatrice v2 Voice Model".into(),
            description: String::new(),
            author: "Unknown".into(),
            license: "Unknown".into(),
            voices,
        })
    }
}

/// Cursor over a validated `Vec<u16>` f16 tensor stream.
struct F16Cursor<'a> {
    data: &'a [u16],
    pos: usize,
    label: &'static str,
}

impl<'a> F16Cursor<'a> {
    fn new(data: &'a [u16], label: &'static str) -> Self {
        Self {
            data,
            pos: 0,
            label,
        }
    }

    fn take(&mut self, len: usize) -> Result<Vec<u16>> {
        if self.pos + len > self.data.len() {
            return Err(NextVCError::InvalidModel(format!(
                "{}: unexpected EOF at element {} (requested {}, total {})",
                self.label,
                self.pos,
                len,
                self.data.len()
            )));
        }
        let slice = self.data[self.pos..self.pos + len].to_vec();
        self.pos += len;
        Ok(slice)
    }

    fn take_conv1d(
        &mut self,
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        groups: usize,
        has_bias: bool,
    ) -> Result<Conv1dWeights> {
        let weight = self.take(out_channels * (in_channels / groups) * kernel_size)?;
        let bias = if has_bias {
            Some(self.take(out_channels)?)
        } else {
            None
        };
        Ok(Conv1dWeights {
            out_channels,
            in_channels,
            kernel_size,
            groups,
            weight,
            bias,
        })
    }

    fn take_linear(
        &mut self,
        in_features: usize,
        out_features: usize,
        has_bias: bool,
    ) -> Result<LinearWeights> {
        let weight = self.take(out_features * in_features)?;
        let bias = if has_bias {
            Some(self.take(out_features)?)
        } else {
            None
        };
        Ok(LinearWeights {
            out_features,
            in_features,
            weight,
            bias,
        })
    }

    fn take_layer_norm(&mut self, channels: usize) -> Result<LayerNormWeights> {
        let weight = self.take(channels)?;
        let bias = self.take(channels)?;
        Ok(LayerNormWeights {
            channels,
            weight,
            bias,
        })
    }

    fn take_self_attn(&mut self, embed_dim: usize, num_heads: usize) -> Result<SelfAttentionWeights> {
        let in_proj_weight = self.take(3 * embed_dim * embed_dim)?;
        let in_proj_bias = self.take(3 * embed_dim)?;
        let out_proj = self.take_linear(embed_dim, embed_dim, true)?;
        Ok(SelfAttentionWeights {
            embed_dim,
            num_heads,
            in_proj_weight,
            in_proj_bias,
            out_proj,
        })
    }

    fn take_cross_attn_qout(
        &mut self,
        in_q_channels: usize,
        qk_channels: usize,
        vo_channels: usize,
        out_channels: usize,
        num_heads: usize,
    ) -> Result<CrossAttentionQOutWeights> {
        let q_proj = self.take_linear(in_q_channels, qk_channels, true)?;
        let out_proj = self.take_linear(vo_channels, out_channels, true)?;
        Ok(CrossAttentionQOutWeights {
            in_q_channels,
            qk_channels,
            vo_channels,
            out_channels,
            num_heads,
            q_proj,
            out_proj,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn take_convnext_stack(
        &mut self,
        in_channels: usize,
        channels: usize,
        intermediate_channels: usize,
        n_blocks: usize,
        delay: usize,
        embed_kernel_size: usize,
        kernel_size: usize,
        use_ws: bool,
        use_mha: bool,
        cross_attention: bool,
        num_heads: usize,
        kv_channels: usize,
    ) -> Result<ConvNeXtStackWeights> {
        let embed = self.take_conv1d(in_channels, channels, embed_kernel_size, 1, true)?;
        let norm = if !use_ws {
            Some(self.take_layer_norm(channels)?)
        } else {
            None
        };
        let mut blocks = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            let (self_attn, cross_attn) = if use_mha {
                if cross_attention {
                    (
                        None,
                        Some(self.take_cross_attn_qout(
                            channels,
                            kv_channels,
                            kv_channels,
                            channels,
                            num_heads,
                        )?),
                    )
                } else {
                    (Some(self.take_self_attn(channels, num_heads)?), None)
                }
            } else {
                (None, None)
            };
            let dwconv = self.take_conv1d(channels, channels, kernel_size, channels, true)?;
            let pwconv1 = self.take_linear(channels, intermediate_channels, true)?;
            let pwconv2 = self.take_linear(intermediate_channels, channels, true)?;
            blocks.push(ConvNeXtBlockWeights {
                self_attn,
                cross_attn,
                dwconv,
                pwconv1,
                pwconv2,
            });
        }
        let final_norm = if !use_ws {
            Some(self.take_layer_norm(channels)?)
        } else {
            None
        };
        Ok(ConvNeXtStackWeights {
            embed,
            norm,
            blocks,
            final_norm,
            delay,
            use_ws,
        })
    }

    fn finish(self) -> Result<()> {
        if self.pos != self.data.len() {
            return Err(NextVCError::InvalidModel(format!(
                "{}: trailing unread data ({} of {} elements consumed)",
                self.label,
                self.pos,
                self.data.len()
            )));
        }
        Ok(())
    }
}

pub fn parse_phone_extractor(bytes: &[u8]) -> Result<PhoneExtractorWeights> {
    if bytes.len() != PHONE_EXTRACTOR_BYTES {
        return Err(NextVCError::InvalidModel(format!(
            "phone_extractor.bin size mismatch: expected {PHONE_EXTRACTOR_BYTES} bytes, got {}",
            bytes.len()
        )));
    }
    let raw = parse_f16_le_bytes(bytes, "phone_extractor.bin")
        .map_err(NextVCError::InvalidModel)?;
    let mut c = F16Cursor::new(&raw, "phone_extractor.bin");

    let conv0 = c.take_conv1d(1, 16, 10, 1, false)?;
    let conv1 = c.take_conv1d(16, 32, 3, 1, false)?;
    let conv2 = c.take_conv1d(32, 64, 3, 1, false)?;
    let conv3 = c.take_conv1d(64, 128, 3, 1, false)?;
    let conv4 = c.take_conv1d(128, 128, 3, 1, false)?;
    let conv5 = c.take_conv1d(128, 128, 2, 1, false)?;
    let backbone = c.take_convnext_stack(128, 128, 384, 20, 0, 9, 17, false, true, false, 4, 0)?;
    let head = c.take_conv1d(128, 128, 1, 1, true)?;
    c.finish()?;

    Ok(PhoneExtractorWeights {
        conv0,
        conv1,
        conv2,
        conv3,
        conv4,
        conv5,
        backbone,
        head,
    })
}

pub fn parse_pitch_estimator(bytes: &[u8]) -> Result<PitchEstimatorWeights> {
    if bytes.len() != PITCH_ESTIMATOR_BYTES {
        return Err(NextVCError::InvalidModel(format!(
            "pitch_estimator.bin size mismatch: expected {PITCH_ESTIMATOR_BYTES} bytes, got {}",
            bytes.len()
        )));
    }
    let raw = parse_f16_le_bytes(bytes, "pitch_estimator.bin")
        .map_err(NextVCError::InvalidModel)?;
    let mut c = F16Cursor::new(&raw, "pitch_estimator.bin");

    let instfreq_embed_0 = c.take_conv1d(192, 192, 1, 1, true)?;
    let instfreq_embed_1 = c.take_conv1d(192, 192, 1, 1, true)?;
    let corr_embed_0 = c.take_conv1d(256, 192, 1, 1, true)?;
    let corr_embed_1 = c.take_conv1d(192, 192, 1, 1, true)?;
    let backbone = c.take_convnext_stack(192, 192, 384, 9, 1, 3, 33, false, false, false, 4, 0)?;
    let head = c.take_conv1d(192, PITCH_BINS, 1, 1, true)?;
    c.finish()?;

    Ok(PitchEstimatorWeights {
        instfreq_embed_0,
        instfreq_embed_1,
        corr_embed_0,
        corr_embed_1,
        backbone,
        head,
    })
}

pub fn parse_waveform_generator(bytes: &[u8]) -> Result<WaveformGeneratorWeights> {
    if bytes.len() != WAVEFORM_GENERATOR_BYTES {
        return Err(NextVCError::InvalidModel(format!(
            "waveform_generator.bin size mismatch: expected {WAVEFORM_GENERATOR_BYTES} bytes, got {}",
            bytes.len()
        )));
    }
    let raw = parse_f16_le_bytes(bytes, "waveform_generator.bin")
        .map_err(NextVCError::InvalidModel)?;
    let mut c = F16Cursor::new(&raw, "waveform_generator.bin");

    let embed_phone = c.take_conv1d(PHONE_CHANNELS, HIDDEN_CHANNELS, 1, 1, true)?;
    let embed_quantized_pitch = c.take(PITCH_BINS * HIDDEN_CHANNELS)?;
    let embed_pitch_features = c.take_conv1d(4, HIDDEN_CHANNELS, 1, 1, true)?;
    let prenet = c.take_convnext_stack(
        HIDDEN_CHANNELS,
        HIDDEN_CHANNELS,
        HIDDEN_CHANNELS * 2,
        PRENET_BLOCKS,
        2,
        7,
        33,
        false,
        true,
        true,
        PRENET_HEADS,
        KV_SPEAKER_CHANNELS,
    )?;
    let ir_generator = c.take_convnext_stack(
        HIDDEN_CHANNELS,
        HIDDEN_CHANNELS,
        HIDDEN_CHANNELS * 2,
        2,
        0,
        3,
        33,
        true,
        false,
        false,
        4,
        0,
    )?;
    let ir_generator_post = c.take_conv1d(HIDDEN_CHANNELS, 512, 1, 1, true)?;
    let ir_window = c.take(512)?;
    let aperiodicity_generator = c.take_convnext_stack(
        HIDDEN_CHANNELS,
        HIDDEN_CHANNELS,
        HIDDEN_CHANNELS * 2,
        1,
        0,
        3,
        33,
        true,
        false,
        false,
        4,
        0,
    )?;
    let aperiodicity_generator_post = c.take_conv1d(HIDDEN_CHANNELS, OUT_HOP_LENGTH, 1, 1, false)?;
    let post_filter_generator = c.take_convnext_stack(
        HIDDEN_CHANNELS,
        HIDDEN_CHANNELS,
        HIDDEN_CHANNELS * 2,
        1,
        0,
        3,
        33,
        true,
        false,
        false,
        4,
        0,
    )?;
    let post_filter_generator_post = c.take_conv1d(HIDDEN_CHANNELS, 512, 1, 1, false)?;
    c.finish()?;

    Ok(WaveformGeneratorWeights {
        embed_phone,
        embed_quantized_pitch,
        embed_pitch_features,
        prenet,
        ir_generator,
        ir_generator_post,
        ir_window,
        aperiodicity_generator,
        aperiodicity_generator_post,
        post_filter_generator,
        post_filter_generator_post,
    })
}

pub fn parse_embedding_setter(bytes: &[u8]) -> Result<EmbeddingSetterWeights> {
    if bytes.len() != EMBEDDING_SETTER_BYTES {
        return Err(NextVCError::InvalidModel(format!(
            "embedding_setter.bin size mismatch: expected {EMBEDDING_SETTER_BYTES} bytes, got {}",
            bytes.len()
        )));
    }
    let raw = parse_f16_le_bytes(bytes, "embedding_setter.bin")
        .map_err(NextVCError::InvalidModel)?;
    let mut c = F16Cursor::new(&raw, "embedding_setter.bin");

    let head_qk = KV_SPEAKER_CHANNELS / PRENET_HEADS; // 32
    let head_vo = KV_SPEAKER_CHANNELS / PRENET_HEADS; // 32
    let mut blocks = Vec::with_capacity(PRENET_BLOCKS);
    for _ in 0..PRENET_BLOCKS {
        let mut k_weights = Vec::with_capacity(PRENET_HEADS);
        let mut v_weights = Vec::with_capacity(PRENET_HEADS);
        for _ in 0..PRENET_HEADS {
            k_weights.push(c.take(head_qk * KV_SPEAKER_CHANNELS)?);
            v_weights.push(c.take(head_vo * KV_SPEAKER_CHANNELS)?);
        }
        let mut k_biases = Vec::with_capacity(PRENET_HEADS);
        let mut v_biases = Vec::with_capacity(PRENET_HEADS);
        for _ in 0..PRENET_HEADS {
            k_biases.push(c.take(head_qk)?);
            v_biases.push(c.take(head_vo)?);
        }
        blocks.push(CrossAttentionKvBlockWeights {
            num_heads: PRENET_HEADS,
            head_qk,
            head_vo,
            in_kv_channels: KV_SPEAKER_CHANNELS,
            k_weights,
            v_weights,
            k_biases,
            v_biases,
        });
    }
    c.finish()?;

    Ok(EmbeddingSetterWeights { blocks })
}

pub fn validate_speaker_embeddings_size(byte_len: usize) -> Result<usize> {
    if byte_len < SPEAKER_EMBEDDINGS_BASE_BYTES + SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES {
        return Err(NextVCError::InvalidModel(format!(
            "speaker_embeddings.bin too small ({byte_len} bytes; minimum {} bytes for 1 speaker)",
            SPEAKER_EMBEDDINGS_BASE_BYTES + SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES
        )));
    }
    let rem = byte_len - SPEAKER_EMBEDDINGS_BASE_BYTES;
    if rem % SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES != 0 {
        return Err(NextVCError::InvalidModel(format!(
            "speaker_embeddings.bin size {byte_len} is not equal to {SPEAKER_EMBEDDINGS_BASE_BYTES} + n_speakers * {SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES}"
        )));
    }
    let n_speakers = rem / SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES;
    if n_speakers == 0 || n_speakers > MAX_SPEAKERS {
        return Err(NextVCError::InvalidModel(format!(
            "speaker_embeddings.bin speaker count {n_speakers} out of valid range 1..={MAX_SPEAKERS}"
        )));
    }
    Ok(n_speakers)
}

pub fn parse_speaker_embeddings(bytes: &[u8]) -> Result<SpeakerEmbeddingsWeights> {
    let n_speakers = validate_speaker_embeddings_size(bytes.len())?;
    let raw = parse_f16_le_bytes(bytes, "speaker_embeddings.bin")
        .map_err(NextVCError::InvalidModel)?;
    let mut c = F16Cursor::new(&raw, "speaker_embeddings.bin");

    let vq_codebooks = c.take(n_speakers * VQ_CODEBOOK_SIZE * PHONE_CHANNELS)?;
    let embed_speaker = c.take(n_speakers * HIDDEN_CHANNELS)?;
    let embed_formant_shift = c.take(FORMANT_BINS * HIDDEN_CHANNELS)?;
    let key_value_speaker_embedding = c.take(n_speakers * KV_SPEAKER_LEN * KV_SPEAKER_CHANNELS)?;
    c.finish()?;

    Ok(SpeakerEmbeddingsWeights {
        n_speakers,
        vq_codebooks,
        embed_speaker,
        embed_formant_shift,
        key_value_speaker_embedding,
    })
}
