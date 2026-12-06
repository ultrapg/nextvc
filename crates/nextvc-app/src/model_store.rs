use nextvc_core::{
    default_models_dir, ModelMetadata, NextVCError, Result, VoiceGender, VoiceId,
};
use std::fs;
use std::path::{Path, PathBuf};

use crate::embedded_voices::{
    embedded_voices, BASE_WEIGHT_SPECS, SPEAKER_EMBEDDINGS_BASE_BYTES,
    SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES,
};

pub const BEATRICE_V2_VERSION: &str = "2.0.0-rc.0";

/// Parsed summary of a `beatrice_paraphernalia_*.toml` manifest.
#[derive(Debug, Clone, PartialEq)]
pub struct ParaphernaliaManifest {
    pub version: String,
    pub name: String,
    pub description: String,
    pub voices: Vec<ParaphernaliaVoiceEntry>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParaphernaliaVoiceEntry {
    pub index: u32,
    pub name: String,
    pub description: String,
    pub average_pitch: Option<f32>,
}

/// Location of the weight payloads for a loaded or stored voice model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelPayloadSource {
    Embedded {
        id: String,
    },
    Directory {
        dir: PathBuf,
        toml_path: PathBuf,
        has_local_base_weights: bool,
    },
    Zip {
        path: PathBuf,
    },
}

/// A voice model entry managed by `ModelStore`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredVoiceModel {
    pub metadata: ModelMetadata,
    pub source: ModelPayloadSource,
}

/// Local XDG Beatrice `2.0.0-rc.0` paraphernalia model store (`~/.local/share/nextvc/models/`).
#[derive(Debug, Clone)]
pub struct ModelStore {
    models_dir: PathBuf,
    models: Vec<StoredVoiceModel>,
}

impl ModelStore {
    /// Creates a `ModelStore` rooted at `models_dir` and scans existing models.
    pub fn new(models_dir: PathBuf) -> Result<Self> {
        let mut store = Self {
            models_dir,
            models: Vec::new(),
        };
        store.reload()?;
        Ok(store)
    }

    /// Creates a `ModelStore` using the XDG default models directory.
    pub fn default_xdg() -> Result<Self> {
        Self::new(default_models_dir()?)
    }

    #[allow(dead_code)]
    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    pub fn models(&self) -> &[StoredVoiceModel] {
        &self.models
    }

    pub fn find(&self, id: &VoiceId) -> Option<&StoredVoiceModel> {
        self.models.iter().find(|m| &m.metadata.id == id)
    }

    /// Reloads built-in embedded voices and user-imported models from `models_dir`.
    pub fn reload(&mut self) -> Result<()> {
        self.models.clear();

        for pack in embedded_voices() {
            let speaker_count = validate_speaker_embeddings_len(pack.speaker_embeddings.len())?;
            self.models.push(StoredVoiceModel {
                metadata: pack.to_metadata(speaker_count),
                source: ModelPayloadSource::Embedded {
                    id: pack.id.to_owned(),
                },
            });
        }

        if self.models_dir.exists() {
            let mut entries: Vec<PathBuf> = fs::read_dir(&self.models_dir)?
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .collect();
            entries.sort();

            for entry in entries {
                if entry.is_dir() {
                    if let Ok(model) = inspect_paraphernalia_dir(&entry, false) {
                        self.models.push(model);
                    }
                } else if entry.extension().and_then(|e| e.to_str()) == Some("zip") {
                    if let Ok(bm) = nextvc_infer_cpu::BeatriceModel::load_from_zip(&entry) {
                        let slug = entry
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .map(sanitize_id)
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| sanitize_id(&bm.manifest.name));
                        let mut meta = bm.to_metadata(
                            VoiceId::new(slug.as_str()),
                            VoiceGender::Neutral,
                            false,
                        );
                        meta.author = "User Imported".into();
                        meta.license = "See model archive".into();
                        self.models.push(StoredVoiceModel {
                            metadata: meta,
                            source: ModelPayloadSource::Zip { path: entry },
                        });
                    }
                }
            }
        }

        Ok(())
    }

    /// Validates and imports a Beatrice `2.0.0-rc.0` model from a directory, `.toml` path, or `.zip` archive.
    pub fn import_path(&mut self, src: &Path) -> Result<StoredVoiceModel> {
        if src.is_file() && src.extension().and_then(|e| e.to_str()) == Some("zip") {
            let bm = nextvc_infer_cpu::BeatriceModel::load_from_path(src)?;
            let base_slug = src
                .file_stem()
                .and_then(|s| s.to_str())
                .map(sanitize_id)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| sanitize_id(&bm.manifest.name));
            fs::create_dir_all(&self.models_dir)?;
            let mut target = self.models_dir.join(format!("{base_slug}.zip"));
            let mut slug = base_slug.clone();
            if target.exists() {
                let mut suffix = 2usize;
                loop {
                    slug = format!("{base_slug}-{suffix}");
                    let candidate = self.models_dir.join(format!("{slug}.zip"));
                    if !candidate.exists() {
                        target = candidate;
                        break;
                    }
                    suffix += 1;
                }
            }
            fs::copy(src, &target)?;
            let mut meta = bm.to_metadata(
                VoiceId::new(slug.as_str()),
                VoiceGender::Neutral,
                false,
            );
            meta.author = "User Imported".into();
            meta.license = "See model archive".into();
            let stored = StoredVoiceModel {
                metadata: meta,
                source: ModelPayloadSource::Zip { path: target },
            };
            self.models.push(stored.clone());
            return Ok(stored);
        }

        let dir = if src.is_file() {
            src.parent().unwrap_or(src)
        } else {
            src
        };
        self.import_paraphernalia_dir(dir)
    }

    /// Validates and imports a Beatrice `2.0.0-rc.0` paraphernalia directory into `models_dir`.
    pub fn import_paraphernalia_dir(&mut self, src_dir: &Path) -> Result<StoredVoiceModel> {
        let inspected = inspect_paraphernalia_dir(src_dir, false)?;
        let slug = sanitize_id(&inspected.metadata.id.0);
        let mut target_dir = self.models_dir.join(&slug);
        if target_dir.exists() {
            let mut suffix = 2usize;
            loop {
                let candidate = self.models_dir.join(format!("{slug}-{suffix}"));
                if !candidate.exists() {
                    target_dir = candidate;
                    break;
                }
                suffix += 1;
            }
        }

        fs::create_dir_all(&self.models_dir)?;
        let staging_dir = self.models_dir.join(format!(".staging-{slug}-{}", std::process::id()));
        if staging_dir.exists() {
            let _ = fs::remove_dir_all(&staging_dir);
        }
        fs::create_dir_all(&staging_dir)?;

        if let Err(err) = copy_paraphernalia_files(src_dir, &staging_dir) {
            let _ = fs::remove_dir_all(&staging_dir);
            return Err(err);
        }

        if let Err(err) = fs::rename(&staging_dir, &target_dir) {
            let _ = fs::remove_dir_all(&staging_dir);
            return Err(NextVCError::Io(err));
        }

        let imported = inspect_paraphernalia_dir(&target_dir, false)?;
        self.models.push(imported.clone());
        Ok(imported)
    }

    /// Removes a user-imported model from `models_dir`. Built-in models cannot be removed.
    pub fn remove_model(&mut self, id: &VoiceId) -> Result<()> {
        let idx = self
            .models
            .iter()
            .position(|m| &m.metadata.id == id)
            .ok_or_else(|| NextVCError::ModelNotFound(id.to_string()))?;

        if self.models[idx].metadata.built_in {
            return Err(NextVCError::InvalidInput(format!(
                "Cannot remove built-in voice '{id}'"
            )));
        }

        match &self.models[idx].source {
            ModelPayloadSource::Directory { dir, .. } => {
                if dir.exists() {
                    fs::remove_dir_all(dir)?;
                }
            }
            ModelPayloadSource::Zip { path } => {
                if path.exists() {
                    fs::remove_file(path)?;
                }
            }
            ModelPayloadSource::Embedded { .. } => {}
        }
        self.models.remove(idx);
        Ok(())
    }
}

/// Validates `speaker_embeddings.bin` byte length and returns `n_speakers`.
pub fn validate_speaker_embeddings_len(len: usize) -> Result<u32> {
    if len < SPEAKER_EMBEDDINGS_BASE_BYTES + SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES {
        return Err(NextVCError::InvalidModel(format!(
            "speaker_embeddings.bin too small: {len} bytes"
        )));
    }
    let rem = len - SPEAKER_EMBEDDINGS_BASE_BYTES;
    if rem % SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES != 0 {
        return Err(NextVCError::InvalidModel(format!(
            "speaker_embeddings.bin invalid size {len}: expected 4608 + n * 229888"
        )));
    }
    let n_speakers = rem / SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES;
    u32::try_from(n_speakers)
        .map_err(|_| NextVCError::InvalidModel("speaker count overflow".into()))
}

/// Inspects a paraphernalia directory, validating its TOML manifest and `.bin` file sizes.
pub fn inspect_paraphernalia_dir(dir: &Path, built_in: bool) -> Result<StoredVoiceModel> {
    if !dir.is_dir() {
        return Err(NextVCError::InvalidModel(format!(
            "Model path is not a directory: {}",
            dir.display()
        )));
    }

    let toml_path = find_manifest_toml(dir)?;
    let toml_text = fs::read_to_string(&toml_path)?;
    let manifest = parse_paraphernalia_toml(&toml_text)?;
    if manifest.version != BEATRICE_V2_VERSION {
        return Err(NextVCError::InvalidModel(format!(
            "Unsupported Beatrice version '{}' (expected '{BEATRICE_V2_VERSION}')",
            manifest.version
        )));
    }

    let speaker_path = dir.join("speaker_embeddings.bin");
    let speaker_len = fs::metadata(&speaker_path)
        .map_err(|_| {
            NextVCError::InvalidModel(format!("Missing {}", speaker_path.display()))
        })?
        .len() as usize;
    let speaker_count = validate_speaker_embeddings_len(speaker_len)?;

    let mut present_base_count = 0usize;
    for spec in BASE_WEIGHT_SPECS {
        let p = dir.join(spec.filename);
        if p.exists() {
            let actual = fs::metadata(&p)?.len() as usize;
            if actual != spec.expected_bytes {
                return Err(NextVCError::InvalidModel(format!(
                    "{} has {} bytes, expected {} bytes",
                    spec.filename, actual, spec.expected_bytes
                )));
            }
            present_base_count += 1;
        }
    }

    let has_local_base_weights = present_base_count == BASE_WEIGHT_SPECS.len();
    if present_base_count != 0 && !has_local_base_weights {
        return Err(NextVCError::InvalidModel(
            "Incomplete base weight files in paraphernalia directory".into(),
        ));
    }

    let dir_slug = dir
        .file_name()
        .and_then(|s| s.to_str())
        .map(sanitize_id)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| sanitize_id(&manifest.name));

    let metadata = ModelMetadata {
        id: VoiceId::new(dir_slug),
        name: manifest.name,
        gender: VoiceGender::Neutral,
        description: manifest.description,
        author: "User Imported".into(),
        license: "See model directory".into(),
        sample_rate_in: 16_000,
        sample_rate_out: 24_000,
        hop_size: 160,
        speaker_count,
        built_in,
    };

    Ok(StoredVoiceModel {
        metadata,
        source: ModelPayloadSource::Directory {
            dir: dir.to_path_buf(),
            toml_path,
            has_local_base_weights,
        },
    })
}

fn find_manifest_toml(dir: &Path) -> Result<PathBuf> {
    let mut tomls: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("toml"))
        .collect();
    tomls.sort();
    tomls.into_iter().next().ok_or_else(|| {
        NextVCError::InvalidModel(format!("No .toml manifest found in {}", dir.display()))
    })
}

fn copy_paraphernalia_files(src: &Path, dst: &Path) -> Result<()> {
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            let file_name = entry.file_name();
            fs::copy(&path, dst.join(file_name))?;
        }
    }
    Ok(())
}

/// Minimal pure-std parser for `beatrice_paraphernalia_*.toml`.
pub fn parse_paraphernalia_toml(input: &str) -> Result<ParaphernaliaManifest> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        None,
        Model,
        Voice(u32),
        Other,
    }

    let mut section = Section::None;
    let mut version: Option<String> = None;
    let mut model_name: Option<String> = None;
    let mut model_desc = String::new();
    let mut voices: Vec<ParaphernaliaVoiceEntry> = Vec::new();

    for raw_line in input.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if line.starts_with('[') && line.ends_with(']') {
            let header = line[1..line.len() - 1].trim();
            section = if header == "model" {
                Section::Model
            } else if let Some(rest) = header.strip_prefix("voice.") {
                if let Ok(idx) = rest.parse::<u32>() {
                    if !voices.iter().any(|v| v.index == idx) {
                        voices.push(ParaphernaliaVoiceEntry {
                            index: idx,
                            name: format!("Speaker {idx}"),
                            description: String::new(),
                            average_pitch: None,
                        });
                    }
                    Section::Voice(idx)
                } else {
                    Section::Other
                }
            } else {
                Section::Other
            };
            continue;
        }

        let Some((key, val_raw)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let val = val_raw.trim();

        match section {
            Section::Model => match key {
                "version" => version = Some(unquote_toml_string(val)?),
                "name" => model_name = Some(unquote_toml_string(val)?),
                "description" => model_desc = unquote_toml_string(val)?,
                _ => {}
            },
            Section::Voice(idx) => {
                if let Some(voice) = voices.iter_mut().find(|v| v.index == idx) {
                    match key {
                        "name" => voice.name = unquote_toml_string(val)?,
                        "description" => voice.description = unquote_toml_string(val)?,
                        "average_pitch" => {
                            if let Ok(p) = val.parse::<f32>() {
                                voice.average_pitch = Some(p);
                            }
                        }
                        _ => {}
                    }
                }
            }
            Section::None | Section::Other => {}
        }
    }

    let version = version.ok_or_else(|| {
        NextVCError::InvalidModel("Missing [model].version in paraphernalia TOML".into())
    })?;
    let name = model_name.ok_or_else(|| {
        NextVCError::InvalidModel("Missing [model].name in paraphernalia TOML".into())
    })?;

    Ok(ParaphernaliaManifest {
        version,
        name,
        description: model_desc,
        voices,
    })
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escaped = true,
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn unquote_toml_string(val: &str) -> Result<String> {
    if val.len() >= 2 && val.starts_with('"') && val.ends_with('"') {
        Ok(val[1..val.len() - 1]
            .replace("\\\"", "\"")
            .replace("\\\\", "\\"))
    } else if val.len() >= 2 && val.starts_with('\'') && val.ends_with('\'') {
        Ok(val[1..val.len() - 1].to_owned())
    } else {
        Err(NextVCError::InvalidModel(format!(
            "Expected TOML string, got: {val}"
        )))
    }
}

fn sanitize_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch.to_ascii_lowercase());
        } else if ch.is_whitespace() || ch == '.' {
            out.push('-');
        }
    }
    out.trim_matches('-').to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("nextvc_app_test_{label}_{}_{}", std::process::id(), seq))
    }

    #[test]
    fn parses_paraphernalia_toml_manifest() {
        let toml = r#"
[model]
version = "2.0.0-rc.0"
name = "Clear Studio"
description = "Clean voice"

[voice.0]
name = "Speaker Zero"
description = "Warm"
average_pitch = 62.5
"#;
        let parsed = parse_paraphernalia_toml(toml).unwrap();
        assert_eq!(parsed.version, "2.0.0-rc.0");
        assert_eq!(parsed.name, "Clear Studio");
        assert_eq!(parsed.voices.len(), 1);
        assert_eq!(parsed.voices[0].average_pitch, Some(62.5));
    }

    #[test]
    fn validates_speaker_embeddings_sizes() {
        assert_eq!(
            validate_speaker_embeddings_len(
                SPEAKER_EMBEDDINGS_BASE_BYTES + SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES
            )
            .unwrap(),
            1
        );
        assert_eq!(
            validate_speaker_embeddings_len(
                SPEAKER_EMBEDDINGS_BASE_BYTES + 3 * SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES
            )
            .unwrap(),
            3
        );
        assert!(validate_speaker_embeddings_len(1000).is_err());
        assert!(validate_speaker_embeddings_len(
            SPEAKER_EMBEDDINGS_BASE_BYTES + SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES + 1
        )
        .is_err());
    }

    #[test]
    fn import_list_and_remove_paraphernalia_dir() {
        let root = temp_dir("store");
        let src = root.join("src_voice");
        let store_dir = root.join("models");
        fs::create_dir_all(&src).unwrap();

        fs::write(
            src.join("beatrice_paraphernalia_test.toml"),
            "[model]\nversion = \"2.0.0-rc.0\"\nname = \"Test Voice\"\n[voice.0]\nname = \"V0\"\n",
        )
        .unwrap();
        fs::write(
            src.join("speaker_embeddings.bin"),
            vec![0u8; SPEAKER_EMBEDDINGS_BASE_BYTES + SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES],
        )
        .unwrap();

        let mut store = ModelStore::new(store_dir).unwrap();
        let baseline = store.models().len();
        assert_eq!(baseline, 4);

        let imported = store.import_paraphernalia_dir(&src).unwrap();
        assert_eq!(imported.metadata.name, "Test Voice");
        assert_eq!(imported.metadata.speaker_count, 1);
        assert_eq!(store.models().len(), baseline + 1);

        store.remove_model(&imported.metadata.id).unwrap();
        assert_eq!(store.models().len(), baseline);

        let _ = fs::remove_dir_all(&root);
    }
}
