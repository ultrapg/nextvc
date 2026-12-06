use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::audio::{AppPreferences, AudioConfig};
use crate::error::{NextVCError, Result};
use crate::infer::{BackendKind, CpuConfig};
use crate::model::{VoiceId, VoiceSettings};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Current persisted configuration schema version.
pub const CURRENT_CONFIG_VERSION: u32 = 2;

/// Complete persisted user configuration for NextVC.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppConfig {
    #[serde(default)]
    pub config_version: u32,
    pub selected_voice: Option<VoiceId>,
    #[serde(default)]
    pub voice_settings: BTreeMap<VoiceId, VoiceSettings>,
    #[serde(default)]
    pub audio: AudioConfig,
    #[serde(default)]
    pub backend: BackendKind,
    #[serde(default)]
    pub cpu: CpuConfig,
    #[serde(default)]
    pub preferences: AppPreferences,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            config_version: CURRENT_CONFIG_VERSION,
            selected_voice: None,
            voice_settings: BTreeMap::new(),
            audio: AudioConfig::default(),
            backend: BackendKind::default(),
            cpu: CpuConfig::default(),
            preferences: AppPreferences::default(),
        }
    }
}

impl AppConfig {
    /// Loads configuration from `path`, returning `AppConfig::default()` if the file does not exist.
    pub fn load_from(path: &Path) -> Result<Self> {
        match fs::read_to_string(path) {
            Ok(contents) => {
                let mut cfg: Self = serde_json::from_str(&contents)?;
                if cfg.config_version < CURRENT_CONFIG_VERSION {
                    for settings in cfg.voice_settings.values_mut() {
                        if settings.conversion_strength >= 0.99 {
                            settings.conversion_strength = 0.0;
                        }
                    }
                    cfg.config_version = CURRENT_CONFIG_VERSION;
                }
                Ok(cfg)
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(err) => Err(NextVCError::Io(err)),
        }
    }

    /// Atomically writes configuration to `path` using a temporary file in the same directory.
    pub fn save_to(&self, path: &Path) -> Result<()> {
        let parent = path.parent().ok_or_else(|| {
            NextVCError::Config(format!("Config path has no parent: {}", path.display()))
        })?;
        fs::create_dir_all(parent)?;

        let json = serde_json::to_string_pretty(self)?;
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("config.json");
        let tmp_path = parent.join(format!(".{file_name}.{}.{}.tmp", std::process::id(), seq));

        {
            let mut file = fs::File::create(&tmp_path)?;
            file.write_all(json.as_bytes())?;
            file.sync_all()?;
        }

        if let Err(err) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(NextVCError::Io(err));
        }

        Ok(())
    }

    /// Loads configuration from the XDG default config path.
    pub fn load_default() -> Result<Self> {
        Self::load_from(&default_config_path()?)
    }

    /// Atomically saves configuration to the XDG default config path.
    pub fn save_default(&self) -> Result<()> {
        self.save_to(&default_config_path()?)
    }
}

/// Returns `$XDG_CONFIG_HOME/nextvc` or `$HOME/.config/nextvc`.
pub fn xdg_config_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(dir).join("nextvc"));
    }
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .ok_or_else(|| NextVCError::Config("Neither XDG_CONFIG_HOME nor HOME is set".into()))?;
    Ok(PathBuf::from(home).join(".config").join("nextvc"))
}

/// Returns `$XDG_DATA_HOME/nextvc` or `$HOME/.local/share/nextvc`.
pub fn xdg_data_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(dir).join("nextvc"));
    }
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .ok_or_else(|| NextVCError::Config("Neither XDG_DATA_HOME nor HOME is set".into()))?;
    Ok(PathBuf::from(home)
        .join(".local")
        .join("share")
        .join("nextvc"))
}

/// Returns the default configuration file path (`~/.config/nextvc/config.json`).
pub fn default_config_path() -> Result<PathBuf> {
    Ok(xdg_config_dir()?.join("config.json"))
}

/// Returns the default local models directory (`~/.local/share/nextvc/models`).
pub fn default_models_dir() -> Result<PathBuf> {
    Ok(xdg_data_dir()?.join("models"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::{PerformancePreset, ThemeMode};

    fn unique_temp_dir(label: &str) -> PathBuf {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "nextvc_core_test_{label}_{}_{}",
            std::process::id(),
            seq
        ))
    }

    #[test]
    fn missing_config_returns_default() {
        let dir = unique_temp_dir("missing");
        let path = dir.join("config.json");
        let cfg = AppConfig::load_from(&path).expect("missing config should return default");
        assert_eq!(cfg, AppConfig::default());
    }

    #[test]
    fn atomic_save_and_reload_roundtrip() {
        let dir = unique_temp_dir("roundtrip");
        let path = dir.join("nested").join("config.json");

        let mut cfg = AppConfig::default();
        let voice = VoiceId::new("beatrice-female-1");
        cfg.selected_voice = Some(voice.clone());
        cfg.voice_settings.insert(
            voice,
            VoiceSettings {
                custom_name: Some("Studio Lead".into()),
                favorite: true,
                auto_pitch: true,
                pitch_semitones: 2.5,
                formant_shift: -0.4,
                conversion_strength: 0.9,
                input_gain_db: 1.5,
                output_gain_db: -1.0,
                speaker_id: 3,
            },
        );
        cfg.audio.buffer_preset = PerformancePreset::Quality;
        cfg.backend = BackendKind::Cpu;
        cfg.preferences.theme = ThemeMode::System;
        cfg.preferences.auto_unload_idle_secs = Some(300);

        cfg.save_to(&path).expect("save_to should succeed");
        let loaded = AppConfig::load_from(&path).expect("load_from should succeed");
        assert_eq!(loaded, cfg);

        // Ensure no stray .tmp files remain in the config directory.
        let leftovers: Vec<_> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "stray temp files: {leftovers:?}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_config_v0_migrates_conversion_strength_to_zero() {
        let dir = unique_temp_dir("migrate_v0");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.json");
        let legacy_json = r#"{
  "selected_voice": "claire",
  "voice_settings": {
    "claire": {
      "custom_name": null,
      "favorite": true,
      "auto_pitch": true,
      "pitch_semitones": 0.0,
      "formant_shift": 0.0,
      "conversion_strength": 1.0,
      "input_gain_db": 0.0,
      "output_gain_db": 0.0,
      "speaker_id": 0
    },
    "elena": {
      "custom_name": null,
      "favorite": false,
      "auto_pitch": true,
      "pitch_semitones": 0.0,
      "formant_shift": 0.0,
      "conversion_strength": 0.45,
      "input_gain_db": 0.0,
      "output_gain_db": 0.0,
      "speaker_id": 0
    }
  }
}"#;
        fs::write(&path, legacy_json).unwrap();
        let loaded = AppConfig::load_from(&path).expect("load legacy config");
        assert_eq!(loaded.config_version, CURRENT_CONFIG_VERSION);
        assert_eq!(
            loaded.voice_settings[&VoiceId::new("claire")].conversion_strength,
            0.0
        );
        assert_eq!(
            loaded.voice_settings[&VoiceId::new("elena")].conversion_strength,
            0.45
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v2_config_preserves_explicit_conversion_strength_one() {
        let dir = unique_temp_dir("preserve_v2");
        let path = dir.join("config.json");
        let mut cfg = AppConfig::default();
        assert_eq!(cfg.config_version, CURRENT_CONFIG_VERSION);
        cfg.voice_settings.insert(
            VoiceId::new("claire"),
            VoiceSettings {
                conversion_strength: 1.0,
                ..VoiceSettings::default()
            },
        );
        cfg.save_to(&path).unwrap();
        let loaded = AppConfig::load_from(&path).unwrap();
        assert_eq!(loaded.config_version, CURRENT_CONFIG_VERSION);
        assert_eq!(
            loaded.voice_settings[&VoiceId::new("claire")].conversion_strength,
            1.0
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
