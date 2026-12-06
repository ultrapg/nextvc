use serde::{Deserialize, Serialize};
use std::fmt;

/// Stable identifier for a built-in or user-imported voice model.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct VoiceId(pub String);

impl VoiceId {
    /// Creates a new `VoiceId` from any string-like value.
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns the underlying string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for VoiceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for VoiceId {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl From<String> for VoiceId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

/// Perceived vocal gender classification for UI filtering and display.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum VoiceGender {
    Female,
    Male,
    #[default]
    Neutral,
}

/// Format metadata describing a model's weights/container format.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ModelFormatInfo {
    pub format_name: String,
    pub version: String,
    pub architecture: String,
    pub file_extension: String,
}

/// Static metadata describing a voice model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelMetadata {
    pub id: VoiceId,
    pub name: String,
    pub gender: VoiceGender,
    pub description: String,
    pub author: String,
    pub license: String,
    pub sample_rate_in: u32,
    pub sample_rate_out: u32,
    pub hop_size: usize,
    pub speaker_count: u32,
    pub built_in: bool,
}

fn default_true() -> bool {
    true
}

/// Per-voice user customization persisted in local configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceSettings {
    pub custom_name: Option<String>,
    pub favorite: bool,
    #[serde(default = "default_true")]
    pub auto_pitch: bool,
    pub pitch_semitones: f32,
    pub formant_shift: f32,
    pub conversion_strength: f32,
    pub input_gain_db: f32,
    pub output_gain_db: f32,
    pub speaker_id: u32,
}

impl Default for VoiceSettings {
    fn default() -> Self {
        Self {
            custom_name: None,
            favorite: false,
            auto_pitch: true,
            pitch_semitones: 0.0,
            formant_shift: 0.0,
            conversion_strength: 1.0,
            input_gain_db: 0.0,
            output_gain_db: 0.0,
            speaker_id: 0,
        }
    }
}
