use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use crate::audio::{AppPreferences, AudioConfig, PerformancePreset, ThemeMode};
use crate::infer::{BackendKind, CpuConfig};
use crate::model::{VoiceId, VoiceSettings};

/// High-level lifecycle status of the audio/inference engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum EngineStatus {
    #[default]
    Ready,
    Converting,
    Bypassed,
    LoadingModel {
        name: String,
    },
    SwitchingModel {
        target: String,
    },
    Error {
        message: String,
    },
}

/// Live telemetry snapshot published from the engine to the UI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct RealtimeMetrics {
    pub input_peak_db: f32,
    pub input_rms_db: f32,
    pub output_peak_db: f32,
    pub output_rms_db: f32,
    pub gate_open: bool,
    pub latency_ms: f32,
    pub inference_ms: f32,
    pub hop_budget_ms: f32,
    pub xruns: u64,
    pub ram_rss_mb: f32,
    pub cpu_usage_pct: f32,
    pub active_backend: String,
    pub virtual_mic_active: bool,
    pub virtual_mic_name: String,
}

/// Commands sent from the UI or tray to the engine/coordinator loop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum UiCommand {
    ToggleConversion(bool),
    SelectVoice(VoiceId),
    ImportModel {
        path: PathBuf,
    },
    RemoveModel(VoiceId),
    RenameModel {
        id: VoiceId,
        new_name: Option<String>,
    },
    ToggleFavorite(VoiceId),
    UpdateVoiceSettings {
        id: VoiceId,
        settings: VoiceSettings,
    },
    UpdateAudioConfig(AudioConfig),
    RefreshAudioDevices,
    SelectBackend(BackendKind),
    UpdateCpuConfig(CpuConfig),
    SetPreset(PerformancePreset),
    SetTheme(ThemeMode),
    UpdatePreferences(AppPreferences),
    SaveConfig,
    ResetConfig,
    ReconnectVirtualMic,
    ShowWindow,
    QuitApp,
}
