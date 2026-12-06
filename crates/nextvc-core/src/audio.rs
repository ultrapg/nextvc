use serde::{Deserialize, Serialize};

/// Latency / quality trade-off preset for audio buffering and processing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum PerformancePreset {
    Eco,
    #[default]
    Balanced,
    Quality,
}

/// Audio routing, DSP conditioning, and buffering configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioConfig {
    pub input_device: Option<String>,
    pub monitor_device: Option<String>,
    pub input_gain_db: f32,
    pub output_gain_db: f32,
    pub noise_suppression: bool,
    pub noise_gate_enabled: bool,
    pub noise_gate_threshold_db: f32,
    pub limiter_enabled: bool,
    pub monitor_enabled: bool,
    pub conversion_enabled: bool,
    pub buffer_preset: PerformancePreset,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            input_device: None,
            monitor_device: None,
            input_gain_db: 0.0,
            output_gain_db: 0.0,
            noise_suppression: false,
            noise_gate_enabled: false,
            noise_gate_threshold_db: -55.0,
            limiter_enabled: true,
            monitor_enabled: false,
            conversion_enabled: true,
            buffer_preset: PerformancePreset::Balanced,
        }
    }
}

/// Desktop UI theme preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ThemeMode {
    #[default]
    Dark,
    Light,
    System,
}

/// General desktop application preferences.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppPreferences {
    pub theme: ThemeMode,
    #[serde(default)]
    pub system_tray_enabled: bool,
    pub close_to_tray: bool,
    pub auto_unload_idle_secs: Option<u64>,
}

impl Default for AppPreferences {
    fn default() -> Self {
        Self {
            theme: ThemeMode::Dark,
            system_tray_enabled: false,
            close_to_tray: false,
            auto_unload_idle_secs: None,
        }
    }
}
