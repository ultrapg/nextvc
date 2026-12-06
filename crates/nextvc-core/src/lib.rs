pub mod audio;
pub mod config;
pub mod error;
pub mod infer;
pub mod model;
pub mod state;

pub use audio::{AppPreferences, AudioConfig, PerformancePreset, ThemeMode};
pub use config::{
    default_config_path, default_models_dir, xdg_config_dir, xdg_data_dir, AppConfig,
};
pub use error::{NextVCError, Result};
pub use infer::{
    detect_avx2, BackendKind, ConversionParams, CpuConfig, GpuDeviceInfo, StreamingVoiceConverter,
};
pub use model::{ModelFormatInfo, ModelMetadata, VoiceGender, VoiceId, VoiceSettings};
pub use state::{EngineStatus, RealtimeMetrics, UiCommand};
