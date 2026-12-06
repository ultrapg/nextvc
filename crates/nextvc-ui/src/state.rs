use crossbeam_channel::{Receiver, Sender};
use nextvc_core::{
    AppConfig, AppPreferences, AudioConfig, BackendKind, CpuConfig, EngineStatus, GpuDeviceInfo,
    ModelFormatInfo, ModelMetadata, PerformancePreset, RealtimeMetrics, ThemeMode, UiCommand,
    VoiceGender, VoiceId, VoiceSettings,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Primary navigation sections in the NextVC desktop UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NavSection {
    Voices,
    Models,
    Audio,
    Performance,
    Settings,
}

impl NavSection {
    pub const ALL: [NavSection; 5] = [
        NavSection::Voices,
        NavSection::Models,
        NavSection::Audio,
        NavSection::Performance,
        NavSection::Settings,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Voices => "Voices",
            Self::Models => "Models",
            Self::Audio => "Audio",
            Self::Performance => "Performance",
            Self::Settings => "Settings",
        }
    }

    pub fn subtitle(self) -> &'static str {
        match self {
            Self::Voices => "Select a voice identity and fine-tune real-time conversion parameters",
            Self::Models => "Manage built-in and imported Beatrice v2 voice models locally",
            Self::Audio => "Configure microphone input, conditioning DSP, monitoring, and virtual mic",
            Self::Performance => "Tune latency presets, CPU/GPU compute backends, and inspect telemetry",
            Self::Settings => "Customize appearance, background tray behavior, storage, and licenses",
        }
    }
}

/// Filter tabs for the Voices library view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VoiceFilter {
    #[default]
    All,
    Favorites,
    Female,
    Male,
    BuiltIn,
    Imported,
}

impl VoiceFilter {
    pub const ALL: [VoiceFilter; 6] = [
        VoiceFilter::All,
        VoiceFilter::Favorites,
        VoiceFilter::Female,
        VoiceFilter::Male,
        VoiceFilter::BuiltIn,
        VoiceFilter::Imported,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Favorites => "Favorites",
            Self::Female => "Female",
            Self::Male => "Male",
            Self::BuiltIn => "Built-in",
            Self::Imported => "Imported",
        }
    }
}

/// Audio device entry exposed by the audio engine to the UI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioDeviceOption {
    pub id: String,
    pub name: String,
    pub is_default: bool,
}

/// Severity level for dismissible UI toast banners.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToastLevel {
    Info,
    Success,
    Warning,
    Error,
}

/// Notification toast message displayed in the UI overlay stack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UiNotification {
    pub id: u64,
    pub level: ToastLevel,
    pub title: String,
    pub message: String,
}

/// Complete engine-to-UI state snapshot.
#[derive(Debug, Clone)]
pub struct UiSnapshot {
    pub revision: u64,
    pub status: EngineStatus,
    pub metrics: RealtimeMetrics,
    pub config: AppConfig,
    pub voices: Vec<ModelMetadata>,
    pub format_info: BTreeMap<VoiceId, ModelFormatInfo>,
    pub input_devices: Vec<AudioDeviceOption>,
    pub monitor_devices: Vec<AudioDeviceOption>,
    pub gpus: Vec<GpuDeviceInfo>,
    pub tray_available: bool,
    pub models_dir: PathBuf,
    pub config_path: PathBuf,
    pub notifications: Vec<UiNotification>,
    pub window_show_seq: u64,
    pub quit_requested: bool,
}

impl Default for UiSnapshot {
    fn default() -> Self {
        Self {
            revision: 1,
            status: EngineStatus::Ready,
            metrics: RealtimeMetrics {
                input_peak_db: -60.0,
                input_rms_db: -60.0,
                output_peak_db: -60.0,
                output_rms_db: -60.0,
                gate_open: false,
                latency_ms: 0.0,
                inference_ms: 0.0,
                hop_budget_ms: 10.0,
                xruns: 0,
                ram_rss_mb: 0.0,
                cpu_usage_pct: 0.0,
                active_backend: "CPU (AVX2)".into(),
                virtual_mic_active: false,
                virtual_mic_name: "NextVC Virtual Microphone".into(),
            },
            config: AppConfig::default(),
            voices: Vec::new(),
            format_info: BTreeMap::new(),
            input_devices: Vec::new(),
            monitor_devices: Vec::new(),
            gpus: Vec::new(),
            tray_available: false,
            models_dir: nextvc_core::default_models_dir()
                .unwrap_or_else(|_| PathBuf::from("~/.local/share/nextvc/models")),
            config_path: nextvc_core::default_config_path()
                .unwrap_or_else(|_| PathBuf::from("~/.config/nextvc/config.json")),
            notifications: Vec::new(),
            window_show_seq: 0,
            quit_requested: false,
        }
    }
}

/// Decides whether a metrics update warrants waking the `egui` event loop.
///
/// Returns `false` when hidden to tray (`!window_visible`) or when completely silent with no
/// meaningful status transition, keeping idle CPU usage near 0%.
pub fn should_wake_for_metrics(
    window_visible: bool,
    prev: &RealtimeMetrics,
    next: &RealtimeMetrics,
) -> bool {
    if !window_visible {
        return false;
    }
    next.gate_open
        || next.input_peak_db > -58.0
        || next.output_peak_db > -58.0
        || prev.gate_open != next.gate_open
        || prev.xruns != next.xruns
        || prev.active_backend != next.active_backend
        || prev.virtual_mic_active != next.virtual_mic_active
}

/// Resolves a concise human-readable label for the currently selected input microphone.
pub fn active_input_device_label(snapshot: &UiSnapshot) -> String {
    if let Some(id) = snapshot.config.audio.input_device.as_deref() {
        if let Some(dev) = snapshot.input_devices.iter().find(|d| d.id == id) {
            return dev.name.clone();
        }
        return id.to_owned();
    }
    if let Some(dev) = snapshot.input_devices.iter().find(|d| d.is_default) {
        return dev.name.clone();
    }
    if let Some(dev) = snapshot.input_devices.first() {
        return dev.name.clone();
    }
    "System Default Input".to_owned()
}

/// Returns `true` when conversion is active but the microphone input is completely silent.
pub fn is_input_silent_while_converting(
    status: &EngineStatus,
    conversion_enabled: bool,
    input_peak_db: f32,
    meter_peak_db: f32,
) -> bool {
    conversion_enabled
        && matches!(status, EngineStatus::Converting | EngineStatus::Ready)
        && input_peak_db <= -58.0
        && meter_peak_db <= -58.0
}

/// Shared state container synchronized between the application engine/tray and `NextVCApp`.
#[derive(Clone)]
pub struct UiHandle {
    shared: Arc<Mutex<UiSnapshot>>,
    egui_ctx: Arc<Mutex<Option<egui::Context>>>,
    window_visible: Arc<AtomicBool>,
    cmd_rx: Receiver<UiCommand>,
    next_toast_id: Arc<AtomicU64>,
}

/// UI-side end of the bridge passed into `NextVCApp`.
pub struct UiBridge {
    pub(crate) shared: Arc<Mutex<UiSnapshot>>,
    pub(crate) egui_ctx: Arc<Mutex<Option<egui::Context>>>,
    pub(crate) window_visible: Arc<AtomicBool>,
    pub(crate) cmd_tx: Sender<UiCommand>,
    pub(crate) local_demo_mode: bool,
}

impl UiBridge {
    /// Creates a linked `(UiBridge, UiHandle)` pair for production integration with `nextvc-app`.
    pub fn pair(initial: UiSnapshot) -> (Self, UiHandle) {
        let (cmd_tx, cmd_rx) = crossbeam_channel::unbounded();
        let shared = Arc::new(Mutex::new(initial));
        let egui_ctx = Arc::new(Mutex::new(None));
        let window_visible = Arc::new(AtomicBool::new(true));
        let bridge = Self {
            shared: Arc::clone(&shared),
            egui_ctx: Arc::clone(&egui_ctx),
            window_visible: Arc::clone(&window_visible),
            cmd_tx,
            local_demo_mode: false,
        };
        let handle = UiHandle {
            shared,
            egui_ctx,
            window_visible,
            cmd_rx,
            next_toast_id: Arc::new(AtomicU64::new(100)),
        };
        (bridge, handle)
    }

    /// Creates a self-contained demo bridge where UI commands directly mutate the local snapshot.
    pub fn demo(initial: UiSnapshot) -> Self {
        let (cmd_tx, _cmd_rx) = crossbeam_channel::unbounded();
        Self {
            shared: Arc::new(Mutex::new(initial)),
            egui_ctx: Arc::new(Mutex::new(None)),
            window_visible: Arc::new(AtomicBool::new(true)),
            cmd_tx,
            local_demo_mode: true,
        }
    }

    pub(crate) fn attach_context(&self, ctx: &egui::Context) {
        if let Ok(mut guard) = self.egui_ctx.lock() {
            *guard = Some(ctx.clone());
        }
    }

    pub(crate) fn set_window_visible(&self, visible: bool) {
        self.window_visible.store(visible, Ordering::Release);
    }

    pub fn is_window_visible(&self) -> bool {
        self.window_visible.load(Ordering::Acquire)
    }

    pub(crate) fn read_snapshot(&self) -> UiSnapshot {
        self.shared
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|e| e.into_inner().clone())
    }

    pub(crate) fn send_command(&self, cmd: UiCommand) {
        if self.local_demo_mode {
            if let Ok(mut snap) = self.shared.lock() {
                apply_demo_command(&mut snap, &cmd);
            }
        }
        let _ = self.cmd_tx.send(cmd);
    }
}

impl UiHandle {
    /// Replaces or mutates the shared snapshot and wakes the UI if needed.
    pub fn update_snapshot<F: FnOnce(&mut UiSnapshot)>(&self, f: F) {
        if let Ok(mut guard) = self.shared.lock() {
            f(&mut guard);
            guard.revision = guard.revision.wrapping_add(1);
        }
        self.wake_ui();
    }

    /// Updates only real-time audio/inference metrics; wakes UI only when visible and active or
    /// when a user-visible state transition occurs, keeping hidden-to-tray and silent-idle CPU ~0%.
    pub fn update_metrics(&self, metrics: RealtimeMetrics) {
        let visible = self.window_visible.load(Ordering::Acquire);
        let should_wake = if let Ok(mut guard) = self.shared.lock() {
            let wake = should_wake_for_metrics(visible, &guard.metrics, &metrics);
            guard.metrics = metrics;
            guard.revision = guard.revision.wrapping_add(1);
            wake
        } else {
            false
        };
        if should_wake {
            self.wake_ui();
        }
    }

    /// Returns whether the main window is currently visible (false while hidden to system tray).
    pub fn is_window_visible(&self) -> bool {
        self.window_visible.load(Ordering::Acquire)
    }

    /// Pushes a toast notification to the UI.
    pub fn push_notification(&self, level: ToastLevel, title: impl Into<String>, message: impl Into<String>) {
        let id = self
            .next_toast_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let note = UiNotification {
            id,
            level,
            title: title.into(),
            message: message.into(),
        };
        self.update_snapshot(|snap| {
            snap.notifications.push(note);
            if snap.notifications.len() > 8 {
                let excess = snap.notifications.len() - 8;
                snap.notifications.drain(0..excess);
            }
        });
    }

    /// Requests the desktop window to restore and focus from the system tray.
    pub fn request_show_window(&self) {
        self.window_visible.store(true, Ordering::Release);
        self.update_snapshot(|snap| {
            snap.window_show_seq = snap.window_show_seq.wrapping_add(1);
        });
    }

    /// Requests a clean application shutdown from external signals or the system tray.
    pub fn request_quit(&self) {
        self.update_snapshot(|snap| {
            snap.quit_requested = true;
        });
    }

    /// Non-blocking receive of the next pending `UiCommand`.
    pub fn try_recv_command(&self) -> Option<UiCommand> {
        self.cmd_rx.try_recv().ok()
    }

    /// Direct access to the command receiver for event-loop `select!` or blocking wait.
    pub fn command_receiver(&self) -> &Receiver<UiCommand> {
        &self.cmd_rx
    }

    /// Wakes the egui event loop immediately.
    pub fn wake_ui(&self) {
        if let Ok(guard) = self.egui_ctx.lock() {
            if let Some(ctx) = guard.as_ref() {
                ctx.request_repaint();
            }
        }
    }
}

/// Smooth ballistic state for a single level meter channel (dBFS in `-60.0..=0.0`).
#[derive(Debug, Clone)]
pub struct MeterChannelState {
    pub rms_db: f32,
    pub peak_db: f32,
    pub peak_hold_db: f32,
    pub clip_hold_until: Option<Instant>,
    peak_hold_timer: f32,
}

impl Default for MeterChannelState {
    fn default() -> Self {
        Self {
            rms_db: -60.0,
            peak_db: -60.0,
            peak_hold_db: -60.0,
            clip_hold_until: None,
            peak_hold_timer: 0.0,
        }
    }
}

impl MeterChannelState {
    pub const FLOOR_DB: f32 = -60.0;

    /// Advances smooth attack/release ballistics and returns `true` if still visibly moving.
    pub fn update(&mut self, target_rms_db: f32, target_peak_db: f32, dt: f32, now: Instant) -> bool {
        let dt = dt.clamp(0.001, 0.2);
        let rms = target_rms_db.clamp(Self::FLOOR_DB, 0.0);
        let peak = target_peak_db.clamp(Self::FLOOR_DB, 0.0);

        // Fast attack, smooth studio release (~28 dB/sec)
        let release_step = 28.0 * dt;
        if rms >= self.rms_db {
            self.rms_db = rms;
        } else {
            self.rms_db = (self.rms_db - release_step).max(rms);
        }

        if peak >= self.peak_db {
            self.peak_db = peak;
        } else {
            self.peak_db = (self.peak_db - release_step * 1.25).max(peak);
        }

        // Peak hold for 0.65s, then fall gracefully
        if peak >= self.peak_hold_db {
            self.peak_hold_db = peak;
            self.peak_hold_timer = 0.65;
        } else if self.peak_hold_timer > 0.0 {
            self.peak_hold_timer = (self.peak_hold_timer - dt).max(0.0);
        } else {
            self.peak_hold_db = (self.peak_hold_db - 22.0 * dt).max(self.peak_db);
        }

        // Clip latch (>= -0.5 dBFS) held for 1.5s
        if peak >= -0.5 {
            self.clip_hold_until = Some(now + Duration::from_millis(1500));
        } else if let Some(until) = self.clip_hold_until {
            if now >= until {
                self.clip_hold_until = None;
            }
        }

        let above_floor = self.rms_db > Self::FLOOR_DB + 0.35
            || self.peak_db > Self::FLOOR_DB + 0.35
            || self.peak_hold_db > Self::FLOOR_DB + 0.35;
        let clipping = self.clip_hold_until.is_some();
        above_floor || clipping
    }

    pub fn is_clipped(&self, now: Instant) -> bool {
        self.clip_hold_until.is_some_and(|until| now < until)
    }
}

/// Dual-channel (Input + Output) meter ballistics tracker.
#[derive(Debug, Clone, Default)]
pub struct MeterBallistics {
    pub input: MeterChannelState,
    pub output: MeterChannelState,
}

impl MeterBallistics {
    pub fn update(&mut self, metrics: &RealtimeMetrics, dt: f32, now: Instant) -> bool {
        let in_active = self
            .input
            .update(metrics.input_rms_db, metrics.input_peak_db, dt, now);
        let out_active = self
            .output
            .update(metrics.output_rms_db, metrics.output_peak_db, dt, now);
        in_active || out_active
    }
}

/// Applies commands locally when running in standalone interactive preview / demo mode.
pub fn apply_demo_command(snap: &mut UiSnapshot, cmd: &UiCommand) {
    snap.revision = snap.revision.wrapping_add(1);
    match cmd {
        UiCommand::ToggleConversion(enabled) => {
            snap.config.audio.conversion_enabled = *enabled;
            snap.status = if *enabled {
                EngineStatus::Converting
            } else {
                EngineStatus::Bypassed
            };
        }
        UiCommand::SelectVoice(id) => {
            snap.config.selected_voice = Some(id.clone());
            if snap.config.audio.conversion_enabled {
                snap.status = EngineStatus::Converting;
            }
        }
        UiCommand::ImportModel { path } => {
            let file_name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Imported Voice");
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let valid = path.is_dir() || matches!(ext.as_str(), "bin" | "safetensors" | "toml" | "b2");
            let toast_id = snap.revision + 1000;
            if valid {
                let id = VoiceId::new(format!("imported-{}", snap.voices.len() + 1));
                snap.voices.push(ModelMetadata {
                    id: id.clone(),
                    name: file_name.to_owned(),
                    gender: VoiceGender::Neutral,
                    description: format!("Custom imported Beatrice v2 model from {}", path.display()),
                    author: "User Imported".into(),
                    license: "User-Provided".into(),
                    sample_rate_in: 16000,
                    sample_rate_out: 24000,
                    hop_size: 160,
                    speaker_count: 1,
                    built_in: false,
                });
                snap.format_info.insert(
                    id,
                    ModelFormatInfo {
                        format_name: "Beatrice v2".into(),
                        version: "2.0".into(),
                        architecture: "Beatrice v2 Parler-Conv".into(),
                        file_extension: if ext.is_empty() { "dir".into() } else { ext },
                    },
                );
                snap.notifications.push(UiNotification {
                    id: toast_id,
                    level: ToastLevel::Success,
                    title: "Model Imported".into(),
                    message: format!("Validated and installed \"{file_name}\" locally."),
                });
            } else {
                snap.notifications.push(UiNotification {
                    id: toast_id,
                    level: ToastLevel::Error,
                    title: "Incompatible Model Format".into(),
                    message: format!(
                        "\"{}\" is not a valid Beatrice v2 model file or folder.",
                        path.display()
                    ),
                });
            }
        }
        UiCommand::RemoveModel(id) => {
            if let Some(pos) = snap.voices.iter().position(|v| &v.id == id && !v.built_in) {
                let removed = snap.voices.remove(pos);
                snap.config.voice_settings.remove(id);
                if snap.config.selected_voice.as_ref() == Some(id) {
                    snap.config.selected_voice = snap.voices.first().map(|v| v.id.clone());
                }
                snap.notifications.push(UiNotification {
                    id: snap.revision + 1000,
                    level: ToastLevel::Info,
                    title: "Model Deleted".into(),
                    message: format!("Removed \"{}\" from local storage.", removed.name),
                });
            }
        }
        UiCommand::RenameModel { id, new_name } => {
            let entry = snap.config.voice_settings.entry(id.clone()).or_default();
            entry.custom_name = new_name.clone();
            snap.notifications.push(UiNotification {
                id: snap.revision + 1000,
                level: ToastLevel::Success,
                title: "Model Renamed".into(),
                message: match new_name {
                    Some(n) => format!("Updated display name to \"{n}\"."),
                    None => "Restored original model name.".into(),
                },
            });
        }
        UiCommand::ToggleFavorite(id) => {
            let entry = snap.config.voice_settings.entry(id.clone()).or_default();
            entry.favorite = !entry.favorite;
        }
        UiCommand::UpdateVoiceSettings { id, settings } => {
            snap.config.voice_settings.insert(id.clone(), settings.clone());
        }
        UiCommand::UpdateAudioConfig(cfg) => {
            snap.config.audio = cfg.clone();
            snap.status = if cfg.conversion_enabled {
                EngineStatus::Converting
            } else {
                EngineStatus::Bypassed
            };
        }
        UiCommand::SelectBackend(backend) => {
            snap.config.backend = *backend;
            snap.metrics.active_backend = match backend {
                BackendKind::Auto => "CPU (AVX2 Auto)".into(),
                BackendKind::Cpu => {
                    if snap.config.cpu.force_scalar {
                        "CPU (Scalar)".into()
                    } else {
                        "CPU (AVX2)".into()
                    }
                }
                BackendKind::Gpu { device_index } => snap
                    .gpus
                    .iter()
                    .find(|g| g.index == *device_index && g.supported)
                    .map(|g| format!("GPU ({})", g.backend_api))
                    .unwrap_or_else(|| "CPU (AVX2 Fallback)".into()),
            };
        }
        UiCommand::UpdateCpuConfig(cpu) => {
            snap.config.cpu = cpu.clone();
            if matches!(snap.config.backend, BackendKind::Cpu | BackendKind::Auto) {
                snap.metrics.active_backend = if cpu.force_scalar || !cpu.avx2_available {
                    "CPU (Scalar)".into()
                } else {
                    "CPU (AVX2)".into()
                };
            }
        }
        UiCommand::SetPreset(preset) => {
            snap.config.audio.buffer_preset = *preset;
            snap.metrics.latency_ms = match preset {
                PerformancePreset::Eco => 86.0,
                PerformancePreset::Balanced => 64.2,
                PerformancePreset::Quality => 52.8,
            };
        }
        UiCommand::SetTheme(theme) => {
            snap.config.preferences.theme = *theme;
        }
        UiCommand::ReconnectVirtualMic => {
            snap.metrics.virtual_mic_active = true;
            snap.notifications.push(UiNotification {
                id: snap.revision + 1000,
                level: ToastLevel::Success,
                title: "Virtual Microphone Ready".into(),
                message: format!("Connected \"{}\".", snap.metrics.virtual_mic_name),
            });
        }
        UiCommand::RefreshAudioDevices => {
            snap.notifications.push(UiNotification {
                id: snap.revision + 1000,
                level: ToastLevel::Info,
                title: "Audio Devices Refreshed".into(),
                message: format!(
                    "Found {} input and {} monitoring output devices.",
                    snap.input_devices.len(),
                    snap.monitor_devices.len()
                ),
            });
        }
        UiCommand::UpdatePreferences(prefs) => {
            snap.config.preferences = prefs.clone();
        }
        UiCommand::SaveConfig => {
            snap.notifications.push(UiNotification {
                id: snap.revision + 1000,
                level: ToastLevel::Success,
                title: "Configuration Saved".into(),
                message: format!("Saved locally to {}", snap.config_path.display()),
            });
        }
        UiCommand::ResetConfig => {
            let selected = snap.voices.first().map(|v| v.id.clone());
            snap.config = AppConfig {
                selected_voice: selected,
                ..AppConfig::default()
            };
            snap.notifications.push(UiNotification {
                id: snap.revision + 1000,
                level: ToastLevel::Warning,
                title: "Defaults Restored".into(),
                message: "All audio, voice tuning, and appearance settings were reset.".into(),
            });
        }
        UiCommand::ShowWindow => {
            snap.window_show_seq = snap.window_show_seq.wrapping_add(1);
        }
        UiCommand::QuitApp => {
            snap.quit_requested = true;
        }
    }
}

/// Builds a rich, realistic standalone snapshot for UI previews, screenshots, and unit tests.
pub fn demo_snapshot(theme: ThemeMode) -> UiSnapshot {
    let voices = vec![
        ModelMetadata {
            id: VoiceId::new("elena"),
            name: "Elena".into(),
            gender: VoiceGender::Female,
            description: "Warm, articulate studio soprano ideal for podcasts, calls, and streaming.".into(),
            author: "NextVC Bundled Voices".into(),
            license: "CC BY 4.0 (LibriTTS-R) / MIT".into(),
            sample_rate_in: 16000,
            sample_rate_out: 24000,
            hop_size: 160,
            speaker_count: 1,
            built_in: true,
        },
        ModelMetadata {
            id: VoiceId::new("claire"),
            name: "Claire".into(),
            gender: VoiceGender::Female,
            description: "Bright, expressive conversational voice with natural breathiness and clarity.".into(),
            author: "NextVC Bundled Voices".into(),
            license: "CC BY 4.0 (LibriTTS-R) / MIT".into(),
            sample_rate_in: 16000,
            sample_rate_out: 24000,
            hop_size: 160,
            speaker_count: 1,
            built_in: true,
        },
        ModelMetadata {
            id: VoiceId::new("marcus"),
            name: "Marcus".into(),
            gender: VoiceGender::Male,
            description: "Rich, grounded baritone tuned for crisp vocal presence and broadcast clarity.".into(),
            author: "NextVC Bundled Voices".into(),
            license: "CC BY 4.0 (LibriTTS-R) / MIT".into(),
            sample_rate_in: 16000,
            sample_rate_out: 24000,
            hop_size: 160,
            speaker_count: 1,
            built_in: true,
        },
        ModelMetadata {
            id: VoiceId::new("liam"),
            name: "Liam".into(),
            gender: VoiceGender::Male,
            description: "Clean, relaxed contemporary tenor with natural dynamics and smooth diction.".into(),
            author: "NextVC Bundled Voices".into(),
            license: "CC BY 4.0 (LibriTTS-R) / MIT".into(),
            sample_rate_in: 16000,
            sample_rate_out: 24000,
            hop_size: 160,
            speaker_count: 1,
            built_in: true,
        },
        ModelMetadata {
            id: VoiceId::new("custom-velvet-narrator"),
            name: "Velvet Narrator".into(),
            gender: VoiceGender::Female,
            description: "User-imported multi-speaker Beatrice v2 model for calm narration.".into(),
            author: "Local Import".into(),
            license: "User-Provided".into(),
            sample_rate_in: 16000,
            sample_rate_out: 24000,
            hop_size: 160,
            speaker_count: 4,
            built_in: false,
        },
    ];

    let mut format_info = BTreeMap::new();
    for v in &voices {
        format_info.insert(
            v.id.clone(),
            ModelFormatInfo {
                format_name: "Beatrice v2".into(),
                version: "2.0.0".into(),
                architecture: "Beatrice v2 Streaming ConvNet".into(),
                file_extension: "bin".into(),
            },
        );
    }

    let mut voice_settings = BTreeMap::new();
    voice_settings.insert(
        VoiceId::new("elena"),
        VoiceSettings {
            custom_name: None,
            favorite: true,
            auto_pitch: true,
            pitch_semitones: 0.0,
            formant_shift: 0.10,
            conversion_strength: 0.0,
            input_gain_db: 0.0,
            output_gain_db: 0.0,
            speaker_id: 0,
        },
    );
    voice_settings.insert(
        VoiceId::new("marcus"),
        VoiceSettings {
            favorite: true,
            ..VoiceSettings::default()
        },
    );

    let config = AppConfig {
        config_version: 2,
        selected_voice: Some(VoiceId::new("elena")),
        voice_settings,
        audio: AudioConfig {
            input_device: Some("pipewire-default-mic".into()),
            monitor_device: Some("pipewire-headphones".into()),
            input_gain_db: 2.5,
            output_gain_db: 0.5,
            noise_suppression: true,
            noise_gate_enabled: true,
            noise_gate_threshold_db: -55.0,
            limiter_enabled: true,
            monitor_enabled: false,
            conversion_enabled: true,
            buffer_preset: PerformancePreset::Balanced,
        },
        backend: BackendKind::Auto,
        cpu: CpuConfig {
            threads: 2,
            core_affinity: None,
            avx2_available: nextvc_core::detect_avx2(),
            force_scalar: false,
        },
        preferences: AppPreferences {
            theme,
            system_tray_enabled: false,
            close_to_tray: false,
            auto_unload_idle_secs: Some(300),
        },
    };

    UiSnapshot {
        revision: 1,
        status: EngineStatus::Converting,
        metrics: RealtimeMetrics {
            input_peak_db: -13.4,
            input_rms_db: -21.8,
            output_peak_db: -9.6,
            output_rms_db: -17.2,
            gate_open: true,
            latency_ms: 64.2,
            inference_ms: 3.4,
            hop_budget_ms: 10.0,
            xruns: 0,
            ram_rss_mb: 118.4,
            cpu_usage_pct: 16.5,
            active_backend: "CPU (AVX2)".into(),
            virtual_mic_active: true,
            virtual_mic_name: "NextVC Virtual Microphone".into(),
        },
        config,
        voices,
        format_info,
        input_devices: vec![
            AudioDeviceOption {
                id: "pipewire-default-mic".into(),
                name: "USB Studio Condenser Mic (Default)".into(),
                is_default: true,
            },
            AudioDeviceOption {
                id: "alsa-builtin-mic".into(),
                name: "Built-in Audio Digital Microphone".into(),
                is_default: false,
            },
            AudioDeviceOption {
                id: "headset-mic".into(),
                name: "Bluetooth Hands-Free Headset Mic".into(),
                is_default: false,
            },
        ],
        monitor_devices: vec![
            AudioDeviceOption {
                id: "pipewire-headphones".into(),
                name: "Studio Headphones Analog Output (Default)".into(),
                is_default: true,
            },
            AudioDeviceOption {
                id: "hdmi-audio".into(),
                name: "DisplayPort / HDMI Audio Output".into(),
                is_default: false,
            },
        ],
        gpus: vec![GpuDeviceInfo {
            index: 0,
            name: "Intel(R) Iris(R) Graphics 540 (SKL GT3)".into(),
            vendor: "Intel".into(),
            backend_api: "Vulkan".into(),
            is_discrete: false,
            supported: true,
            reason_if_unsupported: None,
        }],
        tray_available: true,
        models_dir: nextvc_core::default_models_dir()
            .unwrap_or_else(|_| PathBuf::from("/home/user/.local/share/nextvc/models")),
        config_path: nextvc_core::default_config_path()
            .unwrap_or_else(|_| PathBuf::from("/home/user/.config/nextvc/config.json")),
        notifications: Vec::new(),
        window_show_seq: 0,
        quit_requested: false,
    }
}
