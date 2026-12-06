use nextvc_audio::{
    list_audio_devices, AudioDeviceInfo, AudioEngine, AudioEngineOptions, ModelLoaderFn,
};
use nextvc_core::{
    default_config_path, default_models_dir, AppConfig, BackendKind, ConversionParams, CpuConfig,
    ModelFormatInfo, NextVCError, Result, StreamingVoiceConverter, UiCommand, VoiceId,
    VoiceSettings,
};
use nextvc_infer_cpu::{BeatriceModel, SharedBaseWeights as CpuSharedBaseWeights};
use nextvc_infer_gpu::{create_resilient_converter, enumerate_gpus};
use nextvc_linux::{
    install_lifecycle_handlers, SystemTray, VirtualMicConfig, VirtualMicManager, DEFAULT_MIC_DESC,
    DEFAULT_MIC_NAME, DEFAULT_SINK_NAME,
};
use nextvc_ui::{
    run_native, AudioDeviceOption, LaunchOptions, ToastLevel, UiBridge, UiHandle, UiNotification,
    UiSnapshot,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::embedded_voices::{embedded_voices, shared_base_weights};
use crate::model_store::{ModelPayloadSource, ModelStore, StoredVoiceModel};

/// Builds the shared Beatrice `2.0.0-rc.0` base weights once in RAM for all built-in voices.
pub fn init_shared_base_weights() -> Result<Arc<CpuSharedBaseWeights>> {
    let base = shared_base_weights()
        .ok_or_else(|| NextVCError::InvalidModel("Embedded base weights missing".into()))?;
    let parsed = CpuSharedBaseWeights::from_slices(
        base.phone_extractor,
        base.pitch_estimator,
        base.waveform_generator,
        base.embedding_setter,
    )?;
    Ok(Arc::new(parsed))
}

/// Loads a `BeatriceModel` from either the embedded voice pack or an imported XDG directory.
pub fn load_beatrice_model(
    stored: &StoredVoiceModel,
    shared_base: &Arc<CpuSharedBaseWeights>,
) -> Result<Arc<BeatriceModel>> {
    let model = match &stored.source {
        ModelPayloadSource::Embedded { id } => {
            let pack = embedded_voices()
                .iter()
                .find(|v| v.id == id)
                .ok_or_else(|| NextVCError::ModelNotFound(id.clone()))?;
            let toml_str = std::str::from_utf8(pack.toml_manifest).map_err(|e| {
                NextVCError::InvalidModel(format!("Invalid UTF-8 in embedded TOML: {e}"))
            })?;
            BeatriceModel::load_with_shared_base(
                shared_base,
                pack.speaker_embeddings,
                Some(toml_str),
            )?
        }
        ModelPayloadSource::Directory {
            dir,
            toml_path,
            has_local_base_weights,
        } => {
            if *has_local_base_weights {
                BeatriceModel::load_from_dir(dir)?
            } else {
                let spk_bytes = std::fs::read(dir.join("speaker_embeddings.bin"))?;
                let toml_str = std::fs::read_to_string(toml_path)?;
                BeatriceModel::load_with_shared_base(shared_base, &spk_bytes, Some(&toml_str))?
            }
        }
        ModelPayloadSource::Zip { path } => BeatriceModel::load_from_path(path)?,
    };
    Ok(Arc::new(model))
}

/// Constructs a `ModelLoaderFn` for `AudioEngine::switch_model`.
pub fn make_converter_loader(
    stored: StoredVoiceModel,
    shared_base: Arc<CpuSharedBaseWeights>,
    backend: BackendKind,
    cpu_cfg: CpuConfig,
) -> ModelLoaderFn {
    Box::new(move || {
        let model = load_beatrice_model(&stored, &shared_base)?;
        let conv = create_resilient_converter(model, backend, cpu_cfg)?;
        Ok(Box::new(conv))
    })
}

/// Creates a converter synchronously (used by `--convert-wav` and `--self-test`).
pub fn create_sync_converter(
    stored: &StoredVoiceModel,
    shared_base: &Arc<CpuSharedBaseWeights>,
    backend: BackendKind,
    cpu_cfg: CpuConfig,
) -> Result<Box<dyn StreamingVoiceConverter>> {
    let model = load_beatrice_model(stored, shared_base)?;
    let conv = create_resilient_converter(model, backend, cpu_cfg)?;
    Ok(Box::new(conv))
}

fn map_audio_devices(
    inputs: &[AudioDeviceInfo],
    outputs: &[AudioDeviceInfo],
) -> (Vec<AudioDeviceOption>, Vec<AudioDeviceOption>) {
    let map_list = |list: &[AudioDeviceInfo]| -> Vec<AudioDeviceOption> {
        list.iter()
            .map(|d| AudioDeviceOption {
                id: d.id.clone(),
                name: d.description.clone(),
                is_default: d.is_default,
            })
            .collect()
    };
    (map_list(inputs), map_list(outputs))
}

fn build_format_info(store: &ModelStore) -> BTreeMap<VoiceId, ModelFormatInfo> {
    let mut map = BTreeMap::new();
    for m in store.models() {
        map.insert(
            m.metadata.id.clone(),
            ModelFormatInfo {
                format_name: "Beatrice v2 Paraphernalia".into(),
                version: "2.0.0-rc.0".into(),
                architecture: "ConvNeXt + Interleaved Causal Self-Attn + Pitch-Sync OLA".into(),
                file_extension: ".bin / .toml".into(),
            },
        );
    }
    map
}

fn effective_conversion_params(config: &AppConfig) -> ConversionParams {
    config
        .selected_voice
        .as_ref()
        .and_then(|id| config.voice_settings.get(id))
        .map(ConversionParams::from)
        .unwrap_or_default()
}

struct ProcCpuSampler {
    last_proc_ticks: u64,
    last_time: Instant,
    last_sample_at: Instant,
    cached_rss_mb: f32,
    cached_cpu_pct: f32,
    num_cpus: f32,
}

impl ProcCpuSampler {
    fn new() -> Self {
        let num_cpus = std::thread::available_parallelism()
            .map(|n| n.get() as f32)
            .unwrap_or(1.0);
        let now = Instant::now();
        Self {
            last_proc_ticks: read_proc_cpu_ticks().unwrap_or(0),
            last_time: now,
            last_sample_at: now - Duration::from_secs(2),
            cached_rss_mb: read_proc_rss_mb().unwrap_or(0.0),
            cached_cpu_pct: 0.0,
            num_cpus,
        }
    }

    fn sample(&mut self) -> (f32, f32) {
        let now = Instant::now();
        if now.duration_since(self.last_sample_at) < Duration::from_secs(1) {
            return (self.cached_rss_mb, self.cached_cpu_pct);
        }
        self.last_sample_at = now;
        if let Some(rss) = read_proc_rss_mb() {
            self.cached_rss_mb = rss;
        }
        let dt = now.duration_since(self.last_time).as_secs_f32();
        if dt >= 0.25 {
            if let Some(ticks) = read_proc_cpu_ticks() {
                let d_ticks = ticks.saturating_sub(self.last_proc_ticks) as f32;
                let clk_tck = 100.0f32; // standard Linux USER_HZ
                self.cached_cpu_pct =
                    ((d_ticks / clk_tck) / (dt * self.num_cpus) * 100.0).clamp(0.0, 100.0);
                self.last_proc_ticks = ticks;
                self.last_time = now;
            }
        }
        (self.cached_rss_mb, self.cached_cpu_pct)
    }
}

fn read_proc_rss_mb() -> Option<f32> {
    let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
    let pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
    Some((pages * 4096) as f32 / (1024.0 * 1024.0))
}

fn read_proc_cpu_ticks() -> Option<u64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    let rparen = stat.rfind(')')?;
    let rest: Vec<&str> = stat[rparen + 2..].split_whitespace().collect();
    // utime is field 14 (index 11 after ')'), stime is field 15 (index 12)
    let utime: u64 = rest.get(11)?.parse().ok()?;
    let stime: u64 = rest.get(12)?.parse().ok()?;
    Some(utime + stime)
}

/// Launches the full NextVC desktop GUI, PipeWire virtual mic, audio engine, and tray.
pub fn launch_desktop_app() -> Result<()> {
    let shared_base = init_shared_base_weights()?;
    let mut store = ModelStore::default_xdg()?;

    let mut config_warning: Option<String> = None;
    let mut config = match AppConfig::load_default() {
        Ok(c) => c,
        Err(e) => {
            config_warning = Some(format!("Loaded defaults (config error: {e})"));
            AppConfig::default()
        }
    };
    if !config.preferences.system_tray_enabled {
        config.preferences.close_to_tray = false;
    }

    if config
        .selected_voice
        .as_ref()
        .and_then(|id| store.find(id))
        .is_none()
    {
        config.selected_voice = store.models().first().map(|m| m.metadata.id.clone());
    }

    let mut vmic = match VirtualMicManager::start(VirtualMicConfig::default()) {
        Ok(vm) => Some(vm),
        Err(e) => {
            eprintln!("Warning: could not start PipeWire virtual mic: {e}");
            None
        }
    };

    let shutdown_guard =
        install_lifecycle_handlers(DEFAULT_SINK_NAME, DEFAULT_MIC_NAME, |_sig| {})?;

    let (tray_cmd_tx, tray_cmd_rx) = std::sync::mpsc::channel::<UiCommand>();
    let mut tray = SystemTray::new(
        tray_cmd_tx,
        config.audio.conversion_enabled,
        config.preferences.system_tray_enabled,
    );
    let tray_available = if config.preferences.system_tray_enabled {
        tray.is_tray_available()
    } else {
        tray.is_host_available()
    };

    let (raw_in, raw_out, _backend_type) = list_audio_devices();
    let (input_devices, monitor_devices) = map_audio_devices(&raw_in, &raw_out);
    let gpus = enumerate_gpus();

    let mut engine = AudioEngine::start(AudioEngineOptions {
        audio_config: config.audio.clone(),
        conversion_params: effective_conversion_params(&config),
        virtual_mic_sink: Some(DEFAULT_SINK_NAME.to_owned()),
        virtual_mic_display_name: DEFAULT_MIC_DESC.to_owned(),
        start_audio_io: true,
    })?;

    if let Some(voice_id) = config.selected_voice.clone() {
        if let Some(stored) = store.find(&voice_id).cloned() {
            tray.set_active_voice_name(Some(stored.metadata.name.clone()));
            let loader = make_converter_loader(
                stored.clone(),
                Arc::clone(&shared_base),
                config.backend,
                config.cpu.clone(),
            );
            let _ = engine.switch_model(stored.metadata.name, loader);
        }
    }

    let mut initial_snapshot = UiSnapshot {
        revision: 1,
        status: engine.status(),
        metrics: engine.metrics(),
        config: config.clone(),
        voices: store.models().iter().map(|m| m.metadata.clone()).collect(),
        format_info: build_format_info(&store),
        input_devices,
        monitor_devices,
        gpus,
        tray_available,
        models_dir: default_models_dir().unwrap_or_else(|_| PathBuf::from("~/.local/share/nextvc/models")),
        config_path: default_config_path().unwrap_or_else(|_| PathBuf::from("~/.config/nextvc/config.json")),
        notifications: Vec::new(),
        window_show_seq: 0,
        quit_requested: false,
    };
    if let Some(warn) = config_warning {
        initial_snapshot.notifications.push(UiNotification {
            id: 1,
            level: ToastLevel::Warning,
            title: "Configuration".into(),
            message: warn,
        });
    }

    let (ui_bridge, ui_handle) = UiBridge::pair(initial_snapshot);
    let stop_coord = Arc::new(AtomicBool::new(false));
    let stop_coord_bg = Arc::clone(&stop_coord);

    let coord_handle = thread::Builder::new()
        .name("nextvc-coordinator".into())
        .spawn(move || {
            let mut cpu_sampler = ProcCpuSampler::new();
            let mut last_activity = Instant::now();
            let mut model_unloaded_for_idle = false;
            let mut last_status = engine.status();

            while !stop_coord_bg.load(Ordering::Relaxed)
                && !shutdown_guard.is_shutdown_requested()
            {
                while let Some(cmd) = ui_handle
                    .try_recv_command()
                    .or_else(|| tray_cmd_rx.try_recv().ok())
                {
                    last_activity = Instant::now();
                    model_unloaded_for_idle = false;
                    let should_quit = handle_ui_command(
                        cmd,
                        &mut config,
                        &mut store,
                        &shared_base,
                        &engine,
                        &mut vmic,
                        &mut tray,
                        &ui_handle,
                    );
                    if should_quit {
                        stop_coord_bg.store(true, Ordering::Relaxed);
                        break;
                    }
                }

                let mut metrics = engine.metrics();
                let (rss_mb, cpu_pct) = cpu_sampler.sample();
                metrics.ram_rss_mb = rss_mb;
                metrics.cpu_usage_pct = cpu_pct;
                metrics.virtual_mic_active =
                    vmic.as_ref().map(|v| v.is_active()).unwrap_or(false);
                if metrics.gate_open {
                    last_activity = Instant::now();
                    if model_unloaded_for_idle {
                        model_unloaded_for_idle = false;
                        if let Some(id) = config.selected_voice.as_ref() {
                            if let Some(stored) = store.find(id).cloned() {
                                let loader = make_converter_loader(
                                    stored.clone(),
                                    Arc::clone(&shared_base),
                                    config.backend,
                                    config.cpu.clone(),
                                );
                                let _ = engine.switch_model(stored.metadata.name, loader);
                            }
                        }
                    }
                } else if let Some(idle_secs) = config.preferences.auto_unload_idle_secs {
                    if !model_unloaded_for_idle
                        && last_activity.elapsed() >= Duration::from_secs(idle_secs)
                    {
                        let _ = engine.unload_model();
                        model_unloaded_for_idle = true;
                    }
                }

                let status = engine.status();
                if status != last_status {
                    last_status = status.clone();
                    ui_handle.update_snapshot(|s| s.status = status);
                }
                let is_silent = !metrics.gate_open
                    && metrics.input_peak_db <= -58.0
                    && metrics.output_peak_db <= -58.0;
                ui_handle.update_metrics(metrics);
                thread::sleep(if is_silent {
                    Duration::from_millis(100)
                } else {
                    Duration::from_millis(33)
                });
            }

            if shutdown_guard.is_shutdown_requested() {
                ui_handle.request_quit();
            }
            tray.shutdown();
            engine.shutdown();
            if let Some(v) = vmic.take() {
                v.stop();
            }
        })
        .map_err(|e| NextVCError::Audio(format!("Failed to spawn coordinator thread: {e}")))?;

    let gui_res = run_native(ui_bridge, LaunchOptions::default());
    stop_coord.store(true, Ordering::Relaxed);
    let _ = coord_handle.join();

    gui_res.map_err(|e| NextVCError::Audio(format!("Desktop UI error: {e}")))
}

#[allow(clippy::too_many_arguments)]
fn handle_ui_command(
    cmd: UiCommand,
    config: &mut AppConfig,
    store: &mut ModelStore,
    shared_base: &Arc<CpuSharedBaseWeights>,
    engine: &AudioEngine,
    vmic: &mut Option<VirtualMicManager>,
    tray: &mut SystemTray,
    ui_handle: &UiHandle,
) -> bool {
    let push_toast = |level: ToastLevel, title: &str, msg: String| {
        ui_handle.push_notification(level, title, msg);
    };

    match cmd {
        UiCommand::ToggleConversion(enabled) => {
            config.audio.conversion_enabled = enabled;
            let _ = engine.set_conversion_enabled(enabled);
            tray.set_conversion_enabled(enabled);
            let _ = config.save_default();
            ui_handle.update_snapshot(|s| s.config = config.clone());
        }
        UiCommand::SelectVoice(id) => {
            if let Some(stored) = store.find(&id).cloned() {
                config.selected_voice = Some(id.clone());
                let params = effective_conversion_params(config);
                let _ = engine.update_conversion_params(params);
                tray.set_active_voice_name(Some(stored.metadata.name.clone()));
                let loader = make_converter_loader(
                    stored.clone(),
                    Arc::clone(shared_base),
                    config.backend,
                    config.cpu.clone(),
                );
                if let Err(e) = engine.switch_model(stored.metadata.name.clone(), loader) {
                    push_toast(ToastLevel::Error, "Voice Switch Failed", e.to_string());
                }
                let _ = config.save_default();
                ui_handle.update_snapshot(|s| s.config = config.clone());
            } else {
                push_toast(
                    ToastLevel::Error,
                    "Voice Not Found",
                    format!("Unknown voice '{id}'"),
                );
            }
        }
        UiCommand::ImportModel { path } => match store.import_path(&path) {
            Ok(imported) => {
                let name = imported.metadata.name.clone();
                ui_handle.update_snapshot(|s| {
                    s.voices = store.models().iter().map(|m| m.metadata.clone()).collect();
                    s.format_info = build_format_info(store);
                });
                push_toast(
                    ToastLevel::Success,
                    "Model Imported",
                    format!("Imported Beatrice v2 model '{name}'"),
                );
            }
            Err(e) => {
                push_toast(ToastLevel::Error, "Import Failed", e.to_string());
            }
        },
        UiCommand::RemoveModel(id) => match store.remove_model(&id) {
            Ok(()) => {
                if config.selected_voice.as_ref() == Some(&id) {
                    config.selected_voice = store.models().first().map(|m| m.metadata.id.clone());
                }
                let _ = config.save_default();
                ui_handle.update_snapshot(|s| {
                    s.config = config.clone();
                    s.voices = store.models().iter().map(|m| m.metadata.clone()).collect();
                    s.format_info = build_format_info(store);
                });
                push_toast(
                    ToastLevel::Info,
                    "Model Removed",
                    format!("Removed model '{id}'"),
                );
            }
            Err(e) => {
                push_toast(ToastLevel::Error, "Remove Failed", e.to_string());
            }
        },
        UiCommand::RenameModel { id, new_name } => {
            let entry = config
                .voice_settings
                .entry(id)
                .or_insert_with(VoiceSettings::default);
            entry.custom_name = new_name.filter(|n| !n.trim().is_empty());
            let _ = config.save_default();
            ui_handle.update_snapshot(|s| s.config = config.clone());
        }
        UiCommand::ToggleFavorite(id) => {
            let entry = config
                .voice_settings
                .entry(id)
                .or_insert_with(VoiceSettings::default);
            entry.favorite = !entry.favorite;
            let _ = config.save_default();
            ui_handle.update_snapshot(|s| s.config = config.clone());
        }
        UiCommand::UpdateVoiceSettings { id, settings } => {
            config.voice_settings.insert(id.clone(), settings);
            if config.selected_voice.as_ref() == Some(&id) {
                let _ = engine.update_conversion_params(effective_conversion_params(config));
            }
            let _ = config.save_default();
            ui_handle.update_snapshot(|s| s.config = config.clone());
        }
        UiCommand::UpdateAudioConfig(audio_cfg) => {
            config.audio = audio_cfg.clone();
            let _ = engine.update_audio_config(audio_cfg);
            tray.set_conversion_enabled(config.audio.conversion_enabled);
            let _ = config.save_default();
            ui_handle.update_snapshot(|s| s.config = config.clone());
        }
        UiCommand::RefreshAudioDevices => {
            let (raw_in, raw_out, _backend_type) = list_audio_devices();
            let (inputs, outputs) = map_audio_devices(&raw_in, &raw_out);
            let gpus = enumerate_gpus();
            ui_handle.update_snapshot(|s| {
                s.input_devices = inputs;
                s.monitor_devices = outputs;
                s.gpus = gpus;
            });
        }
        UiCommand::SelectBackend(backend) => {
            config.backend = backend;
            let _ = config.save_default();
            ui_handle.update_snapshot(|s| s.config = config.clone());
            if let Some(id) = config.selected_voice.as_ref() {
                if let Some(stored) = store.find(id).cloned() {
                    let loader = make_converter_loader(
                        stored.clone(),
                        Arc::clone(shared_base),
                        config.backend,
                        config.cpu.clone(),
                    );
                    let _ = engine.switch_model(stored.metadata.name, loader);
                }
            }
        }
        UiCommand::UpdateCpuConfig(cpu_cfg) => {
            config.cpu = cpu_cfg;
            let _ = config.save_default();
            ui_handle.update_snapshot(|s| s.config = config.clone());
            if let Some(id) = config.selected_voice.as_ref() {
                if let Some(stored) = store.find(id).cloned() {
                    let loader = make_converter_loader(
                        stored.clone(),
                        Arc::clone(shared_base),
                        config.backend,
                        config.cpu.clone(),
                    );
                    let _ = engine.switch_model(stored.metadata.name, loader);
                }
            }
        }
        UiCommand::SetPreset(preset) => {
            config.audio.buffer_preset = preset;
            let _ = engine.update_audio_config(config.audio.clone());
            let _ = config.save_default();
            ui_handle.update_snapshot(|s| s.config = config.clone());
        }
        UiCommand::SetTheme(theme) => {
            config.preferences.theme = theme;
            let _ = config.save_default();
            ui_handle.update_snapshot(|s| s.config = config.clone());
        }
        UiCommand::UpdatePreferences(prefs) => {
            let enabled = prefs.system_tray_enabled;
            let active = tray.set_enabled(enabled);
            let tray_avail = if enabled {
                active
            } else {
                tray.is_host_available()
            };
            config.preferences = prefs;
            let _ = config.save_default();
            ui_handle.update_snapshot(|s| {
                s.config = config.clone();
                s.tray_available = tray_avail;
            });
        }
        UiCommand::SaveConfig => match config.save_default() {
            Ok(()) => push_toast(
                ToastLevel::Success,
                "Saved",
                "Configuration saved to disk.".into(),
            ),
            Err(e) => push_toast(ToastLevel::Error, "Save Failed", e.to_string()),
        },
        UiCommand::ResetConfig => {
            *config = AppConfig::default();
            config.selected_voice = store.models().first().map(|m| m.metadata.id.clone());
            let active = tray.set_enabled(config.preferences.system_tray_enabled);
            let tray_avail = if config.preferences.system_tray_enabled {
                active
            } else {
                tray.is_host_available()
            };
            let _ = engine.update_audio_config(config.audio.clone());
            let _ = engine.update_conversion_params(effective_conversion_params(config));
            let _ = config.save_default();
            ui_handle.update_snapshot(|s| {
                s.config = config.clone();
                s.tray_available = tray_avail;
            });
            push_toast(
                ToastLevel::Info,
                "Reset",
                "Configuration reset to defaults.".into(),
            );
        }
        UiCommand::ReconnectVirtualMic => {
            if let Some(ref mut v) = vmic {
                if let Err(e) = v.reconnect() {
                    push_toast(ToastLevel::Error, "Virtual Mic Error", e.to_string());
                    return false;
                }
            }
            engine.reconnect_streams();
            push_toast(
                ToastLevel::Success,
                "Virtual Microphone",
                "Reconnected NextVC Virtual Microphone.".into(),
            );
        }
        UiCommand::ShowWindow => {
            ui_handle.request_show_window();
        }
        UiCommand::QuitApp => {
            ui_handle.request_quit();
            return true;
        }
    }
    false
}
