use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, unbounded, Receiver, Sender};
use nextvc_core::{
    AudioConfig, ConversionParams, EngineStatus, NextVCError, RealtimeMetrics, Result,
    StreamingVoiceConverter,
};

use crate::backend::cpal_backend::CpalAudioStreams;
use crate::backend::pulse::PulseAudioStreams;
use crate::backend::{
    list_audio_devices, AudioBackendType, AudioDeviceInfo, StreamDiagnostics, StreamHealthFlags,
};
use crate::dsp::{AtomicLevelMeter, MixMode, ModelSwitchPhase};
use crate::pipeline::{
    preset_buffer_targets_ms, AudioPipeline, INTERNAL_BLOCK_SAMPLES, INTERNAL_SAMPLE_RATE,
};

/// Default PipeWire/PulseAudio virtual microphone sink name created by `nextvc-linux`.
pub const DEFAULT_VIRTUAL_MIC_SINK: &str = "NextVCVirtualSink";

/// Default user-facing virtual microphone display name exposed by `nextvc-linux`.
pub const DEFAULT_VIRTUAL_MIC_DISPLAY_NAME: &str = "NextVC Virtual Microphone";

/// Closure executed on the dedicated background loader thread to construct a new converter.
pub type ModelLoaderFn =
    Box<dyn FnOnce() -> Result<Box<dyn StreamingVoiceConverter>> + Send + 'static>;

/// Configuration options for starting `AudioEngine`.
#[derive(Debug, Clone)]
pub struct AudioEngineOptions {
    pub audio_config: AudioConfig,
    pub conversion_params: ConversionParams,
    /// Target sink name created by `nextvc-linux` (e.g., `"NextVCVirtualSink"`).
    pub virtual_mic_sink: Option<String>,
    /// Display name reported in `RealtimeMetrics::virtual_mic_name`.
    pub virtual_mic_display_name: String,
    /// When false, starts only the processing & loader threads without opening OS audio hardware
    /// (useful for deterministic headless testing).
    pub start_audio_io: bool,
}

impl Default for AudioEngineOptions {
    fn default() -> Self {
        Self {
            audio_config: AudioConfig::default(),
            conversion_params: ConversionParams::default(),
            virtual_mic_sink: Some(DEFAULT_VIRTUAL_MIC_SINK.to_string()),
            virtual_mic_display_name: DEFAULT_VIRTUAL_MIC_DISPLAY_NAME.to_string(),
            start_audio_io: true,
        }
    }
}

/// Lock-free shared telemetry written by the audio processing thread and polled by the UI.
struct SharedTelemetry {
    input_meter: AtomicLevelMeter,
    output_meter: AtomicLevelMeter,
    gate_open: AtomicBool,
    latency_ms_bits: AtomicU32,
    inference_ms_bits: AtomicU32,
    hop_budget_ms_bits: AtomicU32,
    health: Arc<StreamHealthFlags>,
    status: RwLock<EngineStatus>,
    active_backend: RwLock<String>,
    virtual_mic_name: RwLock<String>,
    io_backend: RwLock<Option<AudioBackendType>>,
    switch_generation: AtomicU64,
}

impl SharedTelemetry {
    fn new(virtual_mic_display_name: String) -> Arc<Self> {
        Arc::new(Self {
            input_meter: AtomicLevelMeter::new(),
            output_meter: AtomicLevelMeter::new(),
            gate_open: AtomicBool::new(false),
            latency_ms_bits: AtomicU32::new(0.0_f32.to_bits()),
            inference_ms_bits: AtomicU32::new(0.0_f32.to_bits()),
            hop_budget_ms_bits: AtomicU32::new(10.0_f32.to_bits()),
            health: StreamHealthFlags::new(),
            status: RwLock::new(EngineStatus::Ready),
            active_backend: RwLock::new("None".to_string()),
            virtual_mic_name: RwLock::new(virtual_mic_display_name),
            io_backend: RwLock::new(None),
            switch_generation: AtomicU64::new(0),
        })
    }

    fn set_status_nonblocking(&self, new_status: EngineStatus) {
        if let Ok(mut guard) = self.status.try_write() {
            *guard = new_status;
        }
    }

    fn set_status_blocking(&self, new_status: EngineStatus) {
        if let Ok(mut guard) = self.status.write() {
            *guard = new_status;
        }
    }

    fn set_active_backend(&self, name: &str) {
        if let Ok(mut guard) = self.active_backend.try_write() {
            guard.clear();
            guard.push_str(name);
        }
    }

    fn snapshot_metrics(&self) -> RealtimeMetrics {
        let in_lvl = self.input_meter.load();
        let out_lvl = self.output_meter.load();
        RealtimeMetrics {
            input_peak_db: in_lvl.peak_db,
            input_rms_db: in_lvl.rms_db,
            output_peak_db: out_lvl.peak_db,
            output_rms_db: out_lvl.rms_db,
            gate_open: self.gate_open.load(Ordering::Relaxed),
            latency_ms: f32::from_bits(self.latency_ms_bits.load(Ordering::Relaxed)),
            inference_ms: f32::from_bits(self.inference_ms_bits.load(Ordering::Relaxed)),
            hop_budget_ms: f32::from_bits(self.hop_budget_ms_bits.load(Ordering::Relaxed)),
            xruns: self.health.total_xruns(),
            ram_rss_mb: 0.0,
            cpu_usage_pct: 0.0,
            active_backend: self
                .active_backend
                .read()
                .map(|g| g.clone())
                .unwrap_or_else(|_| "None".to_string()),
            virtual_mic_active: self.health.virtual_mic_alive.load(Ordering::Acquire),
            virtual_mic_name: self
                .virtual_mic_name
                .read()
                .map(|g| g.clone())
                .unwrap_or_default(),
        }
    }
}

/// Messages sent to the real-time processing thread.
enum ProcCommand {
    UpdateAudioConfig(AudioConfig),
    UpdateConversionParams(ConversionParams),
    BeginModelSwitch {
        generation: u64,
        target_name: String,
        loader: ModelLoaderFn,
    },
    BeginModelUnload {
        generation: u64,
    },
    SwapStreams(StreamEndpoints),
    Shutdown,
}

/// Ring buffer endpoints handed from the I/O controller thread to the processing thread.
struct StreamEndpoints {
    capture_cons: rtrb::Consumer<f32>,
    virtual_mic_prod: rtrb::Producer<f32>,
    monitor_prod: Option<rtrb::Producer<f32>>,
    input_sample_rate: u32,
    output_sample_rate: u32,
    io_buffer_latency_ms: f32,
}

/// Job sent from the processing thread to the background model loader thread
/// AFTER fade-out reaches silence.
struct LoaderJob {
    generation: u64,
    target_name: String,
    /// Previous model dropped FIRST on the loader thread so two models never bloat RAM.
    old_model: Option<Box<dyn StreamingVoiceConverter>>,
    /// Optional loader closure (`None` means unload-only, e.g. idle unload).
    loader: Option<ModelLoaderFn>,
}

/// Result returned from the background model loader thread back to the processing thread.
struct LoaderResult {
    generation: u64,
    target_name: String,
    outcome: Option<Result<Box<dyn StreamingVoiceConverter>>>,
}

/// Commands sent to the I/O controller & device reconnection watchdog thread.
enum IoCommand {
    Reconfigure {
        audio_config: AudioConfig,
        virtual_mic_sink: Option<String>,
    },
    ForceReconnect,
    Shutdown,
}

enum ActiveBackendStreams {
    Pulse(#[allow(dead_code)] PulseAudioStreams),
    Cpal(#[allow(dead_code)] CpalAudioStreams),
}

/// Real-time lock-free audio processing & model switching engine for NextVC.
///
/// Owns three isolated background threads:
/// 1. `nextvc-audio-proc`: Dedicated real-time DSP + neural inference loop consuming
///    lock-free `rtrb` capture audio and producing to Virtual Mic & Monitor `rtrb` streams.
/// 2. `nextvc-model-loader`: Background thread performing Section 10 safe model switches
///    (dropping the previous model BEFORE loading the replacement, never blocking audio or UI).
/// 3. `nextvc-audio-io`: Manages PipeWire/PulseAudio (or ALSA `cpal` fallback) streams and
///    automatically detects and reconnects disconnected audio devices or virtual mic sinks.
pub struct AudioEngine {
    proc_tx: Sender<ProcCommand>,
    io_tx: Option<Sender<IoCommand>>,
    telemetry: Arc<SharedTelemetry>,
    current_config: RwLock<AudioConfig>,
    current_sink: RwLock<Option<String>>,
    proc_thread: Option<JoinHandle<()>>,
    loader_thread: Option<JoinHandle<()>>,
    io_thread: Option<JoinHandle<()>>,
}

impl AudioEngine {
    /// Starts the real-time audio engine.
    pub fn start(options: AudioEngineOptions) -> Result<Self> {
        let telemetry = SharedTelemetry::new(options.virtual_mic_display_name.clone());
        let (proc_tx, proc_rx) = unbounded::<ProcCommand>();
        let (loader_job_tx, loader_job_rx) = unbounded::<LoaderJob>();
        let (loader_res_tx, loader_res_rx) = unbounded::<LoaderResult>();

        // 1. Background Model Loader Thread
        //    Drops previous model FIRST before calling new loader -> bounded RAM!
        let loader_thread = thread::Builder::new()
            .name("nextvc-model-loader".into())
            .spawn(move || {
                while let Ok(job) = loader_job_rx.recv() {
                    // Step 3 (Section 10): Unload previous model completely BEFORE allocating new model
                    drop(job.old_model);

                    let outcome = job.loader.map(|loader_fn| loader_fn());
                    let _ = loader_res_tx.send(LoaderResult {
                        generation: job.generation,
                        target_name: job.target_name,
                        outcome,
                    });
                }
            })
            .map_err(|e| NextVCError::Audio(format!("Failed to spawn model loader thread: {e}")))?;

        // 2. Real-time Audio / Inference Processing Thread
        let proc_config = options.audio_config.clone();
        let proc_params = options.conversion_params.clone();
        let proc_telemetry = Arc::clone(&telemetry);
        let proc_thread = thread::Builder::new()
            .name("nextvc-audio-proc".into())
            .spawn(move || {
                run_processing_thread(
                    proc_config,
                    proc_params,
                    proc_rx,
                    loader_job_tx,
                    loader_res_rx,
                    proc_telemetry,
                );
            })
            .map_err(|e| NextVCError::Audio(format!("Failed to spawn audio proc thread: {e}")))?;

        // 3. Audio I/O & Device Disconnect Reconnection Thread
        let (io_tx, io_thread) = if options.start_audio_io {
            let (tx, rx) = bounded::<IoCommand>(32);
            let io_proc_tx = proc_tx.clone();
            let io_cfg = options.audio_config.clone();
            let io_sink = options.virtual_mic_sink.clone();
            let io_tel = Arc::clone(&telemetry);
            let handle = thread::Builder::new()
                .name("nextvc-audio-io".into())
                .spawn(move || {
                    run_io_watchdog_thread(io_cfg, io_sink, rx, io_proc_tx, io_tel);
                })
                .map_err(|e| NextVCError::Audio(format!("Failed to spawn audio IO thread: {e}")))?;
            (Some(tx), Some(handle))
        } else {
            (None, None)
        };

        Ok(Self {
            proc_tx,
            io_tx,
            telemetry,
            current_config: RwLock::new(options.audio_config),
            current_sink: RwLock::new(options.virtual_mic_sink),
            proc_thread: Some(proc_thread),
            loader_thread: Some(loader_thread),
            io_thread,
        })
    }

    /// Lists available audio input microphones and output devices (filtering out monitor
    /// sources and NextVC's own virtual mic nodes).
    pub fn list_devices() -> (Vec<AudioDeviceInfo>, Vec<AudioDeviceInfo>, AudioBackendType) {
        list_audio_devices()
    }

    /// Returns a lock-free telemetry snapshot (`RealtimeMetrics`) safe to call at 60+ fps from UI.
    pub fn metrics(&self) -> RealtimeMetrics {
        self.telemetry.snapshot_metrics()
    }

    /// Returns detailed lock-free stream diagnostics (per-stream xruns, burst sizes, ring-buffer watermarks).
    pub fn diagnostics(&self) -> StreamDiagnostics {
        self.telemetry.health.snapshot()
    }

    /// Returns the current high-level `EngineStatus`.
    pub fn status(&self) -> EngineStatus {
        self.telemetry
            .status
            .read()
            .map(|g| g.clone())
            .unwrap_or(EngineStatus::Ready)
    }

    /// Returns which OS audio backend (`PulseAudio` or `CpalAlsa`) is currently running.
    pub fn active_io_backend(&self) -> Option<AudioBackendType> {
        self.telemetry.io_backend.read().ok().and_then(|g| *g)
    }

    /// Updates `AudioConfig`.
    ///
    /// Pure DSP toggles (gain, noise gate, RNNoise, limiter, bypass <-> conversion) apply
    /// smoothly with zero stream interruption; device/monitor/preset changes reconfigure OS
    /// streams cleanly in the background while keeping the loaded voice model intact.
    pub fn update_audio_config(&self, new_config: AudioConfig) -> Result<()> {
        let needs_io_restart = {
            let mut guard = self
                .current_config
                .write()
                .map_err(|_| NextVCError::Audio("Config lock poisoned".into()))?;
            let restart = guard.input_device != new_config.input_device
                || guard.monitor_device != new_config.monitor_device
                || guard.monitor_enabled != new_config.monitor_enabled
                || guard.buffer_preset != new_config.buffer_preset;
            *guard = new_config.clone();
            restart
        };

        self.proc_tx
            .send(ProcCommand::UpdateAudioConfig(new_config.clone()))
            .map_err(|_| NextVCError::Audio("Processing thread stopped".into()))?;

        if needs_io_restart {
            if let Some(io_tx) = &self.io_tx {
                let sink = self.current_sink.read().ok().and_then(|g| g.clone());
                let _ = io_tx.send(IoCommand::Reconfigure {
                    audio_config: new_config,
                    virtual_mic_sink: sink,
                });
            }
        }
        Ok(())
    }

    /// Updates live voice conversion parameters (`pitch_semitones`, `formant_shift`, etc.).
    pub fn update_conversion_params(&self, params: ConversionParams) -> Result<()> {
        self.proc_tx
            .send(ProcCommand::UpdateConversionParams(params))
            .map_err(|_| NextVCError::Audio("Processing thread stopped".into()))
    }

    /// Convenience helper to toggle Voice Conversion <-> Bypass with smooth 16 ms crossfade.
    pub fn set_conversion_enabled(&self, enabled: bool) -> Result<()> {
        let mut cfg = self
            .current_config
            .read()
            .map_err(|_| NextVCError::Audio("Config lock poisoned".into()))?
            .clone();
        cfg.conversion_enabled = enabled;
        self.update_audio_config(cfg)
    }

    /// Updates the target Virtual Microphone sink name (e.g. after `VirtualMicManager::reconnect`)
    /// and reconnects the virtual mic output stream.
    pub fn set_virtual_mic_sink(
        &self,
        sink_name: Option<String>,
        display_name: Option<String>,
    ) -> Result<()> {
        if let Some(name) = display_name {
            if let Ok(mut g) = self.telemetry.virtual_mic_name.write() {
                *g = name;
            }
        }
        if let Ok(mut g) = self.current_sink.write() {
            *g = sink_name.clone();
        }
        if let Some(io_tx) = &self.io_tx {
            let cfg = self
                .current_config
                .read()
                .map_err(|_| NextVCError::Audio("Config lock poisoned".into()))?
                .clone();
            let _ = io_tx.send(IoCommand::Reconfigure {
                audio_config: cfg,
                virtual_mic_sink: sink_name,
            });
        }
        Ok(())
    }

    /// Forces immediate reconnection of OS audio streams (e.g. from `UiCommand::ReconnectVirtualMic`).
    pub fn reconnect_streams(&self) {
        if let Some(io_tx) = &self.io_tx {
            let _ = io_tx.send(IoCommand::ForceReconnect);
        }
    }

    /// Initiates a safe asynchronous model switch implementing the Section 10 sequence:
    /// 1. Smoothly fade out current converted output (~10 ms) and pause inference.
    /// 2. Keep Virtual Microphone stream continuously alive outputting clean silence
    ///    (**never leaking raw mic audio**).
    /// 3. Drop/unload the previous model completely BEFORE invoking `loader` so two models
    ///    never coexist in RAM.
    /// 4. Initialize the new model on `nextvc-model-loader` (never blocking audio or UI).
    /// 5. Smoothly fade in converted audio (~15 ms) on success, or stay safely muted with
    ///    `EngineStatus::Error` on failure.
    pub fn switch_model(
        &self,
        target_name: impl Into<String>,
        loader: ModelLoaderFn,
    ) -> Result<u64> {
        let generation = self
            .telemetry
            .switch_generation
            .fetch_add(1, Ordering::AcqRel)
            + 1;
        let target_name = target_name.into();
        self.telemetry
            .set_status_blocking(EngineStatus::SwitchingModel {
                target: target_name.clone(),
            });
        self.proc_tx
            .send(ProcCommand::BeginModelSwitch {
                generation,
                target_name,
                loader,
            })
            .map_err(|_| NextVCError::Audio("Processing thread stopped".into()))?;
        Ok(generation)
    }

    /// Safely fades out and unloads the currently loaded model to free RAM (e.g. idle unload).
    pub fn unload_model(&self) -> Result<()> {
        let generation = self
            .telemetry
            .switch_generation
            .fetch_add(1, Ordering::AcqRel)
            + 1;
        self.proc_tx
            .send(ProcCommand::BeginModelUnload { generation })
            .map_err(|_| NextVCError::Audio("Processing thread stopped".into()))
    }

    /// Shuts down all background threads and audio streams cleanly.
    pub fn shutdown(&mut self) {
        if let Some(io_tx) = self.io_tx.take() {
            let _ = io_tx.send(IoCommand::Shutdown);
        }
        if let Some(h) = self.io_thread.take() {
            let _ = h.join();
        }
        let _ = self.proc_tx.send(ProcCommand::Shutdown);
        if let Some(h) = self.proc_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.loader_thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for AudioEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Pending model switch request held by the processing thread during the 10 ms fade-out window.
struct PendingSwitch {
    generation: u64,
    target_name: String,
    loader: Option<ModelLoaderFn>,
    started_at: Instant,
}

/// Dedicated real-time DSP + voice conversion processing thread.
fn run_processing_thread(
    initial_config: AudioConfig,
    initial_params: ConversionParams,
    cmd_rx: Receiver<ProcCommand>,
    loader_job_tx: Sender<LoaderJob>,
    loader_res_rx: Receiver<LoaderResult>,
    telemetry: Arc<SharedTelemetry>,
) {
    // Best-effort elevated scheduling priority so GUI/browser load never causes audio choppiness.
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::setpriority(libc::PRIO_PROCESS, 0, -10);
    }

    let mut pipeline = match AudioPipeline::new(
        INTERNAL_SAMPLE_RATE,
        INTERNAL_SAMPLE_RATE,
        initial_config.clone(),
        initial_params.clone(),
    ) {
        Ok(p) => p,
        Err(e) => {
            telemetry.set_status_blocking(EngineStatus::Error {
                message: e.to_string(),
            });
            return;
        }
    };

    let mut endpoints: Option<StreamEndpoints> = None;
    let mut pending_switch: Option<PendingSwitch> = None;
    let mut latest_generation: u64 = 0;
    let mut current_params = initial_params;

    // Pre-allocated hot-path I/O scratch buffers (zero heap allocations in the loop!)
    let mut cap_buf = Vec::with_capacity(INTERNAL_BLOCK_SAMPLES * 4);
    let mut out_buf = Vec::with_capacity(INTERNAL_BLOCK_SAMPLES * 4);
    let mut drift_scratch = Vec::with_capacity(INTERNAL_BLOCK_SAMPLES * 4 + 16);
    let mut current_in_sr = INTERNAL_SAMPLE_RATE;
    let mut current_out_sr = INTERNAL_SAMPLE_RATE;
    let mut io_buffer_latency_ms = 30.0_f32;
    let mut monitor_enabled = initial_config.monitor_enabled;

    let mut last_silent_tick = Instant::now();

    loop {
        // 1. Drain control commands without blocking
        let mut should_exit = false;
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                ProcCommand::Shutdown => {
                    should_exit = true;
                    break;
                }
                ProcCommand::UpdateAudioConfig(cfg) => {
                    monitor_enabled = cfg.monitor_enabled;
                    let conversion_on = cfg.conversion_enabled;
                    let _ = pipeline.update_audio_config(cfg);
                    // Update visible status when not actively switching/loading
                    if pending_switch.is_none()
                        && matches!(
                            pipeline.crossfade().switch_phase(),
                            ModelSwitchPhase::Normal
                        )
                    {
                        let status = if !conversion_on {
                            EngineStatus::Bypassed
                        } else if pipeline.has_converter() {
                            EngineStatus::Converting
                        } else {
                            EngineStatus::Ready
                        };
                        telemetry.set_status_nonblocking(status);
                    }
                }
                ProcCommand::UpdateConversionParams(params) => {
                    current_params = params.clone();
                    pipeline.update_conversion_params(params);
                }
                ProcCommand::BeginModelSwitch {
                    generation,
                    target_name,
                    loader,
                } => {
                    latest_generation = generation;
                    telemetry.set_status_nonblocking(EngineStatus::SwitchingModel {
                        target: target_name.clone(),
                    });
                    pending_switch = Some(PendingSwitch {
                        generation,
                        target_name,
                        loader: Some(loader),
                        started_at: Instant::now(),
                    });
                    // Step 1 (Section 10): If no model is currently loaded (e.g. startup or
                    // recovering from error/unload), skip fade-out immediately so a suspended
                    // microphone never blocks initial model loading. Otherwise fade out 10 ms.
                    if !pipeline.has_converter() {
                        pipeline.crossfade_mut().begin_immediate_switch();
                    } else {
                        pipeline.crossfade_mut().begin_model_switch();
                    }
                }
                ProcCommand::BeginModelUnload { generation } => {
                    latest_generation = generation;
                    pending_switch = Some(PendingSwitch {
                        generation,
                        target_name: String::new(),
                        loader: None,
                        started_at: Instant::now(),
                    });
                    if !pipeline.has_converter() {
                        pipeline.crossfade_mut().begin_immediate_switch();
                    } else {
                        pipeline.crossfade_mut().begin_model_switch();
                    }
                }
                ProcCommand::SwapStreams(mut new_ep) => {
                    io_buffer_latency_ms = new_ep.io_buffer_latency_ms;
                    let sr_changed = new_ep.input_sample_rate != current_in_sr
                        || new_ep.output_sample_rate != current_out_sr;
                    current_in_sr = new_ep.input_sample_rate;
                    current_out_sr = new_ep.output_sample_rate;
                    // Discard stale startup capture backlog (> 20 ms) accumulated while
                    // sequential PulseAudio streams finished connecting so we never dump
                    // a 100 ms burst into virtual_mic / monitor ring buffers.
                    let max_initial_cap = ((current_in_sr as usize) * 20) / 1000;
                    let cap_avail = new_ep.capture_cons.slots();
                    if cap_avail > max_initial_cap {
                        if let Ok(stale) = new_ep.capture_cons.read_chunk(cap_avail - max_initial_cap) {
                            stale.commit_all();
                        }
                    }
                    if sr_changed {
                        let old_conv = pipeline.take_converter();
                        let cfg = pipeline.audio_config().clone();
                        if let Ok(mut rebuilt) = AudioPipeline::new(
                            current_in_sr,
                            current_out_sr,
                            cfg,
                            current_params.clone(),
                        ) {
                            if let Some(c) = old_conv {
                                let _ = rebuilt.install_converter(c);
                            }
                            pipeline = rebuilt;
                        }
                    }
                    endpoints = Some(new_ep);
                }
            }
        }
        if should_exit {
            // Hand converter to loader thread for clean drop if needed
            let _ = pipeline.take_converter();
            break;
        }

        // 2. Check if fade-out has completed (or stalled >25 ms due to paused/suspended mic)
        //    -> drop old model & start background load!
        if let Some(req) = pending_switch.as_ref() {
            if pipeline.crossfade().switch_phase() == ModelSwitchPhase::FadingOut
                && req.started_at.elapsed() >= Duration::from_millis(25)
            {
                pipeline.crossfade_mut().begin_immediate_switch();
            }
        }
        if pipeline.crossfade().ready_to_unload_old_model() {
            if let Some(req) = pending_switch.take() {
                let old_model = pipeline.take_converter();
                pipeline.crossfade_mut().mark_loading();
                if req.loader.is_some() {
                    telemetry.set_status_nonblocking(EngineStatus::LoadingModel {
                        name: req.target_name.clone(),
                    });
                }
                let _ = loader_job_tx.send(LoaderJob {
                    generation: req.generation,
                    target_name: req.target_name,
                    old_model,
                    loader: req.loader,
                });
            }
        }

        // 3. Check for completed background model loads
        while let Ok(res) = loader_res_rx.try_recv() {
            // If a newer switch was already queued while this load ran, discard stale model
            if res.generation < latest_generation {
                drop(res.outcome);
                continue;
            }
            match res.outcome {
                None => {
                    // Explicit unload completed
                    telemetry.set_active_backend("None");
                    pipeline.crossfade_mut().finish_model_switch_err();
                    let status = if pipeline.audio_config().conversion_enabled {
                        EngineStatus::Ready
                    } else {
                        EngineStatus::Bypassed
                    };
                    telemetry.set_status_nonblocking(status);
                }
                Some(Ok(converter)) => {
                    let backend_name = converter.active_backend_name().to_string();
                    match pipeline.install_converter(converter) {
                        Ok(()) => {
                            telemetry.set_active_backend(&backend_name);
                            // Step 5 (Section 10): Smoothly fade in converted audio (~15 ms)
                            pipeline.crossfade_mut().finish_model_switch_ok();
                            let status = if pipeline.crossfade().target_mode() == MixMode::Bypass {
                                EngineStatus::Bypassed
                            } else {
                                EngineStatus::Converting
                            };
                            telemetry.set_status_nonblocking(status);
                        }
                        Err(e) => {
                            telemetry.set_active_backend("None");
                            pipeline.crossfade_mut().finish_model_switch_err();
                            telemetry.set_status_nonblocking(EngineStatus::Error {
                                message: format!("Failed to initialize {}: {e}", res.target_name),
                            });
                        }
                    }
                }
                Some(Err(e)) => {
                    // Failure safety: stay muted (NEVER leak raw mic!) and surface EngineStatus::Error
                    telemetry.set_active_backend("None");
                    pipeline.crossfade_mut().finish_model_switch_err();
                    telemetry.set_status_nonblocking(EngineStatus::Error {
                        message: format!("Failed to load {}: {e}", res.target_name),
                    });
                }
            }
        }

        // 4. Read available capture samples and run DSP + inference pipeline
        let mut processed_any = false;
        if let Some(ep) = &mut endpoints {
            let avail = ep.capture_cons.slots();
            // Process whenever at least one 10 ms block is ready, draining the full quantum burst
            let block_in = ((current_in_sr as usize) / 100).max(64);
            if avail >= block_in {
                let to_read = avail.min(cap_buf.capacity());
                cap_buf.clear();
                if let Ok(chunk) = ep.capture_cons.read_chunk(to_read) {
                    let (a, b) = chunk.as_slices();
                    cap_buf.extend_from_slice(a);
                    cap_buf.extend_from_slice(b);
                    chunk.commit_all();
                }

                if !cap_buf.is_empty() {
                    out_buf.clear();
                    match pipeline.process_chunk(&cap_buf, &mut out_buf) {
                        Ok(m) => {
                            processed_any = true;
                            telemetry
                                .input_meter
                                .store(m.input_levels.peak_db, m.input_levels.rms_db);
                            telemetry
                                .output_meter
                                .store(m.output_levels.peak_db, m.output_levels.rms_db);
                            telemetry.gate_open.store(m.gate_open, Ordering::Relaxed);
                            let total_latency = m.algorithmic_latency_ms + io_buffer_latency_ms;
                            telemetry
                                .latency_ms_bits
                                .store(total_latency.to_bits(), Ordering::Relaxed);
                            telemetry
                                .inference_ms_bits
                                .store(m.inference_ms.to_bits(), Ordering::Relaxed);
                            telemetry
                                .hop_budget_ms_bits
                                .store(m.hop_budget_ms.to_bits(), Ordering::Relaxed);

                            // Push to Virtual Microphone output ring buffer with smooth clock-drift servoing
                            push_with_watermark_servo(
                                &mut ep.virtual_mic_prod,
                                &out_buf,
                                &mut drift_scratch,
                                current_out_sr,
                            );

                            // Push to optional Monitoring ring buffer with independent clock-drift servoing
                            if monitor_enabled {
                                if let Some(mon_prod) = &mut ep.monitor_prod {
                                    push_with_watermark_servo(
                                        mon_prod,
                                        &out_buf,
                                        &mut drift_scratch,
                                        current_out_sr,
                                    );
                                }
                            }
                        }
                        Err(e) => {
                            telemetry.set_status_nonblocking(EngineStatus::Error {
                                message: format!("Processing error: {e}"),
                            });
                        }
                    }
                }
            }
        } else if pending_switch.is_some()
            && pipeline.crossfade().switch_phase() == ModelSwitchPhase::FadingOut
        {
            // Headless / no-hardware-IO mode: still advance fade-out deterministically so
            // model switches complete promptly even without live capture hardware!
            if last_silent_tick.elapsed() >= Duration::from_millis(5) {
                last_silent_tick = Instant::now();
                cap_buf.clear();
                cap_buf.resize(INTERNAL_BLOCK_SAMPLES, 0.0);
                out_buf.clear();
                let _ = pipeline.process_chunk(&cap_buf, &mut out_buf);
                processed_any = true;
            }
        }

        if !processed_any {
            // Brief 1 ms sleep keeps idle CPU near 0% while keeping wakeup latency <= 1 ms
            thread::sleep(Duration::from_millis(1));
        }
    }
}

/// Pre-fills a freshly created playback ring buffer with clean silence to absorb
/// initial server buffer fill and capture/playback callback phase offset.
fn prefill_silence(prod: &mut rtrb::Producer<f32>, count: usize) {
    let n = count.min(prod.slots());
    if n > 0 {
        if let Ok(chunk) = prod.write_chunk_uninit(n) {
            chunk.fill_from_iter(std::iter::repeat(0.0_f32).take(n));
        }
    }
}

/// Smoothly maintains a healthy playback ring-buffer watermark (`18–80 ms`) using
/// inaudible ±1-sample linear-interpolated rate adjustment (`~0.2%`) when approaching
/// underrun or excessive clock-drift buildup.
///
/// Prevents both USB clock-drift micro-underruns and abrupt sample-drop clicks.
/// Zero heap allocations (reuses `scratch`).
#[inline]
fn push_with_watermark_servo(
    prod: &mut rtrb::Producer<f32>,
    samples: &[f32],
    scratch: &mut Vec<f32>,
    sample_rate: u32,
) {
    let n = samples.len();
    if n == 0 {
        return;
    }

    let sr = sample_rate.max(8000) as usize;
    let low_watermark = (sr * 18) / 1000;  // 18 ms -> gently pad +1 sample before underrun
    let high_watermark = (sr * 80) / 1000; // 80 ms -> gently trim -1 sample to bound latency

    let cap = prod.buffer().capacity();
    let free = prod.slots();
    let fill = cap.saturating_sub(free);

    let slice: &[f32] = if fill < low_watermark && n >= 64 && free > n {
        // Gentle +1 sample linear-interpolated stretch (~0.2% tempo pad, zero click!)
        let target_n = n + 1;
        scratch.clear();
        let step = (n - 1) as f32 / (target_n - 1) as f32;
        for i in 0..target_n {
            let pos = i as f32 * step;
            let idx = (pos as usize).min(n - 2);
            let frac = pos - idx as f32;
            scratch.push(samples[idx] * (1.0 - frac) + samples[idx + 1] * frac);
        }
        scratch.as_slice()
    } else if fill > high_watermark && n >= 64 {
        // Gentle -1 sample linear-interpolated trim (~0.2% tempo trim, zero click!)
        let target_n = n - 1;
        scratch.clear();
        let step = (n - 1) as f32 / (target_n - 1) as f32;
        for i in 0..target_n {
            let pos = i as f32 * step;
            let idx = (pos as usize).min(n - 2);
            let frac = pos - idx as f32;
            scratch.push(samples[idx] * (1.0 - frac) + samples[idx + 1] * frac);
        }
        scratch.as_slice()
    } else {
        samples
    };

    if free >= slice.len() {
        if let Ok(chunk) = prod.write_chunk_uninit(slice.len()) {
            chunk.fill_from_iter(slice.iter().copied());
        }
    } else if free > 0 {
        // Extreme fallback if sink is suspended: write tail to prevent stall
        let skip = slice.len() - free;
        if let Ok(chunk) = prod.write_chunk_uninit(free) {
            chunk.fill_from_iter(slice[skip..].iter().copied());
        }
    }
}

/// Background thread managing OS audio streams and automatic device disconnect recovery.
fn run_io_watchdog_thread(
    mut config: AudioConfig,
    mut virtual_mic_sink: Option<String>,
    io_rx: Receiver<IoCommand>,
    proc_tx: Sender<ProcCommand>,
    telemetry: Arc<SharedTelemetry>,
) {
    let mut last_reconnect_attempt = Instant::now() - Duration::from_secs(10);

    // Initial stream open
    let mut active_streams = open_streams_with_fallback(
        &config,
        virtual_mic_sink.as_deref(),
        &proc_tx,
        &telemetry,
    );

    loop {
        match io_rx.recv_timeout(Duration::from_millis(500)) {
            Ok(IoCommand::Shutdown) | Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                drop(active_streams);
                break;
            }
            Ok(IoCommand::Reconfigure {
                audio_config,
                virtual_mic_sink: new_sink,
            }) => {
                config = audio_config;
                virtual_mic_sink = new_sink;
                drop(active_streams.take());
                active_streams = open_streams_with_fallback(
                    &config,
                    virtual_mic_sink.as_deref(),
                    &proc_tx,
                    &telemetry,
                );
                last_reconnect_attempt = Instant::now();
            }
            Ok(IoCommand::ForceReconnect) => {
                drop(active_streams.take());
                active_streams = open_streams_with_fallback(
                    &config,
                    virtual_mic_sink.as_deref(),
                    &proc_tx,
                    &telemetry,
                );
                last_reconnect_attempt = Instant::now();
            }
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                // Watchdog: check if capture, virtual mic, or monitor disconnected
                let capture_ok = telemetry.health.capture_alive.load(Ordering::Acquire);
                let vmic_expected = virtual_mic_sink.is_some();
                let vmic_ok =
                    !vmic_expected || telemetry.health.virtual_mic_alive.load(Ordering::Acquire);
                let mon_ok = !config.monitor_enabled
                    || telemetry.health.monitor_alive.load(Ordering::Acquire);

                let needs_recovery = active_streams.is_none() || !capture_ok || !vmic_ok || !mon_ok;
                if needs_recovery && last_reconnect_attempt.elapsed() >= Duration::from_secs(2) {
                    last_reconnect_attempt = Instant::now();
                    drop(active_streams.take());
                    active_streams = open_streams_with_fallback(
                        &config,
                        virtual_mic_sink.as_deref(),
                        &proc_tx,
                        &telemetry,
                    );
                }
            }
        }
    }
}

/// Opens PipeWire/PulseAudio streams first, falling back to `cpal` ALSA if unavailable.
fn open_streams_with_fallback(
    config: &AudioConfig,
    virtual_mic_sink: Option<&str>,
    proc_tx: &Sender<ProcCommand>,
    telemetry: &Arc<SharedTelemetry>,
) -> Option<ActiveBackendStreams> {
    let (capture_period_ms, playback_target_ms) = preset_buffer_targets_ms(config.buffer_preset);
    // Size ring buffers cleanly (~250 ms capacity -> plenty of wireless HFP jitter margin, tiny RAM)
    let rb_cap = ((INTERNAL_SAMPLE_RATE as usize * 250) / 1000).next_power_of_two();
    // Pre-fill playback ring buffers with `tlength + 40 ms` of silence so initial PipeWire fill
    // and irregular 25-35 ms wireless USB HFP (16 kHz) bursts + 10 ms block framing produce zero underruns.
    let prefill_samples =
        ((INTERNAL_SAMPLE_RATE as usize * (playback_target_ms as usize + 40)) / 1000)
            .min(rb_cap / 2);

    // Try PipeWire / PulseAudio native backend first.
    // If an explicitly saved input/monitor device ID is stale (e.g. unplugged USB mic),
    // retry cleanly with physical default (`None`) on PulseAudio BEFORE ever falling back
    // to ALSA `cpal` (so `NextVCVirtualSink` stays connected!).
    let pulse_attempts: [(Option<&str>, Option<&str>); 2] = [
        (config.input_device.as_deref(), config.monitor_device.as_deref()),
        (None, None),
    ];
    let max_attempts = if config.input_device.is_some() || config.monitor_device.is_some() {
        2
    } else {
        1
    };

    for &(in_dev, mon_dev) in &pulse_attempts[..max_attempts] {
        let (cap_prod, cap_cons) = rtrb::RingBuffer::<f32>::new(rb_cap);
        let (mut vm_prod, vm_cons) = rtrb::RingBuffer::<f32>::new(rb_cap);
        prefill_silence(&mut vm_prod, prefill_samples);
        let (mon_prod, mon_cons) = if config.monitor_enabled {
            let (mut p, c) = rtrb::RingBuffer::<f32>::new(rb_cap);
            prefill_silence(&mut p, prefill_samples);
            (Some(p), Some(c))
        } else {
            (None, None)
        };

        if let Ok(streams) = PulseAudioStreams::start(
            in_dev,
            virtual_mic_sink,
            mon_dev,
            config.monitor_enabled,
            capture_period_ms,
            playback_target_ms,
            cap_prod,
            vm_cons,
            mon_cons,
            Arc::clone(&telemetry.health),
        ) {
            let sr = streams.sample_rate();
            if let Ok(mut g) = telemetry.io_backend.write() {
                *g = Some(AudioBackendType::PulseAudio);
            }
            let _ = proc_tx.send(ProcCommand::SwapStreams(StreamEndpoints {
                capture_cons: cap_cons,
                virtual_mic_prod: vm_prod,
                monitor_prod: mon_prod,
                input_sample_rate: sr,
                output_sample_rate: sr,
                io_buffer_latency_ms: (capture_period_ms + playback_target_ms) as f32,
            }));
            return Some(ActiveBackendStreams::Pulse(streams));
        }
    }

    // Fallback: ALSA via `cpal`
    let (cap_prod, cap_cons) = rtrb::RingBuffer::<f32>::new(rb_cap);
    let (mut vm_prod, vm_cons) = rtrb::RingBuffer::<f32>::new(rb_cap);
    prefill_silence(&mut vm_prod, prefill_samples);
    let (mon_prod, mon_cons) = if config.monitor_enabled {
        let (mut p, c) = rtrb::RingBuffer::<f32>::new(rb_cap);
        prefill_silence(&mut p, prefill_samples);
        (Some(p), Some(c))
    } else {
        (None, None)
    };

    match CpalAudioStreams::start(
        config.input_device.as_deref(),
        virtual_mic_sink,
        config.monitor_device.as_deref(),
        config.monitor_enabled,
        cap_prod,
        vm_cons,
        mon_cons,
        Arc::clone(&telemetry.health),
    ) {
        Ok(streams) => {
            let in_sr = streams.input_sample_rate();
            let out_sr = streams.output_sample_rate();
            if let Ok(mut g) = telemetry.io_backend.write() {
                *g = Some(AudioBackendType::CpalAlsa);
            }
            let _ = proc_tx.send(ProcCommand::SwapStreams(StreamEndpoints {
                capture_cons: cap_cons,
                virtual_mic_prod: vm_prod,
                monitor_prod: mon_prod,
                input_sample_rate: in_sr,
                output_sample_rate: out_sr,
                io_buffer_latency_ms: (capture_period_ms + playback_target_ms) as f32,
            }));
            Some(ActiveBackendStreams::Cpal(streams))
        }
        Err(_) => {
            if let Ok(mut g) = telemetry.io_backend.write() {
                *g = None;
            }
            None
        }
    }
}
