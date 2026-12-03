use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use anyhow::Result;
use clap::{Parser, ValueEnum};
use rtrb::RingBuffer;

use nextvc::audio::{prime_output_buffer, AudioControls, AudioSystem};
use nextvc::dsp::{InputVoice, TargetVoice, VoiceParams};
use nextvc::engine::{FormantVoiceEngine, VoiceEngine, WorkerCommand, DEFAULT_CHUNK_SIZE};
use nextvc::neural::{download_models, resolve_models_dir, EngineMode};
use nextvc::ui::VoiceChangerApp;
use nextvc::virtual_mic::{
    count_listeners_for_source, VirtualMicBridge, VirtualMicConfig, DEFAULT_MIC_DESC,
    DEFAULT_MIC_NAME, DEFAULT_SINK_DESC, DEFAULT_SINK_NAME,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum InputVoiceArg {
    Male,
    Female,
    Auto,
}

impl From<InputVoiceArg> for InputVoice {
    fn from(v: InputVoiceArg) -> Self {
        match v {
            InputVoiceArg::Male => InputVoice::Male,
            InputVoiceArg::Female => InputVoice::Female,
            InputVoiceArg::Auto => InputVoice::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum TargetVoiceArg {
    Male,
    Female,
    Natural,
}

impl From<TargetVoiceArg> for TargetVoice {
    fn from(v: TargetVoiceArg) -> Self {
        match v {
            TargetVoiceArg::Male => TargetVoice::Male,
            TargetVoiceArg::Female => TargetVoice::Female,
            TargetVoiceArg::Natural => TargetVoice::Natural,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum EngineModeArg {
    Neural,
    Hybrid,
    Dsp,
}

impl From<EngineModeArg> for EngineMode {
    fn from(m: EngineModeArg) -> Self {
        match m {
            EngineModeArg::Neural => EngineMode::NeuralAi,
            EngineModeArg::Hybrid => EngineMode::HybridAi,
            EngineModeArg::Dsp => EngineMode::PureDsp,
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    author,
    version,
    about = "Low-resource real-time Linux voice changer & virtual mic router (OpenVoice V2 + SwiftF0 + Formant DSP)"
)]
struct Args {
    /// Your natural speaking voice type (for accurate pitch tracking & preset selection)
    #[arg(long, value_enum, default_value_t = InputVoiceArg::Male)]
    input_voice: InputVoiceArg,

    /// Target output voice profile
    #[arg(long, value_enum, default_value_t = TargetVoiceArg::Female)]
    target_voice: TargetVoiceArg,

    /// Voice engine mode (neural = OpenVoice V2 + SwiftF0, hybrid = SwiftF0 + Formant DSP, dsp = Pure DSP)
    #[arg(long, value_enum, default_value_t = EngineModeArg::Neural)]
    engine_mode: EngineModeArg,

    /// Directory containing ONNX AI models & presets (defaults to ./models)
    #[arg(long)]
    models_dir: Option<PathBuf>,

    /// Download required open-weight ONNX AI models into --models-dir and continue
    #[arg(long)]
    download_models: bool,

    /// Optional custom reference voice WAV file for zero-shot Neural AI cloning
    #[arg(long)]
    target_wav: Option<PathBuf>,

    /// Specific microphone device name to use (defaults to system default)
    #[arg(short, long)]
    input_device: Option<String>,

    /// Specific speaker/output device name to use (defaults to system default)
    #[arg(short, long)]
    output_device: Option<String>,

    /// Initial mic input gain multiplier
    #[arg(short, long, default_value_t = 1.0)]
    gain: f32,

    /// Initial voice output volume multiplier
    #[arg(short, long, default_value_t = 1.0)]
    volume: f32,

    /// Do not create a virtual microphone; output directly to physical speakers
    #[arg(long)]
    no_virtual_mic: bool,

    /// Hear yourself in headphones (headphone monitoring)
    #[arg(long)]
    monitor: bool,

    /// Virtual microphone name (as seen in Discord/OBS)
    #[arg(long, default_value = DEFAULT_MIC_NAME)]
    virtual_mic_name: String,

    /// Virtual speaker sink name
    #[arg(long, default_value = DEFAULT_SINK_NAME)]
    virtual_sink_name: String,

    /// Clean up any lingering virtual audio devices and exit
    #[arg(long)]
    clean_virtual_mic: bool,

    /// Run in headless daemon mode (no GUI window)
    #[arg(long)]
    headless: bool,

    /// List available audio devices and exit
    #[arg(long)]
    list_devices: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();

    if args.clean_virtual_mic {
        println!("Cleaning up any lingering virtual audio devices...");
        VirtualMicBridge::cleanup_existing(&args.virtual_sink_name, &args.virtual_mic_name);
        println!("Cleanup complete.");
        return Ok(());
    }

    if args.list_devices {
        list_audio_devices();
        return Ok(());
    }

    let models_dir = resolve_models_dir(args.models_dir.as_deref());
    if args.download_models {
        download_models(&models_dir)?;
    }

    let mut initial_params =
        VoiceParams::from_config(args.input_voice.into(), args.target_voice.into());
    initial_params.engine_mode = args.engine_mode.into();

    println!("=======================================================");
    println!("   NextVC: Mic -> AI / Formant Engine -> Virtual Mic   ");
    println!(
        "   Preset: {} -> {} ({:+.1} st, mode: {})",
        initial_params.input_voice.label(),
        initial_params.target_voice.label(),
        initial_params.pitch_semitones,
        initial_params.engine_mode.label()
    );
    println!("=======================================================");

    // Initialize Virtual Microphone Bridge unless disabled
    let virtual_mic: Option<Arc<Mutex<VirtualMicBridge>>> = if !args.no_virtual_mic {
        let config = VirtualMicConfig {
            speaker_name: args.virtual_sink_name.clone(),
            speaker_desc: DEFAULT_SINK_DESC.to_string(),
            mic_name: args.virtual_mic_name.clone(),
            mic_desc: DEFAULT_MIC_DESC.to_string(),
            channels: 2,
            latency_ms: None,
        };
        let mut bridge = VirtualMicBridge::new(config);
        match bridge.start() {
            Ok(()) => {
                println!(
                    "Virtual Microphone created: \"{}\" (Backend: {})",
                    args.virtual_mic_name, bridge.active_backend_name
                );
                Some(Arc::new(Mutex::new(bridge)))
            }
            Err(e) => {
                eprintln!(
                    "Warning: Failed to create virtual microphone: {}. Falling back to direct physical output.",
                    e
                );
                None
            }
        }
    } else {
        None
    };

    let sig_bridge = virtual_mic.as_ref().map(Arc::clone);
    ctrlc::set_handler(move || {
        println!("\nTermination signal received. Shutting down cleanly...");
        if let Some(ref b) = sig_bridge {
            if let Ok(mut bridge) = b.lock() {
                bridge.stop();
            }
        }
        set_shutdown();
    })
    .expect("Error setting Ctrl-C handler");

    let controls = Arc::new(AudioControls::default());
    controls.set_input_gain(args.gain);
    controls.set_output_volume(args.volume);

    let (in_producer, mut in_consumer) = RingBuffer::<f32>::new(32768);
    let (mut out_producer, out_consumer) = RingBuffer::<f32>::new(32768);
    prime_output_buffer(&mut out_producer);

    let (command_sender, command_receiver): (Sender<WorkerCommand>, Receiver<WorkerCommand>) =
        channel();

    // Audio processing worker thread (OpenVoice V2 / SwiftF0 + Formant-Shifted TD-PSOLA DSP)
    let worker_controls = Arc::clone(&controls);
    let mut engine_impl = FormantVoiceEngine::new_with_models(initial_params, Some(&models_dir));
    if let Some(ref wav_path) = args.target_wav {
        if let Err(e) = engine_impl.load_custom_target_wav(wav_path) {
            eprintln!("Warning: Could not load --target-wav {:?}: {}", wav_path, e);
        }
    }
    controls.set_neural_ready(engine_impl.neural_ready());
    let mut engine: Box<dyn VoiceEngine> = Box::new(engine_impl);
    let engine_name = engine.name().to_string();

    let worker_handle = thread::spawn(move || {
        let mut chunk_buf = Vec::with_capacity(DEFAULT_CHUNK_SIZE);
        let mut was_enabled = worker_controls.is_enabled();

        while !shutdown_requested() {
            while let Ok(cmd) = command_receiver.try_recv() {
                match cmd {
                    WorkerCommand::ResetEngine => {
                        engine.reset();
                        chunk_buf.clear();
                    }
                    WorkerCommand::RecalibrateBasePitch => {
                        engine.recalibrate_base_f0();
                        worker_controls.set_source_calibrated(engine.source_calibrated());
                    }
                    WorkerCommand::UpdateVoiceParams(params) => {
                        engine.update_params(params);
                    }
                    WorkerCommand::LoadCustomTargetWav(path) => {
                        if let Err(e) = engine.load_custom_target_wav(&path) {
                            eprintln!("Target WAV error: {}", e);
                        }
                    }
                    WorkerCommand::ClearCustomTargetWav => {
                        engine.clear_custom_target_wav();
                    }
                    WorkerCommand::ReloadModels(dir) => {
                        if let Err(e) = engine.reload_models(&dir) {
                            eprintln!("Model reload warning: {}", e);
                        }
                        worker_controls.set_neural_ready(engine.neural_ready());
                    }
                    WorkerCommand::ReplaceBuffers {
                        in_consumer: new_in,
                        out_producer: new_out,
                    } => {
                        in_consumer = new_in;
                        out_producer = new_out;
                        chunk_buf.clear();
                        engine.reset();
                    }
                }
            }

            // Guard against severe clock drift or OS suspend backlog buildup
            if in_consumer.slots() > 12288 {
                while in_consumer.slots() > 2048 {
                    if in_consumer.pop().is_err() {
                        break;
                    }
                }
                chunk_buf.clear();
            }

            let mut processed_any = false;
            loop {
                while chunk_buf.len() < DEFAULT_CHUNK_SIZE {
                    if let Ok(sample) = in_consumer.pop() {
                        chunk_buf.push(sample);
                    } else {
                        break;
                    }
                }

                if chunk_buf.len() < DEFAULT_CHUNK_SIZE {
                    break;
                }
                processed_any = true;

                let is_enabled = worker_controls.is_enabled();
                if is_enabled || was_enabled {
                    match engine.process_chunk(&chunk_buf) {
                        Ok(processed) => {
                            let len = processed.len().max(1);
                            if is_enabled && !was_enabled {
                                for (i, sample) in processed.iter().enumerate() {
                                    let alpha = i as f32 / len as f32;
                                    let blended = chunk_buf[i] * (1.0 - alpha) + *sample * alpha;
                                    let _ = out_producer.push(blended);
                                }
                            } else if !is_enabled && was_enabled {
                                for (i, sample) in processed.iter().enumerate() {
                                    let alpha = i as f32 / len as f32;
                                    let blended = *sample * (1.0 - alpha) + chunk_buf[i] * alpha;
                                    let _ = out_producer.push(blended);
                                }
                            } else {
                                for sample in processed {
                                    let _ = out_producer.push(sample);
                                }
                            }

                            if is_enabled {
                                worker_controls.set_latency_ms(engine.last_process_time_ms());
                                worker_controls.set_detected_f0(engine.detected_f0_hz());
                                worker_controls.set_target_f0(engine.target_f0_hz());
                                worker_controls.set_speaker_base_f0(engine.speaker_base_f0_hz());
                                worker_controls.set_h1_h2_db(engine.h1_h2_db());
                                let (f1, f2, f3) = engine.formants_hz();
                                worker_controls.set_formants_hz(f1, f2, f3);
                                worker_controls.set_vad_prob(engine.vad_prob());
                                worker_controls.set_neural_infer_ms(engine.neural_infer_ms());
                                worker_controls.set_neural_rtf(engine.neural_rtf());
                                worker_controls.set_neural_ready(engine.neural_ready());
                                worker_controls.set_source_calibrated(engine.source_calibrated());
                            } else {
                                worker_controls.set_latency_ms(0.0);
                                worker_controls.set_detected_f0(0.0);
                                worker_controls.set_target_f0(0.0);
                            }
                        }
                        Err(e) => {
                            eprintln!("Engine error: {}", e);
                            for sample in &chunk_buf {
                                let _ = out_producer.push(*sample);
                            }
                        }
                    }
                } else {
                    for sample in &chunk_buf {
                        let _ = out_producer.push(*sample);
                    }
                    worker_controls.set_latency_ms(0.0);
                    worker_controls.set_detected_f0(0.0);
                    worker_controls.set_target_f0(0.0);
                }

                was_enabled = is_enabled;
                chunk_buf.clear();
            }

            if !processed_any {
                thread::sleep(Duration::from_micros(500));
            }
        }
    });

    // Background poller for virtual mic listener count so the UI never blocks on pactl
    let listener_count = Arc::new(AtomicUsize::new(0));
    let poller_handle = virtual_mic.as_ref().map(|vm_arc| {
        let vm_clone = Arc::clone(vm_arc);
        let count_clone = Arc::clone(&listener_count);
        thread::spawn(move || {
            while !shutdown_requested() {
                let source_id = vm_clone
                    .lock()
                    .ok()
                    .and_then(|vm| if vm.is_active { vm.source_id() } else { None });
                let count = source_id.map(count_listeners_for_source).unwrap_or(0);
                count_clone.store(count, Ordering::Relaxed);

                for _ in 0..15 {
                    if shutdown_requested() {
                        break;
                    }
                    thread::sleep(Duration::from_millis(100));
                }
            }
        })
    });

    // Initialize Audio System (Mic -> Engine -> Speaker/Virtual Sink)
    println!("Initializing direct audio pipeline...");
    let audio_system = AudioSystem::init(
        in_producer,
        out_consumer,
        Arc::clone(&controls),
        args.input_device.as_deref(),
        args.output_device.as_deref(),
    )?;

    println!("Audio pipeline is ACTIVE.\n");

    if let Some(ref bridge_arc) = virtual_mic {
        thread::sleep(Duration::from_millis(150));
        let mut bridge = bridge_arc.lock().unwrap();
        bridge.attach_app_stream(args.monitor);
        println!(
            "Virtual Microphone ROUTED -> Select \"{}\" in Discord/OBS (Headphone monitor: {})",
            args.virtual_mic_name,
            if args.monitor {
                "ENABLED"
            } else {
                "DISABLED (use UI or --monitor to hear yourself)"
            }
        );
    }

    if args.headless {
        let _keep_audio_alive = audio_system;
        println!("Running in HEADLESS mode. Press Ctrl+C to stop.");
        while !shutdown_requested() {
            thread::sleep(Duration::from_millis(500));
            let in_rms = controls.input_rms();
            let out_rms = controls.output_rms();
            let f0_in = controls.detected_f0();
            let f0_out = controls.target_f0();
            let mode = if controls.is_muted() {
                "MUTED"
            } else if controls.is_enabled() {
                "LIVE"
            } else {
                "BYPASS"
            };
            let pitch_str = if f0_in > 0.0 {
                format!(" | F0: {:.0}->{:.0}Hz", f0_in, f0_out)
            } else {
                String::new()
            };
            let vm_status = if let Some(ref b) = virtual_mic {
                if let Ok(bridge) = b.lock() {
                    format!(
                        " | Mic: {} ({} app(s)), Mon: {}",
                        bridge.config.mic_name,
                        listener_count.load(Ordering::Relaxed),
                        if bridge.monitor_enabled { "ON" } else { "OFF" }
                    )
                } else {
                    String::new()
                }
            } else {
                " | Virtual Mic: OFF".to_string()
            };
            print!(
                "\r[{}] In: {:.3} | Out: {:.3}{}{}   ",
                mode, in_rms, out_rms, pitch_str, vm_status
            );
            use std::io::Write;
            let _ = std::io::stdout().flush();
        }
        println!();
    } else {
        println!("Launching GUI control window...");
        let native_options = eframe::NativeOptions {
            viewport: eframe::egui::ViewportBuilder::default()
                .with_inner_size([500.0, 700.0])
                .with_min_inner_size([440.0, 580.0])
                .with_title("NextVC"),
            ..Default::default()
        };

        let app_controls = Arc::clone(&controls);
        let app_sender = command_sender.clone();
        let app_virtual_mic = virtual_mic.as_ref().map(Arc::clone);
        let app_listeners = Arc::clone(&listener_count);

        let app_models_dir = models_dir.clone();
        let app_target_wav = args
            .target_wav
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();

        eframe::run_native(
            "NextVC",
            native_options,
            Box::new(move |cc| {
                Box::new(VoiceChangerApp::new(
                    cc,
                    app_controls,
                    app_sender,
                    Some(audio_system),
                    app_virtual_mic,
                    app_listeners,
                    engine_name,
                    initial_params,
                    app_models_dir,
                    app_target_wav,
                ))
            }),
        )
        .map_err(|e| anyhow::anyhow!("GUI execution failed: {}", e))?;
    }

    set_shutdown();
    let _ = worker_handle.join();
    if let Some(handle) = poller_handle {
        let _ = handle.join();
    }
    if let Some(ref bridge_arc) = virtual_mic {
        if let Ok(mut bridge) = bridge_arc.lock() {
            bridge.stop();
        }
    }
    println!("Shutdown complete.");
    Ok(())
}

static SHUTDOWN: AtomicBool = AtomicBool::new(false);

fn shutdown_requested() -> bool {
    SHUTDOWN.load(Ordering::Relaxed)
}

fn set_shutdown() {
    SHUTDOWN.store(true, Ordering::Relaxed);
}

fn list_audio_devices() {
    println!("=== Audio Input Devices (Microphones) ===");
    for name in AudioSystem::list_input_devices() {
        println!("  - {}", name);
    }

    println!("\n=== Audio Output Devices (Speakers / Headphones) ===");
    for name in AudioSystem::list_output_devices() {
        println!("  - {}", name);
    }
}
