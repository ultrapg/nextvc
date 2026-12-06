mod cli;
mod embedded_voices;
mod model_store;
mod runtime;
mod wav_io;

use cli::{help_text, CliAction};
use model_store::ModelStore;
use nextvc_audio::{list_audio_devices, process_buffer_for_qa};
use nextvc_core::{
    AppConfig, AudioConfig, BackendKind, ConversionParams, CpuConfig, NextVCError, Result,
    VoiceId,
};
use nextvc_infer_gpu::enumerate_gpus;
use runtime::{create_sync_converter, init_shared_base_weights, launch_desktop_app};
use std::process::ExitCode;
use wav_io::{read_wav_mono, write_wav_pcm16};

fn run() -> Result<()> {
    let action = CliAction::parse(std::env::args_os())?;
    match action {
        CliAction::ShowVersion => {
            println!("nextvc {}", env!("CARGO_PKG_VERSION"));
        }
        CliAction::ShowHelp => {
            println!("{}", help_text());
        }
        CliAction::ListVoices => {
            let store = ModelStore::default_xdg()?;
            if store.models().is_empty() {
                println!("No voice models installed.");
            } else {
                for m in store.models() {
                    let kind = if m.metadata.built_in {
                        "built-in"
                    } else {
                        "imported"
                    };
                    println!(
                        "{}\t{}\t({:?}, {}, {} speakers, {})",
                        m.metadata.id,
                        m.metadata.name,
                        m.metadata.gender,
                        kind,
                        m.metadata.speaker_count,
                        m.metadata.license
                    );
                }
            }
        }
        CliAction::ListDevices => {
            let (inputs, outputs, backend_type) = list_audio_devices();
            println!("Audio Devices ({backend_type:?}):");
            for d in inputs.iter().chain(outputs.iter()) {
                let def = if d.is_default { " [default]" } else { "" };
                println!("  {:?}: {} ({}){}", d.kind, d.description, d.id, def);
            }
            println!("GPU Devices (Vulkan):");
            let gpus = enumerate_gpus();
            if gpus.is_empty() {
                println!("  (none detected)");
            } else {
                for g in gpus {
                    println!(
                        "  [{}] {} ({}, {}, discrete={}, supported={})",
                        g.index, g.name, g.vendor, g.backend_api, g.is_discrete, g.supported
                    );
                }
            }
        }
        CliAction::SelfTest => {
            let _cfg = AppConfig::load_default()?;
            let store = ModelStore::default_xdg()?;
            let shared_base = init_shared_base_weights()?;
            let cpu_cfg = CpuConfig::default();

            println!(
                "Loaded shared Beatrice v2 base weights; {} voice(s) registered.",
                store.models().len()
            );
            for m in store.models() {
                let converter = create_sync_converter(
                    m,
                    &shared_base,
                    BackendKind::Cpu,
                    cpu_cfg.clone(),
                )?;
                println!(
                    "  [OK] {} ({}) -> backend: {}",
                    m.metadata.id,
                    m.metadata.name,
                    converter.active_backend_name()
                );
            }
            let gpus = enumerate_gpus();
            println!("Detected {} supported Vulkan GPU(s).", gpus.len());
            println!("Self-test PASSED.");
        }
        CliAction::ConvertWav {
            input,
            output,
            voice,
            auto_pitch,
            pitch_semitones,
            formant_shift,
            backend,
        } => {
            let store = ModelStore::default_xdg()?;
            let voice_id = VoiceId::new(voice);
            let stored = store
                .find(&voice_id)
                .ok_or_else(|| NextVCError::ModelNotFound(voice_id.to_string()))?;
            let shared_base = init_shared_base_weights()?;
            let converter =
                create_sync_converter(stored, &shared_base, backend, CpuConfig::default())?;
            let backend_name = converter.active_backend_name().to_owned();

            let wav = read_wav_mono(&input)?;
            let mut audio_cfg = AudioConfig::default();
            audio_cfg.noise_gate_enabled = false;
            let params = ConversionParams {
                auto_pitch,
                pitch_semitones,
                formant_shift,
                conversion_strength: 0.0,
                speaker_id: 0,
                silence_gate_active: false,
            };

            let res = process_buffer_for_qa(
                &wav.samples,
                wav.sample_rate,
                wav.sample_rate,
                &audio_cfg,
                &params,
                Some(converter),
            )?;
            write_wav_pcm16(&output, wav.sample_rate, &res.output)?;
            println!(
                "Converted {} -> {} using '{}' ({}, {} samples @ {} Hz, avg inference {:.2} ms/hop)",
                input.display(),
                output.display(),
                stored.metadata.name,
                backend_name,
                res.output.len(),
                wav.sample_rate,
                res.avg_inference_ms
            );
        }
        CliAction::LaunchGui => {
            launch_desktop_app()?;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
