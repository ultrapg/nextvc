//! Phase 2 Full Audio Evaluation Matrix (`qa-eval-matrix`).
//! Runs real human speech & edge-case fixtures through all 4 bundled Beatrice v2 voices
//! via `nextvc-audio::process_buffer_for_qa` + `nextvc-infer-cpu` + `nextvc-infer-gpu`,
//! saves converted WAVs for native multimodal audio listening, and outputs objective QA metrics.

use nextvc_audio::process_buffer_for_qa;
use nextvc_core::{AudioConfig, BackendKind, ConversionParams, CpuConfig, StreamingVoiceConverter};
use nextvc_infer_cpu::{BeatriceModel, CpuConverter};
use nextvc_infer_gpu::{create_converter, enumerate_gpus};
use nextvc_qa::{analyze_wav_file, compare_wav_files, pitch, wav::WavAudio};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

fn run_pipeline_case(
    in_wav: &WavAudio,
    model: Arc<BeatriceModel>,
    backend: BackendKind,
    cpu_cfg: CpuConfig,
    audio_cfg: &AudioConfig,
    params: &ConversionParams,
    out_path: &Path,
) -> Result<serde_json::Value, String> {
    let t0 = Instant::now();
    let converter = create_converter(model, backend, cpu_cfg)
        .map_err(|e| format!("create_converter failed: {e}"))?;
    let backend_name = converter.active_backend_name().to_string();
    let init_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let res = process_buffer_for_qa(
        &in_wav.samples,
        in_wav.sample_rate,
        48_000,
        audio_cfg,
        params,
        Some(converter),
    )
    .map_err(|e| format!("process_buffer_for_qa failed: {e}"))?;

    let out_wav = WavAudio {
        sample_rate: res.output_sample_rate,
        channels: 1,
        samples: res.output,
    };
    out_wav.write_pcm16(out_path)?;

    // Analyze output (48 kHz -> hop 480 samples = 10ms)
    let report = analyze_wav_file(out_path, 480)?;
    Ok(json!({
        "output_wav": out_path.display().to_string(),
        "backend": backend_name,
        "init_ms": init_ms,
        "algorithmic_latency_ms": res.algorithmic_latency_ms,
        "avg_inference_ms": res.avg_inference_ms,
        "hops_executed": res.hops_executed,
        "non_finite_count": res.non_finite_count,
        "health": report.health,
        "clicks": report.clicks,
        "pitch": report.pitch,
        "spectral": report.spectral,
    }))
}

fn run_raw_converter_16k_to_24k(
    in_wav: &WavAudio,
    converter: &mut dyn StreamingVoiceConverter,
    params: &ConversionParams,
    out_path: &Path,
) -> Result<serde_json::Value, String> {
    let hop_in = converter.input_hop_samples();
    let hop_out = converter.output_hop_samples();
    let mut out = Vec::with_capacity((in_wav.samples.len() / hop_in + 1) * hop_out);
    let mut buf_out = vec![0.0f32; hop_out];
    let t0 = Instant::now();
    let mut hops = 0usize;
    for chunk in in_wav.samples.chunks_exact(hop_in) {
        converter
            .process_hop(chunk, params, &mut buf_out)
            .map_err(|e| format!("process_hop: {e}"))?;
        out.extend_from_slice(&buf_out);
        hops += 1;
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    WavAudio {
        sample_rate: converter.output_sample_rate(),
        channels: 1,
        samples: out,
    }
    .write_pcm16(out_path)?;
    let report = analyze_wav_file(out_path, hop_out)?;
    Ok(json!({
        "output_wav": out_path.display().to_string(),
        "backend": converter.active_backend_name(),
        "hops": hops,
        "avg_ms_per_hop": elapsed_ms / hops.max(1) as f64,
        "health": report.health,
        "clicks": report.clicks,
        "pitch": report.pitch,
        "spectral": report.spectral,
    }))
}

fn main() -> Result<(), String> {
    let root = PathBuf::from("/home/marvin/Dokumente/nextvc");
    let fixtures_dir = root.join("qa/fixtures");
    let voices_dir = root.join("assets/voices");
    let out_dir = root.join("qa/outputs");
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir: {e}"))?;

    let male_48k = WavAudio::read_file(fixtures_dir.join("male_speech_48k.wav"))?;
    let female_48k = WavAudio::read_file(fixtures_dir.join("female_speech_48k.wav"))?;
    let male_16k = WavAudio::read_file(fixtures_dir.join("male_speech_16k.wav"))?;
    let silence_16k = WavAudio::read_file(fixtures_dir.join("edge_silence_16k.wav"))?;
    let plosives_16k = WavAudio::read_file(fixtures_dir.join("edge_plosives_16k.wav"))?;

    let male_f0 = analyze_wav_file(fixtures_dir.join("male_speech_48k.wav"), 480)?.pitch.median_f0_hz;
    let female_f0 = analyze_wav_file(fixtures_dir.join("female_speech_48k.wav"), 480)?.pitch.median_f0_hz;

    let mut cpu_cfg = CpuConfig::default();
    cpu_cfg.threads = 2;
    cpu_cfg.force_scalar = false;

    let mut audio_cfg = AudioConfig::default();
    audio_cfg.conversion_enabled = true;
    audio_cfg.noise_suppression = true;
    audio_cfg.noise_gate_enabled = true;
    audio_cfg.noise_gate_threshold_db = -48.0;
    audio_cfg.limiter_enabled = true;

    let gpus = enumerate_gpus();
    println!("Detected GPUs: {}", serde_json::to_string_pretty(&gpus).unwrap());

    // Load all 4 bundled voices
    let voice_ids = ["claire", "elena", "marcus", "liam"];
    let mut models = std::collections::HashMap::new();
    for id in voice_ids {
        let m = BeatriceModel::load_from_dir(&voices_dir.join(id))
            .map_err(|e| format!("load voice {id}: {e}"))?;
        models.insert(id, Arc::new(m));
    }

    let mut results = serde_json::Map::new();

    // 1. All 4 voices via full 48 kHz AudioPipeline (cross-gender & same-gender)
    let cases: Vec<(&str, &WavAudio, f32, &str, f32)> = vec![
        ("male_to_claire_p0", &male_48k, male_f0, "claire", 0.0),
        ("male_to_claire_p10", &male_48k, male_f0, "claire", 10.0),
        ("male_to_elena_p8", &male_48k, male_f0, "elena", 8.0),
        ("female_to_marcus_m8", &female_48k, female_f0, "marcus", -8.0),
        ("female_to_liam_m6", &female_48k, female_f0, "liam", -6.0),
        ("male_to_marcus_p0", &male_48k, male_f0, "marcus", 0.0),
        ("female_to_claire_p0", &female_48k, female_f0, "claire", 0.0),
        // Pitch shift sweep (-6 / 0 / +6)
        ("male_to_liam_m6", &male_48k, male_f0, "liam", -6.0),
        ("male_to_liam_p0", &male_48k, male_f0, "liam", 0.0),
        ("male_to_liam_p6", &male_48k, male_f0, "liam", 6.0),
    ];

    for (name, wav_in, in_f0, voice_id, pitch_st) in cases {
        let mut params = ConversionParams::default();
        params.pitch_semitones = pitch_st;
        let out_path = out_dir.join(format!("{name}.wav"));
        println!("Running case: {name} (voice={voice_id}, pitch={pitch_st:+.1} st)...");
        let mut val = run_pipeline_case(
            wav_in,
            Arc::clone(&models[voice_id]),
            BackendKind::Cpu,
            cpu_cfg.clone(),
            &audio_cfg,
            &params,
            &out_path,
        )?;
        let out_f0 = val["pitch"]["median_f0_hz"].as_f64().unwrap_or(0.0) as f32;
        val["measured_f0_shift_st"] = json!(pitch::semitone_shift(in_f0, out_f0));
        results.insert(name.to_string(), val);
    }

    // 2. Edge cases: silence & plosives through full AudioPipeline
    for (name, wav_in) in [("edge_silence_claire", &silence_16k), ("edge_plosives_claire", &plosives_16k)] {
        let params = ConversionParams::default();
        let out_path = out_dir.join(format!("{name}.wav"));
        println!("Running edge case: {name}...");
        let val = run_pipeline_case(
            wav_in,
            Arc::clone(&models["claire"]),
            BackendKind::Cpu,
            cpu_cfg.clone(),
            &audio_cfg,
            &params,
            &out_path,
        )?;
        results.insert(name.to_string(), val);
    }

    // 3. AVX2 vs Forced-Scalar Parity (first 2.0s of male_speech_16k -> claire)
    {
        let short_male = WavAudio {
            sample_rate: 16_000,
            channels: 1,
            samples: male_16k.samples[..32_000.min(male_16k.samples.len())].to_vec(),
        };
        let mut params = ConversionParams::default();
        params.pitch_semitones = 8.0;

        let mut cfg_avx2 = cpu_cfg.clone();
        cfg_avx2.force_scalar = false;
        let mut conv_avx2 = CpuConverter::new(Arc::clone(&models["claire"]), cfg_avx2)
            .map_err(|e| format!("avx2: {e}"))?;
        conv_avx2.reset_with_seed(42);
        let avx2_path = out_dir.join("parity_cpu_avx2.wav");
        let avx2_meta = run_raw_converter_16k_to_24k(&short_male, &mut conv_avx2, &params, &avx2_path)?;

        let mut cfg_scalar = cpu_cfg.clone();
        cfg_scalar.force_scalar = true;
        let mut conv_scalar = CpuConverter::new(Arc::clone(&models["claire"]), cfg_scalar)
            .map_err(|e| format!("scalar: {e}"))?;
        conv_scalar.reset_with_seed(42);
        let scalar_path = out_dir.join("parity_cpu_scalar.wav");
        let scalar_meta = run_raw_converter_16k_to_24k(&short_male, &mut conv_scalar, &params, &scalar_path)?;

        let avx2_vs_scalar = compare_wav_files(&avx2_path, &scalar_path)?;
        results.insert(
            "parity_avx2_vs_scalar".into(),
            json!({
                "avx2": avx2_meta,
                "scalar": scalar_meta,
                "parity": avx2_vs_scalar,
            }),
        );

        // 4. CPU vs GPU Parity on Iris Graphics 540 Vulkan (first 1.5s = 150 hops)
        if !gpus.is_empty() {
            let short_gpu = WavAudio {
                sample_rate: 16_000,
                channels: 1,
                samples: male_16k.samples[..24_000.min(male_16k.samples.len())].to_vec(),
            };
            let mut conv_cpu = CpuConverter::new(Arc::clone(&models["claire"]), cpu_cfg.clone())
                .map_err(|e| format!("cpu: {e}"))?;
            let cpu_gpu_ref_path = out_dir.join("parity_cpu_ref_150hops.wav");
            let cpu_meta = run_raw_converter_16k_to_24k(&short_gpu, &mut conv_cpu, &params, &cpu_gpu_ref_path)?;

            let mut conv_gpu = create_converter(
                Arc::clone(&models["claire"]),
                BackendKind::Gpu { device_index: 0 },
                cpu_cfg.clone(),
            )
            .map_err(|e| format!("gpu: {e}"))?;
            let gpu_path = out_dir.join("parity_gpu_iris540_150hops.wav");
            let gpu_meta = run_raw_converter_16k_to_24k(&short_gpu, conv_gpu.as_mut(), &params, &gpu_path)?;

            let cpu_vs_gpu = compare_wav_files(&cpu_gpu_ref_path, &gpu_path)?;
            results.insert(
                "parity_cpu_vs_gpu".into(),
                json!({
                    "cpu": cpu_meta,
                    "gpu": gpu_meta,
                    "parity": cpu_vs_gpu,
                }),
            );
        }
    }

    let summary_path = root.join("qa/phase2_metrics.json");
    std::fs::write(&summary_path, serde_json::to_string_pretty(&results).unwrap())
        .map_err(|e| format!("write summary: {e}"))?;
    println!("Phase 2 QA metrics written to {}", summary_path.display());
    Ok(())
}
