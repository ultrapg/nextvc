pub mod beatrice_gpu;
pub mod beatrice_kernels;
pub mod beatrice_layout;
pub mod device;
pub mod fallback;

pub use beatrice_gpu::GpuBeatriceConverter;
pub use beatrice_layout::{
    BeatriceRawWeights, EMBEDDING_SETTER_BYTES, IN_HOP_SAMPLES, IN_SAMPLE_RATE, OUT_HOP_SAMPLES,
    OUT_SAMPLE_RATE, PHONE_EXTRACTOR_BYTES, PITCH_ESTIMATOR_BYTES, SPEAKER_ENTRY_BYTES,
    SPEAKER_FORMANT_TABLE_BYTES, WAVEFORM_GENERATOR_BYTES,
};
pub use device::{enumerate_gpus, gpu_disabled_by_env, GpuContext};
pub use fallback::{
    create_converter, create_resilient_converter, resolve_backend_choice, BackendSelectionDecision,
    CpuFallbackFactory, ResilientGpuConverter,
};

#[cfg(test)]
mod tests {
    use super::*;
    use nextvc_core::{
        BackendKind, ConversionParams, CpuConfig, NextVCError, StreamingVoiceConverter,
    };
    use nextvc_infer_cpu::{BeatriceModel, CpuConverter};
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Instant;

    fn compute_parity_metrics(a: &[f32], b: &[f32]) -> (f32, f64, f64) {
        assert_eq!(a.len(), b.len());
        let mut max_abs = 0.0f32;
        let mut sig_pow = 0.0f64;
        let mut err_pow = 0.0f64;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = x - y;
            max_abs = max_abs.max(d.abs());
            sig_pow += (x as f64) * (x as f64);
            err_pow += (d as f64) * (d as f64);
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        let snr_db = if err_pow < 1e-20 {
            120.0
        } else {
            10.0 * (sig_pow / err_pow).log10()
        };
        let cos_sim = if na > 0.0 && nb > 0.0 {
            dot / (na.sqrt() * nb.sqrt())
        } else {
            1.0
        };
        (max_abs, snr_db, cos_sim)
    }

    fn load_wav_mono_f32(path: &Path) -> Vec<f32> {
        let bytes = std::fs::read(path).expect("read wav fixture");
        // Find "data" chunk in RIFF WAVE
        let mut pos = 12usize;
        let mut bits_per_sample = 16u16;
        let mut audio_format = 1u16;
        while pos + 8 <= bytes.len() {
            let id = &bytes[pos..pos + 4];
            let sz = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as usize;
            if id == b"fmt " && sz >= 16 {
                audio_format = u16::from_le_bytes([bytes[pos + 8], bytes[pos + 9]]);
                bits_per_sample = u16::from_le_bytes([bytes[pos + 22], bytes[pos + 23]]);
            } else if id == b"data" {
                let data = &bytes[pos + 8..(pos + 8 + sz).min(bytes.len())];
                if audio_format == 3 && bits_per_sample == 32 {
                    return data
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                } else {
                    return data
                        .chunks_exact(2)
                        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                        .collect();
                }
            }
            pos += 8 + sz + (sz & 1);
        }
        panic!("No data chunk in WAV {:?}", path);
    }

    fn has_supported_gpu() -> bool {
        enumerate_gpus().iter().any(|g| g.supported)
    }

    #[test]
    fn enumerate_and_auto_selection_policy() {
        let gpus = enumerate_gpus();
        println!("Hardware GPUs: {gpus:#?}");

        let mut cpu_avx2 = CpuConfig::default();
        cpu_avx2.avx2_available = true;
        cpu_avx2.force_scalar = false;
        let auto_decision = resolve_backend_choice(BackendKind::Auto, &cpu_avx2);
        println!("Auto decision (AVX2 host): {auto_decision:?}");
        if !gpus.iter().any(|g| g.supported && g.is_discrete) {
            assert_eq!(auto_decision.chosen, BackendKind::Cpu);
        }

        if let Some(first_supported) = gpus.iter().find(|g| g.supported) {
            assert_eq!(first_supported.backend_api, "Vulkan");
            let manual = resolve_backend_choice(
                BackendKind::Gpu {
                    device_index: first_supported.index,
                },
                &cpu_avx2,
            );
            assert_eq!(
                manual.chosen,
                BackendKind::Gpu {
                    device_index: first_supported.index
                }
            );
        }

        let invalid = resolve_backend_choice(BackendKind::Gpu { device_index: 99 }, &cpu_avx2);
        assert_eq!(invalid.chosen, BackendKind::Cpu);
    }

    #[test]
    fn rejects_corrupted_weight_sizes() {
        let bad_buf = vec![0u8; 1024];
        let bad = BeatriceRawWeights {
            phone_extractor: &bad_buf,
            pitch_estimator: &bad_buf,
            waveform_generator: &bad_buf,
            embedding_setter: &bad_buf,
            speaker_embeddings: &bad_buf,
        };
        let err = bad.validate().unwrap_err();
        assert!(matches!(err, NextVCError::InvalidModel(_)));
    }

    #[test]
    fn cpu_vs_gpu_parity_and_benchmark_on_real_beatrice_voice() {
        if !has_supported_gpu() {
            println!("Skipping hardware GPU parity test (no supported Vulkan GPU)");
            return;
        }
        let voice_dir = Path::new("/home/marvin/Dokumente/nextvc/assets/voices/claire");
        let speech_wav = Path::new("/home/marvin/Dokumente/nextvc/qa/fixtures/male_speech_16k.wav");

        let model = if voice_dir.exists() {
            println!("Loading REAL bundled Beatrice v2 model: {}", voice_dir.display());
            Arc::new(BeatriceModel::load_from_path(voice_dir).expect("load real claire model"))
        } else {
            println!("Falling back to synthetic Beatrice v2 model");
            Arc::new(BeatriceModel::synthetic_for_testing(1))
        };

        let mut cpu = CpuConverter::new(
            Arc::clone(&model),
            CpuConfig {
                threads: 2,
                core_affinity: None,
                avx2_available: true,
                force_scalar: false,
            },
        )
        .expect("init CpuConverter");

        let t_init = Instant::now();
        let mut gpu = GpuBeatriceConverter::from_model(0, Arc::clone(&model))
            .expect("init GpuBeatriceConverter on Intel Iris 540");
        let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;
        println!(
            "GPU init: {:.2} ms | backend='{}' | passes/hop={} | dispatches/hop={} | VRAM={:.2} MiB",
            init_ms,
            gpu.active_backend_name(),
            gpu.compute_pass_count(),
            gpu.scheduled_dispatch_count(),
            gpu.vram_usage_bytes() as f64 / (1024.0 * 1024.0)
        );

        // Disable silence sleep and synchronize deterministic PRNG seeds for exact parity check
        cpu.set_silence_optimization(false);
        gpu.set_silence_optimization(false);
        cpu.reset_with_seed(0xCAFE_BABE_1234_5678);
        gpu.reset_with_seed(0xCAFE_BABE_1234_5678);

        let speech = if speech_wav.exists() {
            load_wav_mono_f32(speech_wav)
        } else {
            (0..16000)
                .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 180.0 * i as f32 / 16000.0).sin())
                .collect()
        };

        let params = ConversionParams {
            pitch_semitones: 6.0,
            auto_pitch: false,
            formant_shift: 0.5,
            conversion_strength: 1.0,
            speaker_id: 0,
            silence_gate_active: false,
        };

        let n_hops = 80usize; // 800 ms of real human speech (lets Iris 540 GPU boost to full 1000 MHz clock)
        let mut cpu_all = Vec::with_capacity(n_hops * OUT_HOP_SAMPLES);
        let mut gpu_all = Vec::with_capacity(n_hops * OUT_HOP_SAMPLES);
        let mut cpu_ms = Vec::new();
        let mut gpu_ms = Vec::new();

        // Skip leading silence in speech WAV if any (start around 0.5s = sample 8000)
        let start_sample = if speech.len() > 8000 + n_hops * IN_HOP_SAMPLES {
            8000
        } else {
            0
        };

        // Run CPU pass first so CPU & GPU don't fight over Skylake-U's 15W package TDP
        for h in 0..n_hops {
            let hop_in = &speech[start_sample + h * IN_HOP_SAMPLES..start_sample + (h + 1) * IN_HOP_SAMPLES];
            let mut out_cpu = [0.0f32; OUT_HOP_SAMPLES];
            let tc = Instant::now();
            cpu.process_hop(hop_in, &params, &mut out_cpu).unwrap();
            let dt_c = tc.elapsed().as_secs_f64() * 1000.0;
            if h >= 15 {
                cpu_ms.push(dt_c);
            }
            cpu_all.extend_from_slice(&out_cpu);
        }

        // Run standalone GPU pass for clean thermal/boost measurements on Intel Iris 540
        for h in 0..n_hops {
            let hop_in = &speech[start_sample + h * IN_HOP_SAMPLES..start_sample + (h + 1) * IN_HOP_SAMPLES];
            let mut out_gpu = [0.0f32; OUT_HOP_SAMPLES];
            let tg = Instant::now();
            gpu.process_hop(hop_in, &params, &mut out_gpu).unwrap();
            let dt_g = tg.elapsed().as_secs_f64() * 1000.0;
            if h >= 15 {
                gpu_ms.push(dt_g);
            }
            assert!(out_gpu.iter().all(|s| s.is_finite()), "Non-finite GPU output at hop {h}");
            gpu_all.extend_from_slice(&out_gpu);
        }

        let (max_abs, snr_db, cos_sim) = compute_parity_metrics(&cpu_all, &gpu_all);
        let avg_cpu = cpu_ms.iter().sum::<f64>() / cpu_ms.len() as f64;
        let avg_gpu = gpu_ms.iter().sum::<f64>() / gpu_ms.len() as f64;
        let min_gpu = gpu_ms.iter().copied().fold(f64::INFINITY, f64::min);
        let mut sorted_gpu = gpu_ms.clone();
        sorted_gpu.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50_gpu = sorted_gpu[sorted_gpu.len() / 2];
        println!(
            "CPU vs GPU parity (80 streaming hops on real Beatrice v2 'claire' + male_speech_16k): max_abs_diff={max_abs:.6}, SNR={snr_db:.2} dB, cosine_sim={cos_sim:.6}"
        );
        println!(
            "Latency (65 steady hops): CPU(AVX2, 2T) avg={avg_cpu:.2} ms (RTF={:.3}) | GPU(Iris 540 Vulkan) avg={avg_gpu:.2} ms, p50={p50_gpu:.2} ms, min={min_gpu:.2} ms (RTF={:.3})",
            avg_cpu / 10.0,
            avg_gpu / 10.0
        );

        assert!(
            cos_sim > 0.9999,
            "CPU vs GPU cosine similarity too low: {cos_sim} (max_abs={max_abs}, snr={snr_db} dB)"
        );
        assert!(
            snr_db > 80.0,
            "CPU vs GPU SNR too low: {snr_db:.2} dB (max_abs={max_abs})"
        );
        assert!(
            max_abs < 1e-4,
            "CPU vs GPU max_abs_diff too high: {max_abs}"
        );
    }

    #[test]
    fn auto_pitch_cpu_vs_gpu_parity_male_to_claire_default_params() {
        if !has_supported_gpu() {
            println!("Skipping hardware GPU auto-pitch parity test (no supported Vulkan GPU)");
            return;
        }
        let voice_dir = Path::new("/home/marvin/Dokumente/nextvc/assets/voices/claire");
        let speech_wav = Path::new("/home/marvin/Dokumente/nextvc/qa/fixtures/male_speech_16k.wav");
        if !voice_dir.exists() || !speech_wav.exists() {
            return;
        }

        let model = Arc::new(BeatriceModel::load_from_path(voice_dir).expect("load claire"));
        let mut cpu = CpuConverter::new(Arc::clone(&model), CpuConfig::default()).expect("cpu");
        let mut gpu = GpuBeatriceConverter::from_model(0, Arc::clone(&model)).expect("gpu");
        cpu.set_silence_optimization(false);
        gpu.set_silence_optimization(false);
        cpu.reset_with_seed(0xABCD_1234_5678_90EF);
        gpu.reset_with_seed(0xABCD_1234_5678_90EF);

        let speech = load_wav_mono_f32(speech_wav);
        // Default params: auto_pitch = true, pitch_semitones = 0.0!
        let params = ConversionParams::default();
        assert!(params.auto_pitch);
        assert_eq!(params.pitch_semitones, 0.0);

        let n_hops = 60usize;
        let start_sample = 8000usize;
        let mut cpu_all = Vec::with_capacity(n_hops * OUT_HOP_SAMPLES);
        let mut gpu_all = Vec::with_capacity(n_hops * OUT_HOP_SAMPLES);
        let mut ir = [0.0f32; 512];
        let mut ap = [0.0f32; 240];
        let mut pf = [0.0f32; 512];
        let mut gpu_f0_sum = 0.0f32;

        for h in 0..n_hops {
            let hop_in = &speech[start_sample + h * IN_HOP_SAMPLES..start_sample + (h + 1) * IN_HOP_SAMPLES];
            let mut out_cpu = [0.0f32; OUT_HOP_SAMPLES];
            let mut out_gpu = [0.0f32; OUT_HOP_SAMPLES];
            cpu.process_hop(hop_in, &params, &mut out_cpu).unwrap();
            gpu.process_hop(hop_in, &params, &mut out_gpu).unwrap();
            cpu_all.extend_from_slice(&out_cpu);
            gpu_all.extend_from_slice(&out_gpu);
        }

        // Also check the adapted F0 on GPU after tracking male_speech -> Claire (MIDI 60 ~ 261 Hz)
        let last_hop = &speech[start_sample + n_hops * IN_HOP_SAMPLES..start_sample + (n_hops + 1) * IN_HOP_SAMPLES];
        let f0 = gpu.run_neural_hop(last_hop, &params, &mut ir, &mut ap, &mut pf).unwrap();
        gpu_f0_sum += f0;

        let (max_abs, snr_db, cos_sim) = compute_parity_metrics(&cpu_all, &gpu_all);
        println!(
            "Auto-Pitch (auto_pitch=true, pitch=0.0, VQ=0%) Male->Claire CPU vs GPU parity (60 hops): max_abs_diff={max_abs:.6}, SNR={snr_db:.2} dB, cosine_sim={cos_sim:.6}, adapted_f0={gpu_f0_sum:.1} Hz"
        );
        assert!(cos_sim > 0.99999, "Auto-pitch CPU vs GPU cosine_sim too low: {cos_sim}");
        assert!(snr_db > 85.0, "Auto-pitch CPU vs GPU SNR too low: {snr_db:.2} dB");
        assert!(max_abs < 1e-4, "Auto-pitch CPU vs GPU max_abs too high: {max_abs}");
        assert!(
            gpu_f0_sum > 125.0,
            "Expected auto_pitch to adapt male ~75 Hz speaker up cleanly (>125 Hz), got {gpu_f0_sum:.1} Hz"
        );
    }

    #[test]
    fn german_vq0_auto_pitch_cpu_vs_gpu_parity() {
        if !has_supported_gpu() {
            println!("Skipping hardware GPU German parity test (no supported Vulkan GPU)");
            return;
        }
        let voice_dir = Path::new("/home/marvin/Dokumente/nextvc/assets/voices/claire");
        let speech_wav = Path::new("/home/marvin/Dokumente/nextvc/qa/fixtures/german_male_speech_16k.wav");
        if !voice_dir.exists() || !speech_wav.exists() {
            return;
        }

        let model = Arc::new(BeatriceModel::load_from_path(voice_dir).expect("load claire"));
        let mut cpu = CpuConverter::new(Arc::clone(&model), CpuConfig::default()).expect("cpu");
        let mut gpu = GpuBeatriceConverter::from_model(0, Arc::clone(&model)).expect("gpu");
        cpu.set_silence_optimization(false);
        gpu.set_silence_optimization(false);
        cpu.reset_with_seed(0x1122_3344_5566_7788);
        gpu.reset_with_seed(0x1122_3344_5566_7788);

        let speech = load_wav_mono_f32(speech_wav);
        let params = ConversionParams {
            pitch_semitones: 0.0,
            auto_pitch: true,
            formant_shift: 0.0,
            conversion_strength: 0.0, // Pure Cross-Attention (VQ = 0%)
            speaker_id: 0,
            silence_gate_active: false,
        };

        let n_hops = 80usize;
        let start_sample = 4000usize;
        let mut cpu_all = Vec::with_capacity(n_hops * OUT_HOP_SAMPLES);
        let mut gpu_all = Vec::with_capacity(n_hops * OUT_HOP_SAMPLES);
        let mut ir_win = [0.0f32; 512];
        nextvc_infer_cpu::f16::f16_slice_to_f32(&model.waveform_generator.ir_window, &mut ir_win);
        let mut synth = nextvc_infer_cpu::BeatriceSynthesizer::new();
        synth.reset_with_seed(0x1122_3344_5566_7788);

        let mut cpu_ir_all = Vec::with_capacity(n_hops * 512);
        let mut gpu_ir_all = Vec::with_capacity(n_hops * 512);
        let mut cpu_ap_all = Vec::with_capacity(n_hops * 240);
        let mut gpu_ap_all = Vec::with_capacity(n_hops * 240);
        let mut cpu_pf_all = Vec::with_capacity(n_hops * 512);
        let mut gpu_pf_all = Vec::with_capacity(n_hops * 512);

        for h in 0..n_hops {
            let hop_in = &speech[start_sample + h * IN_HOP_SAMPLES..start_sample + (h + 1) * IN_HOP_SAMPLES];
            let mut out_cpu = [0.0f32; OUT_HOP_SAMPLES];
            let mut out_gpu = [0.0f32; OUT_HOP_SAMPLES];
            cpu.process_hop(hop_in, &params, &mut out_cpu).unwrap();
            let mut ir_g = [0.0f32; 512];
            let mut ap_g = [0.0f32; 240];
            let mut pf_g = [0.0f32; 512];
            let f0_g = gpu.run_neural_hop(hop_in, &params, &mut ir_g, &mut ap_g, &mut pf_g).unwrap();
            cpu_ir_all.extend_from_slice(cpu.last_ir_out());
            gpu_ir_all.extend_from_slice(&ir_g);
            cpu_ap_all.extend_from_slice(cpu.last_ap_out());
            gpu_ap_all.extend_from_slice(&ap_g);
            cpu_pf_all.extend_from_slice(cpu.last_pf_out());
            gpu_pf_all.extend_from_slice(&pf_g);
            synth.synthesize_hop(&ir_g, &ir_win, &ap_g, &pf_g, f0_g, &mut out_gpu);
            cpu_all.extend_from_slice(&out_cpu);
            gpu_all.extend_from_slice(&out_gpu);
        }

        let (ir_max, ir_snr, ir_cos) = compute_parity_metrics(&cpu_ir_all, &gpu_ir_all);
        let (ap_max, ap_snr, _) = compute_parity_metrics(&cpu_ap_all, &gpu_ap_all);
        let (pf_max, pf_snr, _) = compute_parity_metrics(&cpu_pf_all, &gpu_pf_all);
        let (max_abs, snr_db, cos_sim) = compute_parity_metrics(&cpu_all, &gpu_all);
        println!(
            "German VQ=0% Auto-Pitch Male->Claire CPU vs GPU parity (80 hops): neural(IR SNR={ir_snr:.2} dB max={ir_max:.6}, AP SNR={ap_snr:.2} dB max={ap_max:.6}, PF SNR={pf_snr:.2} dB max={pf_max:.6}) | wav(max_abs={max_abs:.6}, SNR={snr_db:.2} dB, cos={cos_sim:.6})"
        );
        assert!(ir_cos > 0.99999 && ir_snr > 120.0, "German VQ=0% IR neural parity too low: snr={ir_snr:.2} dB");
        assert!(ap_snr > 120.0, "German VQ=0% AP neural parity too low: snr={ap_snr:.2} dB");
        assert!(pf_snr > 120.0, "German VQ=0% PF neural parity too low: snr={pf_snr:.2} dB");
        assert!(cos_sim > 0.99999, "German VQ=0% wav cosine_sim too low: {cos_sim}");
        assert!(snr_db > 72.0, "German VQ=0% wav SNR too low: {snr_db:.2} dB");
        assert!(max_abs < 2e-4, "German VQ=0% wav max_abs too high: {max_abs}");
    }

    #[test]
    fn idle_room_noise_kv_hygiene_and_past_512_kv_cpu_vs_gpu_parity() {
        if !has_supported_gpu() {
            println!("Skipping hardware GPU KV hygiene parity test (no supported Vulkan GPU)");
            return;
        }
        let voice_dir = Path::new("/home/marvin/Dokumente/nextvc/assets/voices/claire");
        let speech_wav = Path::new("/home/marvin/Dokumente/nextvc/qa/fixtures/german_male_speech_16k.wav");
        if !voice_dir.exists() || !speech_wav.exists() {
            return;
        }

        let model = Arc::new(BeatriceModel::load_from_path(voice_dir).expect("load claire"));
        let mut cpu = CpuConverter::new(Arc::clone(&model), CpuConfig::default()).expect("cpu");
        let mut gpu = GpuBeatriceConverter::from_model(0, Arc::clone(&model)).expect("gpu");
        cpu.reset_with_seed(0x55AA_33CC_11EE_7799);
        gpu.reset_with_seed(0x55AA_33CC_11EE_7799);

        let speech = load_wav_mono_f32(speech_wav);
        let params = ConversionParams::default(); // auto_pitch=true, VQ=0%

        // 1. 170 hops (1.7 s) of -55 dBFS idle room noise (triggers PhoneExtractor KV hygiene at hop 150)
        //    followed by 60 hops of real German speech: verifies exact CPU-vs-GPU parity across
        //    idle flush -> sink capping -> active speech onset!
        let mut cpu_speech = Vec::with_capacity(60 * OUT_HOP_SAMPLES);
        let mut gpu_speech = Vec::with_capacity(60 * OUT_HOP_SAMPLES);
        let mut rng: u32 = 0x1234_5678;
        for h in 0..230usize {
            let mut hop_in = [0.0f32; IN_HOP_SAMPLES];
            if h < 170 {
                for s in &mut hop_in {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    let u = ((rng >> 8) as f32) * (1.0 / 16_777_216.0) - 0.5;
                    *s = u * 0.005; // ~-55 dBFS room noise (> -80 dBFS deep-sleep, < -52 dBFS idle guard)
                }
            } else {
                let off = 4000 + (h - 170) * IN_HOP_SAMPLES;
                hop_in.copy_from_slice(&speech[off..off + IN_HOP_SAMPLES]);
            }
            let mut out_cpu = [0.0f32; OUT_HOP_SAMPLES];
            let mut out_gpu = [0.0f32; OUT_HOP_SAMPLES];
            cpu.process_hop(&hop_in, &params, &mut out_cpu).unwrap();
            gpu.process_hop(&hop_in, &params, &mut out_gpu).unwrap();
            if h >= 170 {
                cpu_speech.extend_from_slice(&out_cpu);
                gpu_speech.extend_from_slice(&out_gpu);
            }
        }
        let (max_abs, snr_db, cos_sim) = compute_parity_metrics(&cpu_speech, &gpu_speech);
        println!(
            "Idle -55dBFS room-noise KV hygiene -> German speech CPU vs GPU parity (60 speech hops): max_abs={max_abs:.6}, SNR={snr_db:.2} dB, cos={cos_sim:.6}"
        );
        assert!(cos_sim > 0.99999, "Idle KV hygiene CPU vs GPU cosine_sim too low: {cos_sim}");
        assert!(snr_db > 65.0, "Idle KV hygiene CPU vs GPU SNR too low: {snr_db:.2} dB");
        assert!(max_abs < 5e-4, "Idle KV hygiene CPU vs GPU max_abs too high: {max_abs}");

        // 2. Verify long-stream > 5.12 s (540 hops, past old 128-token/512-frame wraparound) on real speech
        cpu.reset_with_seed(0x9988_7766_5544_3322);
        gpu.reset_with_seed(0x9988_7766_5544_3322);
        cpu.set_silence_optimization(false);
        gpu.set_silence_optimization(false);
        cpu.set_kv_noise_guard(false);
        gpu.set_kv_noise_guard(false);
        let manual_params = ConversionParams {
            auto_pitch: false,
            pitch_semitones: 6.0,
            conversion_strength: 0.0,
            ..Default::default()
        };
        let mut cpu_tail = Vec::with_capacity(40 * OUT_HOP_SAMPLES);
        let mut gpu_tail = Vec::with_capacity(40 * OUT_HOP_SAMPLES);
        for h in 0..540usize {
            let off = (h * IN_HOP_SAMPLES) % (speech.len() - IN_HOP_SAMPLES);
            let hop_in = &speech[off..off + IN_HOP_SAMPLES];
            let mut out_cpu = [0.0f32; OUT_HOP_SAMPLES];
            let mut out_gpu = [0.0f32; OUT_HOP_SAMPLES];
            cpu.process_hop(hop_in, &manual_params, &mut out_cpu).unwrap();
            gpu.process_hop(hop_in, &manual_params, &mut out_gpu).unwrap();
            if h >= 500 {
                cpu_tail.extend_from_slice(&out_cpu);
                gpu_tail.extend_from_slice(&out_gpu);
            }
        }
        let (t_max, t_snr, t_cos) = compute_parity_metrics(&cpu_tail, &gpu_tail);
        println!(
            "Long-stream past 5.12s (hops 500..540, cap=256 sinks=4) CPU vs GPU parity: max_abs={t_max:.6}, SNR={t_snr:.2} dB, cos={t_cos:.6}"
        );
        assert!(t_cos > 0.99999, "Long-stream KV CPU vs GPU cosine_sim too low: {t_cos}");
        assert!(t_snr > 65.0, "Long-stream KV CPU vs GPU SNR too low: {t_snr:.2} dB");
    }

    #[test]
    fn create_converter_auto_cpu_and_manual_gpu_paths() {
        let model = Arc::new(BeatriceModel::synthetic_for_testing(2));
        let hop_in = [0.05f32; IN_HOP_SAMPLES];
        let mut out = [0.0f32; OUT_HOP_SAMPLES];
        let params = ConversionParams {
            pitch_semitones: -4.0,
            auto_pitch: false,
            formant_shift: -0.75,
            conversion_strength: 0.75,
            speaker_id: 1,
            silence_gate_active: false,
        };

        // Auto path
        let mut auto_conv =
            create_converter(Arc::clone(&model), BackendKind::Auto, CpuConfig::default())
                .expect("Auto converter");
        auto_conv.process_hop(&hop_in, &params, &mut out).unwrap();
        assert!(out.iter().all(|s| s.is_finite()));

        // Explicit CPU path
        let mut cpu_conv =
            create_converter(Arc::clone(&model), BackendKind::Cpu, CpuConfig::default())
                .expect("CPU converter");
        assert!(cpu_conv.active_backend_name().contains("CPU"));
        cpu_conv.process_hop(&hop_in, &params, &mut out).unwrap();
        assert!(out.iter().all(|s| s.is_finite()));

        // Explicit Manual GPU 0 path (runs when a supported Vulkan GPU is present)
        if has_supported_gpu() {
            let mut gpu_conv = create_converter(
                Arc::clone(&model),
                BackendKind::Gpu { device_index: 0 },
                CpuConfig::default(),
            )
            .expect("Manual GPU 0 converter");
            assert!(gpu_conv.active_backend_name().contains("GPU"));
            gpu_conv.process_hop(&hop_in, &params, &mut out).unwrap();
            assert!(out.iter().all(|s| s.is_finite()));
        }
    }

    #[test]
    fn runtime_device_lost_and_unavailable_gpu_gracefully_fall_back_to_cpu() {
        let model = Arc::new(BeatriceModel::synthetic_for_testing(1));

        // 1. Out-of-range GPU index -> init fallback to CPU with clear reason
        let mut init_fb = create_resilient_converter(
            Arc::clone(&model),
            BackendKind::Gpu { device_index: 99 },
            CpuConfig::default(),
        )
        .expect("init fallback should succeed on CPU");
        assert!(!init_fb.is_using_gpu());
        assert!(init_fb.fallback_reason().is_some());
        assert!(init_fb.active_backend_name().contains("GPU fallback"));

        let hop_in = [0.0f32; IN_HOP_SAMPLES];
        let mut hop_out = [0.0f32; OUT_HOP_SAMPLES];
        init_fb
            .process_hop(&hop_in, &ConversionParams::default(), &mut hop_out)
            .unwrap();
        assert!(hop_out.iter().all(|s| s.is_finite()));

        // 2. Runtime Vulkan device loss -> seamless fallback to CPU on the exact failing hop!
        if !has_supported_gpu() {
            println!("Skipping runtime Vulkan device-lost subtest (no supported Vulkan GPU)");
            return;
        }
        let gpu = GpuBeatriceConverter::from_model(0, Arc::clone(&model)).expect("open GPU 0");
        gpu.gpu_context()
            .force_device_lost_for_test("Simulated Vulkan VK_ERROR_DEVICE_LOST");

        let fb_model = Arc::clone(&model);
        let mut resilient = ResilientGpuConverter::from_gpu_with_fallback(
            Box::new(gpu),
            Box::new(move || {
                Ok(Box::new(CpuConverter::new(
                    Arc::clone(&fb_model),
                    CpuConfig::default(),
                )?))
            }),
        );
        assert!(resilient.is_using_gpu());
        resilient
            .process_hop(&hop_in, &ConversionParams::default(), &mut hop_out)
            .expect("Expected transparent fallback to CPU without crash");
        assert!(!resilient.is_using_gpu());
        assert!(resilient.fallback_reason().unwrap().contains("VK_ERROR_DEVICE_LOST"));
        assert!(resilient.active_backend_name().contains("GPU fallback"));
    }

    #[test]
    fn silence_optimization_skips_gpu_work_and_wakes_smoothly() {
        if !has_supported_gpu() {
            println!("Skipping hardware GPU silence-optimization test (no supported Vulkan GPU)");
            return;
        }
        let model = Arc::new(BeatriceModel::synthetic_for_testing(1));
        let mut gpu = GpuBeatriceConverter::from_model(0, model).expect("open GPU 0");

        let silent_in = [0.0f32; IN_HOP_SAMPLES];
        let mut out = [0.0f32; OUT_HOP_SAMPLES];
        let silent_params = ConversionParams {
            silence_gate_active: true,
            ..Default::default()
        };

        // 50 hops = 500 ms conversational pause: must stay 100% warm (no cold-start choppiness!)
        for _ in 0..50 {
            gpu.process_hop(&silent_in, &silent_params, &mut out).unwrap();
        }
        assert!(
            !gpu.is_in_silence_sleep(),
            "GPU must stay warm across a 500 ms conversational pause"
        );

        // Continue past SILENCE_HANGOVER_HOPS (150 hops = 1.5 s) -> enters deep sleep cleanly
        for _ in 50..=nextvc_infer_cpu::SILENCE_HANGOVER_HOPS {
            gpu.process_hop(&silent_in, &silent_params, &mut out).unwrap();
        }
        assert!(
            gpu.is_in_silence_sleep(),
            "GPU must enter deep-sleep after 1.5 s of continuous silence"
        );

        let t0 = Instant::now();
        gpu.process_hop(&silent_in, &silent_params, &mut out).unwrap();
        let sleep_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("GPU silence-sleep hop latency: {sleep_ms:.4} ms");
        assert!(sleep_ms < 1.0, "Silence sleep should skip GPU submit (< 1ms)");

        // Wake up smoothly with 128-sample (5.33 ms) cosine fade-in and zero onset pop
        let speech_in: Vec<f32> = (0..IN_HOP_SAMPLES)
            .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 200.0 * i as f32 / 16000.0).sin())
            .collect();
        gpu.process_hop(&speech_in, &ConversionParams::default(), &mut out)
            .unwrap();
        assert!(!gpu.is_in_silence_sleep());
        assert_eq!(out[0], 0.0, "Wake fade-in must start smoothly at 0.0");
        assert!(out.iter().all(|s| s.is_finite()));
    }
}
