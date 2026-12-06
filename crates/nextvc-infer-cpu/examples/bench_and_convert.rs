//! Benchmark and real-speech verification utility for `nextvc-infer-cpu`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use nextvc_core::{ConversionParams, CpuConfig, StreamingVoiceConverter};
use nextvc_infer_cpu::{BeatriceModel, CpuConverter, IN_HOP_LENGTH, OUT_HOP_LENGTH, OUT_SAMPLE_RATE};

fn read_wav_mono_f32(path: &Path) -> (u32, Vec<f32>) {
    let bytes = fs::read(path).expect("failed to read wav");
    assert!(&bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE");
    let mut pos = 12;
    let mut audio_format = 1u16;
    let mut channels = 1u16;
    let mut sample_rate = 16000u32;
    let mut bits_per_sample = 16u16;
    let mut data_slice: &[u8] = &[];

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &bytes[pos + 8..(pos + 8 + sz).min(bytes.len())];
        if id == b"fmt " {
            audio_format = u16::from_le_bytes(body[0..2].try_into().unwrap());
            channels = u16::from_le_bytes(body[2..4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(body[14..16].try_into().unwrap());
        } else if id == b"data" {
            data_slice = body;
            break;
        }
        pos += 8 + sz + (sz & 1);
    }

    let ch = channels as usize;
    let mut out = Vec::new();
    match (audio_format, bits_per_sample) {
        (1, 16) => {
            for frame in data_slice.chunks_exact(2 * ch) {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let s = i16::from_le_bytes([frame[2 * c], frame[2 * c + 1]]);
                    sum += s as f32 / 32768.0;
                }
                out.push(sum / ch as f32);
            }
        }
        (3, 32) => {
            for frame in data_slice.chunks_exact(4 * ch) {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let s = f32::from_le_bytes(frame[4 * c..4 * c + 4].try_into().unwrap());
                    sum += s;
                }
                out.push(sum / ch as f32);
            }
        }
        other => panic!("Unsupported WAV format: {other:?}"),
    }
    (sample_rate, out)
}

fn write_wav_pcm16(path: &Path, sample_rate: u32, samples: &[f32]) {
    let data_bytes = (samples.len() * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0).round() as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path, buf).expect("failed to write wav");
}

fn read_vm_rss_mb() -> f32 {
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kb: f32 = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0.0);
                return kb / 1024.0;
            }
        }
    }
    0.0
}

fn bench_config(model: &Arc<BeatriceModel>, speech: &[f32], cfg: CpuConfig, hops: usize) -> (f64, f64, f64, f32) {
    let mut conv = CpuConverter::new(Arc::clone(model), cfg).expect("init converter");
    conv.set_silence_optimization(false);
    let params = ConversionParams::default();
    let mut out = [0.0f32; OUT_HOP_LENGTH];

    // Warmup 10 hops
    for h in 0..10 {
        let start = (h * IN_HOP_LENGTH) % (speech.len() - IN_HOP_LENGTH);
        conv.process_hop(&speech[start..start + IN_HOP_LENGTH], &params, &mut out)
            .unwrap();
    }

    let mut times_ms = Vec::with_capacity(hops);
    for h in 0..hops {
        let start = ((h + 10) * IN_HOP_LENGTH) % (speech.len() - IN_HOP_LENGTH);
        let t0 = Instant::now();
        conv.process_hop(&speech[start..start + IN_HOP_LENGTH], &params, &mut out)
            .unwrap();
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    let rss = read_vm_rss_mb();
    times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = times_ms.iter().sum::<f64>() / times_ms.len() as f64;
    let p50 = times_ms[times_ms.len() / 2];
    let p95 = times_ms[(times_ms.len() * 95) / 100];
    println!(
        "{:<28} | mean={:.2} ms | p50={:.2} ms | p95={:.2} ms | RTF={:.3} | VmRSS={:.1} MB",
        conv.active_backend_name(),
        mean,
        p50,
        p95,
        mean / 10.0,
        rss
    );
    (mean, p50, p95, rss)
}

fn convert_wav(
    model: &Arc<BeatriceModel>,
    input_wav: &Path,
    output_wav: &Path,
    params: ConversionParams,
) {
    let (sr, samples) = read_wav_mono_f32(input_wav);
    assert_eq!(sr, 16000, "expected 16kHz input");
    let mut conv = CpuConverter::new(
        Arc::clone(model),
        CpuConfig {
            threads: 2,
            core_affinity: None,
            avx2_available: true,
            force_scalar: false,
        },
    )
    .unwrap();
    conv.set_silence_optimization(false);

    let n_hops = samples.len() / IN_HOP_LENGTH;
    let mut out_all = Vec::with_capacity(n_hops * OUT_HOP_LENGTH);
    let mut hop_out = [0.0f32; OUT_HOP_LENGTH];
    for h in 0..n_hops {
        let hop_in = &samples[h * IN_HOP_LENGTH..(h + 1) * IN_HOP_LENGTH];
        conv.process_hop(hop_in, &params, &mut hop_out).unwrap();
        out_all.extend_from_slice(&hop_out);
    }

    let peak = out_all.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let rms = (out_all.iter().map(|&x| x * x).sum::<f32>() / out_all.len() as f32).sqrt();
    let non_finite = out_all.iter().filter(|x| !x.is_finite()).count();
    write_wav_pcm16(output_wav, OUT_SAMPLE_RATE, &out_all);
    println!(
        "Converted {} -> {} ({:.2}s, peak={:.3}, rms={:.3}, non_finite={})",
        input_wav.file_name().unwrap().to_string_lossy(),
        output_wav.display(),
        out_all.len() as f32 / OUT_SAMPLE_RATE as f32,
        peak,
        rms,
        non_finite
    );
}

fn main() {
    let voices_root = PathBuf::from("/home/marvin/Dokumente/nextvc/assets/voices");
    let fixtures_root = PathBuf::from("/home/marvin/Dokumente/nextvc/qa/fixtures");
    let out_dir = PathBuf::from(
        "/home/marvin/.gemini/antigravity/brain/b89e1f6f-85ea-477b-aa21-a107110e5786/scratch/audio_eval",
    );
    fs::create_dir_all(&out_dir).unwrap();

    println!("=== Validating all 4 bundled Beatrice v2 voices ===");
    for name in ["claire", "elena", "marcus", "liam"] {
        let dir = voices_root.join(name);
        let m = BeatriceModel::load_from_dir(&dir).expect("failed to load voice");
        println!(
            "  Loaded {:<8}: version={}, speakers={}, avg_pitch={:.1}, weights={:.2} MB, vq_populated={}",
            name,
            m.manifest.version,
            m.speaker_count(),
            m.manifest.voices[0].average_pitch,
            m.weight_bytes() as f64 / (1024.0 * 1024.0),
            m.speaker_embeddings.has_populated_vq(0)
        );
    }

    let claire = Arc::new(BeatriceModel::load_from_dir(&voices_root.join("claire")).unwrap());
    let marcus = Arc::new(BeatriceModel::load_from_dir(&voices_root.join("marcus")).unwrap());

    let (_, male_speech) = read_wav_mono_f32(&fixtures_root.join("male_speech_16k.wav"));

    println!("\n=== CPU Benchmarks on Intel Core i5-6360U (100 hops = 1.0s audio) ===");
    let (avx_1t, _, _, _) = bench_config(
        &claire,
        &male_speech,
        CpuConfig {
            threads: 1,
            core_affinity: None,
            avx2_available: true,
            force_scalar: false,
        },
        100,
    );
    let (avx_2t, _, _, _) = bench_config(
        &claire,
        &male_speech,
        CpuConfig {
            threads: 2,
            core_affinity: None,
            avx2_available: true,
            force_scalar: false,
        },
        100,
    );
    let (_avx_4t, _, _, _) = bench_config(
        &claire,
        &male_speech,
        CpuConfig {
            threads: 4,
            core_affinity: None,
            avx2_available: true,
            force_scalar: false,
        },
        100,
    );
    let (sca_1t, _, _, _) = bench_config(
        &claire,
        &male_speech,
        CpuConfig {
            threads: 1,
            core_affinity: None,
            avx2_available: false,
            force_scalar: true,
        },
        50,
    );
    let (sca_2t, _, _, _) = bench_config(
        &claire,
        &male_speech,
        CpuConfig {
            threads: 2,
            core_affinity: None,
            avx2_available: false,
            force_scalar: true,
        },
        50,
    );

    println!(
        "\nAVX2 speedup vs Scalar: 1T={:.2}x, 2T={:.2}x | 2T scaling vs 1T (AVX2)={:.2}x",
        sca_1t / avx_1t,
        sca_2t / avx_2t,
        avx_1t / avx_2t
    );

    // Silence deep-sleep benchmark
    let mut conv = CpuConverter::new(
        Arc::clone(&claire),
        CpuConfig {
            threads: 2,
            core_affinity: None,
            avx2_available: true,
            force_scalar: false,
        },
    )
    .unwrap();
    let silent = [0.0f32; IN_HOP_LENGTH];
    let mut out = [0.0f32; OUT_HOP_LENGTH];
    let sp = ConversionParams {
        silence_gate_active: true,
        ..Default::default()
    };
    for _ in 0..20 {
        conv.process_hop(&silent, &sp, &mut out).unwrap();
    }
    let t0 = Instant::now();
    for _ in 0..1000 {
        conv.process_hop(&silent, &sp, &mut out).unwrap();
    }
    let silence_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / 1000.0;
    println!("Silence deep-sleep latency: {:.2} us/hop (RTF={:.5})", silence_us, silence_us / 10_000.0);

    // Real-speech conversions for audio listening verification
    println!("\n=== Real-Speech Conversions ===");
    convert_wav(
        &claire,
        &fixtures_root.join("male_speech_16k.wav"),
        &out_dir.join("male_to_claire_plus10st.wav"),
        ConversionParams {
            pitch_semitones: 10.0,
            auto_pitch: false,
            formant_shift: 0.0,
            conversion_strength: 1.0,
            speaker_id: 0,
            silence_gate_active: false,
        },
    );
    convert_wav(
        &claire,
        &fixtures_root.join("male_speech_16k.wav"),
        &out_dir.join("male_to_claire_auto_pitch.wav"),
        ConversionParams {
            pitch_semitones: 0.0,
            auto_pitch: true,
            formant_shift: 0.0,
            conversion_strength: 1.0,
            speaker_id: 0,
            silence_gate_active: false,
        },
    );
    convert_wav(
        &marcus,
        &fixtures_root.join("female_speech_16k.wav"),
        &out_dir.join("female_to_marcus_minus8st.wav"),
        ConversionParams {
            pitch_semitones: -8.0,
            auto_pitch: false,
            formant_shift: 0.0,
            conversion_strength: 1.0,
            speaker_id: 0,
            silence_gate_active: false,
        },
    );
    convert_wav(
        &marcus,
        &fixtures_root.join("female_speech_16k.wav"),
        &out_dir.join("female_to_marcus_auto_pitch.wav"),
        ConversionParams {
            pitch_semitones: 0.0,
            auto_pitch: true,
            formant_shift: 0.0,
            conversion_strength: 1.0,
            speaker_id: 0,
            silence_gate_active: false,
        },
    );
}
