use std::f32::consts::TAU;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use nextvc_audio::{
    db_to_linear, linear_to_db, process_buffer_for_qa, resolve_physical_input_device,
    resolve_physical_output_device, AtomicLevelMeter, AudioBackendType, AudioEngine,
    AudioEngineOptions, CrossfadeController, GainSmoother, HighPassFilter, LevelMeterProcessor,
    MixMode, ModelSwitchPhase, NoiseGate, NoiseSuppressor, OfflineAudioPipeline,
    PostVocoderPolish, ResamplerQuality, SoftKneeLimiter, StreamingResampler, UnderrunSmoother,
    VocalAutoLeveler, LIMITER_CEILING_LINEAR,
};
use nextvc_core::{
    AudioConfig, ConversionParams, EngineStatus, NextVCError, PerformancePreset, Result,
    StreamingVoiceConverter,
};

/// Mock Beatrice v2-shaped streaming converter (16 kHz in, hop 160 -> 24 kHz out, hop 240).
/// Generates a clean phase-continuous tone (at `tone_hz`) modulated by input RMS energy,
/// or passes resampled input directly when `tone_hz == 0.0`.
struct MockBeatriceConverter {
    tone_hz: f32,
    phase: f32,
    backend_name: &'static str,
    live_counter: Option<Arc<AtomicUsize>>,
    saw_silence_gate: Arc<AtomicBool>,
}

impl MockBeatriceConverter {
    fn new(tone_hz: f32) -> Self {
        Self {
            tone_hz,
            phase: 0.0,
            backend_name: "Mock-CPU",
            live_counter: None,
            saw_silence_gate: Arc::new(AtomicBool::new(false)),
        }
    }

    fn tracked(
        tone_hz: f32,
        live_counter: Arc<AtomicUsize>,
        max_observed_live: Arc<AtomicUsize>,
    ) -> Self {
        let now_live = live_counter.fetch_add(1, Ordering::SeqCst) + 1;
        max_observed_live.fetch_max(now_live, Ordering::SeqCst);
        Self {
            tone_hz,
            phase: 0.0,
            backend_name: "Mock-Tracked",
            live_counter: Some(live_counter),
            saw_silence_gate: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl Drop for MockBeatriceConverter {
    fn drop(&mut self) {
        if let Some(c) = &self.live_counter {
            c.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

impl StreamingVoiceConverter for MockBeatriceConverter {
    fn process_hop(
        &mut self,
        input: &[f32],
        params: &ConversionParams,
        output: &mut [f32],
    ) -> Result<()> {
        assert_eq!(input.len(), 160);
        assert_eq!(output.len(), 240);
        if params.silence_gate_active {
            self.saw_silence_gate.store(true, Ordering::Relaxed);
            output.fill(0.0);
            return Ok(());
        }

        if self.tone_hz <= 0.0 {
            // Simple linear upsample 160 -> 240 (1.5x)
            for (i, out) in output.iter_mut().enumerate() {
                let pos = (i as f32) * (160.0 / 240.0);
                let idx = (pos as usize).min(158);
                let frac = pos - idx as f32;
                *out = input[idx] * (1.0 - frac) + input[idx + 1] * frac;
            }
        } else {
            let energy = (input.iter().map(|s| s * s).sum::<f32>() / input.len() as f32).sqrt();
            let amp = (energy * 1.414).min(0.6);
            let step = TAU * self.tone_hz / 24_000.0;
            for out in output.iter_mut() {
                *out = self.phase.sin() * amp;
                self.phase = (self.phase + step) % TAU;
            }
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.phase = 0.0;
    }

    fn input_sample_rate(&self) -> u32 {
        16_000
    }

    fn output_sample_rate(&self) -> u32 {
        24_000
    }

    fn input_hop_samples(&self) -> usize {
        160
    }

    fn output_hop_samples(&self) -> usize {
        240
    }

    fn active_backend_name(&self) -> &str {
        self.backend_name
    }
}

fn generate_sine(freq_hz: f32, sample_rate: u32, num_samples: usize, amp: f32) -> Vec<f32> {
    (0..num_samples)
        .map(|i| amp * (TAU * freq_hz * i as f32 / sample_rate as f32).sin())
        .collect()
}

fn max_second_derivative(samples: &[f32]) -> f32 {
    if samples.len() < 3 {
        return 0.0;
    }
    let mut max_d2 = 0.0_f32;
    for w in samples.windows(3) {
        let d2 = (w[2] - 2.0 * w[1] + w[0]).abs();
        if d2 > max_d2 {
            max_d2 = d2;
        }
    }
    max_d2
}

#[test]
fn test_gain_smoother_ramping_and_clamping() {
    let mut gain = GainSmoother::new(48_000, 10.0, 0.0);
    assert!((gain.current_linear() - 1.0).abs() < 1e-5);

    // Clamp above +24 dB
    gain.set_target_db(40.0);
    let mut buf = vec![1.0_f32; 960];
    gain.process_in_place(&mut buf);
    let expected_max = db_to_linear(24.0);
    assert!((buf[959] - expected_max).abs() < 1e-3);
    // Smooth monotonic ramp across first 480 samples (zero jump!)
    for i in 1..480 {
        assert!(buf[i] >= buf[i - 1] - 1e-5);
        assert!((buf[i] - buf[i - 1]).abs() < 0.05);
    }

    // Clamp below -24 dB
    gain.set_immediate_db(-60.0);
    assert!((gain.current_linear() - db_to_linear(-24.0)).abs() < 1e-5);
}

#[test]
fn test_noise_gate_hysteresis_and_silence_hint() {
    let mut gate = NoiseGate::new(48_000, true, -30.0);
    assert!(!gate.is_open());

    // 1. Sustained quiet noise (-60 dBFS) stays closed and triggers silence_gate_active (>350 ms delay)
    let mut quiet = generate_sine(200.0, 48_000, 24_000, db_to_linear(-60.0));
    gate.process_in_place(&mut quiet);
    assert!(!gate.is_open());
    assert!(gate.silence_gate_active());
    let quiet_rms = (quiet.iter().map(|s| s * s).sum::<f32>() / quiet.len() as f32).sqrt();
    assert!(quiet_rms < 1e-4, "Quiet signal should be attenuated, got {quiet_rms}");

    // 2. Loud speech (-12 dBFS) opens gate immediately & clears silence_gate_active
    let mut speech = generate_sine(300.0, 48_000, 2400, db_to_linear(-12.0));
    gate.process_in_place(&mut speech);
    assert!(gate.is_open());
    assert!(!gate.silence_gate_active());
    let tail_rms = (speech[1200..].iter().map(|s| s * s).sum::<f32>() / 1200.0).sqrt();
    assert!(tail_rms > 0.15, "Speech should pass cleanly, got {tail_rms}");

    // 3. Quiet consonant inside hysteresis band (-34 dBFS, between -30 open and -36 close)
    //    must keep gate cleanly OPEN without chattering!
    let mut consonant = generate_sine(300.0, 48_000, 9600, db_to_linear(-34.0));
    gate.process_in_place(&mut consonant);
    assert!(gate.is_open(), "Hysteresis band must prevent gate chattering");

    // 4. Drop back to silence for 1.2 s -> closes smoothly after 280 ms hold + silky release + 350 ms delay
    let mut silence = vec![0.0_f32; 57_600];
    gate.process_in_place(&mut silence);
    assert!(!gate.is_open());
    assert!(gate.silence_gate_active());
}

#[test]
fn test_noise_suppressor_48k_arbitrary_blocks() {
    let mut ns = NoiseSuppressor::new(true);
    let mut signal = generate_sine(300.0, 48_000, 4800, 0.25);

    // Feed irregular block sizes (not multiples of 480) to verify zero-alloc FIFO alignment
    for chunk in signal.chunks_mut(137) {
        ns.process_in_place(chunk);
    }

    assert!(signal.iter().all(|s| s.is_finite()));
    let tail_energy: f32 = signal[960..].iter().map(|s| s * s).sum();
    assert!(tail_energy > 0.01, "Denoised speech-band tone should remain audible");

    // Toggle off smoothly
    ns.set_enabled(false);
    let mut tail = generate_sine(300.0, 48_000, 2400, 0.25);
    ns.process_in_place(&mut tail);
    assert!(tail.iter().all(|s| s.is_finite()));
    assert_eq!(ns.latency_samples(), 0);
}

#[test]
fn test_soft_knee_limiter_strict_ceiling_and_nan_safety() {
    let mut limiter = SoftKneeLimiter::new(48_000, true);
    let mut hot = generate_sine(440.0, 48_000, 9600, 12.0); // +21.5 dBFS extreme overdrive
    hot[500] = f32::NAN;
    hot[501] = f32::INFINITY;
    hot[502] = f32::NEG_INFINITY;

    limiter.process_in_place(&mut hot);

    for (i, &s) in hot.iter().enumerate() {
        assert!(s.is_finite(), "Non-finite sample at {i}: {s}");
        assert!(
            s.abs() <= LIMITER_CEILING_LINEAR + 1e-6,
            "Limiter exceeded -0.1 dBFS ceiling at {i}: {s}"
        );
    }
    let peak_db = linear_to_db(hot.iter().map(|s| s.abs()).fold(0.0_f32, f32::max));
    assert!(peak_db <= -0.099, "Peak dBFS must be <= -0.1 dBFS, got {peak_db}");
}

#[test]
fn test_level_meter_accuracy_and_atomic_transport() {
    let atomic = AtomicLevelMeter::new();
    let mut proc = LevelMeterProcessor::new(48_000);

    // Full-scale 1 kHz sine: peak ~= 0 dBFS, RMS ~= -3.01 dBFS
    let sine = generate_sine(1000.0, 48_000, 24_000, 1.0);
    for chunk in sine.chunks(480) {
        let snap = proc.process(chunk);
        atomic.store(snap.peak_db, snap.rms_db);
    }
    let loaded = atomic.load();
    assert!(loaded.peak_db > -0.2 && loaded.peak_db <= 0.0, "peak={}", loaded.peak_db);
    assert!(
        (loaded.rms_db - (-3.01)).abs() < 0.4,
        "Expected RMS near -3.01 dBFS, got {}",
        loaded.rms_db
    );

    // Feed silence -> peak decays ballistically after hold window
    let silence = vec![0.0_f32; 48_000];
    for chunk in silence.chunks(480) {
        let snap = proc.process(chunk);
        atomic.store(snap.peak_db, snap.rms_db);
    }
    let decayed = atomic.load();
    assert!(decayed.peak_db < -15.0, "Expected ballistic decay, got {}", decayed.peak_db);
    assert!(decayed.rms_db < -40.0, "Expected RMS decay, got {}", decayed.rms_db);
}

#[test]
fn test_streaming_resampler_arbitrary_rates() {
    for &(in_sr, out_sr) in &[
        (48_000, 16_000),
        (24_000, 48_000),
        (44_100, 48_000),
        (96_000, 48_000),
        (48_000, 48_000),
    ] {
        let mut r = StreamingResampler::new(in_sr, out_sr, 120, ResamplerQuality::Balanced)
            .expect("resampler init");
        let input = generate_sine(440.0, in_sr, in_sr as usize / 2, 0.5);
        let mut out = Vec::with_capacity(out_sr as usize);
        for chunk in input.chunks(240) {
            r.process(chunk, &mut out).expect("resample");
        }
        let expected = (input.len() as f64 * out_sr as f64 / in_sr as f64) as usize;
        assert!(
            out.len().abs_diff(expected) < 512,
            "{in_sr}->{out_sr}: expected ~{expected}, got {}",
            out.len()
        );
        assert!(out.iter().all(|s| s.is_finite()));
        let peak = out.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        assert!(peak > 0.4 && peak < 0.6, "{in_sr}->{out_sr}: unexpected peak {peak}");
    }
}

#[test]
fn test_crossfade_zero_raw_mic_leakage_during_model_switch() {
    let mut cf = CrossfadeController::new(48_000, MixMode::Converted);
    cf.begin_model_switch();

    // Run 15 ms (720 samples) -> fade-out (10 ms = 480 samples) finishes cleanly to silence
    for i in 0..720 {
        let out = cf.mix_sample(0.95, 0.4); // loud 0.95 raw mic MUST NEVER leak!
        if i >= 480 {
            assert_eq!(out, 0.0, "Post-fadeout sample {i} must be strict 0.0 silence");
        }
    }
    assert!(cf.ready_to_unload_old_model());
    assert_eq!(cf.switch_phase(), ModelSwitchPhase::SilentWaitingUnload);

    // Loading phase: strictly 0.0 regardless of loud raw mic!
    cf.mark_loading();
    for _ in 0..4800 {
        let out = cf.mix_sample(0.99, 0.99);
        assert_eq!(out, 0.0, "Raw mic leaked during SilentLoading!");
    }

    // Load failure: stays strictly 0.0 muted!
    cf.finish_model_switch_err();
    for _ in 0..2400 {
        let out = cf.mix_sample(0.99, 0.99);
        assert_eq!(out, 0.0, "Raw mic leaked during FailedMuted!");
    }

    // Recovery: smooth 15 ms fade-in back to converted audio
    cf.finish_model_switch_ok();
    let mut fade_in = Vec::with_capacity(800);
    for _ in 0..800 {
        fade_in.push(cf.mix_sample(0.99, 0.5));
    }
    assert_eq!(cf.switch_phase(), ModelSwitchPhase::Normal);
    assert!((fade_in[799] - 0.5).abs() < 1e-5);
    assert!(max_second_derivative(&fade_in) < 0.01, "Fade-in must be smooth");
}

#[test]
fn test_offline_qa_pipeline_conversion_bypass_and_zero_leakage() {
    let mut cfg = AudioConfig::default();
    cfg.noise_suppression = false;
    cfg.noise_gate_enabled = false;
    cfg.conversion_enabled = true;
    cfg.buffer_preset = PerformancePreset::Balanced;

    // 1. Full 48k -> 16k -> Beatrice mock (hop 160->240) -> 48k conversion
    let input = generate_sine(220.0, 48_000, 48_000, 0.5);
    let res = process_buffer_for_qa(
        &input,
        48_000,
        48_000,
        &cfg,
        &ConversionParams::default(),
        Some(Box::new(MockBeatriceConverter::new(440.0))),
    )
    .expect("qa process");

    assert_eq!(res.non_finite_count, 0);
    assert!(res.peak_abs > 0.2 && res.peak_abs <= LIMITER_CEILING_LINEAR + 1e-5);
    assert!(res.hops_executed >= 95, "Expected ~100 hops in 1s, got {}", res.hops_executed);
    assert!(
        res.algorithmic_latency_ms < 30.0,
        "Audio DSP + resampler overhead should be low (<30ms), got {:.2} ms",
        res.algorithmic_latency_ms
    );

    // Check smooth hop boundaries (no clicks in steady-state region)
    let steady = &res.output[4800..res.output.len() - 480];
    let d2 = max_second_derivative(steady);
    assert!(d2 < 0.05, "Detected hop boundary click/discontinuity: max d2 = {d2}");

    // 2. Bypass mode preserves full 48 kHz bandwidth (18 kHz tone above 16 kHz Nyquist!)
    let mut bypass_cfg = cfg.clone();
    bypass_cfg.conversion_enabled = false;
    let hi_tone = generate_sine(18_000.0, 48_000, 24_000, 0.4);
    let bypass_res = process_buffer_for_qa(
        &hi_tone,
        48_000,
        48_000,
        &bypass_cfg,
        &ConversionParams::default(),
        Some(Box::new(MockBeatriceConverter::new(440.0))),
    )
    .expect("bypass qa");
    let bypass_tail_peak = bypass_res.output[4800..]
        .iter()
        .map(|s| s.abs())
        .fold(0.0_f32, f32::max);
    assert!(
        bypass_tail_peak > 0.35,
        "Bypass mode must preserve full 48 kHz bandwidth (18 kHz tone), got peak {bypass_tail_peak}"
    );

    // 3. Scripted mid-stream model switch inside OfflineAudioPipeline: ZERO raw mic leakage!
    let mut offline = OfflineAudioPipeline::new(
        48_000,
        48_000,
        cfg.clone(),
        ConversionParams::default(),
        Some(Box::new(MockBeatriceConverter::new(440.0))),
    )
    .expect("offline init");

    let loud_raw = generate_sine(1000.0, 48_000, 480, 0.8);
    let mut out = Vec::with_capacity(24_000);
    // Warm up 100 ms
    for _ in 0..10 {
        offline.process_chunk(&loud_raw, &mut out).unwrap();
    }
    // Begin model switch
    offline.pipeline_mut().crossfade_mut().begin_model_switch();
    // Run 30 ms fade-out
    for _ in 0..3 {
        offline.process_chunk(&loud_raw, &mut out).unwrap();
    }
    assert!(offline.pipeline_mut().crossfade().ready_to_unload_old_model());
    let _old = offline.pipeline_mut().take_converter();
    offline.pipeline_mut().crossfade_mut().mark_loading();

    let silent_start = out.len();
    // Run 100 ms while loading with loud 0.8 raw mic input
    for _ in 0..10 {
        offline.process_chunk(&loud_raw, &mut out).unwrap();
    }
    let silent_end = out.len();
    // Skip first ~96 samples of limiter lookahead tail from fade-out, verify strict 0.0 silence!
    let silent_region = &out[(silent_start + 120)..silent_end];
    let leak_peak = silent_region.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
    assert!(
        leak_peak < 1e-6,
        "Raw microphone leaked during model switch! peak={leak_peak}"
    );
}

#[test]
fn test_underrun_smoother_clickless_recovery() {
    let (mut prod, mut cons) = rtrb::RingBuffer::<f32>::new(256);
    let mut smoother = UnderrunSmoother::new();

    for i in 0..100 {
        prod.push((i as f32 * 0.1).sin() * 0.7).unwrap();
    }

    let mut out = Vec::new();
    let mut xruns = 0;
    // Drain all 100 samples + 100 underrun samples
    for _ in 0..200 {
        let (s, started) = smoother.next_sample(&mut cons);
        if started {
            xruns += 1;
        }
        out.push(s);
    }
    assert_eq!(xruns, 1, "Contiguous underrun should count as 1 xrun event");
    assert!(out[199].abs() < 1e-4, "Underrun must decay smoothly to 0.0");

    // Push resumed signal and verify smooth fade-in
    for i in 0..100 {
        prod.push(0.6 * ((i as f32) * 0.05).cos()).unwrap();
    }
    for _ in 0..100 {
        let (s, _) = smoother.next_sample(&mut cons);
        out.push(s);
    }
    // No abrupt jump > 0.12 at underrun or recovery boundaries
    for w in out.windows(2) {
        assert!(
            (w[1] - w[0]).abs() < 0.12,
            "Abrupt step discontinuity detected: {} -> {}",
            w[0],
            w[1]
        );
    }
}

#[test]
fn test_engine_20x_rapid_sequential_model_switching_and_error_recovery() {
    let opts = AudioEngineOptions {
        audio_config: AudioConfig {
            conversion_enabled: true,
            ..AudioConfig::default()
        },
        start_audio_io: false, // Deterministic headless engine stress test
        ..AudioEngineOptions::default()
    };

    let mut engine = AudioEngine::start(opts).expect("engine start");
    let live_models = Arc::new(AtomicUsize::new(0));
    let max_live = Arc::new(AtomicUsize::new(0));

    // Perform 20 sequential model switches; verify old model ALWAYS drops BEFORE new model constructs!
    for i in 0..20usize {
        let lc = Arc::clone(&live_models);
        let ml = Arc::clone(&max_live);
        engine
            .switch_model(
                format!("Voice-{i}"),
                Box::new(move || {
                    Ok(Box::new(MockBeatriceConverter::tracked(
                        300.0 + i as f32 * 10.0,
                        lc,
                        ml,
                    )))
                }),
            )
            .expect("switch_model");

        let deadline = Instant::now() + Duration::from_secs(2);
        while engine.status() != EngineStatus::Converting {
            assert!(
                Instant::now() < deadline,
                "Switch {i} timed out; status={:?}",
                engine.status()
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    assert_eq!(
        max_live.load(Ordering::SeqCst),
        1,
        "At most 1 model may exist in RAM simultaneously during switching!"
    );

    // Inject a failing model load -> must safely report EngineStatus::Error and drop old model
    engine
        .switch_model(
            "CorruptVoice",
            Box::new(|| Err(NextVCError::InvalidModel("corrupt weights".into()))),
        )
        .expect("switch corrupt");

    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        if matches!(engine.status(), EngineStatus::Error { .. }) {
            break;
        }
        assert!(Instant::now() < deadline, "Error state not reported");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(live_models.load(Ordering::SeqCst), 0);

    // Recover from error cleanly with a valid model
    let lc = Arc::clone(&live_models);
    let ml = Arc::clone(&max_live);
    engine
        .switch_model(
            "RecoveredVoice",
            Box::new(move || Ok(Box::new(MockBeatriceConverter::tracked(440.0, lc, ml)))),
        )
        .expect("recover");

    let deadline = Instant::now() + Duration::from_secs(2);
    while engine.status() != EngineStatus::Converting {
        assert!(Instant::now() < deadline, "Recovery timed out");
        std::thread::sleep(Duration::from_millis(5));
    }

    engine.shutdown();
    assert_eq!(live_models.load(Ordering::SeqCst), 0, "Model must be dropped on shutdown");
}

#[test]
fn test_live_pipewire_device_enumeration_and_engine_lifecycle() {
    let (inputs, outputs, backend) = AudioEngine::list_devices();
    println!(
        "Detected backend: {:?}, inputs: {}, outputs: {}",
        backend,
        inputs.len(),
        outputs.len()
    );
    assert_eq!(
        backend,
        AudioBackendType::PulseAudio,
        "Expected PipeWire/PulseAudio backend on host"
    );
    // Verify no monitor sources or NextVC virtual nodes leak into physical mic list
    for dev in &inputs {
        assert!(
            !dev.id.contains(".monitor") && !dev.id.to_ascii_lowercase().contains("nextvc"),
            "Unexpected virtual/monitor input device: {:?}",
            dev
        );
    }
    assert!(!inputs.is_empty(), "Expected at least one host input device");
    assert!(!outputs.is_empty(), "Expected at least one host output device");

    // Start live AudioEngine capturing from default host mic (no virtual mic sink yet -> gracefully handles None)
    let mut engine = AudioEngine::start(AudioEngineOptions {
        audio_config: AudioConfig {
            conversion_enabled: false, // Clean bypass
            monitor_enabled: false,
            ..AudioConfig::default()
        },
        virtual_mic_sink: None,
        start_audio_io: true,
        ..AudioEngineOptions::default()
    })
    .expect("live engine start");

    // Run live for 250 ms and verify telemetry updates cleanly with zero panic
    std::thread::sleep(Duration::from_millis(250));
    let m = engine.metrics();
    assert_eq!(engine.active_io_backend(), Some(AudioBackendType::PulseAudio));
    assert!(m.input_peak_db >= -96.0 && m.input_peak_db <= 0.0);
    assert!(m.output_peak_db >= -96.0 && m.output_peak_db <= 0.0);

    // Clean teardown
    engine.shutdown();
}

#[test]
fn test_mid_stream_bypass_toggle_and_arbitrary_input_rates() {
    // 1. Mid-stream Conversion <-> Bypass <-> Conversion toggle must be click-free
    let mut cfg = AudioConfig::default();
    cfg.noise_suppression = false;
    cfg.noise_gate_enabled = false;
    cfg.conversion_enabled = true;

    let mut offline = OfflineAudioPipeline::new(
        48_000,
        48_000,
        cfg.clone(),
        ConversionParams::default(),
        Some(Box::new(MockBeatriceConverter::new(330.0))),
    )
    .expect("offline init");

    let input = generate_sine(330.0, 48_000, 48_000, 0.4);
    let mut out = Vec::with_capacity(48_000);
    for (idx, chunk) in input.chunks(480).enumerate() {
        if idx == 30 {
            cfg.conversion_enabled = false;
            offline.update_audio_config(cfg.clone()).unwrap();
        } else if idx == 60 {
            cfg.conversion_enabled = true;
            offline.update_audio_config(cfg.clone()).unwrap();
        }
        offline.process_chunk(chunk, &mut out).unwrap();
    }
    assert!(out.iter().all(|s| s.is_finite()));
    let d2_toggle = max_second_derivative(&out[4800..out.len() - 480]);
    assert!(
        d2_toggle < 0.08,
        "Click detected during Conversion <-> Bypass toggle: max d2 = {d2_toggle}"
    );

    // 2. Arbitrary input device rates (44.1 kHz and 96 kHz) -> 48 kHz output
    cfg.conversion_enabled = true;
    for &in_sr in &[44_100_u32, 96_000_u32] {
        let sig = generate_sine(260.0, in_sr, in_sr as usize / 2, 0.5);
        let res = process_buffer_for_qa(
            &sig,
            in_sr,
            48_000,
            &cfg,
            &ConversionParams::default(),
            Some(Box::new(MockBeatriceConverter::new(440.0))),
        )
        .expect("arbitrary sr qa");
        assert_eq!(res.non_finite_count, 0);
        assert!(res.peak_abs > 0.2 && res.peak_abs <= LIMITER_CEILING_LINEAR + 1e-5);
        assert!(res.hops_executed >= 45, "sr={in_sr}: hops={}", res.hops_executed);
    }
}

struct TempNullSinkGuard {
    module_id: String,
    sink_name: String,
}

impl TempNullSinkGuard {
    fn create(sink_name: &str) -> Option<Self> {
        let out = std::process::Command::new("pactl")
            .args([
                "load-module",
                "module-null-sink",
                &format!("sink_name={sink_name}"),
                "rate=48000",
                "channels=2",
            ])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let module_id = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if module_id.is_empty() {
            return None;
        }
        Some(Self {
            module_id,
            sink_name: sink_name.to_string(),
        })
    }
}

impl Drop for TempNullSinkGuard {
    fn drop(&mut self) {
        let _ = std::process::Command::new("pactl")
            .args(["unload-module", &self.module_id])
            .output();
    }
}

#[test]
fn test_live_pipewire_virtual_mic_stream_stays_alive_across_model_switch() {
    let Some(sink) = TempNullSinkGuard::create("nextvc_audio_test_sink") else {
        // Skip only if pactl unavailable in sandboxed environment
        return;
    };
    std::thread::sleep(Duration::from_millis(100));

    let mut engine = AudioEngine::start(AudioEngineOptions {
        audio_config: AudioConfig {
            conversion_enabled: true,
            monitor_enabled: false,
            // Pure-Rust RNNoise (`nnnoiseless`) runs well below 1 ms in --release,
            // while unoptimized -O0 debug builds exceed 10 ms/frame.
            noise_suppression: !cfg!(debug_assertions),
            ..AudioConfig::default()
        },
        virtual_mic_sink: Some(sink.sink_name.clone()),
        virtual_mic_display_name: "NextVC Test Sink".into(),
        start_audio_io: true,
        ..AudioEngineOptions::default()
    })
    .expect("engine start with live sink");

    // Wait for virtual mic playback stream to connect and USB mic to wake from SUSPENDED
    let deadline = Instant::now() + Duration::from_secs(2);
    while !engine.metrics().virtual_mic_active {
        assert!(Instant::now() < deadline, "Virtual mic playback stream did not activate");
        std::thread::sleep(Duration::from_millis(20));
    }
    std::thread::sleep(Duration::from_millis(150));
    let xruns_after_warmup = engine.metrics().xruns;

    // Perform live model switches while streaming and verify virtual mic stays continuously alive!
    for i in 0..3usize {
        engine
            .switch_model(
                format!("LiveVoice-{i}"),
                Box::new(move || {
                    std::thread::sleep(Duration::from_millis(30));
                    Ok(Box::new(MockBeatriceConverter::new(400.0 + i as f32 * 50.0)))
                }),
            )
            .expect("live switch");

        let sw_deadline = Instant::now() + Duration::from_secs(2);
        while engine.status() != EngineStatus::Converting {
            assert!(
                engine.metrics().virtual_mic_active,
                "Virtual mic stream dropped during model switch {i}!"
            );
            assert!(Instant::now() < sw_deadline, "Live model switch {i} timed out");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(engine.metrics().virtual_mic_active);
    }

    let final_m = engine.metrics();
    let steady_xruns = final_m.xruns.saturating_sub(xruns_after_warmup);
    println!(
        "Live PipeWire metrics: backend={:?}, latency={:.1}ms, inference={:.3}ms, steady_xruns={} (warmup={}), vmic_active={}",
        engine.active_io_backend(),
        final_m.latency_ms,
        final_m.inference_ms,
        steady_xruns,
        xruns_after_warmup,
        final_m.virtual_mic_active
    );
    assert!(final_m.virtual_mic_active);
    assert_eq!(steady_xruns, 0, "Expected 0 steady-state xruns across live streaming + 3 model switches");

    engine.shutdown();
    drop(sink);
}

#[test]
fn test_default_device_resolution_prevents_nextvc_self_loop() {
    let resolved_in = resolve_physical_input_device(None);
    if let Some(ref id) = resolved_in {
        assert!(
            !id.to_ascii_lowercase().contains("nextvcvirtual"),
            "Default input must never resolve to NextVCVirtualMic: {id}"
        );
    }
    let redirected_in = resolve_physical_input_device(Some("NextVCVirtualMic"));
    if let Some(ref id) = redirected_in {
        assert!(
            !id.to_ascii_lowercase().contains("nextvcvirtual"),
            "NextVCVirtualMic input must redirect away from self-loop: {id}"
        );
    }

    let resolved_out = resolve_physical_output_device(None);
    if let Some(ref id) = resolved_out {
        assert!(
            !id.to_ascii_lowercase().contains("nextvcvirtual"),
            "Default monitor output must never resolve to NextVCVirtualSink: {id}"
        );
    }
    let redirected_out = resolve_physical_output_device(Some("NextVCVirtualSink"));
    if let Some(ref id) = redirected_out {
        assert!(
            !id.to_ascii_lowercase().contains("nextvcvirtual"),
            "NextVCVirtualSink monitor must redirect away from self-loop: {id}"
        );
    }

    // Explicitly requested non-NextVC test source must be preserved verbatim
    assert_eq!(
        resolve_physical_input_device(Some("QATestMicSource")).as_deref(),
        Some("QATestMicSource")
    );
}

#[test]
fn test_preset_switch_to_quality_resets_resamplers_cleanly() {
    let mut cfg = AudioConfig::default();
    cfg.noise_suppression = false;
    cfg.noise_gate_enabled = false;
    cfg.conversion_enabled = true;
    cfg.buffer_preset = PerformancePreset::Balanced;

    let mut offline = OfflineAudioPipeline::new(
        48_000,
        48_000,
        cfg.clone(),
        ConversionParams::default(),
        Some(Box::new(MockBeatriceConverter::new(440.0))),
    )
    .expect("offline init");

    let input = generate_sine(220.0, 48_000, 48_000, 0.5);
    let mut out = Vec::with_capacity(48_000);
    for (idx, chunk) in input.chunks(480).enumerate() {
        if idx == 30 {
            cfg.buffer_preset = PerformancePreset::Quality;
            offline.update_audio_config(cfg.clone()).unwrap();
        } else if idx == 65 {
            cfg.buffer_preset = PerformancePreset::Eco;
            offline.update_audio_config(cfg.clone()).unwrap();
        }
        offline.process_chunk(chunk, &mut out).unwrap();
    }
    assert!(out.iter().all(|s| s.is_finite()));
    let peak = out.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
    assert!(peak > 0.2 && peak <= LIMITER_CEILING_LINEAR + 1e-5);
}

struct TempRemapSourceGuard {
    module_id: String,
    source_name: String,
}

impl TempRemapSourceGuard {
    fn create(master: &str, source_name: &str) -> Option<Self> {
        let out = std::process::Command::new("pactl")
            .args([
                "load-module",
                "module-remap-source",
                &format!("master={master}"),
                &format!("source_name={source_name}"),
                "rate=48000",
                "channels=1",
            ])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let module_id = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if module_id.is_empty() {
            return None;
        }
        Some(Self {
            module_id,
            source_name: source_name.to_string(),
        })
    }
}

impl Drop for TempRemapSourceGuard {
    fn drop(&mut self) {
        let _ = std::process::Command::new("pactl")
            .args(["unload-module", &self.module_id])
            .output();
    }
}

#[test]
fn test_live_pipewire_end_to_end_speech_conversion_with_monitor_and_quality_preset() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let Some(in_sink) = TempNullSinkGuard::create("ow_e2e_in_sink") else {
        return;
    };
    let Some(in_src) = TempRemapSourceGuard::create("ow_e2e_in_sink.monitor", "ow_e2e_in_src")
    else {
        return;
    };
    let Some(vm_sink) = TempNullSinkGuard::create("ow_e2e_vm_sink") else {
        return;
    };
    let Some(vm_src) = TempRemapSourceGuard::create("ow_e2e_vm_sink.monitor", "ow_e2e_vm_src")
    else {
        return;
    };
    let Some(mon_sink) = TempNullSinkGuard::create("ow_e2e_mon_sink") else {
        return;
    };
    std::thread::sleep(Duration::from_millis(120));

    let mut engine = AudioEngine::start(AudioEngineOptions {
        audio_config: AudioConfig {
            input_device: Some(in_src.source_name.clone()),
            monitor_device: Some(mon_sink.sink_name.clone()),
            monitor_enabled: true,
            conversion_enabled: true,
            noise_suppression: !cfg!(debug_assertions),
            noise_gate_enabled: true,
            noise_gate_threshold_db: -55.0,
            buffer_preset: PerformancePreset::Quality,
            ..AudioConfig::default()
        },
        virtual_mic_sink: Some(vm_sink.sink_name.clone()),
        virtual_mic_display_name: "NextVC E2E Test Mic".into(),
        start_audio_io: true,
        ..AudioEngineOptions::default()
    })
    .expect("e2e engine start");

    // Load converter (tests immediate startup switch without stalled-mic deadlock too!)
    engine
        .switch_model(
            "E2E-Voice",
            Box::new(|| Ok(Box::new(MockBeatriceConverter::new(660.0)))),
        )
        .expect("switch_model");

    let deadline = Instant::now() + Duration::from_secs(3);
    while engine.status() != EngineStatus::Converting || !engine.metrics().virtual_mic_active {
        assert!(
            Instant::now() < deadline,
            "E2E engine did not become Converting + vmic_active; status={:?}, metrics={:?}",
            engine.status(),
            engine.metrics()
        );
        std::thread::sleep(Duration::from_millis(15));
    }

    // Prepare 1.0 s of 48 kHz mono float32 input (real speech fixture if available, else 220 Hz tone)
    let fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../qa/fixtures/male_speech_48k.wav");
    let mut pcm_in: Vec<f32> = if let Ok(mut reader) = hound::WavReader::open(&fixture_path) {
        let spec = reader.spec();
        match spec.sample_format {
            hound::SampleFormat::Int => reader
                .samples::<i16>()
                .take(48_000)
                .filter_map(|s| s.ok())
                .map(|s| s as f32 / 32768.0)
                .collect(),
            hound::SampleFormat::Float => reader
                .samples::<f32>()
                .take(48_000)
                .filter_map(|s| s.ok())
                .collect(),
        }
    } else {
        generate_sine(220.0, 48_000, 48_000, 0.5)
    };
    if pcm_in.len() < 48_000 {
        pcm_in.resize(48_000, 0.0);
    }

    // Start recording from virtual mic output via `pacat --record --raw` -> File
    let rec_path = std::env::temp_dir().join("ow_e2e_captured.raw");
    let _ = std::fs::remove_file(&rec_path);
    let rec_file = std::fs::File::create(&rec_path).expect("create rec_path");
    let mut recorder = match Command::new("pacat")
        .args([
            "--record",
            "--raw",
            "--latency-msec=20",
            "--format=float32le",
            "--rate=48000",
            "--channels=1",
            "-d",
            &vm_src.source_name,
        ])
        .stdout(Stdio::from(rec_file))
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => {
            engine.shutdown();
            return;
        }
    };

    // Feed input audio into `ow_e2e_in_sink` via `pacat`
    let mut player = match Command::new("pacat")
        .args([
            "--playback",
            "--raw",
            "--latency-msec=20",
            "--format=float32le",
            "--rate=48000",
            "--channels=1",
            "-d",
            &in_sink.sink_name,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => {
            let _ = recorder.kill();
            let _ = recorder.wait();
            engine.shutdown();
            return;
        }
    };

    if let Some(mut stdin) = player.stdin.take() {
        let mut bytes = Vec::with_capacity(pcm_in.len() * 4);
        for s in &pcm_in {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        let _ = stdin.write_all(&bytes);
    }
    let _ = player.wait();
    std::thread::sleep(Duration::from_millis(150));

    let _ = recorder.kill();
    let _ = recorder.wait();

    let metrics = engine.metrics();
    engine.shutdown();

    let captured_bytes = std::fs::read(&rec_path).unwrap_or_default();
    let _ = std::fs::remove_file(&rec_path);

    let captured: Vec<f32> = captured_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    assert!(
        captured.len() > 24_000,
        "Expected >0.5s of captured virtual mic audio, got {} samples",
        captured.len()
    );
    assert!(captured.iter().all(|s| s.is_finite()), "Non-finite samples in live output");

    let peak = captured.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
    let rms = (captured.iter().map(|s| s * s).sum::<f32>() / captured.len() as f32).sqrt();
    println!(
        "Live E2E PipeWire Quality+Monitor: captured={} samples, peak={:.4} ({:.1} dBFS), rms={:.4}, latency={:.1}ms, xruns={}",
        captured.len(),
        peak,
        linear_to_db(peak),
        rms,
        metrics.latency_ms,
        metrics.xruns
    );
    assert!(
        peak > 0.05 && peak <= LIMITER_CEILING_LINEAR + 1e-4,
        "Expected strong audible converted output in virtual mic, got peak={peak}"
    );
    assert!(rms > 0.01, "Expected non-silent RMS on virtual mic, got rms={rms}");

    drop(mon_sink);
    drop(vm_src);
    drop(vm_sink);
    drop(in_src);
    drop(in_sink);
}

#[test]
#[ignore]
fn diag_live_jabra_link_390_5s_xruns_and_bursts() {
    let Some(vm_sink) = TempNullSinkGuard::create("nvc_jabra_diag_sink") else {
        println!("pactl unavailable");
        return;
    };
    std::thread::sleep(Duration::from_millis(120));

    let jabra_in = "alsa_input.usb-_Jabra_Link_390_6CFBED806ACE-00.mono-fallback".to_string();
    let jabra_mon = "alsa_output.usb-_Jabra_Link_390_6CFBED806ACE-00.analog-stereo".to_string();

    let mut engine = AudioEngine::start(AudioEngineOptions {
        audio_config: AudioConfig {
            input_device: Some(jabra_in),
            monitor_device: Some(jabra_mon),
            monitor_enabled: true,
            conversion_enabled: true,
            noise_suppression: false,
            noise_gate_enabled: false,
            buffer_preset: PerformancePreset::Balanced,
            ..AudioConfig::default()
        },
        virtual_mic_sink: Some(vm_sink.sink_name.clone()),
        virtual_mic_display_name: "Jabra Diag Sink".into(),
        start_audio_io: true,
        ..AudioEngineOptions::default()
    })
    .expect("start jabra diag");

    engine
        .switch_model(
            "DiagVoice",
            Box::new(|| Ok(Box::new(MockBeatriceConverter::new(0.0)))),
        )
        .expect("switch");

    for sec in 0..5 {
        std::thread::sleep(Duration::from_secs(1));
        let d = engine.diagnostics();
        let m = engine.metrics();
        println!(
            "t={}s | cap_xrun={} vm_xrun={} mon_xrun={} | cap_samp={} vm_samp={} mon_samp={} | max_burst(cap/vm/mon)={}/{}/{} | vm_fill=[{},{}] mon_fill=[{},{}] | lat={:.1}ms",
            sec + 1,
            d.capture_xruns,
            d.virtual_mic_xruns,
            d.monitor_xruns,
            d.capture_samples,
            d.virtual_mic_samples,
            d.monitor_samples,
            d.capture_max_burst,
            d.virtual_mic_max_burst,
            d.monitor_max_burst,
            d.vm_rb_min_fill,
            d.vm_rb_max_fill,
            d.mon_rb_min_fill,
            d.mon_rb_max_fill,
            m.latency_ms,
        );
    }

    engine.shutdown();
    drop(vm_sink);
}

fn measure_rms(samples: &[f32]) -> f32 {
    (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt()
}

#[test]
fn test_high_pass_filter_strips_rumble_and_preserves_voice() {
    let mut hpf = HighPassFilter::new(48_000, HighPassFilter::DEFAULT_CUTOFF_HZ);

    // 30 Hz sub-bass rumble -> strongly attenuated (~ -12 dB for 2nd-order Butterworth @ 60 Hz)
    let mut rumble = generate_sine(30.0, 48_000, 48_000, 0.5);
    let in_rms = measure_rms(&rumble[16_000..]);
    hpf.process_in_place(&mut rumble);
    let out_rms = measure_rms(&rumble[16_000..]);
    let atten_db = 20.0 * (out_rms / in_rms).log10();
    assert!(
        atten_db < -11.0,
        "Expected 30 Hz rumble attenuation < -11 dB at 60 Hz cutoff, got {atten_db:.2} dB"
    );

    // 60 Hz corner -> exact Butterworth -3.01 dB point
    hpf.reset();
    let mut hum = generate_sine(60.0, 48_000, 48_000, 0.5);
    let hum_in = measure_rms(&hum[16_000..]);
    hpf.process_in_place(&mut hum);
    let hum_db = 20.0 * (measure_rms(&hum[16_000..]) / hum_in).log10();
    assert!(
        (-3.5..=-2.5).contains(&hum_db),
        "Expected 60 Hz Butterworth -3 dB corner, got {hum_db:.2} dB"
    );

    // 300 Hz & 2 kHz speech -> passed transparently (> -0.3 dB)
    for &freq in &[300.0_f32, 2000.0_f32] {
        hpf.reset();
        let mut tone = generate_sine(freq, 48_000, 24_000, 0.5);
        let t_in = measure_rms(&tone[8_000..]);
        hpf.process_in_place(&mut tone);
        let gain_db = 20.0 * (measure_rms(&tone[8_000..]) / t_in).log10();
        assert!(
            gain_db > -0.3 && gain_db < 0.2,
            "Expected {freq} Hz speech transparent pass-through, got {gain_db:.2} dB"
        );
    }
}

#[test]
fn test_vocal_auto_leveler_normalizes_speech_and_freezes_on_silence() {
    let mut agc = VocalAutoLeveler::new(48_000);

    // 1. Quiet speech (-30 dBFS RMS) with gate_open = true -> gently boosts toward -21 dBFS (up to +10 dB max)
    let quiet_amp = db_to_linear(-30.0) * std::f32::consts::SQRT_2;
    let quiet_speech = generate_sine(300.0, 48_000, 144_000, quiet_amp);
    let mut leveled = quiet_speech.clone();
    for chunk in leveled.chunks_mut(480) {
        agc.process_in_place(chunk, true);
    }
    let gain_after_quiet_db = 20.0 * agc.current_gain().log10();
    assert!(
        gain_after_quiet_db > 5.0 && gain_after_quiet_db <= 10.05,
        "Expected gentle boost in (5, 10] dB for -30 dBFS speech, got {gain_after_quiet_db:.2} dB"
    );

    // 2. Gate closes -> gain MUST stay strictly frozen during quiet room noise (zero noise pumping!)
    let frozen_gain = agc.current_gain();
    let mut room_noise = generate_sine(150.0, 48_000, 48_000, db_to_linear(-45.0));
    for chunk in room_noise.chunks_mut(480) {
        agc.process_in_place(chunk, false);
        assert_eq!(
            agc.current_gain(),
            frozen_gain,
            "VocalAutoLeveler MUST stay strictly frozen when gate_open == false!"
        );
    }

    // 2b. Even when Noise Gate is OFF (`gate_open == true`), quiet room noise (< -42 dBFS)
    //     MUST keep gain strictly frozen so pauses never amplify background room hiss!
    let mut room_noise_ungated = generate_sine(150.0, 48_000, 48_000, db_to_linear(-48.0));
    for chunk in room_noise_ungated.chunks_mut(480) {
        agc.process_in_place(chunk, true);
        assert_eq!(
            agc.current_gain(),
            frozen_gain,
            "VocalAutoLeveler MUST stay strictly frozen on < -42 dBFS room noise even with gate_open == true!"
        );
    }

    // 3. Hot close-mic speech (-6 dBFS RMS) with gate_open = true -> gently cuts toward -6 dB
    let loud_amp = db_to_linear(-6.0) * std::f32::consts::SQRT_2;
    let mut loud_speech = generate_sine(300.0, 48_000, 96_000, loud_amp);
    for chunk in loud_speech.chunks_mut(480) {
        agc.process_in_place(chunk, true);
    }
    let gain_after_loud_db = 20.0 * agc.current_gain().log10();
    assert!(
        gain_after_loud_db < -3.0 && gain_after_loud_db >= -6.05,
        "Expected gentle cut in [-6, -3) dB for hot speech, got {gain_after_loud_db:.2} dB"
    );
}

#[test]
fn test_post_vocoder_polish_eq_and_latency_safe_dehiss() {
    use nextvc_audio::VocalPolishProfile;

    // 0. Default profile is 100% Transparent pass-through (zero EQ coloration, zero expander pumping)
    let mut default_polish = PostVocoderPolish::new(48_000);
    assert_eq!(default_polish.profile(), VocalPolishProfile::Transparent);
    let orig = generate_sine(440.0, 48_000, 4800, 0.3);
    let mut pass = orig.clone();
    default_polish.process_in_place(&mut pass, false, true);
    assert_eq!(pass, orig);

    // 1. Verify optional StudioClean EQ frequency response (active speech, gate open)
    let mut polish = PostVocoderPolish::with_profile(48_000, VocalPolishProfile::StudioClean);
    let measure_eq_db = |freq: f32| -> f32 {
        let mut p = PostVocoderPolish::with_profile(48_000, VocalPolishProfile::StudioClean);
        let mut sig = generate_sine(freq, 48_000, 24_000, 0.3);
        let in_rms = measure_rms(&sig[8_000..]);
        p.process_in_place(&mut sig, true, false);
        20.0 * (measure_rms(&sig[8_000..]) / in_rms).log10()
    };

    let db_135 = measure_eq_db(135.0);
    let db_230 = measure_eq_db(230.0);
    let db_2800 = measure_eq_db(2_800.0);
    let db_7500 = measure_eq_db(7_500.0);
    let db_18000 = measure_eq_db(18_000.0);
    assert!(
        (-1.4..=-0.6).contains(&db_135),
        "Expected subtle -1.0 dB chest trim at 135 Hz, got {db_135:.2} dB"
    );
    assert!(
        (-0.35..=0.2).contains(&db_230),
        "Expected female fundamental warmth (230 Hz) preserved near 0 dB, got {db_230:.2} dB"
    );
    assert!(
        (-1.2..=-0.4).contains(&db_2800),
        "Expected subtle -0.8 dB upper-mid de-honk at 2.8 kHz, got {db_2800:.2} dB"
    );
    assert!(
        (-1.5..=0.1).contains(&db_7500),
        "Expected neutral 0 dB HF shelf (no HF fizz boost) at 7.5 kHz in StudioClean, got {db_7500:.2} dB"
    );
    assert!(
        db_18000 < -9.0,
        "Expected 10.5 kHz clean LPF to attenuate 18 kHz fizz < -9.0 dB, got {db_18000:.2} dB"
    );

    // 2. Active speech -> expander gain stays strictly unity (1.0)
    let mut active = generate_sine(400.0, 48_000, 4800, 0.2);
    polish.process_in_place(&mut active, true, false);
    assert!((polish.current_expander_gain() - 1.0).abs() < 1e-4);

    // 3. First 180 ms after gate closes (protecting breaths & consonant tails < 220 ms!) -> stays open!
    let mut tail = generate_sine(4000.0, 48_000, 8640, db_to_linear(-55.0));
    polish.process_in_place(&mut tail, false, false);
    assert!(
        polish.current_expander_gain() > 0.99,
        "Consonant tail (<220 ms) must not be chopped, got gain {}",
        polish.current_expander_gain()
    );

    // 4. Sustained silence (>900 ms) on -55 dBFS residual vocoder hiss -> gently attenuated (~-18..-20 dB)!
    let mut hiss = generate_sine(5000.0, 48_000, 48_000, db_to_linear(-55.0));
    let hiss_in_rms = measure_rms(&hiss[38_400..]);
    polish.process_in_place(&mut hiss, false, true);
    let hiss_out_rms = measure_rms(&hiss[38_400..]);
    let hiss_atten_db = 20.0 * (hiss_out_rms / hiss_in_rms).log10();
    assert!(
        hiss_atten_db < -14.0 && hiss_atten_db > -24.0,
        "Expected gentle residual vocoder hiss attenuation in (-24, -14) dB in silence, got {hiss_atten_db:.2} dB"
    );
}

#[test]
fn test_very_quiet_mic_m52db_speech_preservation_and_silence_gating() {
    // Load real speech fixture and scale it to -52 dBFS RMS (very quiet headset mic)
    let fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../qa/fixtures/male_speech_48k.wav");
    let raw_speech: Vec<f32> = if let Ok(mut reader) = hound::WavReader::open(&fixture_path) {
        let spec = reader.spec();
        match spec.sample_format {
            hound::SampleFormat::Int => reader
                .samples::<i16>()
                .take(48_000 * 3)
                .filter_map(|s| s.ok())
                .map(|s| s as f32 / 32768.0)
                .collect(),
            hound::SampleFormat::Float => reader
                .samples::<f32>()
                .take(48_000 * 3)
                .filter_map(|s| s.ok())
                .collect(),
        }
    } else {
        generate_sine(220.0, 48_000, 48_000 * 2, 0.2)
    };

    let raw_rms = measure_rms(&raw_speech).max(1e-6);
    let target_rms = db_to_linear(-52.0);
    let scale = target_rms / raw_rms;
    let quiet_speech: Vec<f32> = raw_speech.iter().map(|&s| s * scale).collect();

    let cfg = AudioConfig {
        noise_suppression: !cfg!(debug_assertions),
        noise_gate_enabled: true,
        noise_gate_threshold_db: -55.0,
        conversion_enabled: true,
        ..AudioConfig::default()
    };

    let res = process_buffer_for_qa(
        &quiet_speech,
        48_000,
        48_000,
        &cfg,
        &ConversionParams::default(),
        Some(Box::new(MockBeatriceConverter::new(0.0))),
    )
    .expect("quiet mic qa");

    assert_eq!(res.non_finite_count, 0);
    // Measure fraction of 20 ms frames with audible speech (> -58 dBFS RMS)
    let active_in = quiet_speech
        .chunks(960)
        .filter(|c| linear_to_db(measure_rms(c)) > -58.0)
        .count();
    let active_out = res
        .output
        .chunks(960)
        .filter(|c| linear_to_db(measure_rms(c)) > -58.0)
        .count();
    let out_rms_db = linear_to_db(measure_rms(&res.output));
    println!(
        "Very quiet (-52 dBFS) speech preservation: active_in={active_in}, active_out={active_out}, out_rms={out_rms_db:.1} dBFS, peak={:.1} dBFS",
        linear_to_db(res.peak_abs)
    );
    assert!(
        active_out * 10 >= active_in * 7,
        "Very quiet -52 dBFS speech was chopped too aggressively: active_in={active_in}, active_out={active_out}"
    );
    assert!(
        out_rms_db > -56.0,
        "Expected -52 dBFS quiet speech preserved cleanly without chopping, got {out_rms_db:.1} dBFS"
    );
}

#[test]
fn test_jittery_16khz_wireless_bursts_zero_underruns_and_zero_holes() {
    use nextvc_audio::{preset_buffer_targets_ms, INTERNAL_SAMPLE_RATE};

    // Simulate a jittery 16 kHz wireless USB HFP headset (e.g. Jabra Link 390) delivering
    // irregular 25–35 ms bursts while PipeWire playback pulls steadily every 10 ms at 48 kHz!
    let cfg = AudioConfig {
        noise_suppression: !cfg!(debug_assertions),
        noise_gate_enabled: false,
        conversion_enabled: true,
        buffer_preset: PerformancePreset::Balanced,
        ..AudioConfig::default()
    };

    let mut offline = OfflineAudioPipeline::new(
        16_000,
        INTERNAL_SAMPLE_RATE,
        cfg.clone(),
        ConversionParams::default(),
        Some(Box::new(MockBeatriceConverter::new(330.0))),
    )
    .expect("offline 16k->48k init");

    let (_, playback_target_ms) = preset_buffer_targets_ms(cfg.buffer_preset);
    assert_eq!(playback_target_ms, 32);
    let rb_cap = ((INTERNAL_SAMPLE_RATE as usize * 250) / 1000).next_power_of_two();
    let prefill_samples = ((INTERNAL_SAMPLE_RATE as usize * (playback_target_ms as usize + 40)) / 1000)
        .min(rb_cap / 2);

    let (mut vm_prod, mut vm_cons) = rtrb::RingBuffer::<f32>::new(rb_cap);
    // Simulate engine pre-fill: after PipeWire drains `tlength` (32 ms), 40 ms cushion remains
    let steady_cushion = prefill_samples - ((INTERNAL_SAMPLE_RATE as usize * playback_target_ms as usize) / 1000);
    for _ in 0..steady_cushion {
        vm_prod.push(0.0).unwrap();
    }

    // Generate 2.0 seconds of continuous 16 kHz voiced tone
    let full_in_16k = generate_sine(220.0, 16_000, 32_000, 0.35);
    // Irregular wireless HFP burst schedule in milliseconds (25..35 ms, mean ~30 ms)
    let burst_ms_pattern = [25usize, 34, 28, 35, 26, 33, 30, 35, 25, 32, 29, 34];

    let mut smoother = UnderrunSmoother::new();
    let mut playback_out = Vec::with_capacity(96_000);
    let mut out_scratch = Vec::with_capacity(4096);
    let mut underrun_events = 0usize;

    let mut in_cursor_16k = 0usize;
    let mut elapsed_ms = 0usize;
    let mut next_burst_idx = 0usize;
    let mut next_burst_at_ms = burst_ms_pattern[0];
    let mut pending_burst_samples = burst_ms_pattern[0] * 16; // 16 samples/ms @ 16 kHz

    // Step simulation in 10 ms playback ticks (480 samples @ 48 kHz)
    while in_cursor_16k < full_in_16k.len() {
        elapsed_ms += 10;

        // Deliver wireless burst whenever scheduled arrival time is reached
        while elapsed_ms >= next_burst_at_ms && in_cursor_16k < full_in_16k.len() {
            let take = pending_burst_samples.min(full_in_16k.len() - in_cursor_16k);
            out_scratch.clear();
            offline
                .process_chunk(&full_in_16k[in_cursor_16k..in_cursor_16k + take], &mut out_scratch)
                .expect("process jittery burst");
            in_cursor_16k += take;

            for &s in &out_scratch {
                let _ = vm_prod.push(s);
            }

            next_burst_idx = (next_burst_idx + 1) % burst_ms_pattern.len();
            let next_ms = burst_ms_pattern[next_burst_idx];
            next_burst_at_ms += next_ms;
            pending_burst_samples = next_ms * 16;
        }

        // Steady 10 ms PipeWire playback callback pulling 480 samples @ 48 kHz
        for _ in 0..480 {
            let (s, started) = smoother.next_sample(&mut vm_cons);
            if started {
                underrun_events += 1;
            }
            playback_out.push(s);
        }
    }

    assert_eq!(
        underrun_events, 0,
        "Jittery 25-35 ms 16 kHz wireless bursts must cause ZERO playback underruns, got {underrun_events}"
    );

    // After initial startup latency (~120 ms = 5760 samples), verify ZERO 10 ms silence holes!
    let steady = &playback_out[7200..playback_out.len().saturating_sub(2400)];
    assert!(steady.len() > 48_000);
    let mut silence_holes = 0usize;
    for window in steady.chunks_exact(480) {
        let rms = measure_rms(window);
        if rms < 0.01 {
            silence_holes += 1;
        }
    }
    assert_eq!(
        silence_holes, 0,
        "Detected {silence_holes} silence holes in steady-state wireless burst output!"
    );
    let d2 = max_second_derivative(steady);
    assert!(d2 < 0.06, "Discontinuity/click detected under wireless burst jitter: d2={d2}");
}

#[test]
fn test_live_pipewire_runtime_monitor_toggle_and_4voice_switching() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let Some(in_sink) = TempNullSinkGuard::create("nvc_rt_in_sink") else {
        return;
    };
    let Some(in_src) = TempRemapSourceGuard::create("nvc_rt_in_sink.monitor", "nvc_rt_in_src")
    else {
        return;
    };
    let Some(vm_sink) = TempNullSinkGuard::create("nvc_rt_vm_sink") else {
        return;
    };
    let Some(vm_src) = TempRemapSourceGuard::create("nvc_rt_vm_sink.monitor", "nvc_rt_vm_src")
    else {
        return;
    };
    let Some(mon_sink) = TempNullSinkGuard::create("nvc_rt_mon_sink") else {
        return;
    };
    let Some(mon_src) = TempRemapSourceGuard::create("nvc_rt_mon_sink.monitor", "nvc_rt_mon_src")
    else {
        return;
    };
    std::thread::sleep(Duration::from_millis(120));

    // Start with monitor_enabled = false (matching user config)
    let mut cfg = AudioConfig {
        input_device: Some(in_src.source_name.clone()),
        monitor_device: Some(mon_sink.sink_name.clone()),
        monitor_enabled: false,
        conversion_enabled: true,
        noise_suppression: !cfg!(debug_assertions),
        noise_gate_enabled: true,
        noise_gate_threshold_db: -55.0,
        buffer_preset: PerformancePreset::Quality,
        ..AudioConfig::default()
    };

    let mut engine = AudioEngine::start(AudioEngineOptions {
        audio_config: cfg.clone(),
        virtual_mic_sink: Some(vm_sink.sink_name.clone()),
        virtual_mic_display_name: "NextVC RT Test Mic".into(),
        start_audio_io: true,
        ..AudioEngineOptions::default()
    })
    .expect("rt engine start");

    // Switch through all 4 voices live while toggling Monitor ON at runtime!
    for (idx, name) in ["Claire", "Elena", "Marcus", "Liam"].iter().enumerate() {
        let freq = 350.0 + idx as f32 * 80.0;
        engine
            .switch_model(*name, Box::new(move || Ok(Box::new(MockBeatriceConverter::new(freq)))))
            .expect("switch voice");
        let dl = Instant::now() + Duration::from_secs(2);
        while engine.status() != EngineStatus::Converting {
            assert!(Instant::now() < dl, "Switch to {name} timed out");
            std::thread::sleep(Duration::from_millis(10));
        }
        if idx == 1 {
            // Enable Monitor dynamically at runtime!
            cfg.monitor_enabled = true;
            engine.update_audio_config(cfg.clone()).expect("enable monitor");
            std::thread::sleep(Duration::from_millis(120));
        }
    }

    // Record BOTH Virtual Mic AND Monitor simultaneously while playing 0.8s speech-band tone
    let vm_rec_path = std::env::temp_dir().join("nvc_rt_vm.raw");
    let mon_rec_path = std::env::temp_dir().join("nvc_rt_mon.raw");
    let _ = std::fs::remove_file(&vm_rec_path);
    let _ = std::fs::remove_file(&mon_rec_path);

    let vm_file = std::fs::File::create(&vm_rec_path).unwrap();
    let mon_file = std::fs::File::create(&mon_rec_path).unwrap();

    let Ok(mut vm_rec) = Command::new("pacat")
        .args([
            "--record",
            "--raw",
            "--latency-msec=20",
            "--format=float32le",
            "--rate=48000",
            "--channels=1",
            "-d",
            &vm_src.source_name,
        ])
        .stdout(Stdio::from(vm_file))
        .stderr(Stdio::null())
        .spawn()
    else {
        engine.shutdown();
        return;
    };

    let Ok(mut mon_rec) = Command::new("pacat")
        .args([
            "--record",
            "--raw",
            "--latency-msec=20",
            "--format=float32le",
            "--rate=48000",
            "--channels=1",
            "-d",
            &mon_src.source_name,
        ])
        .stdout(Stdio::from(mon_file))
        .stderr(Stdio::null())
        .spawn()
    else {
        let _ = vm_rec.kill();
        let _ = vm_rec.wait();
        engine.shutdown();
        return;
    };

    let pcm_in = generate_sine(240.0, 48_000, 38_400, 0.25);
    if let Ok(mut player) = Command::new("pacat")
        .args([
            "--playback",
            "--raw",
            "--latency-msec=20",
            "--format=float32le",
            "--rate=48000",
            "--channels=1",
            "-d",
            &in_sink.sink_name,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        if let Some(mut stdin) = player.stdin.take() {
            let mut bytes = Vec::with_capacity(pcm_in.len() * 4);
            for s in &pcm_in {
                bytes.extend_from_slice(&s.to_le_bytes());
            }
            let _ = stdin.write_all(&bytes);
        }
        let _ = player.wait();
    }
    std::thread::sleep(Duration::from_millis(120));

    let _ = vm_rec.kill();
    let _ = vm_rec.wait();
    let _ = mon_rec.kill();
    let _ = mon_rec.wait();
    engine.shutdown();

    let parse_raw = |p: &std::path::Path| -> Vec<f32> {
        let b = std::fs::read(p).unwrap_or_default();
        let _ = std::fs::remove_file(p);
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    let vm_pcm = parse_raw(&vm_rec_path);
    let mon_pcm = parse_raw(&mon_rec_path);
    let vm_peak = vm_pcm.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
    let mon_peak = mon_pcm.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
    println!(
        "Runtime Monitor Toggle + 4-Voice Switch: vm_peak={:.4} ({:.1} dBFS), mon_peak={:.4} ({:.1} dBFS)",
        vm_peak,
        linear_to_db(vm_peak),
        mon_peak,
        linear_to_db(mon_peak)
    );
    assert!(vm_peak > 0.05, "Virtual mic had no output after 4-voice switch + monitor toggle");
    assert!(mon_peak > 0.05, "Monitor sink had no output after runtime toggle ON");

    drop(mon_src);
    drop(mon_sink);
    drop(vm_src);
    drop(vm_sink);
    drop(in_src);
    drop(in_sink);
}

#[test]
#[ignore]
fn ab_test_rnnoise_and_agc_on_jabra_and_german_fixtures() {
    let qa_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../qa");
    let out_dir = qa_dir.join("outputs/audio_dsp_ab");
    let _ = std::fs::create_dir_all(&out_dir);

    let read_wav_48k = |rel: &str| -> Vec<f32> {
        let mut r = hound::WavReader::open(qa_dir.join(rel)).expect("open fixture");
        let spec = r.spec();
        match spec.sample_format {
            hound::SampleFormat::Int => r
                .samples::<i16>()
                .filter_map(|s| s.ok())
                .map(|s| s as f32 / 32768.0)
                .collect(),
            hound::SampleFormat::Float => r.samples::<f32>().filter_map(|s| s.ok()).collect(),
        }
    };
    let write_wav_48k = |name: &str, samples: &[f32]| {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(out_dir.join(name), spec).expect("create wav");
        for &s in samples {
            w.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)
                .unwrap();
        }
        w.finalize().unwrap();
    };

    for (tag, fixture) in [
        ("german_48k", "fixtures/german_male_speech_48k.wav"),
        ("jabra_german", "fixtures/jabra_band_german_48k.wav"),
        ("jabra_english", "fixtures/jabra_band_male_48k.wav"),
        ("noisy_english", "fixtures/noisy_male_speech_48k.wav"),
    ] {
        let pcm = read_wav_48k(fixture);
        // Compare RNNoise ON vs RNNoise OFF in Bypass-equivalent conditioning (HPF + RNNoise + Gate + AGC)
        for &(rnnoise_on, label) in &[(true, "rnnoise_on"), (false, "rnnoise_off")] {
            let mut hpf = HighPassFilter::new(48_000, HighPassFilter::DEFAULT_CUTOFF_HZ);
            let mut ns = NoiseSuppressor::new(rnnoise_on);
            let mut gate = NoiseGate::new(48_000, true, -55.0);
            let mut agc = VocalAutoLeveler::new(48_000);

            let mut out = pcm.clone();
            let mut vad_sum = 0.0_f64;
            let mut vad_n = 0usize;
            let mut open_blocks = 0usize;
            let mut total_blocks = 0usize;
            for chunk in out.chunks_mut(480) {
                if chunk.len() < 480 {
                    continue;
                }
                hpf.process_in_place(chunk);
                ns.process_in_place(chunk);
                if rnnoise_on {
                    vad_sum += ns.last_vad_probability() as f64;
                    vad_n += 1;
                }
                gate.process_in_place(chunk);
                let open = gate.is_open();
                if open {
                    open_blocks += 1;
                }
                total_blocks += 1;
                agc.process_in_place(chunk, open);
            }

            let rms_db = linear_to_db(measure_rms(&out));
            let peak_db = linear_to_db(out.iter().map(|s| s.abs()).fold(0.0_f32, f32::max));
            // Measure 2-7 kHz diff energy vs original
            let mut hf_in = 0.0_f64;
            let mut hf_out = 0.0_f64;
            for i in 1..out.len() {
                let di = (pcm[i] - pcm[i - 1]) as f64;
                let do_ = (out[i] - out[i - 1]) as f64;
                hf_in += di * di;
                hf_out += do_ * do_;
            }
            let hf_db = 10.0 * ((hf_out + 1e-12) / (hf_in + 1e-12)).log10();
            let avg_vad = if vad_n > 0 { vad_sum / vad_n as f64 } else { 0.0 };
            println!(
                "{tag:14} | {label:11} | rms={rms_db:6.1} dB | peak={peak_db:6.1} dB | hf_vs_in={hf_db:+6.2} dB | gate_open={:.0}% | avg_vad={avg_vad:.2}",
                100.0 * open_blocks as f64 / total_blocks.max(1) as f64
            );
            write_wav_48k(&format!("{tag}_{label}.wav"), &out);
        }
    }
}

#[test]
#[ignore]
fn ab_test_post_vocoder_polish_profiles() {
    use nextvc_audio::VocalPolishProfile;
    let qa_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../qa");
    let out_dir = qa_dir.join("outputs/polish_ab");
    let _ = std::fs::create_dir_all(&out_dir);

    for (tag, rel) in [
        ("german_claire", "outputs/smooth_final_zip/smooth_german_claire.wav"),
        ("english_claire", "outputs/smooth_final_zip/smooth_english_claire.wav"),
    ] {
        let p = qa_dir.join(rel);
        let Ok(mut r) = hound::WavReader::open(&p) else {
            continue;
        };
        let spec = r.spec();
        let pcm: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Int => r
                .samples::<i16>()
                .filter_map(|s| s.ok())
                .map(|s| s as f32 / 32768.0)
                .collect(),
            hound::SampleFormat::Float => r.samples::<f32>().filter_map(|s| s.ok()).collect(),
        };

        for (pname, profile) in [
            ("studio_clean_10k5", VocalPolishProfile::StudioClean),
            ("studio_silky_6k8boost", VocalPolishProfile::StudioSilky),
            ("transparent_flat", VocalPolishProfile::Transparent),
        ] {
            let mut polish = PostVocoderPolish::with_profile(48_000, profile);
            let mut out = pcm.clone();
            for chunk in out.chunks_mut(480) {
                polish.process_in_place(chunk, true, false);
            }
            // Measure high-frequency (>6 kHz) diff energy vs input
            let mut hf_in = 0.0_f64;
            let mut hf_out = 0.0_f64;
            for i in 1..out.len() {
                let di = (pcm[i] - pcm[i - 1]) as f64;
                let do_ = (out[i] - out[i - 1]) as f64;
                hf_in += di * di;
                hf_out += do_ * do_;
            }
            let hf_db = 10.0 * ((hf_out + 1e-12) / (hf_in + 1e-12)).log10();
            println!(
                "polish_ab | {tag:14} | {pname:21} | rms={:5.1} dB | hf_vs_in={hf_db:+5.2} dB",
                linear_to_db(measure_rms(&out))
            );
            let out_spec = hound::WavSpec {
                channels: 1,
                sample_rate: 48_000,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut w =
                hound::WavWriter::create(out_dir.join(format!("{tag}_{pname}.wav")), out_spec)
                    .unwrap();
            for &s in &out {
                w.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)
                    .unwrap();
            }
            w.finalize().unwrap();
        }
    }
}






