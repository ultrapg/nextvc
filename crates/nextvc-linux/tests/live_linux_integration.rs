use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use nextvc_linux::{
    detect_tray_available, find_sink, find_source, get_default_sink, get_default_source,
    get_source_description, ports_are_linked, pw_node_exists, SystemTray, VirtualMicBackend,
    VirtualMicBridge, VirtualMicConfig, VirtualMicManager, DEFAULT_MIC_DESC, DEFAULT_MIC_NAME,
    DEFAULT_SINK_NAME,
};

#[test]
fn live_virtual_mic_lifecycle_audio_and_teardown() {
    if !VirtualMicBridge::is_pipewire_available() && !VirtualMicBridge::is_pulse_available() {
        eprintln!("Skipping live virtual mic test: neither PipeWire nor PulseAudio available");
        return;
    }

    let default_sink_before = get_default_sink().ok().flatten();
    let default_source_before = get_default_source().ok().flatten();

    let mut cfg = VirtualMicConfig::default();
    cfg.watchdog_interval = Duration::from_millis(500);

    {
        let manager = VirtualMicManager::start(cfg).expect("VirtualMicManager::start should succeed");
        assert!(manager.is_active(), "virtual mic should report active");
        assert_eq!(manager.sink_name(), DEFAULT_SINK_NAME);
        assert_eq!(manager.mic_name(), DEFAULT_MIC_NAME);
        assert_eq!(manager.mic_description(), DEFAULT_MIC_DESC);

        // Give pipewire-pulse a brief moment to mirror the new nodes into pactl
        thread::sleep(Duration::from_millis(150));

        // 0. Verify @DEFAULT_SINK@ and @DEFAULT_SOURCE@ were NOT hijacked by NextVC nodes
        let default_sink_during = get_default_sink().ok().flatten();
        let default_source_during = get_default_source().ok().flatten();
        assert_eq!(
            default_sink_during, default_sink_before,
            "VirtualMicManager::start must not switch @DEFAULT_SINK@"
        );
        assert_eq!(
            default_source_during, default_source_before,
            "VirtualMicManager::start must not switch @DEFAULT_SOURCE@"
        );
        assert_ne!(default_sink_during.as_deref(), Some(DEFAULT_SINK_NAME));
        assert_ne!(default_source_during.as_deref(), Some(DEFAULT_MIC_NAME));

        // 1. Verify virtual sink exists in pactl
        let sink = find_sink(DEFAULT_SINK_NAME)
            .expect("pactl list sinks failed")
            .expect("NextVCVirtualSink should exist");
        assert_eq!(sink.name, DEFAULT_SINK_NAME);

        // 2. Verify virtual microphone exists in pactl as a real non-monitor source
        let source = find_source(DEFAULT_MIC_NAME)
            .expect("pactl list sources failed")
            .expect("NextVCVirtualMic should exist");
        assert_eq!(source.name, DEFAULT_MIC_NAME);
        assert!(
            !source.name.ends_with(".monitor"),
            "Virtual mic must be a real source, not a .monitor"
        );

        // 3. Verify human-readable description is "NextVC Virtual Microphone"
        let desc = get_source_description(DEFAULT_MIC_NAME)
            .expect("pactl list sources verbose failed");
        assert_eq!(
            desc.as_deref(),
            Some(DEFAULT_MIC_DESC),
            "Virtual mic description should be '{}'",
            DEFAULT_MIC_DESC
        );

        // 4. Verify PipeWire links and watchdog link recovery
        if manager.backend() == Some(VirtualMicBackend::PipeWire) {
            let fl_out = format!("{DEFAULT_SINK_NAME}:monitor_FL");
            let fl_in = format!("{DEFAULT_MIC_NAME}:input_FL");
            let fr_out = format!("{DEFAULT_SINK_NAME}:monitor_FR");
            let fr_in = format!("{DEFAULT_MIC_NAME}:input_FR");

            assert!(ports_are_linked(&fl_out, &fl_in), "FL bridge link missing");
            assert!(ports_are_linked(&fr_out, &fr_in), "FR bridge link missing");

            // Simulate link drop and confirm watchdog automatically heals it
            let _ = Command::new("pw-link")
                .env("LC_ALL", "C")
                .args(["-d", &fl_out, &fl_in])
                .output();
            thread::sleep(Duration::from_millis(900));
            assert!(
                ports_are_linked(&fl_out, &fl_in),
                "Watchdog should have automatically relinked FL bridge"
            );
        }

        // 5. Verify live audio routing from NextVCVirtualSink -> NextVCVirtualMic
        if Command::new("pacat").arg("--version").output().is_ok() {
            // Start recording 0.35s of 48kHz stereo f32le from NextVCVirtualMic
            let mut rec = Command::new("pacat")
                .env("LC_ALL", "C")
                .args([
                    "--record",
                    "--device",
                    DEFAULT_MIC_NAME,
                    "--format=float32le",
                    "--rate=48000",
                    "--channels=2",
                    "--latency-msec=20",
                ])
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .expect("failed to spawn pacat --record");

            // Play a 440Hz sine wave into NextVCVirtualSink
            let mut play = Command::new("pacat")
                .env("LC_ALL", "C")
                .args([
                    "--playback",
                    "--device",
                    DEFAULT_SINK_NAME,
                    "--format=float32le",
                    "--rate=48000",
                    "--channels=2",
                    "--latency-msec=20",
                ])
                .stdin(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .expect("failed to spawn pacat --playback");

            if let Some(mut stdin) = play.stdin.take() {
                use std::io::Write;
                let frames = 48_000 / 2; // 0.5 seconds
                let mut pcm = Vec::with_capacity(frames * 2 * 4);
                for i in 0..frames {
                    let s = (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 48_000.0).sin() * 0.5;
                    pcm.extend_from_slice(&s.to_le_bytes());
                    pcm.extend_from_slice(&s.to_le_bytes());
                }
                let _ = stdin.write_all(&pcm);
                let _ = stdin.flush();
            }

            thread::sleep(Duration::from_millis(450));
            let _ = rec.kill();
            let rec_out = rec.wait_with_output().expect("failed to wait on pacat --record");
            let _ = play.kill();
            let _ = play.wait();

            let samples: Vec<f32> = rec_out
                .stdout
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let peak = samples
                .iter()
                .fold(0.0_f32, |acc, &x| if x.is_finite() { acc.max(x.abs()) } else { acc });
            assert!(
                peak > 0.05,
                "Expected routed audio signal on {DEFAULT_MIC_NAME}, got peak={peak} across {} samples",
                samples.len()
            );
        }

        // Manager drops here -> must cleanly remove all virtual nodes
    }

    // 6. Verify 100% clean teardown
    thread::sleep(Duration::from_millis(150));
    assert!(
        !pw_node_exists(DEFAULT_SINK_NAME),
        "NextVCVirtualSink PipeWire node should be removed after drop"
    );
    assert!(
        !pw_node_exists(DEFAULT_MIC_NAME),
        "NextVCVirtualMic PipeWire node should be removed after drop"
    );
    assert!(
        find_sink(DEFAULT_SINK_NAME).unwrap().is_none(),
        "NextVCVirtualSink should be gone from pactl"
    );
    assert!(
        find_source(DEFAULT_MIC_NAME).unwrap().is_none(),
        "NextVCVirtualMic should be gone from pactl"
    );
}

#[test]
fn tray_live_and_no_tray_fallback() {
    let (tx, _rx) = mpsc::channel();

    // 1. Test graceful no-tray fallback via NEXTVC_DISABLE_TRAY=1
    std::env::set_var("NEXTVC_DISABLE_TRAY", "1");
    assert!(!detect_tray_available());
    let fallback_tray = SystemTray::start(tx.clone(), false);
    assert!(
        !fallback_tray.is_tray_available(),
        "Tray must report unavailable when disabled / no host"
    );
    fallback_tray.set_conversion_enabled(true);
    drop(fallback_tray);

    // 2. Test dormant/disabled by default + dynamic runtime enable/disable toggle
    std::env::remove_var("NEXTVC_DISABLE_TRAY");
    let expected_available = detect_tray_available();
    let mut live_tray = SystemTray::new(tx, true, false);
    assert!(
        !live_tray.is_tray_available(),
        "Disabled tray must not register an icon"
    );
    assert_eq!(live_tray.is_host_available(), expected_available);

    // State updates while disabled should be preserved when enabled later
    live_tray.set_active_voice_name(Some("Claire".to_string()));
    live_tray.set_conversion_enabled(false);

    let now_active = live_tray.set_enabled(true);
    assert_eq!(now_active, expected_available);
    assert_eq!(live_tray.is_tray_available(), expected_available);

    live_tray.set_conversion_enabled(true);
    let after_disable = live_tray.set_enabled(false);
    assert!(!after_disable);
    assert!(!live_tray.is_tray_available());
    live_tray.shutdown();
    assert!(!live_tray.is_tray_available());
}
