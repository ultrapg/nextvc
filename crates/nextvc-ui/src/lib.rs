//! Consumer-grade native desktop UI for NextVC v0.2.0 built with `egui` / `eframe`.

pub mod app;
pub mod state;
pub mod theme;
pub mod views;
pub mod widgets;

pub use app::{
    build_window_icon, compute_repaint_policy, decide_close_action, run_native,
    save_color_image_png, CloseDecision, LaunchOptions, NextVCApp, RepaintAction,
    ScreenshotPlan, ScreenshotStep,
};
pub use state::{
    active_input_device_label, apply_demo_command, demo_snapshot, is_input_silent_while_converting,
    should_wake_for_metrics, AudioDeviceOption, MeterBallistics, MeterChannelState, NavSection,
    ToastLevel, UiBridge, UiHandle, UiNotification, UiSnapshot, VoiceFilter,
};
pub use theme::{apply_theme, detect_linux_fallback_theme, resolve_theme, ResolvedTheme, StudioPalette};

#[cfg(test)]
mod tests {
    use super::*;
    use nextvc_core::{
        AppPreferences, BackendKind, EngineStatus, PerformancePreset, RealtimeMetrics, ThemeMode,
        UiCommand, VoiceId,
    };
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    #[test]
    fn repaint_policy_sleeps_when_hidden_to_tray() {
        let action = compute_repaint_policy(
            false,
            false,
            true,
            &EngineStatus::Converting,
            true,
            true,
        );
        assert_eq!(action, RepaintAction::None);
    }

    #[test]
    fn repaint_policy_sleeps_when_visible_and_idle() {
        let action = compute_repaint_policy(
            true,
            false,
            false,
            &EngineStatus::Bypassed,
            false,
            false,
        );
        assert_eq!(action, RepaintAction::None);
    }

    #[test]
    fn repaint_policy_paces_at_30fps_when_meters_move() {
        let action = compute_repaint_policy(
            true,
            false,
            true,
            &EngineStatus::Converting,
            false,
            false,
        );
        assert_eq!(action, RepaintAction::After(Duration::from_millis(33)));
    }

    #[test]
    fn close_policy_hides_only_when_tray_available() {
        assert_eq!(
            decide_close_action(true, true, true, false, false),
            CloseDecision::HideToTray
        );
        assert_eq!(
            decide_close_action(false, true, true, false, false),
            CloseDecision::AllowCloseAndQuit
        );
        assert_eq!(
            decide_close_action(true, true, false, false, false),
            CloseDecision::AllowCloseAndQuit
        );
        assert_eq!(
            decide_close_action(true, false, true, false, false),
            CloseDecision::AllowCloseAndQuit
        );
        assert_eq!(
            decide_close_action(true, true, true, true, false),
            CloseDecision::AllowClose
        );
    }

    #[test]
    fn meter_ballistics_decays_to_idle_and_latches_clip() {
        let mut ch = MeterChannelState::default();
        let t0 = Instant::now();

        // Loud clip spike
        assert!(ch.update(-3.0, -0.2, 0.033, t0));
        assert!(ch.is_clipped(t0 + Duration::from_millis(500)));

        // Decay in silence over several seconds -> settles to floor and reports inactive
        let mut t = t0 + Duration::from_secs(2);
        let mut active = true;
        for _ in 0..120 {
            t += Duration::from_millis(33);
            active = ch.update(-60.0, -60.0, 0.033, t);
        }
        assert!(!active, "meter should stop animating once decayed to silence");
        assert!(!ch.is_clipped(t));
    }

    #[test]
    fn ui_bridge_and_handle_exchange_commands_and_snapshots() {
        let (bridge, handle) = UiBridge::pair(demo_snapshot(ThemeMode::Dark));

        handle.update_snapshot(|s| {
            s.status = EngineStatus::Bypassed;
            s.tray_available = false;
        });
        let snap = bridge.read_snapshot();
        assert_eq!(snap.status, EngineStatus::Bypassed);
        assert!(!snap.tray_available);

        bridge.send_command(UiCommand::ToggleConversion(false));
        bridge.send_command(UiCommand::SetTheme(ThemeMode::Light));
        assert_eq!(
            handle.try_recv_command(),
            Some(UiCommand::ToggleConversion(false))
        );
        assert_eq!(
            handle.try_recv_command(),
            Some(UiCommand::SetTheme(ThemeMode::Light))
        );
    }

    #[test]
    fn demo_commands_cover_full_lifecycle() {
        let mut snap = demo_snapshot(ThemeMode::Dark);
        let initial_voices = snap.voices.len();

        // Import valid and invalid models
        apply_demo_command(
            &mut snap,
            &UiCommand::ImportModel {
                path: PathBuf::from("/tmp/custom_voice.bin"),
            },
        );
        assert_eq!(snap.voices.len(), initial_voices + 1);
        assert_eq!(snap.notifications.last().unwrap().level, ToastLevel::Success);

        apply_demo_command(
            &mut snap,
            &UiCommand::ImportModel {
                path: PathBuf::from("/tmp/not_a_model.txt"),
            },
        );
        assert_eq!(snap.voices.len(), initial_voices + 1);
        assert_eq!(snap.notifications.last().unwrap().level, ToastLevel::Error);

        // Built-in model cannot be removed
        let built_in_id = snap.voices[0].id.clone();
        apply_demo_command(&mut snap, &UiCommand::RemoveModel(built_in_id));
        assert_eq!(snap.voices.len(), initial_voices + 1);

        // Imported model can be renamed and removed
        let imported_id = snap.voices.last().unwrap().id.clone();
        apply_demo_command(
            &mut snap,
            &UiCommand::RenameModel {
                id: imported_id.clone(),
                new_name: Some("Studio Custom".into()),
            },
        );
        assert_eq!(
            snap.config
                .voice_settings
                .get(&imported_id)
                .and_then(|s| s.custom_name.as_deref()),
            Some("Studio Custom")
        );
        apply_demo_command(&mut snap, &UiCommand::RemoveModel(imported_id));
        assert_eq!(snap.voices.len(), initial_voices);

        // Preset, Backend, Preferences, Favorite, Reset
        apply_demo_command(&mut snap, &UiCommand::SetPreset(PerformancePreset::Quality));
        assert_eq!(snap.config.audio.buffer_preset, PerformancePreset::Quality);

        apply_demo_command(&mut snap, &UiCommand::SelectBackend(BackendKind::Cpu));
        assert_eq!(snap.config.backend, BackendKind::Cpu);

        apply_demo_command(
            &mut snap,
            &UiCommand::UpdatePreferences(AppPreferences {
                theme: ThemeMode::System,
                system_tray_enabled: true,
                close_to_tray: false,
                auto_unload_idle_secs: Some(600),
            }),
        );
        assert!(snap.config.preferences.system_tray_enabled);
        assert!(!snap.config.preferences.close_to_tray);
        assert_eq!(snap.config.preferences.auto_unload_idle_secs, Some(600));

        let v2 = VoiceId::new("liam");
        apply_demo_command(&mut snap, &UiCommand::ToggleFavorite(v2.clone()));
        assert!(snap.config.voice_settings.get(&v2).unwrap().favorite);

        apply_demo_command(&mut snap, &UiCommand::ResetConfig);
        assert_eq!(snap.config.preferences.theme, ThemeMode::Dark);
    }

    #[test]
    fn window_icon_dimensions_and_png_encoding() {
        let icon = build_window_icon();
        assert_eq!(icon.width, 64);
        assert_eq!(icon.height, 64);
        assert_eq!(icon.rgba.len(), 64 * 64 * 4);

        let img = egui::ColorImage::from_rgba_unmultiplied([4, 4], &[128u8; 4 * 4 * 4]);
        let tmp = std::env::temp_dir().join(format!("nextvc_ui_test_{}.png", std::process::id()));
        save_color_image_png(&img, &tmp).expect("PNG save should succeed");
        let bytes = std::fs::read(&tmp).expect("PNG read should succeed");
        assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn metrics_update_increments_revision() {
        let (bridge, handle) = UiBridge::pair(demo_snapshot(ThemeMode::Dark));
        let rev0 = bridge.read_snapshot().revision;
        handle.update_metrics(RealtimeMetrics {
            latency_ms: 58.0,
            ..RealtimeMetrics::default()
        });
        let snap = bridge.read_snapshot();
        assert!(snap.revision > rev0);
        assert!((snap.metrics.latency_ms - 58.0).abs() < 0.01);
    }

    #[test]
    fn metrics_wake_gating_suppresses_hidden_tray_and_silent_idle() {
        let silent = RealtimeMetrics {
            input_peak_db: -60.0,
            input_rms_db: -60.0,
            output_peak_db: -60.0,
            output_rms_db: -60.0,
            gate_open: false,
            xruns: 0,
            active_backend: "CPU (AVX2)".into(),
            virtual_mic_active: true,
            ..RealtimeMetrics::default()
        };
        let active = RealtimeMetrics {
            input_peak_db: -18.0,
            output_peak_db: -14.0,
            gate_open: true,
            ..silent.clone()
        };

        // Hidden to tray: NEVER wake even on loud active audio or status transitions
        assert!(!should_wake_for_metrics(false, &silent, &active));
        assert!(!should_wake_for_metrics(false, &silent, &silent));

        // Visible and silent with unchanged state: do NOT wake (0% idle CPU)
        assert!(!should_wake_for_metrics(true, &silent, &silent));

        // Visible with active signal or gate open: wake
        assert!(should_wake_for_metrics(true, &silent, &active));
        let input_only = RealtimeMetrics {
            input_peak_db: -42.0,
            ..silent.clone()
        };
        assert!(should_wake_for_metrics(true, &silent, &input_only));

        // Visible state transitions while silent (gate close, xrun, backend change, mic disconnect): wake
        assert!(should_wake_for_metrics(true, &active, &silent));
        let xrun_changed = RealtimeMetrics {
            xruns: 1,
            ..silent.clone()
        };
        assert!(should_wake_for_metrics(true, &silent, &xrun_changed));
        let backend_changed = RealtimeMetrics {
            active_backend: "GPU (Vulkan)".into(),
            ..silent.clone()
        };
        assert!(should_wake_for_metrics(true, &silent, &backend_changed));
        let mic_changed = RealtimeMetrics {
            virtual_mic_active: false,
            ..silent.clone()
        };
        assert!(should_wake_for_metrics(true, &silent, &mic_changed));

        // Shared visibility flag propagates between UiBridge and UiHandle
        let (bridge, handle) = UiBridge::pair(demo_snapshot(ThemeMode::Dark));
        assert!(bridge.is_window_visible());
        assert!(handle.is_window_visible());
        bridge.set_window_visible(false);
        assert!(!handle.is_window_visible());
        handle.request_show_window();
        assert!(bridge.is_window_visible());
        assert!(handle.is_window_visible());
    }

    #[test]
    fn active_input_label_and_silent_hint_predicate() {
        let mut snap = demo_snapshot(ThemeMode::Dark);
        assert_eq!(
            active_input_device_label(&snap),
            "USB Studio Condenser Mic (Default)"
        );
        snap.config.audio.input_device = None;
        assert_eq!(
            active_input_device_label(&snap),
            "USB Studio Condenser Mic (Default)"
        );

        assert!(is_input_silent_while_converting(
            &EngineStatus::Converting,
            true,
            -60.0,
            -60.0
        ));
        assert!(!is_input_silent_while_converting(
            &EngineStatus::Converting,
            true,
            -25.0,
            -60.0
        ));
        assert!(!is_input_silent_while_converting(
            &EngineStatus::Bypassed,
            false,
            -60.0,
            -60.0
        ));
    }

    #[test]
    fn voice_card_summary_displays_natural_when_vq_zero() {
        use nextvc_core::VoiceSettings;
        assert_eq!(
            views::voices::format_voice_card_summary(None),
            "Auto Pitch · Natural"
        );
        let natural = VoiceSettings {
            auto_pitch: true,
            pitch_semitones: 0.0,
            conversion_strength: 0.0,
            ..VoiceSettings::default()
        };
        assert_eq!(
            views::voices::format_voice_card_summary(Some(&natural)),
            "Auto Pitch · Natural"
        );
        let blended = VoiceSettings {
            auto_pitch: true,
            pitch_semitones: 2.0,
            conversion_strength: 0.35,
            ..VoiceSettings::default()
        };
        assert_eq!(
            views::voices::format_voice_card_summary(Some(&blended)),
            "Auto +2.0 st · VQ 35%"
        );
    }
}
