use crate::state::{MeterBallistics, UiSnapshot};
use crate::theme::StudioPalette;
use crate::views::voices::display_voice_name;
use crate::widgets;
use egui::{Align, Layout, RichText, Rounding, Stroke, Ui, Vec2};
use nextvc_core::UiCommand;
use std::time::Instant;

/// Persistent bottom Live Studio Bar (Master toggle, active voice, dual meters, monitor, status).
pub fn show(
    ui: &mut Ui,
    palette: &StudioPalette,
    snapshot: &UiSnapshot,
    meters: &MeterBallistics,
    pulse_phase: f32,
    now: Instant,
    out_cmds: &mut Vec<UiCommand>,
) {
    let total_w = ui.available_width();
    let total_h = ui.available_height();

    // Fixed, non-overlapping zone widths so controls never collide at any window width >= 920px
    let left_zone_w = 274.0_f32;
    let right_zone_w = 304.0_f32;
    let center_zone_w = (total_w - left_zone_w - right_zone_w - 32.0).max(190.0);

    ui.horizontal_centered(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;

        // 1. Left Zone: Master Toggle + Active Voice + Status Pill
        ui.allocate_ui_with_layout(
            Vec2::new(left_zone_w, total_h),
            Layout::left_to_right(Align::Center),
            |ui| {
                ui.spacing_mut().item_spacing.x = 12.0;
                let mut conv_on = snapshot.config.audio.conversion_enabled;
                if widgets::master_conversion_toggle(ui, palette, &mut conv_on).changed() {
                    out_cmds.push(UiCommand::ToggleConversion(conv_on));
                }

                let selected_voice = snapshot
                    .config
                    .selected_voice
                    .as_ref()
                    .and_then(|id| snapshot.voices.iter().find(|v| &v.id == id))
                    .or_else(|| snapshot.voices.first());

                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 4.0;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        if let Some(voice) = selected_voice {
                            let settings = snapshot.config.voice_settings.get(&voice.id);
                            let name = display_voice_name(voice, settings);
                            widgets::paint_voice_avatar(
                                ui,
                                palette,
                                voice.id.as_str(),
                                voice.gender,
                                conv_on,
                                pulse_phase,
                                20.0,
                            );
                            ui.label(
                                RichText::new(name)
                                    .size(13.5)
                                    .strong()
                                    .color(palette.text_primary),
                            );
                            let pitch = settings.map(|s| s.pitch_semitones).unwrap_or(0.0);
                            if pitch.abs() >= 0.05 {
                                ui.label(
                                    RichText::new(format!("{pitch:+.1} st"))
                                        .size(11.0)
                                        .monospace()
                                        .color(palette.accent),
                                );
                            }
                        } else {
                            ui.label(
                                RichText::new("No Voice")
                                    .size(13.0)
                                    .color(palette.text_muted),
                            );
                        }
                    });
                    widgets::status_pill(ui, palette, &snapshot.status);
                });
            },
        );

        ui.separator();

        // 2. Center Zone: Dual-Channel Live Peak/RMS Meters (IN + OUT)
        ui.allocate_ui_with_layout(
            Vec2::new(center_zone_w, total_h),
            Layout::top_down(Align::LEFT),
            |ui| {
                ui.add_space(7.0);
                ui.spacing_mut().item_spacing.y = 8.0;
                let bar_w = (center_zone_w - 130.0).clamp(72.0, 210.0);
                widgets::level_meter_bar(
                    ui,
                    palette,
                    "IN",
                    meters.input.rms_db,
                    meters.input.peak_db,
                    meters.input.peak_hold_db,
                    meters.input.is_clipped(now),
                    bar_w,
                );
                widgets::level_meter_bar(
                    ui,
                    palette,
                    "OUT",
                    meters.output.rms_db,
                    meters.output.peak_db,
                    meters.output.peak_hold_db,
                    meters.output.is_clipped(now),
                    bar_w,
                );
            },
        );

        // 3. Right Zone: Monitor Toggle + Virtual Mic Pill + Compact Latency/Backend Badge
        ui.allocate_ui_with_layout(
            Vec2::new(right_zone_w, total_h),
            Layout::right_to_left(Align::Center),
            |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;

                // Compact Latency + Backend pill (fixed width so it never stretches)
                egui::Frame::none()
                    .fill(palette.bg_input)
                    .stroke(Stroke::new(1.0_f32, palette.border_subtle))
                    .rounding(Rounding::same(8.0))
                    .inner_margin(egui::Margin::symmetric(10.0, 5.0))
                    .show(ui, |ui| {
                        ui.set_max_width(96.0);
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 1.0;
                            ui.label(
                                RichText::new(format!("{:.0} ms", snapshot.metrics.latency_ms))
                                    .size(12.0)
                                    .strong()
                                    .monospace()
                                    .color(palette.text_primary),
                            );
                            ui.label(
                                RichText::new(&snapshot.metrics.active_backend)
                                    .size(10.0)
                                    .color(palette.text_muted),
                            );
                        });
                    });

                // Virtual Mic status pill
                if snapshot.metrics.virtual_mic_active {
                    widgets::badge_pill(
                        ui,
                        "Virtual Mic",
                        palette.success,
                        palette.success_soft,
                        Some(palette.success),
                    );
                } else {
                    widgets::badge_pill(
                        ui,
                        "Mic Offline",
                        palette.danger,
                        palette.danger_soft,
                        Some(palette.danger),
                    );
                }

                // Quick Mic Monitor toggle button
                let mon_on = snapshot.config.audio.monitor_enabled;
                let mon_btn = egui::Button::new(
                    RichText::new(if mon_on { "Monitor ON" } else { "Monitor" })
                        .size(11.5)
                        .strong()
                        .color(if mon_on {
                            palette.accent
                        } else {
                            palette.text_secondary
                        }),
                )
                .fill(if mon_on {
                    palette.accent_soft
                } else {
                    palette.bg_elevated
                })
                .stroke(Stroke::new(
                    1.0_f32,
                    if mon_on {
                        palette.accent
                    } else {
                        palette.border_subtle
                    },
                ))
                .rounding(Rounding::same(8.0))
                .min_size(Vec2::new(78.0, 30.0));

                if ui
                    .add(mon_btn)
                    .on_hover_text("Toggle local microphone monitoring (use headphones)")
                    .clicked()
                {
                    let mut cfg = snapshot.config.audio.clone();
                    cfg.monitor_enabled = !cfg.monitor_enabled;
                    out_cmds.push(UiCommand::UpdateAudioConfig(cfg));
                }
            },
        );
    });
}
