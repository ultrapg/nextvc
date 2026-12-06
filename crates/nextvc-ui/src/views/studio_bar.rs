use crate::state::{MeterBallistics, UiSnapshot};
use crate::theme::StudioPalette;
use crate::views::voices::display_voice_name;
use crate::widgets;
use egui::{Align, Layout, RichText, Rounding, Sense, Stroke, Ui, Vec2};
use nextvc_core::UiCommand;
use std::time::Instant;

/// Actions returned from the Live Studio Bar back to `NextVCApp`.
#[derive(Debug, Default)]
pub struct StudioBarOutcome {
    pub open_audio_settings: bool,
}

/// Persistent bottom Live Studio Bar (Master toggle, active voice, dual meters, monitor, status).
pub fn show(
    ui: &mut Ui,
    palette: &StudioPalette,
    snapshot: &UiSnapshot,
    meters: &MeterBallistics,
    pulse_phase: f32,
    now: Instant,
    out_cmds: &mut Vec<UiCommand>,
) -> StudioBarOutcome {
    let mut outcome = StudioBarOutcome::default();
    let total_w = ui.available_width();
    let total_h = ui.available_height();

    // Responsive, strictly non-overlapping zone widths for both 920px min width (~674px bar)
    // and 1180px+ wide (~934px bar).
    let compact = total_w < 780.0;
    let left_zone_w = if compact { 232.0_f32 } else { 274.0_f32 };
    let right_zone_w = if compact { 250.0_f32 } else { 312.0_f32 };
    let center_zone_w = (total_w - left_zone_w - right_zone_w - 26.0).max(166.0);

    ui.horizontal_centered(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;

        // 1. Left Zone: Master Toggle + Active Voice + Status Pill
        ui.allocate_ui_with_layout(
            Vec2::new(left_zone_w, total_h),
            Layout::left_to_right(Align::Center),
            |ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                let mut conv_on = snapshot.config.audio.conversion_enabled;
                if widgets::master_conversion_toggle(ui, palette, &mut conv_on)
                    .on_hover_text("Toggle NextVC real-time voice conversion (Active / Bypass)")
                    .changed()
                {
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
                                        .size(10.5)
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
                let bar_w = (center_zone_w - 122.0).clamp(36.0, 220.0);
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

        // 3. Right Zone: Monitor Toggle + Clickable Virtual Mic Pill + Compact Latency/Backend Badge
        ui.allocate_ui_with_layout(
            Vec2::new(right_zone_w, total_h),
            Layout::right_to_left(Align::Center),
            |ui| {
                ui.spacing_mut().item_spacing.x = if compact { 5.0 } else { 7.0 };

                // Compact Latency + Backend pill (fixed max width so it never stretches)
                egui::Frame::none()
                    .fill(palette.bg_input)
                    .stroke(Stroke::new(1.0_f32, palette.border_subtle))
                    .rounding(Rounding::same(8.0))
                    .inner_margin(egui::Margin::symmetric(if compact { 7.0 } else { 9.0 }, 4.5))
                    .show(ui, |ui| {
                        ui.set_max_width(if compact { 70.0 } else { 94.0 });
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 1.0;
                            ui.label(
                                RichText::new(format!("{:.0} ms", snapshot.metrics.latency_ms))
                                    .size(11.5)
                                    .strong()
                                    .monospace()
                                    .color(palette.text_primary),
                            );
                            let backend_short = if compact && snapshot.metrics.active_backend.len() > 10 {
                                snapshot
                                    .metrics
                                    .active_backend
                                    .split_whitespace()
                                    .next()
                                    .unwrap_or(&snapshot.metrics.active_backend)
                            } else {
                                &snapshot.metrics.active_backend
                            };
                            ui.label(
                                RichText::new(backend_short)
                                    .size(9.5)
                                    .color(palette.text_muted),
                            );
                        });
                    });

                // Clickable Virtual Mic status pill -> jumps to Audio tab
                let vmic_active = snapshot.metrics.virtual_mic_active;
                let (vmic_label, vmic_fg, vmic_bg) = if vmic_active {
                    ("Virtual Mic", palette.success, palette.success_soft)
                } else {
                    ("Mic Offline", palette.danger, palette.danger_soft)
                };
                let vmic_resp = clickable_status_pill(ui, vmic_label, vmic_fg, vmic_bg)
                    .on_hover_text(format!(
                        "{} — Click to open Audio & Virtual Mic settings",
                        snapshot.metrics.virtual_mic_name
                    ));
                if vmic_resp.clicked() {
                    outcome.open_audio_settings = true;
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
                .min_size(Vec2::new(if compact { 64.0 } else { 82.0 }, 29.0));

                if ui
                    .add(mon_btn)
                    .on_hover_text("Toggle local headphone monitoring of your converted NextVC voice")
                    .clicked()
                {
                    let mut cfg = snapshot.config.audio.clone();
                    cfg.monitor_enabled = !cfg.monitor_enabled;
                    out_cmds.push(UiCommand::UpdateAudioConfig(cfg));
                }
            },
        );
    });

    outcome
}

fn clickable_status_pill(
    ui: &mut Ui,
    text: &str,
    fg: egui::Color32,
    bg: egui::Color32,
) -> egui::Response {
    let font_id = egui::FontId::proportional(11.5);
    let galley = ui.fonts(|f| f.layout_no_wrap(text.to_owned(), font_id, fg));
    let pad_x = 9.0_f32;
    let pad_y = 4.0_f32;
    let dot_w = 11.0_f32;
    let total_size = Vec2::new(
        pad_x * 2.0 + dot_w + galley.size().x,
        (galley.size().y + pad_y * 2.0).max(24.0),
    );
    let (rect, response) = ui.allocate_exact_size(total_size, Sense::click());
    let painter = ui.painter();
    let alpha = if response.hovered() { 155 } else { 85 };
    painter.rect(
        rect,
        Rounding::same(rect.height() * 0.5),
        bg,
        Stroke::new(
            1.0_f32,
            egui::Color32::from_rgba_unmultiplied(fg.r(), fg.g(), fg.b(), alpha),
        ),
    );
    painter.circle_filled(
        egui::Pos2::new(rect.left() + pad_x + 3.0, rect.center().y),
        3.1,
        fg,
    );
    painter.galley(
        egui::Pos2::new(
            rect.left() + pad_x + dot_w,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        fg,
    );
    response
}
