use crate::state::UiSnapshot;
use crate::theme::{ResolvedTheme, StudioPalette};
use crate::widgets;
use egui::{Color32, RichText, Rounding, Sense, Stroke, Ui, Vec2};
use nextvc_core::{ThemeMode, UiCommand};

/// Persistent UI state local to the Settings view.
#[derive(Debug, Default)]
pub struct SettingsViewState {
    pub confirm_reset: bool,
}

/// Renders the Appearance, Tray Behavior, Configuration Storage, and About NextVC section.
pub fn show(
    ui: &mut Ui,
    palette: &StudioPalette,
    resolved_theme: ResolvedTheme,
    snapshot: &UiSnapshot,
    view_state: &mut SettingsViewState,
    out_cmds: &mut Vec<UiCommand>,
) {
    widgets::section_header(
        ui,
        palette,
        "Settings & About",
        "Configure visual theme, system tray behavior, local storage, and view attributions",
    );
    ui.add_space(12.0);

    egui::ScrollArea::vertical()
        .id_salt("settings_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // 1. Appearance Card
            let card_inner_w = (ui.available_width() - 34.0).max(300.0);
            widgets::studio_card(palette, false).show(ui, |ui| {
                ui.set_width(card_inner_w);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Appearance")
                            .size(15.0)
                            .strong()
                            .color(palette.text_primary),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        widgets::badge_pill(
                            ui,
                            &format!("Active: {}", resolved_theme.label()),
                            palette.accent,
                            palette.accent_soft,
                            None,
                        );
                    });
                });
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Choose between NextVC Dark Studio, Light Studio, or automatically match your Linux desktop theme.",
                    )
                    .size(12.0)
                    .color(palette.text_secondary),
                );
                ui.add_space(12.0);

                let avail = ui.available_width();
                let gap = 12.0;
                let tile_w = ((avail - gap * 2.0) / 3.0).max(150.0).floor();

                let options: [(ThemeMode, &str, &str, Color32, Color32, Color32); 3] = [
                    (
                        ThemeMode::Dark,
                        "Dark",
                        "Deep obsidian studio surfaces",
                        Color32::from_rgb(12, 15, 22),
                        Color32::from_rgb(24, 31, 46),
                        Color32::from_rgb(34, 211, 238),
                    ),
                    (
                        ThemeMode::Light,
                        "Light",
                        "Crisp alabaster daylight studio",
                        Color32::from_rgb(244, 246, 250),
                        Color32::from_rgb(255, 255, 255),
                        Color32::from_rgb(37, 99, 235),
                    ),
                    (
                        ThemeMode::System,
                        "System",
                        "Follows Linux desktop scheme",
                        Color32::from_rgb(22, 28, 41),
                        Color32::from_rgb(235, 239, 246),
                        Color32::from_rgb(13, 148, 136),
                    ),
                ];

                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    for (mode, title, desc, sw1, sw2, sw3) in options {
                        let selected = snapshot.config.preferences.theme == mode;
                        ui.allocate_ui_with_layout(
                            Vec2::new(tile_w, 0.0),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                let frame_resp = egui::Frame::none()
                                    .fill(if selected {
                                        palette.bg_card_selected
                                    } else {
                                        palette.bg_input
                                    })
                                    .stroke(Stroke::new(
                                        if selected { 1.6_f32 } else { 1.0_f32 },
                                        if selected {
                                            palette.accent
                                        } else {
                                            palette.border_subtle
                                        },
                                    ))
                                    .rounding(Rounding::same(10.0))
                                    .inner_margin(egui::Margin::same(12.0))
                                    .show(ui, |ui| {
                                        ui.set_width((tile_w - 26.0).max(120.0));
                                        ui.vertical(|ui| {
                                            // Mini theme swatch preview painted cleanly
                                            let (sw_rect, _) = ui.allocate_exact_size(
                                                Vec2::new(ui.available_width(), 34.0),
                                                Sense::hover(),
                                            );
                                            let p = ui.painter_at(sw_rect);
                                            p.rect(
                                                sw_rect,
                                                Rounding::same(6.0),
                                                sw1,
                                                Stroke::new(1.0_f32, palette.border_subtle),
                                            );
                                            let card_rect = egui::Rect::from_min_max(
                                                egui::pos2(
                                                    sw_rect.left() + sw_rect.width() * 0.28,
                                                    sw_rect.top() + 5.0,
                                                ),
                                                egui::pos2(
                                                    sw_rect.right() - 6.0,
                                                    sw_rect.bottom() - 5.0,
                                                ),
                                            );
                                            p.rect_filled(card_rect, Rounding::same(4.0), sw2);
                                            let accent_bar = egui::Rect::from_min_size(
                                                egui::pos2(
                                                    card_rect.left() + 6.0,
                                                    card_rect.center().y - 3.0,
                                                ),
                                                Vec2::new(28.0, 6.0),
                                            );
                                            p.rect_filled(accent_bar, Rounding::same(3.0), sw3);

                                            ui.add_space(8.0);
                                            ui.horizontal(|ui| {
                                                ui.label(
                                                    RichText::new(title)
                                                        .size(13.5)
                                                        .strong()
                                                        .color(palette.text_primary),
                                                );
                                                if selected {
                                                    ui.with_layout(
                                                        egui::Layout::right_to_left(
                                                            egui::Align::Center,
                                                        ),
                                                        |ui| {
                                                            ui.label(
                                                                RichText::new("Selected")
                                                                    .size(11.0)
                                                                    .strong()
                                                                    .color(palette.accent),
                                                            );
                                                        },
                                                    );
                                                }
                                            });
                                            ui.label(
                                                RichText::new(desc)
                                                    .size(11.0)
                                                    .color(palette.text_muted),
                                            );
                                        });
                                    });

                                let click = ui.interact(
                                    frame_resp.response.rect,
                                    ui.id().with(("theme_tile", title)),
                                    Sense::click(),
                                );
                                if click.clicked() && !selected {
                                    out_cmds.push(UiCommand::SetTheme(mode));
                                }
                            },
                        );
                    }
                });
            });

            ui.add_space(14.0);

            // 2. Background & System Tray Card
            widgets::studio_card(palette, false).show(ui, |ui| {
                ui.set_width(card_inner_w);
                let mut prefs = snapshot.config.preferences.clone();
                let mut prefs_changed = false;

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Background & System Tray")
                            .size(15.0)
                            .strong()
                            .color(palette.text_primary),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if !prefs.system_tray_enabled {
                            widgets::badge_pill(
                                ui,
                                "Tray Disabled",
                                palette.text_muted,
                                palette.bg_input,
                                Some(palette.text_muted),
                            );
                        } else if snapshot.tray_available {
                            widgets::badge_pill(
                                ui,
                                "System Tray Active",
                                palette.success,
                                palette.success_soft,
                                Some(palette.success),
                            );
                        } else {
                            widgets::badge_pill(
                                ui,
                                "No System Tray Detected",
                                palette.warning,
                                palette.warning_soft,
                                Some(palette.warning),
                            );
                        }
                    });
                });

                ui.add_space(10.0);

                let tray_text_w = (ui.available_width() - 64.0).max(200.0);
                ui.horizontal(|ui| {
                    ui.allocate_ui_with_layout(
                        Vec2::new(tray_text_w, 0.0),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            ui.label(
                                RichText::new("Enable System Tray Icon")
                                    .size(13.5)
                                    .strong()
                                    .color(palette.text_primary),
                            );
                            ui.label(
                                RichText::new(
                                    "Show an NextVC status icon in your desktop panel (disabled by default).",
                                )
                                .size(11.5)
                                .color(palette.text_secondary),
                            );
                        },
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if widgets::studio_toggle(ui, palette, &mut prefs.system_tray_enabled)
                            .changed()
                        {
                            if !prefs.system_tray_enabled {
                                prefs.close_to_tray = false;
                            }
                            prefs_changed = true;
                        }
                    });
                });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(10.0);

                ui.horizontal(|ui| {
                    ui.allocate_ui_with_layout(
                        Vec2::new(tray_text_w, 0.0),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            ui.label(
                                RichText::new("Close Window to System Tray")
                                    .size(13.5)
                                    .strong()
                                    .color(if prefs.system_tray_enabled {
                                        palette.text_primary
                                    } else {
                                        palette.text_muted
                                    }),
                            );
                            ui.label(
                                RichText::new(
                                    "Keep voice conversion and NextVC Virtual Microphone running quietly in the background when you close the main window.",
                                )
                                .size(11.5)
                                .color(palette.text_secondary),
                            );
                        },
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add_enabled_ui(
                            prefs.system_tray_enabled && snapshot.tray_available,
                            |ui| {
                                if widgets::studio_toggle(ui, palette, &mut prefs.close_to_tray)
                                    .changed()
                                {
                                    prefs_changed = true;
                                }
                            },
                        );
                    });
                });

                if prefs_changed {
                    out_cmds.push(UiCommand::UpdatePreferences(prefs.clone()));
                }

                if prefs.system_tray_enabled && !snapshot.tray_available {
                    ui.add_space(8.0);
                    widgets::sub_panel_frame(palette).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            RichText::new(
                                "Safety Notice: Your current Linux desktop environment does not expose a StatusNotifier system tray. Closing the window will cleanly exit NextVC and remove the virtual microphone so the app never becomes trapped in the background.",
                            )
                            .size(11.5)
                            .color(palette.warning),
                        );
                    });
                }
            });

            ui.add_space(14.0);

            // 3. Configuration & Local Storage Card
            widgets::studio_card(palette, false).show(ui, |ui| {
                ui.set_width(card_inner_w);
                ui.label(
                    RichText::new("Configuration & Local Storage")
                        .size(15.0)
                        .strong()
                        .color(palette.text_primary),
                );
                ui.add_space(8.0);

                widgets::sub_panel_frame(palette).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("Config File:")
                                .size(11.5)
                                .strong()
                                .color(palette.text_muted),
                        );
                        ui.label(
                            RichText::new(snapshot.config_path.display().to_string())
                                .size(11.5)
                                .monospace()
                                .color(palette.text_primary),
                        );
                    });
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("Models Dir:")
                                .size(11.5)
                                .strong()
                                .color(palette.text_muted),
                        );
                        ui.label(
                            RichText::new(snapshot.models_dir.display().to_string())
                                .size(11.5)
                                .monospace()
                                .color(palette.text_primary),
                        );
                    });
                });

                ui.add_space(10.0);

                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if widgets::primary_button(ui, palette, "Save Configuration").clicked() {
                        out_cmds.push(UiCommand::SaveConfig);
                    }

                    if view_state.confirm_reset {
                        if widgets::danger_button(ui, palette, "Confirm Reset to Defaults")
                            .clicked()
                        {
                            out_cmds.push(UiCommand::ResetConfig);
                            view_state.confirm_reset = false;
                        }
                        if widgets::secondary_button(ui, palette, "Cancel").clicked() {
                            view_state.confirm_reset = false;
                        }
                    } else if widgets::danger_button(ui, palette, "Reset to Defaults").clicked() {
                        view_state.confirm_reset = true;
                    }
                });
            });

            ui.add_space(14.0);

            // 4. About NextVC v0.2.0 Card
            widgets::studio_card(palette, false).show(ui, |ui| {
                ui.set_width(card_inner_w);
                ui.horizontal(|ui| {
                    widgets::paint_brand_logo(ui, palette, 38.0);
                    ui.add_space(4.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 2.0;
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("NextVC")
                                    .size(16.0)
                                    .strong()
                                    .color(palette.text_primary),
                            );
                            widgets::badge_pill(
                                ui,
                                "v0.2.0",
                                palette.accent,
                                palette.accent_soft,
                                None,
                            );
                            widgets::badge_pill(
                                ui,
                                "100% Offline & Private",
                                palette.success,
                                palette.success_soft,
                                Some(palette.success),
                            );
                        });
                        ui.label(
                            RichText::new(
                                "Standalone native Rust real-time AI voice changer for Linux (Beatrice v2 engine)",
                            )
                            .size(12.0)
                            .color(palette.text_secondary),
                        );
                    });
                });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(8.0);

                ui.label(
                    RichText::new("Privacy & Local Execution Guarantee")
                        .size(12.5)
                        .strong()
                        .color(palette.text_primary),
                );
                ui.label(
                    RichText::new(
                        "All microphone capture, neural voice conversion, and virtual microphone routing execute strictly locally on your machine. NextVC performs zero network calls, zero telemetry, and requires no accounts or cloud services.",
                    )
                    .size(11.5)
                    .color(palette.text_secondary),
                );

                ui.add_space(10.0);
                ui.label(
                    RichText::new("Bundled Voices & Third-Party Licenses")
                        .size(12.5)
                        .strong()
                        .color(palette.text_primary),
                );
                ui.label(
                    RichText::new(
                        "Built-in voice models are redistributed with explicit open licensing and voice-provider consent (see MODELS_LICENSE.md). Open-source Rust dependencies including egui/eframe, PipeWire/ALSA audio bindings, and Beatrice v2 format attributions are documented in THIRD_PARTY_NOTICES.md.",
                    )
                    .size(11.5)
                    .color(palette.text_secondary),
                );
            });
        });
}
