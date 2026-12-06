use crate::state::{
    active_input_device_label, is_input_silent_while_converting, MeterBallistics, UiSnapshot,
};
use crate::theme::StudioPalette;
use crate::widgets;
use egui::{RichText, Ui, Vec2};
use nextvc_core::UiCommand;
use std::time::Instant;

/// Renders the Audio routing, DSP conditioning, monitoring, and Virtual Microphone section.
pub fn show(
    ui: &mut Ui,
    palette: &StudioPalette,
    snapshot: &UiSnapshot,
    meters: &MeterBallistics,
    now: Instant,
    out_cmds: &mut Vec<UiCommand>,
) {
    widgets::section_header(
        ui,
        palette,
        "Audio & Routing",
        "Select hardware devices, tune vocal conditioning DSP, and manage your NextVC virtual mic",
    );
    ui.add_space(10.0);

    let mut cfg = snapshot.config.audio.clone();
    let mut cfg_changed = false;
    let active_mic = active_input_device_label(snapshot);
    let input_silent = is_input_silent_while_converting(
        &snapshot.status,
        cfg.conversion_enabled,
        snapshot.metrics.input_peak_db,
        meters.input.peak_db,
    );

    egui::ScrollArea::vertical()
        .id_salt("audio_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let avail = ui.available_width();

            // Compact Live Signal Path Summary Strip
            let strip_w = (avail - 26.0).max(300.0);
            egui::Frame::none()
                .fill(palette.bg_card)
                .stroke(egui::Stroke::new(1.0_f32, palette.border_subtle))
                .rounding(egui::Rounding::same(10.0))
                .inner_margin(egui::Margin::symmetric(14.0, 9.0))
                .show(ui, |ui| {
                    ui.set_width(strip_w);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        ui.label(
                            RichText::new("SIGNAL PATH")
                                .size(10.0)
                                .strong()
                                .color(palette.text_muted),
                        );
                        ui.label(
                            RichText::new(&active_mic)
                                .size(11.5)
                                .strong()
                                .color(palette.text_primary),
                        );
                        ui.label(RichText::new("->").size(11.5).color(palette.text_muted));
                        ui.label(
                            RichText::new(if cfg.conversion_enabled {
                                "NextVC AI"
                            } else {
                                "Bypass"
                            })
                            .size(11.5)
                            .strong()
                            .color(if cfg.conversion_enabled {
                                palette.accent
                            } else {
                                palette.text_secondary
                            }),
                        );
                        ui.label(RichText::new("->").size(11.5).color(palette.text_muted));
                        ui.label(
                            RichText::new(&snapshot.metrics.virtual_mic_name)
                                .size(11.5)
                                .strong()
                                .color(if snapshot.metrics.virtual_mic_active {
                                    palette.success
                                } else {
                                    palette.danger
                                }),
                        );

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if cfg.monitor_enabled {
                                widgets::badge_pill(
                                    ui,
                                    "Monitor ON",
                                    palette.accent,
                                    palette.accent_soft,
                                    Some(palette.accent),
                                );
                            } else {
                                widgets::badge_pill(
                                    ui,
                                    "Monitor OFF",
                                    palette.text_muted,
                                    palette.bg_input,
                                    None,
                                );
                            }
                            if input_silent {
                                widgets::badge_pill(
                                    ui,
                                    "No Mic Signal",
                                    palette.warning,
                                    palette.warning_soft,
                                    Some(palette.warning),
                                );
                            }
                        });
                    });
                });

            ui.add_space(10.0);

            let two_col = avail >= 720.0;
            let gap = 12.0;
            let col_w = if two_col {
                ((avail - gap) * 0.5).floor()
            } else {
                avail
            };

            let render_left = |ui: &mut Ui,
                               cfg: &mut nextvc_core::AudioConfig,
                               changed: &mut bool,
                               cmds: &mut Vec<UiCommand>| {
                // Devices & Monitoring Card
                widgets::studio_card(palette, false).show(ui, |ui| {
                    ui.set_width((col_w - 34.0).max(220.0));
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Audio Devices")
                                .size(14.5)
                                .strong()
                                .color(palette.text_primary),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if widgets::secondary_button(ui, palette, "Refresh Devices").clicked() {
                                cmds.push(UiCommand::RefreshAudioDevices);
                            }
                        });
                    });
                    ui.add_space(8.0);

                    // Input Microphone dropdown
                    ui.label(
                        RichText::new("Input Microphone")
                            .size(12.0)
                            .color(palette.text_secondary),
                    );
                    ui.add_space(3.0);
                    let selected_in_name = cfg
                        .input_device
                        .as_ref()
                        .and_then(|id| snapshot.input_devices.iter().find(|d| &d.id == id))
                        .map(|d| d.name.as_str())
                        .unwrap_or("System Default Input");

                    egui::ComboBox::from_id_salt("audio_input_device")
                        .width(ui.available_width())
                        .selected_text(selected_in_name)
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_label(cfg.input_device.is_none(), "System Default Input")
                                .clicked()
                            {
                                cfg.input_device = None;
                                *changed = true;
                            }
                            for dev in &snapshot.input_devices {
                                let is_sel = cfg.input_device.as_deref() == Some(dev.id.as_str());
                                if ui.selectable_label(is_sel, &dev.name).clicked() {
                                    cfg.input_device = Some(dev.id.clone());
                                    *changed = true;
                                }
                            }
                        });

                    ui.add_space(10.0);

                    // Monitoring Output dropdown
                    ui.label(
                        RichText::new("Monitoring Output Device")
                            .size(12.0)
                            .color(palette.text_secondary),
                    );
                    ui.add_space(3.0);
                    let selected_mon_name = cfg
                        .monitor_device
                        .as_ref()
                        .and_then(|id| snapshot.monitor_devices.iter().find(|d| &d.id == id))
                        .map(|d| d.name.as_str())
                        .unwrap_or("System Default Output");

                    egui::ComboBox::from_id_salt("audio_monitor_device")
                        .width(ui.available_width())
                        .selected_text(selected_mon_name)
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_label(
                                    cfg.monitor_device.is_none(),
                                    "System Default Output",
                                )
                                .clicked()
                            {
                                cfg.monitor_device = None;
                                *changed = true;
                            }
                            for dev in &snapshot.monitor_devices {
                                let is_sel = cfg.monitor_device.as_deref() == Some(dev.id.as_str());
                                if ui.selectable_label(is_sel, &dev.name).clicked() {
                                    cfg.monitor_device = Some(dev.id.clone());
                                    *changed = true;
                                }
                            }
                        });

                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(8.0);

                    // Microphone Monitoring toggle
                    let mon_text_w = (ui.available_width() - 56.0).max(140.0);
                    ui.horizontal(|ui| {
                        ui.allocate_ui_with_layout(
                            Vec2::new(mon_text_w, 0.0),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                ui.label(
                                    RichText::new("Microphone Monitoring")
                                        .size(13.0)
                                        .strong()
                                        .color(palette.text_primary),
                                );
                                ui.label(
                                    RichText::new(
                                        "Hear your converted voice locally. Use headphones to prevent feedback.",
                                    )
                                    .size(11.0)
                                    .color(palette.text_muted),
                                );
                            },
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if widgets::studio_toggle(ui, palette, &mut cfg.monitor_enabled)
                                .changed()
                            {
                                *changed = true;
                            }
                        });
                    });
                });

                ui.add_space(10.0);

                // Virtual Microphone Status Card
                widgets::studio_card(palette, snapshot.metrics.virtual_mic_active).show(ui, |ui| {
                    ui.set_width((col_w - 34.0).max(220.0));
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Virtual Microphone")
                                .size(14.5)
                                .strong()
                                .color(palette.text_primary),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if snapshot.metrics.virtual_mic_active {
                                widgets::badge_pill(
                                    ui,
                                    "Connected",
                                    palette.success,
                                    palette.success_soft,
                                    Some(palette.success),
                                );
                            } else {
                                widgets::badge_pill(
                                    ui,
                                    "Disconnected",
                                    palette.danger,
                                    palette.danger_soft,
                                    Some(palette.danger),
                                );
                            }
                        });
                    });

                    ui.add_space(8.0);
                    widgets::sub_panel_frame(palette).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            RichText::new("Linux PipeWire / PulseAudio Source")
                                .size(10.5)
                                .color(palette.text_muted),
                        );
                        ui.add_space(2.0);
                        ui.label(
                            RichText::new(&snapshot.metrics.virtual_mic_name)
                                .size(13.5)
                                .strong()
                                .monospace()
                                .color(palette.text_primary),
                        );
                        ui.add_space(3.0);
                        ui.label(
                            RichText::new(
                                "Choose this source as your microphone in Discord, OBS Studio, Zoom, or browsers. Removed cleanly on exit.",
                            )
                            .size(11.0)
                            .color(palette.text_secondary),
                        );
                    });

                    ui.add_space(8.0);
                    if widgets::primary_button(ui, palette, "Reconnect Virtual Mic").clicked() {
                        cmds.push(UiCommand::ReconnectVirtualMic);
                    }
                });
            };

            let render_right = |ui: &mut Ui, cfg: &mut nextvc_core::AudioConfig, changed: &mut bool| {
                // Live Signal Level Monitor Card (top of right column so meters are ALWAYS visible!)
                widgets::studio_card(palette, false).show(ui, |ui| {
                    ui.set_width((col_w - 34.0).max(220.0));
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Live Signal Meters")
                                .size(14.5)
                                .strong()
                                .color(palette.text_primary),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if input_silent {
                                ui.label(
                                    RichText::new("Silent input — check mic")
                                        .size(11.0)
                                        .color(palette.warning),
                                );
                            } else if snapshot.metrics.gate_open {
                                widgets::badge_pill(
                                    ui,
                                    "Signal Active",
                                    palette.success,
                                    palette.success_soft,
                                    Some(palette.success),
                                );
                            }
                        });
                    });
                    ui.add_space(6.0);
                    let meter_w = (ui.available_width() - 125.0).max(100.0);
                    widgets::level_meter_bar(
                        ui,
                        palette,
                        "IN",
                        meters.input.rms_db,
                        meters.input.peak_db,
                        meters.input.peak_hold_db,
                        meters.input.is_clipped(now),
                        meter_w,
                    );
                    ui.add_space(5.0);
                    widgets::level_meter_bar(
                        ui,
                        palette,
                        "OUT",
                        meters.output.rms_db,
                        meters.output.peak_db,
                        meters.output.peak_hold_db,
                        meters.output.is_clipped(now),
                        meter_w,
                    );
                });

                ui.add_space(10.0);

                // Gain & DSP Conditioning Card
                widgets::studio_card(palette, false).show(ui, |ui| {
                    ui.set_width((col_w - 34.0).max(220.0));
                    ui.label(
                        RichText::new("Signal Conditioning & Gain")
                            .size(14.5)
                            .strong()
                            .color(palette.text_primary),
                    );
                    ui.add_space(8.0);

                    if widgets::slider_with_reset(
                        ui,
                        palette,
                        "Input Gain",
                        &mut cfg.input_gain_db,
                        -24.0..=24.0,
                        0.0,
                        "dB",
                        1,
                    ) {
                        *changed = true;
                    }
                    ui.add_space(6.0);
                    if widgets::slider_with_reset(
                        ui,
                        palette,
                        "Output Gain",
                        &mut cfg.output_gain_db,
                        -24.0..=24.0,
                        0.0,
                        "dB",
                        1,
                    ) {
                        *changed = true;
                    }

                    ui.add_space(8.0);
                    ui.separator();
                    ui.add_space(8.0);

                    // Noise Suppression
                    let dsp_text_w = (ui.available_width() - 56.0).max(140.0);
                    ui.horizontal(|ui| {
                        ui.allocate_ui_with_layout(
                            Vec2::new(dsp_text_w, 0.0),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                ui.label(
                                    RichText::new("Noise Suppression")
                                        .size(13.0)
                                        .strong()
                                        .color(palette.text_primary),
                                );
                                ui.label(
                                    RichText::new(
                                        "Removes steady fan hiss and hum before NextVC conversion.",
                                    )
                                    .size(11.0)
                                    .color(palette.text_muted),
                                );
                            },
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if widgets::studio_toggle(ui, palette, &mut cfg.noise_suppression)
                                .changed()
                            {
                                *changed = true;
                            }
                        });
                    });

                    ui.add_space(8.0);

                    // Noise Gate + Live Gate Open/Closed LED
                    ui.horizontal(|ui| {
                        ui.allocate_ui_with_layout(
                            Vec2::new(dsp_text_w, 0.0),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("Noise Gate")
                                            .size(13.0)
                                            .strong()
                                            .color(palette.text_primary),
                                    );
                                    ui.add_space(4.0);
                                    if cfg.noise_gate_enabled {
                                        if snapshot.metrics.gate_open {
                                            widgets::badge_pill(
                                                ui,
                                                "Gate Open",
                                                palette.success,
                                                palette.success_soft,
                                                Some(palette.success),
                                            );
                                        } else {
                                            widgets::badge_pill(
                                                ui,
                                                "Gate Closed",
                                                palette.text_muted,
                                                palette.bg_input,
                                                Some(palette.text_muted),
                                            );
                                        }
                                    }
                                });
                                ui.label(
                                    RichText::new(
                                        "Mutes room background noise and clicks between words.",
                                    )
                                    .size(11.0)
                                    .color(palette.text_muted),
                                );
                            },
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if widgets::studio_toggle(ui, palette, &mut cfg.noise_gate_enabled)
                                .changed()
                            {
                                *changed = true;
                            }
                        });
                    });

                    ui.add_space(5.0);
                    ui.add_enabled_ui(cfg.noise_gate_enabled, |ui| {
                        if widgets::slider_with_reset(
                            ui,
                            palette,
                            "Gate Threshold",
                            &mut cfg.noise_gate_threshold_db,
                            -75.0..=-10.0,
                            -55.0,
                            "dB",
                            1,
                        ) {
                            *changed = true;
                        }
                    });

                    ui.add_space(8.0);

                    // Output Limiter
                    ui.horizontal(|ui| {
                        ui.allocate_ui_with_layout(
                            Vec2::new(dsp_text_w, 0.0),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                ui.label(
                                    RichText::new("Output Safety Limiter")
                                        .size(13.0)
                                        .strong()
                                        .color(palette.text_primary),
                                );
                                ui.label(
                                    RichText::new(
                                        "Prevents hard clipping and loud spikes on the virtual mic.",
                                    )
                                    .size(11.0)
                                    .color(palette.text_muted),
                                );
                            },
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if widgets::studio_toggle(ui, palette, &mut cfg.limiter_enabled)
                                .changed()
                            {
                                *changed = true;
                            }
                        });
                    });
                });
            };

            if two_col {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    ui.allocate_ui_with_layout(
                        Vec2::new(col_w, 0.0),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| render_left(ui, &mut cfg, &mut cfg_changed, out_cmds),
                    );
                    ui.allocate_ui_with_layout(
                        Vec2::new(col_w, 0.0),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| render_right(ui, &mut cfg, &mut cfg_changed),
                    );
                });
            } else {
                render_left(ui, &mut cfg, &mut cfg_changed, out_cmds);
                ui.add_space(12.0);
                render_right(ui, &mut cfg, &mut cfg_changed);
            }
        });

    if cfg_changed {
        out_cmds.push(UiCommand::UpdateAudioConfig(cfg));
    }
}
