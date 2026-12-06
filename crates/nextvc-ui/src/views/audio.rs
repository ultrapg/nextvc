use crate::state::{MeterBallistics, UiSnapshot};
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
        "Select hardware devices, tune vocal conditioning DSP, and manage your PipeWire virtual mic",
    );
    ui.add_space(12.0);

    let mut cfg = snapshot.config.audio.clone();
    let mut cfg_changed = false;

    egui::ScrollArea::vertical()
        .id_salt("audio_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let avail = ui.available_width();
            let two_col = avail >= 740.0;
            let gap = 14.0;
            let col_w = if two_col {
                ((avail - gap) * 0.5).floor()
            } else {
                avail
            };

            let render_left = |ui: &mut Ui, cfg: &mut nextvc_core::AudioConfig, changed: &mut bool, cmds: &mut Vec<UiCommand>| {
                // Devices & Monitoring Card
                widgets::studio_card(palette, false).show(ui, |ui| {
                    ui.set_width((col_w - 34.0).max(220.0));
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Audio Devices")
                                .size(15.0)
                                .strong()
                                .color(palette.text_primary),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if widgets::secondary_button(ui, palette, "Refresh Devices").clicked() {
                                cmds.push(UiCommand::RefreshAudioDevices);
                            }
                        });
                    });
                    ui.add_space(10.0);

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

                    ui.add_space(12.0);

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

                    ui.add_space(12.0);
                    ui.separator();
                    ui.add_space(10.0);

                    // Microphone Monitoring toggle
                    let mon_text_w = (ui.available_width() - 56.0).max(140.0);
                    ui.horizontal(|ui| {
                        ui.allocate_ui_with_layout(
                            Vec2::new(mon_text_w, 0.0),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                ui.label(
                                    RichText::new("Microphone Monitoring")
                                        .size(13.5)
                                        .strong()
                                        .color(palette.text_primary),
                                );
                                ui.label(
                                    RichText::new(
                                        "Listen to your converted voice locally. Use headphones to prevent feedback.",
                                    )
                                    .size(11.5)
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

                ui.add_space(14.0);

                // Virtual Microphone Status Card
                widgets::studio_card(palette, snapshot.metrics.virtual_mic_active).show(ui, |ui| {
                    ui.set_width((col_w - 34.0).max(220.0));
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Virtual Microphone")
                                .size(15.0)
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

                    ui.add_space(10.0);
                    widgets::sub_panel_frame(palette).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            RichText::new("Linux PipeWire / PulseAudio Source")
                                .size(11.0)
                                .color(palette.text_muted),
                        );
                        ui.add_space(2.0);
                        ui.label(
                            RichText::new(&snapshot.metrics.virtual_mic_name)
                                .size(14.0)
                                .strong()
                                .monospace()
                                .color(palette.text_primary),
                        );
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(
                                "Select this device as your microphone in Discord, OBS Studio, Zoom, or browsers. Automatically removed cleanly on exit.",
                            )
                            .size(11.5)
                            .color(palette.text_secondary),
                        );
                    });

                    ui.add_space(10.0);
                    if widgets::primary_button(ui, palette, "Reconnect Virtual Mic").clicked() {
                        cmds.push(UiCommand::ReconnectVirtualMic);
                    }
                });
            };

            let render_right = |ui: &mut Ui, cfg: &mut nextvc_core::AudioConfig, changed: &mut bool| {
                // Gain & DSP Conditioning Card
                widgets::studio_card(palette, false).show(ui, |ui| {
                    ui.set_width((col_w - 34.0).max(220.0));
                    ui.label(
                        RichText::new("Signal Conditioning & Gain")
                            .size(15.0)
                            .strong()
                            .color(palette.text_primary),
                    );
                    ui.add_space(10.0);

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
                    ui.add_space(10.0);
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

                    ui.add_space(12.0);
                    ui.separator();
                    ui.add_space(10.0);

                    // Noise Suppression
                    let dsp_text_w = (ui.available_width() - 56.0).max(140.0);
                    ui.horizontal(|ui| {
                        ui.allocate_ui_with_layout(
                            Vec2::new(dsp_text_w, 0.0),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                ui.label(
                                    RichText::new("Noise Suppression")
                                        .size(13.5)
                                        .strong()
                                        .color(palette.text_primary),
                                );
                                ui.label(
                                    RichText::new("Reduces steady room hiss and fan noise before AI conversion.")
                                        .size(11.5)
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

                    ui.add_space(10.0);

                    // Noise Gate + Live Gate Open/Closed LED
                    ui.horizontal(|ui| {
                        ui.allocate_ui_with_layout(
                            Vec2::new(dsp_text_w, 0.0),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("Noise Gate")
                                            .size(13.5)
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
                                        "Mutes background noise and keyboard clicks when you stop speaking.",
                                    )
                                    .size(11.5)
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

                    ui.add_space(6.0);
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

                    ui.add_space(10.0);

                    // Output Limiter
                    ui.horizontal(|ui| {
                        ui.allocate_ui_with_layout(
                            Vec2::new(dsp_text_w, 0.0),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                ui.label(
                                    RichText::new("Output Safety Limiter")
                                        .size(13.5)
                                        .strong()
                                        .color(palette.text_primary),
                                );
                                ui.label(
                                    RichText::new(
                                        "Prevents hard clipping and sudden loud spikes on the virtual mic.",
                                    )
                                    .size(11.5)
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

                ui.add_space(10.0);

                // Live Signal Level Monitor Card
                widgets::studio_card(palette, false).show(ui, |ui| {
                    ui.set_width((col_w - 34.0).max(220.0));
                    ui.label(
                        RichText::new("Live Signal Meters")
                            .size(14.0)
                            .strong()
                            .color(palette.text_primary),
                    );
                    ui.add_space(8.0);
                    let meter_w = (ui.available_width() - 125.0).max(110.0);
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
                    ui.add_space(6.0);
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
                ui.add_space(14.0);
                render_right(ui, &mut cfg, &mut cfg_changed);
            }
        });

    if cfg_changed {
        out_cmds.push(UiCommand::UpdateAudioConfig(cfg));
    }
}
