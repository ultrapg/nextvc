use crate::state::UiSnapshot;
use crate::theme::StudioPalette;
use crate::widgets;
use egui::{RichText, Rounding, Sense, Stroke, Ui, Vec2};
use nextvc_core::{BackendKind, PerformancePreset, UiCommand};

/// Renders the Performance presets, backend/GPU/CPU tuning, model unloading, and live telemetry dashboard.
pub fn show(
    ui: &mut Ui,
    palette: &StudioPalette,
    snapshot: &UiSnapshot,
    out_cmds: &mut Vec<UiCommand>,
) {
    widgets::section_header(
        ui,
        palette,
        "Performance & Telemetry",
        "Balance latency and CPU/GPU load, configure threading, and monitor real-time engine health",
    );
    ui.add_space(12.0);

    egui::ScrollArea::vertical()
        .id_salt("performance_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // 1. Live Telemetry Dashboard (prominent top summary or compact presets)
            // Keep presets compact so Live Engine Telemetry KPIs are immediately visible on screen
            ui.label(
                RichText::new("PERFORMANCE PRESET")
                    .size(10.5)
                    .strong()
                    .color(palette.text_muted),
            );
            ui.add_space(4.0);

            let avail = ui.available_width();
            let gap = 12.0;
            let card_w = ((avail - gap * 2.0) / 3.0).max(160.0).floor();

            let presets: [(PerformancePreset, &str, &str, &str); 3] = [
                (
                    PerformancePreset::Eco,
                    "Eco",
                    "~80–95 ms · Lowest CPU",
                    "Larger audio ring buffer and conservative thread load for laptops and battery life.",
                ),
                (
                    PerformancePreset::Balanced,
                    "Balanced",
                    "~60–75 ms · Recommended",
                    "Optimal studio balance of natural responsiveness, low jitter, and reliable xrun headroom.",
                ),
                (
                    PerformancePreset::Quality,
                    "Quality",
                    "~50–60 ms · Tightest Latency",
                    "Smallest real-time scheduling jitter and full-precision DSP for live streaming and calls.",
                ),
            ];

            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for (preset, title, badge, desc) in presets {
                    let selected = snapshot.config.audio.buffer_preset == preset;
                    ui.allocate_ui_with_layout(
                        Vec2::new(card_w, 0.0),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            let frame_resp = widgets::studio_card(palette, selected).show(ui, |ui| {
                                ui.set_width((card_w - 34.0).max(120.0));
                                ui.set_min_height(78.0);
                                ui.vertical(|ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(title)
                                                .size(15.0)
                                                .strong()
                                                .color(palette.text_primary),
                                        );
                                        if selected {
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    widgets::badge_pill(
                                                        ui,
                                                        "Active",
                                                        palette.accent,
                                                        palette.accent_soft,
                                                        Some(palette.accent),
                                                    );
                                                },
                                            );
                                        }
                                    });
                                    ui.add_space(3.0);
                                    ui.label(
                                        RichText::new(badge)
                                            .size(11.5)
                                            .monospace()
                                            .color(if selected {
                                                palette.accent
                                            } else {
                                                palette.text_secondary
                                            }),
                                    );
                                    ui.add_space(4.0);
                                    ui.label(
                                        RichText::new(desc)
                                            .size(11.5)
                                            .color(palette.text_muted),
                                    );
                                });
                            });
                            let click = ui.interact(
                                frame_resp.response.rect,
                                ui.id().with(("preset_card", title)),
                                Sense::click(),
                            );
                            if click.clicked() && !selected {
                                out_cmds.push(UiCommand::SetPreset(preset));
                            }
                        },
                    );
                }
            });

            ui.add_space(10.0);

            // 2. Live Telemetry Dashboard (prominently visible right below presets)
            show_telemetry_card(ui, palette, snapshot, avail);

            ui.add_space(10.0);

            // 3. Compute Backend + CPU/GPU Configuration
            let two_col = avail >= 760.0;
            let col_w = if two_col {
                ((avail - gap) * 0.5).floor()
            } else {
                avail
            };

            let render_compute = |ui: &mut Ui, cmds: &mut Vec<UiCommand>| {
                widgets::studio_card(palette, false).show(ui, |ui| {
                    ui.set_width((col_w - 34.0).max(220.0));
                    ui.label(
                        RichText::new("Compute Backend & GPU Acceleration")
                            .size(15.0)
                            .strong()
                            .color(palette.text_primary),
                    );
                    ui.add_space(8.0);

                    let current_backend = snapshot.config.backend;
                    let is_auto = matches!(current_backend, BackendKind::Auto);
                    let is_cpu = matches!(current_backend, BackendKind::Cpu);
                    let is_gpu = matches!(current_backend, BackendKind::Gpu { .. });

                    let first_supported_gpu = snapshot
                        .gpus
                        .iter()
                        .find(|g| g.supported)
                        .map(|g| g.index);

                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        if widgets::filter_chip(ui, palette, "Automatic", is_auto).clicked()
                            && !is_auto
                        {
                            cmds.push(UiCommand::SelectBackend(BackendKind::Auto));
                        }
                        if widgets::filter_chip(ui, palette, "CPU Only", is_cpu).clicked()
                            && !is_cpu
                        {
                            cmds.push(UiCommand::SelectBackend(BackendKind::Cpu));
                        }
                        if widgets::filter_chip(ui, palette, "GPU (Vulkan)", is_gpu).clicked()
                            && !is_gpu
                        {
                            let idx = first_supported_gpu.unwrap_or(0);
                            cmds.push(UiCommand::SelectBackend(BackendKind::Gpu {
                                device_index: idx,
                            }));
                        }
                    });

                    ui.add_space(12.0);
                    ui.label(
                        RichText::new("Detected GPU Device")
                            .size(12.0)
                            .color(palette.text_secondary),
                    );
                    ui.add_space(4.0);

                    if snapshot.gpus.is_empty() {
                        widgets::sub_panel_frame(palette).show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(
                                RichText::new("No Vulkan-compatible GPU detected")
                                    .size(12.5)
                                    .strong()
                                    .color(palette.warning),
                            );
                            ui.label(
                                RichText::new(
                                    "NextVC automatically runs on optimized native CPU SIMD (AVX2 / scalar fallback).",
                                )
                                .size(11.5)
                                .color(palette.text_muted),
                            );
                        });
                    } else {
                        let selected_gpu_idx = match current_backend {
                            BackendKind::Gpu { device_index } => device_index,
                            _ => first_supported_gpu.unwrap_or(snapshot.gpus[0].index),
                        };
                        let selected_gpu = snapshot
                            .gpus
                            .iter()
                            .find(|g| g.index == selected_gpu_idx)
                            .unwrap_or(&snapshot.gpus[0]);

                        egui::ComboBox::from_id_salt("gpu_device_selector")
                            .width(ui.available_width())
                            .selected_text(format!(
                                "{} ({})",
                                selected_gpu.name, selected_gpu.backend_api
                            ))
                            .show_ui(ui, |ui| {
                                for gpu in &snapshot.gpus {
                                    let kind = if gpu.is_discrete {
                                        "Discrete"
                                    } else {
                                        "Integrated"
                                    };
                                    let status = if gpu.supported {
                                        "Supported"
                                    } else {
                                        "Unsupported"
                                    };
                                    let text = format!(
                                        "{} · {} {} [{}]",
                                        gpu.name, gpu.vendor, kind, status
                                    );
                                    let is_cur = matches!(
                                        current_backend,
                                        BackendKind::Gpu { device_index } if device_index == gpu.index
                                    );
                                    if ui.selectable_label(is_cur, text).clicked() {
                                        cmds.push(UiCommand::SelectBackend(BackendKind::Gpu {
                                            device_index: gpu.index,
                                        }));
                                    }
                                }
                            });

                        ui.add_space(6.0);
                        if !selected_gpu.supported {
                            let reason = selected_gpu
                                .reason_if_unsupported
                                .as_deref()
                                .unwrap_or("Adapter lacks required compute shader features.");
                            ui.label(
                                RichText::new(format!(
                                    "Unavailable: {reason} Falling back safely to CPU."
                                ))
                                .size(11.5)
                                .color(palette.warning),
                            );
                        } else {
                            ui.label(
                                RichText::new(format!(
                                    "{} · {} adapter ready · Automatic CPU fallback enabled on error",
                                    selected_gpu.vendor,
                                    if selected_gpu.is_discrete {
                                        "Discrete GPU"
                                    } else {
                                        "Integrated GPU"
                                    }
                                ))
                                .size(11.5)
                                .color(palette.text_muted),
                            );
                        }
                    }

                    ui.add_space(12.0);
                    ui.separator();
                    ui.add_space(10.0);

                    // Automatic Model Unloading on Inactivity
                    let mut prefs = snapshot.config.preferences.clone();
                    let current_unload = prefs.auto_unload_idle_secs;
                    let unload_label = |secs: Option<u64>| -> &'static str {
                        match secs {
                            None => "Never (Keep Model Resident)",
                            Some(120) => "After 2 minutes idle",
                            Some(300) => "After 5 minutes idle",
                            Some(900) => "After 15 minutes idle",
                            Some(1800) => "After 30 minutes idle",
                            Some(_) => "Custom idle timeout",
                        }
                    };

                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(
                                RichText::new("Automatic Model Unloading")
                                    .size(13.0)
                                    .strong()
                                    .color(palette.text_primary),
                            );
                            ui.label(
                                RichText::new(
                                    "Frees RAM automatically when voice conversion stays inactive.",
                                )
                                .size(11.5)
                                .color(palette.text_muted),
                            );
                        });
                    });
                    ui.add_space(6.0);
                    let mut unload_changed = false;
                    egui::ComboBox::from_id_salt("auto_unload_timeout")
                        .width(ui.available_width())
                        .selected_text(unload_label(current_unload))
                        .show_ui(ui, |ui| {
                            for opt in [None, Some(120), Some(300), Some(900), Some(1800)] {
                                if ui
                                    .selectable_label(current_unload == opt, unload_label(opt))
                                    .clicked()
                                {
                                    prefs.auto_unload_idle_secs = opt;
                                    unload_changed = true;
                                }
                            }
                        });
                    if unload_changed {
                        cmds.push(UiCommand::UpdatePreferences(prefs));
                    }
                });
            };

            let render_cpu = |ui: &mut Ui, cmds: &mut Vec<UiCommand>| {
                widgets::studio_card(palette, false).show(ui, |ui| {
                    ui.set_width((col_w - 34.0).max(220.0));
                    let mut cpu = snapshot.config.cpu.clone();
                    let mut cpu_changed = false;

                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("CPU Threading & Affinity")
                                .size(15.0)
                                .strong()
                                .color(palette.text_primary),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if cpu.avx2_available && !cpu.force_scalar {
                                widgets::badge_pill(
                                    ui,
                                    "AVX2 SIMD",
                                    palette.success,
                                    palette.success_soft,
                                    Some(palette.success),
                                );
                            } else {
                                widgets::badge_pill(
                                    ui,
                                    "Scalar Path",
                                    palette.warning,
                                    palette.warning_soft,
                                    Some(palette.warning),
                                );
                            }
                        });
                    });
                    ui.add_space(10.0);

                    let logical_cores = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .clamp(1, 32);

                    let mut thread_f = cpu.threads.clamp(1, logical_cores) as f32;
                    let default_threads = logical_cores.min(4).max(1) as f32;
                    if widgets::slider_with_reset(
                        ui,
                        palette,
                        &format!("Inference Worker Threads (1–{logical_cores})"),
                        &mut thread_f,
                        1.0..=(logical_cores as f32),
                        default_threads,
                        "threads",
                        0,
                    ) {
                        cpu.threads = (thread_f.round() as usize).clamp(1, logical_cores);
                        cpu_changed = true;
                    }

                    ui.add_space(10.0);

                    // Core Affinity selector
                    ui.label(
                        RichText::new("CPU Core Affinity")
                            .size(12.5)
                            .color(palette.text_secondary),
                    );
                    ui.add_space(4.0);

                    let is_auto_aff = cpu.core_affinity.is_none();
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                        if widgets::filter_chip(ui, palette, "OS Automatic", is_auto_aff).clicked()
                            && !is_auto_aff
                        {
                            cpu.core_affinity = None;
                            cpu_changed = true;
                        }
                        if widgets::filter_chip(
                            ui,
                            palette,
                            &format!("Pin First {} Cores", cpu.threads),
                            cpu.core_affinity
                                .as_ref()
                                .is_some_and(|v| v == &(0..cpu.threads).collect::<Vec<_>>()),
                        )
                        .clicked()
                        {
                            cpu.core_affinity = Some((0..cpu.threads).collect());
                            cpu_changed = true;
                        }
                        if widgets::filter_chip(
                            ui,
                            palette,
                            "Custom Core Mask",
                            cpu.core_affinity.is_some(),
                        )
                        .clicked()
                            && cpu.core_affinity.is_none()
                        {
                            cpu.core_affinity = Some((0..cpu.threads.min(logical_cores)).collect());
                            cpu_changed = true;
                        }
                    });

                    if let Some(ref mut mask) = cpu.core_affinity {
                        ui.add_space(6.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                            for core in 0..logical_cores.min(16) {
                                let pinned = mask.contains(&core);
                                let btn = egui::Button::new(
                                    RichText::new(format!("C{core}"))
                                        .size(11.0)
                                        .monospace()
                                        .color(if pinned {
                                            palette.accent
                                        } else {
                                            palette.text_muted
                                        }),
                                )
                                .fill(if pinned {
                                    palette.accent_soft
                                } else {
                                    palette.bg_input
                                })
                                .stroke(Stroke::new(
                                    1.0_f32,
                                    if pinned {
                                        palette.accent
                                    } else {
                                        palette.border_subtle
                                    },
                                ))
                                .rounding(Rounding::same(6.0))
                                .min_size(Vec2::new(34.0, 24.0));
                                if ui.add(btn).clicked() {
                                    if pinned {
                                        if mask.len() > 1 {
                                            mask.retain(|&c| c != core);
                                            cpu_changed = true;
                                        }
                                    } else {
                                        mask.push(core);
                                        mask.sort_unstable();
                                        cpu_changed = true;
                                    }
                                }
                            }
                        });
                    }

                    ui.add_space(12.0);
                    ui.separator();
                    ui.add_space(10.0);

                    // Force Scalar diagnostic toggle
                    let label_w = (ui.available_width() - 56.0).max(140.0);
                    ui.horizontal(|ui| {
                        ui.allocate_ui_with_layout(
                            Vec2::new(label_w, 0.0),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                ui.label(
                                    RichText::new("Force Portable Scalar CPU Path")
                                        .size(13.0)
                                        .strong()
                                        .color(palette.text_primary),
                                );
                                ui.label(
                                    RichText::new(
                                        "Diagnostic override: disables AVX2 kernels to verify baseline x86-64 behavior.",
                                    )
                                    .size(11.5)
                                    .color(palette.text_muted),
                                );
                            },
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if widgets::studio_toggle(ui, palette, &mut cpu.force_scalar).changed()
                            {
                                cpu_changed = true;
                            }
                        });
                    });

                    if cpu_changed {
                        cmds.push(UiCommand::UpdateCpuConfig(cpu));
                    }
                });
            };

            if two_col {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    ui.allocate_ui_with_layout(
                        Vec2::new(col_w, 0.0),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| render_compute(ui, out_cmds),
                    );
                    ui.allocate_ui_with_layout(
                        Vec2::new(col_w, 0.0),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| render_cpu(ui, out_cmds),
                    );
                });
            } else {
                render_compute(ui, out_cmds);
                ui.add_space(12.0);
                render_cpu(ui, out_cmds);
            }
        });
}

fn show_telemetry_card(
    ui: &mut Ui,
    palette: &StudioPalette,
    snapshot: &UiSnapshot,
    avail: f32,
) {
    let full_card_w = (avail - 34.0).max(300.0);
    widgets::studio_card(palette, false).show(ui, |ui| {
        ui.set_width(full_card_w);
        let m = &snapshot.metrics;

        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Live Engine Telemetry")
                    .size(14.5)
                    .strong()
                    .color(palette.text_primary),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                widgets::badge_pill(
                    ui,
                    &m.active_backend,
                    palette.accent,
                    palette.accent_soft,
                    Some(palette.accent),
                );
            });
        });

        ui.add_space(6.0);

        // Inference hop time vs budget progress bar
        let budget = m.hop_budget_ms.max(1.0);
        let pct = (m.inference_ms / budget) * 100.0;
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Inference Hop Load")
                    .size(11.5)
                    .color(palette.text_secondary),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format!(
                        "{:.1} ms / {:.1} ms budget ({:.0}%)",
                        m.inference_ms, budget, pct
                    ))
                    .size(11.5)
                    .monospace()
                    .strong()
                    .color(if pct < 55.0 {
                        palette.success
                    } else if pct < 85.0 {
                        palette.warning
                    } else {
                        palette.danger
                    }),
                );
            });
        });
        ui.add_space(4.0);
        widgets::hop_budget_bar(ui, palette, m.inference_ms, budget);
        ui.add_space(10.0);

        // 6 KPI tiles in a single responsive studio telemetry strip (or 2x3 if narrow)
        let tile_gap = 8.0;
        let inner_w = ui.available_width();
        let cols = if inner_w >= 820.0 { 6 } else { 3 };
        let tile_w = ((inner_w - tile_gap * (cols - 1) as f32) / cols as f32)
            .max(120.0)
            .floor();

        let latency_color = if m.latency_ms <= 85.0 {
            palette.success
        } else if m.latency_ms <= 110.0 {
            palette.warning
        } else {
            palette.danger
        };
        let xrun_color = if m.xruns == 0 {
            palette.success
        } else {
            palette.danger
        };

        let kpis = [
            (
                "Latency",
                format!("{:.1} ms", m.latency_ms),
                "Target 50–100 ms".into(),
                latency_color,
            ),
            (
                "Inference",
                format!("{:.2} ms", m.inference_ms),
                format!("Budget {:.0} ms", budget),
                palette.text_primary,
            ),
            (
                "Backend",
                m.active_backend.clone(),
                "Real-time SIMD".into(),
                palette.accent,
            ),
            (
                "Memory",
                format!("{:.0} MB", m.ram_rss_mb),
                "Active < 200 MB".into(),
                if m.ram_rss_mb <= 200.0 {
                    palette.text_primary
                } else {
                    palette.warning
                },
            ),
            (
                "CPU Load",
                format!("{:.1}%", m.cpu_usage_pct),
                "Process total".into(),
                palette.text_primary,
            ),
            (
                "Xruns",
                m.xruns.to_string(),
                if m.xruns == 0 {
                    "Glitch-free".into()
                } else {
                    "Increase buffer".into()
                },
                xrun_color,
            ),
        ];

        for (row_idx, chunk) in kpis.chunks(cols).enumerate() {
            if row_idx > 0 {
                ui.add_space(8.0);
            }
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = tile_gap;
                for (title, val, sub, col) in chunk {
                    show_kpi_tile(ui, palette, tile_w, title, val, sub, *col);
                }
            });
        }
    });
}

fn show_kpi_tile(
    ui: &mut Ui,
    palette: &StudioPalette,
    width: f32,
    title: &str,
    value: &str,
    subtitle: &str,
    value_color: egui::Color32,
) {
    ui.allocate_ui_with_layout(
        Vec2::new(width, 0.0),
        egui::Layout::top_down(egui::Align::LEFT),
        |ui| {
            egui::Frame::none()
                .fill(palette.bg_input)
                .stroke(Stroke::new(1.0_f32, palette.border_subtle))
                .rounding(Rounding::same(8.0))
                .inner_margin(egui::Margin::symmetric(10.0, 8.0))
                .show(ui, |ui| {
                    ui.set_width((width - 22.0).max(96.0));
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 2.0;
                        ui.label(RichText::new(title).size(10.5).color(palette.text_muted));
                        ui.label(
                            RichText::new(value)
                                .size(14.5)
                                .strong()
                                .monospace()
                                .color(value_color),
                        );
                        ui.label(
                            RichText::new(subtitle)
                                .size(10.0)
                                .color(palette.text_secondary),
                        );
                    });
                });
        },
    );
}
