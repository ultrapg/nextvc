use crate::state::{UiSnapshot, VoiceFilter};
use crate::theme::StudioPalette;
use crate::widgets;
use egui::{Margin, RichText, Rounding, Sense, Stroke, Ui, Vec2};
use nextvc_core::{ModelMetadata, UiCommand, VoiceGender, VoiceSettings};

/// Persistent UI state local to the Voices view.
#[derive(Debug, Default)]
pub struct VoicesViewState {
    pub filter: VoiceFilter,
    pub search_query: String,
}

/// Resolves display name for a voice (custom user alias if set, otherwise model name).
pub fn display_voice_name<'a>(model: &'a ModelMetadata, settings: Option<&'a VoiceSettings>) -> &'a str {
    settings
        .and_then(|s| s.custom_name.as_deref())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&model.name)
}

/// Formats the compact tuning summary shown at the bottom-left of a voice card.
pub fn format_voice_card_summary(settings: Option<&VoiceSettings>) -> String {
    let pitch = settings.map(|s| s.pitch_semitones).unwrap_or(0.0);
    let auto_p = settings.map(|s| s.auto_pitch).unwrap_or(true);
    let strength = settings.map(|s| s.conversion_strength).unwrap_or(0.0);
    let pitch_label = if auto_p && pitch.abs() < 0.05 {
        "Auto Pitch".to_owned()
    } else if auto_p {
        format!("Auto {pitch:+.1} st")
    } else if pitch.abs() < 0.05 {
        "0.0 st".to_owned()
    } else {
        format!("{pitch:+.1} st")
    };
    let timbre_label = if strength <= 0.01 {
        "Natural".to_owned()
    } else {
        format!("VQ {:.0}%", strength * 100.0)
    };
    format!("{pitch_label} · {timbre_label}")
}

/// Renders the Voices library grid and right-hand Voice Inspector panel.
pub fn show(
    ui: &mut Ui,
    palette: &StudioPalette,
    snapshot: &UiSnapshot,
    view_state: &mut VoicesViewState,
    pulse_phase: f32,
    out_cmds: &mut Vec<UiCommand>,
) {
    widgets::section_header(
        ui,
        palette,
        "Voices",
        "Choose a target voice identity and customize pitch, formant, strength, and gain trim",
    );
    ui.add_space(12.0);

    let total_width = ui.available_width();
    let inspector_width = if total_width >= 820.0 { 286.0 } else { 250.0 };
    let grid_width = (total_width - inspector_width - 14.0).max(260.0);

    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 14.0;

        // Left column: Search + Filter chips + Voice card grid
        ui.allocate_ui_with_layout(
            Vec2::new(grid_width, ui.available_height()),
            egui::Layout::top_down(egui::Align::LEFT),
            |ui| {
                // Search bar + filter row
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                    let search_w = (grid_width * 0.36).clamp(150.0, 220.0);
                    let search_edit = egui::TextEdit::singleline(&mut view_state.search_query)
                        .hint_text("Search voices...")
                        .desired_width(search_w)
                        .margin(Margin::symmetric(10.0, 6.0));
                    ui.add(search_edit);

                    if !view_state.search_query.is_empty()
                        && widgets::secondary_button(ui, palette, "Clear").clicked()
                    {
                        view_state.search_query.clear();
                    }
                });

                ui.add_space(6.0);

                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                    for filter in VoiceFilter::ALL {
                        let selected = view_state.filter == filter;
                        if widgets::filter_chip(ui, palette, filter.label(), selected).clicked() {
                            view_state.filter = filter;
                        }
                    }
                });

                ui.add_space(10.0);

                // Filter matching voices
                let query = view_state.search_query.trim().to_ascii_lowercase();
                let filtered: Vec<&ModelMetadata> = snapshot
                    .voices
                    .iter()
                    .filter(|v| {
                        let settings = snapshot.config.voice_settings.get(&v.id);
                        let is_fav = settings.is_some_and(|s| s.favorite);
                        let matches_tab = match view_state.filter {
                            VoiceFilter::All => true,
                            VoiceFilter::Favorites => is_fav,
                            VoiceFilter::Female => v.gender == VoiceGender::Female,
                            VoiceFilter::Male => v.gender == VoiceGender::Male,
                            VoiceFilter::BuiltIn => v.built_in,
                            VoiceFilter::Imported => !v.built_in,
                        };
                        if !matches_tab {
                            return false;
                        }
                        if query.is_empty() {
                            return true;
                        }
                        let name = display_voice_name(v, settings).to_ascii_lowercase();
                        name.contains(&query) || v.description.to_ascii_lowercase().contains(&query)
                    })
                    .collect();

                egui::ScrollArea::vertical()
                    .id_salt("voices_grid_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if filtered.is_empty() {
                            widgets::studio_card(palette, false).show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.vertical_centered(|ui| {
                                    ui.add_space(18.0);
                                    ui.label(
                                        RichText::new("No matching voices found")
                                            .size(15.0)
                                            .strong()
                                            .color(palette.text_primary),
                                    );
                                    ui.add_space(4.0);
                                    ui.label(
                                        RichText::new("Try another filter or import a custom Beatrice v2 model in Models.")
                                            .size(12.5)
                                            .color(palette.text_secondary),
                                    );
                                    ui.add_space(18.0);
                                });
                            });
                            return;
                        }

                        let avail = ui.available_width();
                        let cols = if avail >= 520.0 { 2 } else { 1 };
                        let gap = 12.0;
                        let card_w = ((avail - gap * (cols - 1) as f32) / cols as f32).floor();

                        for row in filtered.chunks(cols) {
                            ui.horizontal_top(|ui| {
                                ui.spacing_mut().item_spacing.x = gap;
                                for voice in row {
                                    ui.allocate_ui_with_layout(
                                        Vec2::new(card_w, 0.0),
                                        egui::Layout::top_down(egui::Align::LEFT),
                                        |ui| {
                                            show_voice_card(
                                                ui,
                                                palette,
                                                snapshot,
                                                voice,
                                                card_w,
                                                pulse_phase,
                                                out_cmds,
                                            );
                                        },
                                    );
                                }
                            });
                            ui.add_space(12.0);
                        }
                    });
            },
        );

        // Right column: Voice Inspector Drawer
        ui.allocate_ui_with_layout(
            Vec2::new(inspector_width, ui.available_height()),
            egui::Layout::top_down(egui::Align::LEFT),
            |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("voice_inspector_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        show_voice_inspector(ui, palette, snapshot, pulse_phase, out_cmds);
                    });
            },
        );
    });
}

fn show_voice_card(
    ui: &mut Ui,
    palette: &StudioPalette,
    snapshot: &UiSnapshot,
    voice: &ModelMetadata,
    width: f32,
    pulse_phase: f32,
    out_cmds: &mut Vec<UiCommand>,
) {
    let is_selected = snapshot.config.selected_voice.as_ref() == Some(&voice.id);
    let settings = snapshot.config.voice_settings.get(&voice.id);
    let is_fav = settings.is_some_and(|s| s.favorite);
    let name = display_voice_name(voice, settings);
    let is_converting = is_selected && snapshot.config.audio.conversion_enabled;

    let mut select_clicked = false;
    let mut fav_clicked = false;

    let frame_resp = widgets::studio_card(palette, is_selected).show(ui, |ui| {
        ui.set_width((width - 34.0).max(160.0));
        ui.set_min_height(132.0);
        ui.vertical(|ui| {
            ui.horizontal(|ui| {
                widgets::paint_voice_avatar(
                    ui,
                    palette,
                    voice.id.as_str(),
                    voice.gender,
                    is_converting,
                    pulse_phase,
                    40.0,
                );
                ui.add_space(4.0);

                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 3.0;
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(name)
                                .size(15.0)
                                .strong()
                                .color(palette.text_primary),
                        );
                        if is_selected {
                            widgets::badge_pill(
                                ui,
                                "Active",
                                palette.accent,
                                palette.accent_soft,
                                Some(palette.accent),
                            );
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let gender_text = match voice.gender {
                            VoiceGender::Female => "Female",
                            VoiceGender::Male => "Male",
                            VoiceGender::Neutral => "Neutral",
                        };
                        ui.label(
                            RichText::new(gender_text)
                                .size(11.5)
                                .color(palette.text_secondary),
                        );
                        ui.label(RichText::new("·").size(11.5).color(palette.text_muted));
                        ui.label(
                            RichText::new(if voice.built_in { "Built-in" } else { "Imported" })
                                .size(11.5)
                                .color(if voice.built_in {
                                    palette.text_muted
                                } else {
                                    palette.accent_secondary
                                }),
                        );
                    });
                });

                // Right-aligned favorite star toggle
                ui.with_layout(egui::Layout::right_to_left(egui::Align::TOP), |ui| {
                    if paint_star_button(ui, palette, is_fav).clicked() {
                        fav_clicked = true;
                    }
                });
            });

            ui.add_space(8.0);
            ui.label(
                RichText::new(&voice.description)
                    .size(12.0)
                    .color(palette.text_secondary),
            );

            ui.add_space(10.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format_voice_card_summary(settings))
                        .size(11.0)
                        .monospace()
                        .color(palette.text_muted),
                );

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let btn_label = if is_selected { "Selected" } else { "Use Voice" };
                    let btn = if is_selected {
                        egui::Button::new(
                            RichText::new(btn_label)
                                .size(11.5)
                                .strong()
                                .color(palette.accent),
                        )
                        .fill(palette.accent_soft)
                        .stroke(Stroke::new(1.0_f32, palette.accent))
                        .rounding(Rounding::same(7.0))
                    } else {
                        egui::Button::new(
                            RichText::new(btn_label)
                                .size(11.5)
                                .color(palette.text_primary),
                        )
                        .fill(palette.bg_elevated)
                        .stroke(Stroke::new(1.0_f32, palette.border_strong))
                        .rounding(Rounding::same(7.0))
                    };
                    if ui.add(btn).clicked() {
                        select_clicked = true;
                    }
                });
            });
        });
    });

    // Clicking anywhere on the card body selects the voice (unless favorite star was clicked)
    let card_click = ui.interact(
        frame_resp.response.rect,
        ui.id().with(("voice_card", &voice.id.0)),
        Sense::click(),
    );
    if !fav_clicked && (select_clicked || card_click.clicked()) && !is_selected {
        out_cmds.push(UiCommand::SelectVoice(voice.id.clone()));
    }
    if fav_clicked {
        out_cmds.push(UiCommand::ToggleFavorite(voice.id.clone()));
    }
}

fn paint_star_button(ui: &mut Ui, palette: &StudioPalette, active: bool) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(26.0), Sense::click());
    let painter = ui.painter();

    if response.hovered() {
        painter.rect_filled(rect, Rounding::same(6.0), palette.bg_elevated);
    }

    // Draw crisp 5-point vector star
    let center = rect.center();
    let r_outer = 8.0;
    let r_inner = 3.5;
    let mut pts = Vec::with_capacity(10);
    for i in 0..10 {
        let angle = -std::f32::consts::FRAC_PI_2 + (i as f32) * std::f32::consts::PI / 5.0;
        let r = if i % 2 == 0 { r_outer } else { r_inner };
        pts.push(egui::Pos2::new(
            center.x + angle.cos() * r,
            center.y + angle.sin() * r,
        ));
    }

    if active {
        painter.add(egui::Shape::convex_polygon(
            pts.clone(),
            palette.star_active,
            Stroke::NONE,
        ));
        // Paint outline cleanly to cover non-convex star tips
        painter.add(egui::Shape::closed_line(
            pts,
            Stroke::new(1.3_f32, palette.star_active),
        ));
        painter.circle_filled(center, 3.6, palette.star_active);
    } else {
        painter.add(egui::Shape::closed_line(
            pts,
            Stroke::new(
                1.3_f32,
                if response.hovered() {
                    palette.text_primary
                } else {
                    palette.text_muted
                },
            ),
        ));
    }

    response.on_hover_text(if active {
        "Remove from favorites"
    } else {
        "Add to favorites"
    })
}

fn show_voice_inspector(
    ui: &mut Ui,
    palette: &StudioPalette,
    snapshot: &UiSnapshot,
    pulse_phase: f32,
    out_cmds: &mut Vec<UiCommand>,
) {
    widgets::studio_card(palette, false).show(ui, |ui| {
        ui.set_width((ui.available_width() - 34.0).max(200.0));

        let selected_voice = snapshot
            .config
            .selected_voice
            .as_ref()
            .and_then(|id| snapshot.voices.iter().find(|v| &v.id == id))
            .or_else(|| snapshot.voices.first());

        let Some(voice) = selected_voice else {
            ui.label(
                RichText::new("No Voice Selected")
                    .size(15.0)
                    .strong()
                    .color(palette.text_primary),
            );
            ui.add_space(4.0);
            ui.label(
                RichText::new("Import a Beatrice v2 voice model in the Models tab to get started.")
                    .size(12.0)
                    .color(palette.text_secondary),
            );
            return;
        };

        let mut settings = snapshot
            .config
            .voice_settings
            .get(&voice.id)
            .cloned()
            .unwrap_or_default();
        let mut modified = false;

        ui.label(
            RichText::new("VOICE INSPECTOR")
                .size(10.5)
                .strong()
                .color(palette.text_muted),
        );
        ui.add_space(8.0);

        ui.horizontal(|ui| {
            widgets::paint_voice_avatar(
                ui,
                palette,
                voice.id.as_str(),
                voice.gender,
                snapshot.config.audio.conversion_enabled,
                pulse_phase,
                40.0,
            );
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.label(
                    RichText::new(display_voice_name(voice, Some(&settings)))
                        .size(16.0)
                        .strong()
                        .color(palette.text_primary),
                );
                ui.label(
                    RichText::new(format!(
                        "{} kHz -> {} kHz · {} spk",
                        voice.sample_rate_in / 1000,
                        voice.sample_rate_out / 1000,
                        voice.speaker_count
                    ))
                    .size(11.5)
                    .monospace()
                    .color(palette.text_muted),
                );
            });
        });

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(8.0);

        // Auto Pitch Matching toggle
        let ap_label_w = (ui.available_width() - 52.0).max(120.0);
        ui.horizontal(|ui| {
            ui.allocate_ui_with_layout(
                Vec2::new(ap_label_w, 0.0),
                egui::Layout::top_down(egui::Align::LEFT),
                |ui| {
                    ui.label(
                        RichText::new("Auto Pitch Matching")
                            .size(12.5)
                            .strong()
                            .color(palette.text_primary),
                    );
                    ui.label(
                        RichText::new("Matches your pitch to this voice's natural range.")
                            .size(10.5)
                            .color(palette.text_muted),
                    );
                },
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if widgets::studio_toggle(ui, palette, &mut settings.auto_pitch).changed() {
                    modified = true;
                }
            });
        });

        ui.add_space(8.0);

        // Pitch shift (-12.0 to +12.0 st) with 0.0 detent
        let pitch_label = if settings.auto_pitch {
            "Pitch Offset"
        } else {
            "Pitch Shift"
        };
        if widgets::slider_with_reset(
            ui,
            palette,
            pitch_label,
            &mut settings.pitch_semitones,
            -12.0..=12.0,
            0.0,
            "st",
            1,
        ) {
            // Subtle magnetic detent near 0.0
            if settings.pitch_semitones.abs() < 0.15 {
                settings.pitch_semitones = 0.0;
            }
            modified = true;
        }

        // Quick pitch step chips
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            for step in [-6.0f32, -3.0, 0.0, 3.0, 6.0] {
                let lbl = if step == 0.0 {
                    "0".to_owned()
                } else {
                    format!("{step:+.0}")
                };
                let is_cur = (settings.pitch_semitones - step).abs() < 0.05;
                let btn = egui::Button::new(
                    RichText::new(lbl)
                        .size(11.0)
                        .monospace()
                        .color(if is_cur {
                            palette.accent
                        } else {
                            palette.text_secondary
                        }),
                )
                .fill(if is_cur {
                    palette.accent_soft
                } else {
                    palette.bg_input
                })
                .stroke(Stroke::new(
                    1.0_f32,
                    if is_cur {
                        palette.accent
                    } else {
                        palette.border_subtle
                    },
                ))
                .rounding(Rounding::same(6.0))
                .min_size(Vec2::new(38.0, 22.0));
                if ui.add(btn).clicked() {
                    settings.pitch_semitones = step;
                    modified = true;
                }
            }
        });

        ui.add_space(8.0);

        // Formant shift (-1.0 to +1.0)
        if widgets::slider_with_reset(
            ui,
            palette,
            "Formant Shift",
            &mut settings.formant_shift,
            -1.0..=1.0,
            0.0,
            "",
            2,
        ) {
            if settings.formant_shift.abs() < 0.02 {
                settings.formant_shift = 0.0;
            }
            modified = true;
        }

        ui.add_space(8.0);

        // Timbre Lock (VQ) — 0% = Natural Cross-Attention (default), >0% = English VQ codebook blend
        let mut vq_pct = (settings.conversion_strength * 100.0).clamp(0.0, 100.0);
        let vq_modified = vq_pct > 1.0;
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 4.0;
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Timbre Lock (VQ)")
                        .size(12.5)
                        .color(palette.text_secondary),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if vq_modified {
                        let reset_btn = egui::Button::new(
                            RichText::new("Reset")
                                .size(10.5)
                                .color(palette.accent),
                        )
                        .fill(palette.accent_soft)
                        .stroke(Stroke::new(0.8_f32, palette.accent))
                        .rounding(Rounding::same(5.0))
                        .min_size(Vec2::new(40.0, 18.0));
                        if ui.add(reset_btn).clicked() {
                            vq_pct = 0.0;
                            settings.conversion_strength = 0.0;
                            modified = true;
                        }
                    }
                    let val_text = if vq_pct <= 1.0 {
                        "Natural".to_owned()
                    } else {
                        format!("{vq_pct:.0}%")
                    };
                    ui.label(
                        RichText::new(val_text)
                            .monospace()
                            .size(12.0)
                            .strong()
                            .color(if vq_pct <= 1.0 {
                                palette.accent
                            } else {
                                palette.text_primary
                            }),
                    );
                });
            });

            let slider_w = ui.available_width();
            ui.spacing_mut().slider_width = (slider_w - 8.0).max(80.0);
            let resp = ui.add(
                egui::Slider::new(&mut vq_pct, 0.0..=100.0)
                    .show_value(false)
                    .trailing_fill(true),
            );
            if resp.double_clicked() {
                vq_pct = 0.0;
                settings.conversion_strength = 0.0;
                modified = true;
            } else if resp.changed() {
                if vq_pct < 1.0 {
                    vq_pct = 0.0;
                }
                settings.conversion_strength = (vq_pct / 100.0).clamp(0.0, 1.0);
                modified = true;
            }
            ui.label(
                RichText::new(
                    "0% uses natural Cross-Attention (cleanest pronunciation in all languages); higher blends English VQ codebook.",
                )
                .size(10.5)
                .color(palette.text_muted),
            );
        });

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(8.0);

        // Speaker ID selector for multi-speaker models
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Speaker")
                    .size(12.5)
                    .color(palette.text_secondary),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if voice.speaker_count > 1 {
                    egui::ComboBox::from_id_salt(("speaker_id", &voice.id.0))
                        .width(120.0)
                        .selected_text(format!("Speaker #{}", settings.speaker_id))
                        .show_ui(ui, |ui| {
                            for spk in 0..voice.speaker_count {
                                if ui
                                    .selectable_value(
                                        &mut settings.speaker_id,
                                        spk,
                                        format!("Speaker #{spk}"),
                                    )
                                    .changed()
                                {
                                    modified = true;
                                }
                            }
                        });
                } else {
                    ui.label(
                        RichText::new("Single (ID 0)")
                            .size(11.5)
                            .monospace()
                            .color(palette.text_muted),
                    );
                }
            });
        });

        ui.add_space(12.0);
        ui.separator();
        ui.add_space(10.0);

        // Per-voice gain trims
        ui.label(
            RichText::new("PER-VOICE GAIN TRIM")
                .size(10.5)
                .strong()
                .color(palette.text_muted),
        );
        ui.add_space(6.0);

        if widgets::slider_with_reset(
            ui,
            palette,
            "Input Trim",
            &mut settings.input_gain_db,
            -12.0..=12.0,
            0.0,
            "dB",
            1,
        ) {
            modified = true;
        }
        ui.add_space(8.0);
        if widgets::slider_with_reset(
            ui,
            palette,
            "Output Trim",
            &mut settings.output_gain_db,
            -12.0..=12.0,
            0.0,
            "dB",
            1,
        ) {
            modified = true;
        }

        ui.add_space(14.0);

        // Reset voice tuning button
        let is_default_tuning = settings.auto_pitch
            && settings.pitch_semitones.abs() < 0.01
            && settings.formant_shift.abs() < 0.01
            && settings.conversion_strength.abs() < 0.01
            && settings.input_gain_db.abs() < 0.01
            && settings.output_gain_db.abs() < 0.01
            && settings.speaker_id == 0;

        ui.add_enabled_ui(!is_default_tuning, |ui| {
            let btn = egui::Button::new(
                RichText::new("Reset Voice Tuning")
                    .size(12.0)
                    .color(if is_default_tuning {
                        palette.text_muted
                    } else {
                        palette.text_primary
                    }),
            )
            .fill(palette.bg_elevated)
            .stroke(Stroke::new(1.0_f32, palette.border_subtle))
            .rounding(Rounding::same(8.0))
            .min_size(Vec2::new(ui.available_width(), 30.0));
            if ui.add(btn).clicked() {
                settings.auto_pitch = true;
                settings.pitch_semitones = 0.0;
                settings.formant_shift = 0.0;
                settings.conversion_strength = 0.0;
                settings.input_gain_db = 0.0;
                settings.output_gain_db = 0.0;
                settings.speaker_id = 0;
                modified = true;
            }
        });

        if modified {
            out_cmds.push(UiCommand::UpdateVoiceSettings {
                id: voice.id.clone(),
                settings,
            });
        }
    });
}
