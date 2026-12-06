use crate::state::UiSnapshot;
use crate::theme::StudioPalette;
use crate::views::voices::display_voice_name;
use crate::widgets;
use egui::{Margin, RichText, Ui};
use nextvc_core::{UiCommand, VoiceGender, VoiceId};
use std::path::PathBuf;
use std::sync::mpsc;

/// Persistent UI state local to the Models management view.
#[derive(Debug, Default)]
pub struct ModelsViewState {
    pub renaming_id: Option<VoiceId>,
    pub rename_buffer: String,
    pub confirm_delete_id: Option<VoiceId>,
    pub dialog_pending: bool,
    pub dialog_rx: Option<mpsc::Receiver<Option<PathBuf>>>,
}

impl ModelsViewState {
    /// Polls any background native file/folder dialog result without blocking the UI thread.
    pub fn poll_file_dialog(&mut self, out_cmds: &mut Vec<UiCommand>) {
        if let Some(rx) = &self.dialog_rx {
            match rx.try_recv() {
                Ok(Some(path)) => {
                    self.dialog_pending = false;
                    self.dialog_rx = None;
                    out_cmds.push(UiCommand::ImportModel { path });
                }
                Ok(None) | Err(mpsc::TryRecvError::Disconnected) => {
                    self.dialog_pending = false;
                    self.dialog_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
    }

    fn spawn_file_dialog(&mut self, pick_folder: bool, ctx: egui::Context) {
        if self.dialog_pending {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.dialog_pending = true;
        self.dialog_rx = Some(rx);

        std::thread::spawn(move || {
            let picked = if pick_folder {
                rfd::FileDialog::new()
                    .set_title("Import Beatrice v2 Model Folder")
                    .pick_folder()
            } else {
                rfd::FileDialog::new()
                    .set_title("Import Beatrice v2 Voice Model")
                    .add_filter("Beatrice v2 Models", &["bin", "safetensors", "toml", "b2"])
                    .add_filter("All Files", &["*"])
                    .pick_file()
            };
            let _ = tx.send(picked);
            ctx.request_repaint();
        });
    }
}

/// Renders the Models import & management section.
pub fn show(
    ui: &mut Ui,
    palette: &StudioPalette,
    snapshot: &UiSnapshot,
    view_state: &mut ModelsViewState,
    out_cmds: &mut Vec<UiCommand>,
) {
    widgets::section_header(
        ui,
        palette,
        "Voice Models",
        "Import compatible Beatrice v2 models directly from disk or manage installed local voices",
    );
    ui.add_space(12.0);

    egui::ScrollArea::vertical()
        .id_salt("models_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // Direct Import Dropzone Card
            let card_inner_w = (ui.available_width() - 34.0).max(300.0);
            widgets::studio_card(palette, false).show(ui, |ui| {
                ui.set_width(card_inner_w);

                ui.horizontal_wrapped(|ui| {
                    ui.vertical(|ui| {
                        ui.label(
                            RichText::new("Direct Beatrice v2 Model Import")
                                .size(15.0)
                                .strong()
                                .color(palette.text_primary),
                        );
                        ui.add_space(2.0);
                        ui.label(
                            RichText::new(
                                "Drag and drop a Beatrice v2 model file (.bin, .safetensors, .toml) or folder anywhere onto this window, or browse below.",
                            )
                            .size(12.5)
                            .color(palette.text_secondary),
                        );
                    });
                });

                ui.add_space(10.0);

                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    ui.add_enabled_ui(!view_state.dialog_pending, |ui| {
                        let file_lbl = if view_state.dialog_pending {
                            "Waiting for Dialog..."
                        } else {
                            "Import Model File..."
                        };
                        if widgets::primary_button(ui, palette, file_lbl).clicked() {
                            view_state.spawn_file_dialog(false, ui.ctx().clone());
                        }
                        if widgets::secondary_button(ui, palette, "Import Model Folder...").clicked()
                        {
                            view_state.spawn_file_dialog(true, ui.ctx().clone());
                        }
                    });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        widgets::badge_pill(
                            ui,
                            "100% Local Offline Storage",
                            palette.success,
                            palette.success_soft,
                            Some(palette.success),
                        );
                    });
                });

                ui.add_space(10.0);

                // Local models directory path bar
                widgets::sub_panel_frame(palette).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("Local Models Directory:")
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
            });

            ui.add_space(14.0);

            // Installed models header
            let built_in_count = snapshot.voices.iter().filter(|v| v.built_in).count();
            let imported_count = snapshot.voices.len().saturating_sub(built_in_count);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Installed Models")
                        .size(15.0)
                        .strong()
                        .color(palette.text_primary),
                );
                ui.add_space(6.0);
                ui.label(
                    RichText::new(format!(
                        "{} total · {} built-in · {} imported",
                        snapshot.voices.len(),
                        built_in_count,
                        imported_count
                    ))
                    .size(12.0)
                    .color(palette.text_muted),
                );
            });
            ui.add_space(8.0);

            for voice in &snapshot.voices {
                let settings = snapshot.config.voice_settings.get(&voice.id);
                let shown_name = display_voice_name(voice, settings);
                let is_active = snapshot.config.selected_voice.as_ref() == Some(&voice.id);
                let fmt_info = snapshot.format_info.get(&voice.id);
                let is_renaming = view_state.renaming_id.as_ref() == Some(&voice.id);
                let is_confirming_del = view_state.confirm_delete_id.as_ref() == Some(&voice.id);

                widgets::studio_card(palette, is_active).show(ui, |ui| {
                    ui.set_width(card_inner_w);

                    ui.horizontal(|ui| {
                        widgets::paint_voice_avatar(
                            ui,
                            palette,
                            voice.id.as_str(),
                            voice.gender,
                            is_active && snapshot.config.audio.conversion_enabled,
                            0.0,
                            38.0,
                        );
                        ui.add_space(6.0);

                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 3.0;
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(shown_name)
                                        .size(14.5)
                                        .strong()
                                        .color(palette.text_primary),
                                );
                                if voice.built_in {
                                    widgets::badge_pill(
                                        ui,
                                        "Built-in · Protected",
                                        palette.accent_secondary,
                                        palette.accent_secondary_soft,
                                        None,
                                    );
                                } else {
                                    widgets::badge_pill(
                                        ui,
                                        "Imported",
                                        palette.accent,
                                        palette.accent_soft,
                                        None,
                                    );
                                }
                                if is_active {
                                    widgets::badge_pill(
                                        ui,
                                        "Active",
                                        palette.success,
                                        palette.success_soft,
                                        Some(palette.success),
                                    );
                                }
                            });

                            let fmt_label = fmt_info
                                .map(|f| format!("{} v{}", f.format_name, f.version))
                                .unwrap_or_else(|| "Beatrice v2".to_owned());
                            let gender_lbl = match voice.gender {
                                VoiceGender::Female => "Female",
                                VoiceGender::Male => "Male",
                                VoiceGender::Neutral => "Neutral",
                            };
                            ui.label(
                                RichText::new(format!(
                                    "{fmt_label} · {gender_lbl} · {} kHz -> {} kHz · Hop {} · {} speaker(s)",
                                    voice.sample_rate_in / 1000,
                                    voice.sample_rate_out / 1000,
                                    voice.hop_size,
                                    voice.speaker_count
                                ))
                                .size(11.5)
                                .monospace()
                                .color(palette.text_secondary),
                            );
                            ui.label(
                                RichText::new(format!(
                                    "Author: {}  ·  License: {}",
                                    voice.author, voice.license
                                ))
                                .size(11.5)
                                .color(palette.text_muted),
                            );
                        });

                        // Right-hand action buttons
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;

                            if !voice.built_in {
                                if is_confirming_del {
                                    if widgets::danger_button(ui, palette, "Confirm Delete")
                                        .clicked()
                                    {
                                        out_cmds.push(UiCommand::RemoveModel(voice.id.clone()));
                                        view_state.confirm_delete_id = None;
                                    }
                                    if widgets::secondary_button(ui, palette, "Cancel").clicked() {
                                        view_state.confirm_delete_id = None;
                                    }
                                } else if widgets::danger_button(ui, palette, "Delete").clicked() {
                                    view_state.confirm_delete_id = Some(voice.id.clone());
                                    view_state.renaming_id = None;
                                }
                            }

                            if !is_renaming
                                && widgets::secondary_button(ui, palette, "Rename").clicked()
                            {
                                view_state.renaming_id = Some(voice.id.clone());
                                view_state.rename_buffer = shown_name.to_owned();
                                view_state.confirm_delete_id = None;
                            }

                            if !is_active
                                && widgets::secondary_button(ui, palette, "Select").clicked()
                            {
                                out_cmds.push(UiCommand::SelectVoice(voice.id.clone()));
                            }
                        });
                    });

                    // Inline rename bar
                    if is_renaming {
                        ui.add_space(10.0);
                        widgets::sub_panel_frame(palette).show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new("Custom Name:")
                                        .size(12.0)
                                        .color(palette.text_secondary),
                                );
                                let edit = egui::TextEdit::singleline(&mut view_state.rename_buffer)
                                    .desired_width(220.0)
                                    .margin(Margin::symmetric(8.0, 5.0));
                                let resp = ui.add(edit);
                                let enter =
                                    resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));

                                if enter || widgets::primary_button(ui, palette, "Save Name").clicked()
                                {
                                    let trimmed = view_state.rename_buffer.trim();
                                    let new_name = if trimmed.is_empty() || trimmed == voice.name {
                                        None
                                    } else {
                                        Some(trimmed.to_owned())
                                    };
                                    out_cmds.push(UiCommand::RenameModel {
                                        id: voice.id.clone(),
                                        new_name,
                                    });
                                    view_state.renaming_id = None;
                                }
                                if widgets::secondary_button(ui, palette, "Restore Original")
                                    .clicked()
                                {
                                    out_cmds.push(UiCommand::RenameModel {
                                        id: voice.id.clone(),
                                        new_name: None,
                                    });
                                    view_state.renaming_id = None;
                                }
                                if widgets::secondary_button(ui, palette, "Cancel").clicked() {
                                    view_state.renaming_id = None;
                                }
                            });
                        });
                    }
                });
                ui.add_space(10.0);
            }
        });
}
