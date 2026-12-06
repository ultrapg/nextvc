use crate::state::{
    active_input_device_label, is_input_silent_while_converting, MeterBallistics, NavSection,
    ToastLevel, UiBridge, UiNotification, UiSnapshot,
};
use crate::theme::{self, ResolvedTheme, StudioPalette};
use crate::views::{self, models::ModelsViewState, settings::SettingsViewState, voices::VoicesViewState};
use crate::widgets;
use egui::{
    Align2, Color32, Context, FontId, Frame, Margin, Pos2, Rect, RichText, Rounding, Sense,
    Stroke, Vec2, ViewportCommand,
};
use nextvc_core::{EngineStatus, ThemeMode, UiCommand};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Launch configuration for `run_native`.
#[derive(Debug, Clone)]
pub struct LaunchOptions {
    pub title: String,
    pub initial_size: [f32; 2],
    pub min_size: [f32; 2],
    pub initial_section: NavSection,
    pub screenshot_plan: Option<ScreenshotPlan>,
}

impl Default for LaunchOptions {
    fn default() -> Self {
        Self {
            title: "NextVC — AI Real-Time Voice Changer".into(),
            initial_size: [1180.0, 740.0],
            min_size: [920.0, 620.0],
            initial_section: NavSection::Voices,
            screenshot_plan: None,
        }
    }
}

/// Automated screenshot capture step for visual verification harnesses.
#[derive(Debug, Clone)]
pub struct ScreenshotStep {
    pub section: NavSection,
    pub theme: ThemeMode,
    pub output_path: PathBuf,
}

/// Automated multi-view screenshot capture plan executed inside a real `eframe` window.
#[derive(Debug, Clone)]
pub struct ScreenshotPlan {
    pub steps: Vec<ScreenshotStep>,
    pub settle_frames: u32,
}

/// Repaint scheduling decision produced by the event-driven repaint policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepaintAction {
    /// Do not schedule a timer repaint (0% idle CPU; wakes on user input or backend updates).
    None,
    /// Schedule a ~30 FPS repaint for live meters or active animations.
    After(Duration),
    /// Repaint immediately (e.g., screenshot automation step).
    Immediate,
}

/// Window close decision when `ViewportCommand::CloseRequested` is received.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloseDecision {
    /// Cancel close and hide window to system tray while audio continues running.
    HideToTray,
    /// Allow window to close and emit `UiCommand::QuitApp`.
    AllowCloseAndQuit,
    /// Already shutting down; allow close without duplicate command.
    AllowClose,
}

/// Pure function deciding window close behavior so tray safety is deterministically testable.
pub fn decide_close_action(
    system_tray_enabled: bool,
    close_to_tray: bool,
    tray_available: bool,
    quit_requested: bool,
    force_quit: bool,
) -> CloseDecision {
    if force_quit || quit_requested {
        return CloseDecision::AllowClose;
    }
    if system_tray_enabled && close_to_tray && tray_available {
        CloseDecision::HideToTray
    } else {
        CloseDecision::AllowCloseAndQuit
    }
}

/// Pure function implementing NextVC's strict event-driven repaint policy.
pub fn compute_repaint_policy(
    window_visible: bool,
    screenshot_active: bool,
    meters_animating: bool,
    status: &EngineStatus,
    has_active_toasts: bool,
    file_dialog_pending: bool,
) -> RepaintAction {
    if !window_visible {
        return RepaintAction::None;
    }
    if screenshot_active {
        return RepaintAction::Immediate;
    }
    let status_animating = matches!(
        status,
        EngineStatus::LoadingModel { .. } | EngineStatus::SwitchingModel { .. }
    );
    if meters_animating || status_animating || has_active_toasts || file_dialog_pending {
        RepaintAction::After(Duration::from_millis(33))
    } else {
        RepaintAction::None
    }
}

struct ActiveToast {
    note: UiNotification,
    expires_at: Instant,
}

struct ScreenshotRunner {
    plan: ScreenshotPlan,
    index: usize,
    frames_waited: u32,
    capture_requested: bool,
}

/// Main `eframe::App` implementation for NextVC v0.2.0.
pub struct NextVCApp {
    bridge: UiBridge,
    active_section: NavSection,
    voices_state: VoicesViewState,
    models_state: ModelsViewState,
    settings_state: SettingsViewState,
    meters: MeterBallistics,
    last_frame: Instant,
    pulse_phase: f32,
    applied_theme: Option<ResolvedTheme>,
    palette: StudioPalette,
    window_visible: bool,
    force_quit: bool,
    last_show_seq: u64,
    seen_toast_ids: HashMap<u64, Instant>,
    active_toasts: Vec<ActiveToast>,
    silent_since: Option<Instant>,
    screenshot_runner: Option<ScreenshotRunner>,
}

impl NextVCApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        bridge: UiBridge,
        initial_section: NavSection,
        screenshot_plan: Option<ScreenshotPlan>,
    ) -> Self {
        bridge.attach_context(&cc.egui_ctx);
        let snap = bridge.read_snapshot();
        let resolved = theme::resolve_theme(snap.config.preferences.theme, &cc.egui_ctx);
        let palette = theme::apply_theme(&cc.egui_ctx, resolved);

        let screenshot_runner = screenshot_plan.map(|plan| ScreenshotRunner {
            plan,
            index: 0,
            frames_waited: 0,
            capture_requested: false,
        });

        Self {
            bridge,
            active_section: initial_section,
            voices_state: VoicesViewState::default(),
            models_state: ModelsViewState::default(),
            settings_state: SettingsViewState::default(),
            meters: MeterBallistics::default(),
            last_frame: Instant::now(),
            pulse_phase: 0.0,
            applied_theme: Some(resolved),
            palette,
            window_visible: true,
            force_quit: false,
            last_show_seq: snap.window_show_seq,
            seen_toast_ids: HashMap::new(),
            active_toasts: Vec::new(),
            silent_since: None,
            screenshot_runner,
        }
    }

    fn sync_toasts(&mut self, snapshot: &UiSnapshot, now: Instant) {
        for note in &snapshot.notifications {
            if !self.seen_toast_ids.contains_key(&note.id) {
                let expires_at = now + Duration::from_secs(5);
                self.seen_toast_ids.insert(note.id, expires_at);
                self.active_toasts.push(ActiveToast {
                    note: note.clone(),
                    expires_at,
                });
            }
        }
        self.active_toasts.retain(|t| t.expires_at > now);
    }

    fn handle_screenshot_step(&mut self, ctx: &Context, out_cmds: &mut Vec<UiCommand>) {
        let Some(runner) = self.screenshot_runner.as_mut() else {
            return;
        };

        // Check if a screenshot image arrived this frame
        let received_img = ctx.input(|i| {
            i.events.iter().find_map(|ev| match ev {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        });

        if let Some(image) = received_img {
            if let Some(step) = runner.plan.steps.get(runner.index) {
                if let Err(err) = save_color_image_png(&image, &step.output_path) {
                    eprintln!(
                        "Failed to save screenshot {}: {err}",
                        step.output_path.display()
                    );
                }
            }
            runner.index += 1;
            runner.frames_waited = 0;
            runner.capture_requested = false;
        }

        if runner.index >= runner.plan.steps.len() {
            self.force_quit = true;
            ctx.send_viewport_cmd(ViewportCommand::Close);
            return;
        }

        let step = &runner.plan.steps[runner.index];
        if self.active_section != step.section {
            self.active_section = step.section;
            runner.frames_waited = 0;
            runner.capture_requested = false;
        }
        let cur_theme = self.bridge.read_snapshot().config.preferences.theme;
        if cur_theme != step.theme {
            out_cmds.push(UiCommand::SetTheme(step.theme));
            runner.frames_waited = 0;
            runner.capture_requested = false;
        }

        runner.frames_waited += 1;
        if runner.frames_waited >= runner.plan.settle_frames.max(3) && !runner.capture_requested {
            runner.capture_requested = true;
            ctx.send_viewport_cmd(ViewportCommand::Screenshot(egui::UserData::default()));
        }
    }

    fn render_sidebar(&mut self, ctx: &Context, snapshot: &UiSnapshot) {
        let p = &self.palette;
        egui::SidePanel::left("nextvc_sidebar")
            .exact_width(214.0)
            .resizable(false)
            .frame(
                Frame::none()
                    .fill(p.bg_sidebar)
                    .stroke(Stroke::new(1.0_f32, p.border_subtle))
                    .inner_margin(Margin::symmetric(14.0, 16.0)),
            )
            .show(ctx, |ui| {
                // Brand Header
                ui.horizontal(|ui| {
                    widgets::paint_brand_logo(ui, p, 34.0);
                    ui.add_space(2.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.label(
                            RichText::new("NextVC")
                                .size(16.5)
                                .strong()
                                .color(p.text_primary),
                        );
                        ui.label(
                            RichText::new("STUDIO · v0.2.0")
                                .size(10.0)
                                .monospace()
                                .color(p.text_muted),
                        );
                    });
                });

                ui.add_space(20.0);
                ui.label(
                    RichText::new("WORKSPACE")
                        .size(10.0)
                        .strong()
                        .color(p.text_muted),
                );
                ui.add_space(6.0);

                // Navigation items
                for section in NavSection::ALL {
                    let selected = self.active_section == section;
                    if sidebar_nav_item(ui, p, section, selected).clicked() {
                        self.active_section = section;
                    }
                    ui.add_space(4.0);
                }

                // Bottom sidebar status card (Active Input Mic + Virtual Mic + Monitor + Backend)
                let active_mic = active_input_device_label(snapshot);
                ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                    Frame::none()
                        .fill(p.bg_card)
                        .stroke(Stroke::new(1.0_f32, p.border_subtle))
                        .rounding(Rounding::same(10.0))
                        .inner_margin(Margin::same(11.0))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 4.0;
                                ui.horizontal(|ui| {
                                    let (dot_r, _) =
                                        ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                                    let dot_c = if snapshot.metrics.virtual_mic_active {
                                        p.success
                                    } else {
                                        p.danger
                                    };
                                    ui.painter().circle_filled(dot_r.center(), 3.6, dot_c);
                                    ui.label(
                                        RichText::new(if snapshot.metrics.virtual_mic_active {
                                            "Virtual Mic Live"
                                        } else {
                                            "Virtual Mic Offline"
                                        })
                                        .size(11.5)
                                        .strong()
                                        .color(p.text_primary),
                                    );
                                });
                                ui.label(
                                    RichText::new(&snapshot.metrics.virtual_mic_name)
                                        .size(10.0)
                                        .color(p.text_muted),
                                );
                                ui.separator();
                                ui.label(
                                    RichText::new("INPUT MIC")
                                        .size(9.0)
                                        .strong()
                                        .color(p.text_muted),
                                );
                                ui.label(
                                    RichText::new(&active_mic)
                                        .size(10.5)
                                        .color(p.text_secondary),
                                );
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(if snapshot.config.audio.monitor_enabled {
                                            "Monitor: ON"
                                        } else {
                                            "Monitor: OFF"
                                        })
                                        .size(10.0)
                                        .color(if snapshot.config.audio.monitor_enabled {
                                            p.accent
                                        } else {
                                            p.text_muted
                                        }),
                                    );
                                });
                                ui.separator();
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(&snapshot.metrics.active_backend)
                                            .size(10.0)
                                            .monospace()
                                            .color(p.accent),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            ui.label(
                                                RichText::new(format!(
                                                    "{:.0} MB",
                                                    snapshot.metrics.ram_rss_mb
                                                ))
                                                .size(10.0)
                                                .monospace()
                                                .color(p.text_muted),
                                            );
                                        },
                                    );
                                });
                            });
                        });
                });
            });
    }

    fn render_toasts(&mut self, ctx: &Context) {
        if self.active_toasts.is_empty() {
            return;
        }
        let p = self.palette;
        let mut dismiss_id: Option<u64> = None;

        egui::Area::new(egui::Id::new("nextvc_toasts_overlay"))
            .anchor(Align2::RIGHT_TOP, Vec2::new(-18.0, 18.0))
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 8.0;
                    for toast in &self.active_toasts {
                        let accent = match toast.note.level {
                            ToastLevel::Info => p.accent,
                            ToastLevel::Success => p.success,
                            ToastLevel::Warning => p.warning,
                            ToastLevel::Error => p.danger,
                        };
                        Frame::none()
                            .fill(p.bg_card)
                            .stroke(Stroke::new(1.2_f32, accent))
                            .rounding(Rounding::same(10.0))
                            .inner_margin(Margin::symmetric(12.0, 9.0))
                            .show(ui, |ui| {
                                ui.set_width(310.0);
                                ui.horizontal(|ui| {
                                    let (bar_r, _) = ui.allocate_exact_size(
                                        Vec2::new(4.0, 32.0),
                                        Sense::hover(),
                                    );
                                    ui.painter().rect_filled(
                                        bar_r,
                                        Rounding::same(2.0),
                                        accent,
                                    );
                                    ui.vertical(|ui| {
                                        ui.spacing_mut().item_spacing.y = 2.0;
                                        ui.label(
                                            RichText::new(&toast.note.title)
                                                .size(12.5)
                                                .strong()
                                                .color(p.text_primary),
                                        );
                                        ui.label(
                                            RichText::new(&toast.note.message)
                                                .size(11.5)
                                                .color(p.text_secondary),
                                        );
                                    });
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::TOP),
                                        |ui| {
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new("x")
                                                            .size(11.0)
                                                            .color(p.text_muted),
                                                    )
                                                    .frame(false),
                                                )
                                                .clicked()
                                            {
                                                dismiss_id = Some(toast.note.id);
                                            }
                                        },
                                    );
                                });
                            });
                    }
                });
            });

        if let Some(id) = dismiss_id {
            self.active_toasts.retain(|t| t.note.id != id);
        }
    }

    fn handle_drag_and_drop(&self, ctx: &Context, out_cmds: &mut Vec<UiCommand>) {
        let hovered_count = ctx.input(|i| i.raw.hovered_files.len());
        if hovered_count > 0 {
            let screen = ctx.screen_rect();
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("drag_drop_overlay"),
            ));
            painter.rect_filled(screen, Rounding::ZERO, Color32::from_black_alpha(150));

            let card_rect = Rect::from_center_size(screen.center(), Vec2::new(420.0, 140.0));
            painter.rect(
                card_rect,
                Rounding::same(16.0),
                self.palette.bg_card,
                Stroke::new(2.0_f32, self.palette.accent),
            );
            painter.text(
                Pos2::new(card_rect.center().x, card_rect.center().y - 14.0),
                Align2::CENTER_CENTER,
                "Drop Beatrice v2 Model to Import",
                FontId::proportional(17.0),
                self.palette.text_primary,
            );
            painter.text(
                Pos2::new(card_rect.center().x, card_rect.center().y + 16.0),
                Align2::CENTER_CENTER,
                "Release to validate and install locally into NextVC",
                FontId::proportional(12.5),
                self.palette.text_secondary,
            );
        }

        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        for path in dropped {
            out_cmds.push(UiCommand::ImportModel { path });
        }
    }
}

impl eframe::App for NextVCApp {
    fn update(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.001, 0.2);
        self.last_frame = now;

        let snapshot = self.bridge.read_snapshot();
        let mut out_cmds: Vec<UiCommand> = Vec::new();

        // 1. Handle external quit or restore-from-tray requests
        if snapshot.quit_requested {
            self.force_quit = true;
            ctx.send_viewport_cmd(ViewportCommand::Close);
            return;
        }
        if snapshot.window_show_seq != self.last_show_seq {
            self.last_show_seq = snapshot.window_show_seq;
            self.window_visible = true;
            self.bridge.set_window_visible(true);
            ctx.send_viewport_cmd(ViewportCommand::Visible(true));
            ctx.send_viewport_cmd(ViewportCommand::Focus);
        }

        // 2. Intercept window CloseRequested for seamless close-to-tray behavior
        if ctx.input(|i| i.viewport().close_requested()) {
            match decide_close_action(
                snapshot.config.preferences.system_tray_enabled,
                snapshot.config.preferences.close_to_tray,
                snapshot.tray_available,
                snapshot.quit_requested,
                self.force_quit,
            ) {
                CloseDecision::HideToTray => {
                    ctx.send_viewport_cmd(ViewportCommand::CancelClose);
                    ctx.send_viewport_cmd(ViewportCommand::Visible(false));
                    self.window_visible = false;
                    self.bridge.set_window_visible(false);
                    return;
                }
                CloseDecision::AllowCloseAndQuit => {
                    self.force_quit = true;
                    self.bridge.send_command(UiCommand::QuitApp);
                    return;
                }
                CloseDecision::AllowClose => {
                    return;
                }
            }
        }

        // 3. When hidden to tray, perform zero layout/paint work and zero repaints!
        if !self.window_visible {
            return;
        }

        // 4. Sync theme cleanly only when resolved theme changes
        let resolved = theme::resolve_theme(snapshot.config.preferences.theme, ctx);
        if self.applied_theme != Some(resolved) {
            self.palette = theme::apply_theme(ctx, resolved);
            self.applied_theme = Some(resolved);
        }

        // 5. Poll background file dialog & sync toasts
        self.models_state.poll_file_dialog(&mut out_cmds);
        self.sync_toasts(&snapshot, now);

        // 6. Advance smooth meter ballistics & subtle waveform pulse
        let meters_animating = self.meters.update(&snapshot.metrics, dt, now);
        if meters_animating && snapshot.config.audio.conversion_enabled {
            self.pulse_phase = (self.pulse_phase + dt * 6.0) % std::f32::consts::TAU;
        }
        let silent_now = is_input_silent_while_converting(
            &snapshot.status,
            snapshot.config.audio.conversion_enabled,
            snapshot.metrics.input_peak_db,
            self.meters.input.peak_db,
        );
        if silent_now {
            self.silent_since.get_or_insert(now);
        } else {
            self.silent_since = None;
        }

        // 7. Render Left Sidebar
        self.render_sidebar(ctx, &snapshot);

        // 8. Render Persistent Bottom Live Studio Bar
        let bar_fill = self.palette.bg_bar;
        let bar_border = self.palette.border_subtle;
        let mut open_audio_requested = false;
        egui::TopBottomPanel::bottom("nextvc_studio_bar")
            .exact_height(74.0)
            .frame(
                Frame::none()
                    .fill(bar_fill)
                    .stroke(Stroke::new(1.0_f32, bar_border))
                    .inner_margin(Margin::symmetric(16.0, 10.0)),
            )
            .show(ctx, |ui| {
                let outcome = views::studio_bar::show(
                    ui,
                    &self.palette,
                    &snapshot,
                    &self.meters,
                    self.pulse_phase,
                    now,
                    &mut out_cmds,
                );
                if outcome.open_audio_settings {
                    open_audio_requested = true;
                }
            });
        if open_audio_requested {
            self.active_section = NavSection::Audio;
        }

        // 9. Render Main Content Panel
        let canvas_fill = self.palette.bg_canvas;
        let show_silent_hint = self.active_section != NavSection::Audio
            && self
                .silent_since
                .is_some_and(|since| now.duration_since(since) >= Duration::from_millis(1500));
        egui::CentralPanel::default()
            .frame(
                Frame::none()
                    .fill(canvas_fill)
                    .inner_margin(Margin::symmetric(22.0, 16.0)),
            )
            .show(ctx, |ui| {
                // Global error banner if engine reports an error
                if let EngineStatus::Error { ref message } = snapshot.status {
                    Frame::none()
                        .fill(self.palette.danger_soft)
                        .stroke(Stroke::new(1.0_f32, self.palette.danger))
                        .rounding(Rounding::same(10.0))
                        .inner_margin(Margin::symmetric(14.0, 9.0))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("Engine Error:")
                                        .size(12.5)
                                        .strong()
                                        .color(self.palette.danger),
                                );
                                ui.label(
                                    RichText::new(message)
                                        .size(12.5)
                                        .color(self.palette.text_primary),
                                );
                            });
                        });
                    ui.add_space(10.0);
                } else if show_silent_hint {
                    let active_mic = active_input_device_label(&snapshot);
                    Frame::none()
                        .fill(self.palette.warning_soft)
                        .stroke(Stroke::new(1.0_f32, self.palette.warning))
                        .rounding(Rounding::same(10.0))
                        .inner_margin(Margin::symmetric(14.0, 8.0))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "No mic input detected on \"{active_mic}\" — speak to test or check Input Device."
                                    ))
                                    .size(12.0)
                                    .color(self.palette.text_primary),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if widgets::secondary_button(
                                            ui,
                                            &self.palette,
                                            "Open Audio Settings",
                                        )
                                        .clicked()
                                        {
                                            self.active_section = NavSection::Audio;
                                        }
                                        if !snapshot.config.audio.monitor_enabled
                                            && widgets::secondary_button(
                                                ui,
                                                &self.palette,
                                                "Enable Monitor",
                                            )
                                            .clicked()
                                        {
                                            let mut cfg = snapshot.config.audio.clone();
                                            cfg.monitor_enabled = true;
                                            out_cmds.push(UiCommand::UpdateAudioConfig(cfg));
                                        }
                                    },
                                );
                            });
                        });
                    ui.add_space(10.0);
                }

                match self.active_section {
                    NavSection::Voices => views::voices::show(
                        ui,
                        &self.palette,
                        &snapshot,
                        &mut self.voices_state,
                        self.pulse_phase,
                        &mut out_cmds,
                    ),
                    NavSection::Models => views::models::show(
                        ui,
                        &self.palette,
                        &snapshot,
                        &mut self.models_state,
                        &mut out_cmds,
                    ),
                    NavSection::Audio => views::audio::show(
                        ui,
                        &self.palette,
                        &snapshot,
                        &self.meters,
                        now,
                        &mut out_cmds,
                    ),
                    NavSection::Performance => {
                        views::performance::show(ui, &self.palette, &snapshot, &mut out_cmds)
                    }
                    NavSection::Settings => views::settings::show(
                        ui,
                        &self.palette,
                        resolved,
                        &snapshot,
                        &mut self.settings_state,
                        &mut out_cmds,
                    ),
                }
            });

        // 10. Floating Overlays (Toasts + Drag-and-Drop)
        self.render_toasts(ctx);
        self.handle_drag_and_drop(ctx, &mut out_cmds);

        // 11. Screenshot automation step (if configured)
        self.handle_screenshot_step(ctx, &mut out_cmds);

        // 12. Dispatch accumulated UiCommands to the engine/coordinator
        for cmd in out_cmds {
            self.bridge.send_command(cmd);
        }

        // 13. Strict Event-Driven Repaint Policy (never unconditional every-frame spin!)
        let policy = compute_repaint_policy(
            self.window_visible,
            self.screenshot_runner.is_some(),
            meters_animating,
            &snapshot.status,
            !self.active_toasts.is_empty(),
            self.models_state.dialog_pending,
        );
        match policy {
            RepaintAction::None => {}
            RepaintAction::After(delay) => ctx.request_repaint_after(delay),
            RepaintAction::Immediate => ctx.request_repaint(),
        }
    }
}

fn sidebar_nav_item(
    ui: &mut egui::Ui,
    palette: &StudioPalette,
    section: NavSection,
    selected: bool,
) -> egui::Response {
    let desired = Vec2::new(ui.available_width(), 38.0);
    let (rect, response) = ui.allocate_exact_size(desired, Sense::click());
    let painter = ui.painter();

    let bg = if selected {
        palette.bg_card_selected
    } else if response.hovered() {
        palette.bg_card_hover
    } else {
        Color32::TRANSPARENT
    };

    if bg != Color32::TRANSPARENT {
        painter.rect(
            rect,
            Rounding::same(9.0),
            bg,
            Stroke::new(
                1.0_f32,
                if selected {
                    palette.border_subtle
                } else {
                    Color32::TRANSPARENT
                },
            ),
        );
    }

    // Crisp left accent indicator bar when selected
    if selected {
        let bar = Rect::from_min_size(
            Pos2::new(rect.left() + 2.0, rect.top() + 8.0),
            Vec2::new(3.0, rect.height() - 16.0),
        );
        painter.rect_filled(bar, Rounding::same(2.0), palette.accent);
    }

    let icon_color = if selected {
        palette.accent
    } else if response.hovered() {
        palette.text_primary
    } else {
        palette.text_secondary
    };
    let icon_rect = Rect::from_center_size(Pos2::new(rect.left() + 24.0, rect.center().y), Vec2::splat(17.0));
    widgets::paint_nav_icon(painter, icon_rect, section, icon_color);

    painter.text(
        Pos2::new(rect.left() + 44.0, rect.center().y),
        Align2::LEFT_CENTER,
        section.label(),
        FontId::proportional(13.5),
        if selected {
            palette.text_primary
        } else if response.hovered() {
            palette.text_primary
        } else {
            palette.text_secondary
        },
    );

    response
}

/// Generates NextVC's 64x64 procedural RGBA window icon.
pub fn build_window_icon() -> egui::IconData {
    let size = 64usize;
    let mut rgba = vec![0u8; size * size * 4];
    let cx = size as f32 * 0.5;
    let cy = size as f32 * 0.5;

    for y in 0..size {
        for x in 0..size {
            let idx = (y * size + x) * 4;
            let dx = (x as f32 + 0.5 - cx).abs();
            let dy = (y as f32 + 0.5 - cy).abs();
            // Rounded square mask
            let corner_r = 14.0f32;
            let half = 29.0f32;
            let qx = (dx - (half - corner_r)).max(0.0);
            let qy = (dy - (half - corner_r)).max(0.0);
            let dist = (qx * qx + qy * qy).sqrt() - corner_r;

            if dist <= 0.0 {
                // Dark obsidian background with subtle cyan rim
                if dist > -2.5 {
                    rgba[idx] = 34;
                    rgba[idx + 1] = 211;
                    rgba[idx + 2] = 238;
                    rgba[idx + 3] = 255;
                } else {
                    rgba[idx] = 15;
                    rgba[idx + 1] = 23;
                    rgba[idx + 2] = 38;
                    rgba[idx + 3] = 255;
                }
            }
        }
    }

    // Draw 5 crisp wave bars inside the icon
    let bar_xs = [17, 24, 31, 38, 45];
    let bar_hs = [10, 18, 24, 16, 10];
    for (i, (&bx, &bh)) in bar_xs.iter().zip(bar_hs.iter()).enumerate() {
        let color: [u8; 4] = if i == 2 {
            [34, 211, 238, 255]
        } else if i == 1 || i == 3 {
            [129, 140, 248, 255]
        } else {
            [241, 245, 249, 255]
        };
        for y in (32 - bh)..=(32 + bh) {
            for x in bx..(bx + 4) {
                let idx = (y * size + x) * 4;
                rgba[idx..idx + 4].copy_from_slice(&color);
            }
        }
    }

    egui::IconData {
        rgba,
        width: size as u32,
        height: size as u32,
    }
}

/// Encodes an `egui::ColorImage` to a crisp PNG file on disk.
pub fn save_color_image_png(image: &egui::ColorImage, path: &std::path::Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::File::create(path)?;
    let w = std::io::BufWriter::new(file);
    let mut encoder = png::Encoder::new(w, image.width() as u32, image.height() as u32);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
    writer
        .write_image_data(image.as_raw())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
    Ok(())
}

/// Launches the NextVC native desktop window using `eframe` (OpenGL/glow on X11 or Wayland).
pub fn run_native(bridge: UiBridge, options: LaunchOptions) -> eframe::Result<()> {
    let viewport = egui::ViewportBuilder::default()
        .with_title(options.title.clone())
        .with_inner_size(options.initial_size)
        .with_min_inner_size(options.min_size)
        .with_icon(build_window_icon());

    let native_options = eframe::NativeOptions {
        viewport,
        vsync: true,
        ..eframe::NativeOptions::default()
    };

    let initial_section = options.initial_section;
    let screenshot_plan = options.screenshot_plan;

    eframe::run_native(
        &options.title,
        native_options,
        Box::new(move |cc| {
            Ok(Box::new(NextVCApp::new(
                cc,
                bridge,
                initial_section,
                screenshot_plan,
            )))
        }),
    )
}
