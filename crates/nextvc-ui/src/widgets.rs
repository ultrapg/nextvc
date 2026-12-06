use crate::state::NavSection;
use crate::theme::StudioPalette;
use egui::{
    Align2, Color32, FontId, Frame, Margin, Pos2, Rect, Response, RichText, Rounding, Sense,
    Shape, Stroke, Ui, Vec2,
};
use nextvc_core::{EngineStatus, VoiceGender};
use std::ops::RangeInclusive;

/// Returns a consistent elevated studio card frame.
pub fn studio_card(palette: &StudioPalette, selected: bool) -> Frame {
    Frame::none()
        .fill(if selected {
            palette.bg_card_selected
        } else {
            palette.bg_card
        })
        .stroke(Stroke::new(
            if selected { 1.4_f32 } else { 1.0_f32 },
            if selected {
                palette.border_accent
            } else {
                palette.border_subtle
            },
        ))
        .rounding(Rounding::same(12.0))
        .inner_margin(Margin::same(16.0))
}

/// Compact inner sub-panel frame used inside cards.
pub fn sub_panel_frame(palette: &StudioPalette) -> Frame {
    Frame::none()
        .fill(palette.bg_input)
        .stroke(Stroke::new(1.0_f32, palette.border_subtle))
        .rounding(Rounding::same(9.0))
        .inner_margin(Margin::same(12.0))
}

/// Paints NextVC's custom vector wave brand emblem.
pub fn paint_brand_logo(ui: &mut Ui, palette: &StudioPalette, size: f32) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    let painter = ui.painter_at(rect);

    // Rounded emblem base with subtle rim
    painter.rect(
        rect,
        Rounding::same(size * 0.28),
        palette.accent_soft,
        Stroke::new(1.2_f32, palette.accent),
    );

    // 5 stylized harmonic audio bars forming a clean acoustic wave
    let heights = [0.28, 0.56, 0.78, 0.50, 0.30];
    let bar_count = heights.len();
    let pad_x = size * 0.22;
    let usable_w = size - pad_x * 2.0;
    let bar_w = (usable_w / (bar_count as f32 * 1.65)).max(2.2);
    let step = usable_w / (bar_count.saturating_sub(1).max(1) as f32);
    let cy = rect.center().y;

    for (i, &h_frac) in heights.iter().enumerate() {
        let cx = rect.left() + pad_x + i as f32 * step;
        let half_h = (size * 0.58 * h_frac) * 0.5;
        let color = if i == 2 {
            palette.accent
        } else if i == 1 || i == 3 {
            palette.accent_secondary
        } else {
            palette.text_primary
        };
        let bar_rect = Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(bar_w, half_h * 2.0));
        painter.rect_filled(bar_rect, Rounding::same(bar_w * 0.5), color);
    }

    response
}

/// Paints crisp custom vector navigation icons (no Unicode/emoji font dependency).
pub fn paint_nav_icon(painter: &egui::Painter, rect: Rect, section: NavSection, color: Color32) {
    let c = rect.center();
    let s = rect.width().min(rect.height());
    let stroke = Stroke::new(1.6_f32, color);

    match section {
        NavSection::Voices => {
            // 4-bar studio waveform icon
            let xs = [-0.30, -0.10, 0.10, 0.30];
            let hs = [0.22, 0.42, 0.30, 0.18];
            for (x, h) in xs.iter().zip(hs.iter()) {
                let p1 = Pos2::new(c.x + x * s, c.y - h * s);
                let p2 = Pos2::new(c.x + x * s, c.y + h * s);
                painter.line_segment([p1, p2], Stroke::new(2.0_f32, color));
            }
        }
        NavSection::Models => {
            // Stacked neural layers diamond/plates
            let w = s * 0.36;
            let h = s * 0.14;
            let top = [
                Pos2::new(c.x, c.y - s * 0.34),
                Pos2::new(c.x + w, c.y - s * 0.14),
                Pos2::new(c.x, c.y + s * 0.04),
                Pos2::new(c.x - w, c.y - s * 0.14),
            ];
            painter.add(Shape::closed_line(top.to_vec(), stroke));
            let mid = [
                Pos2::new(c.x - w, c.y + h * 0.55),
                Pos2::new(c.x, c.y + h * 1.65),
                Pos2::new(c.x + w, c.y + h * 0.55),
            ];
            painter.add(Shape::line(mid.to_vec(), stroke));
            let bot = [
                Pos2::new(c.x - w, c.y + h * 1.65),
                Pos2::new(c.x, c.y + h * 2.75),
                Pos2::new(c.x + w, c.y + h * 1.65),
            ];
            painter.add(Shape::line(bot.to_vec(), stroke));
        }
        NavSection::Audio => {
            // Three vertical mixer faders with knobs
            let xs = [-0.26, 0.0, 0.26];
            let knobs = [-0.12, 0.14, -0.05];
            for (x, ky) in xs.iter().zip(knobs.iter()) {
                let px = c.x + x * s;
                painter.line_segment(
                    [Pos2::new(px, c.y - s * 0.34), Pos2::new(px, c.y + s * 0.34)],
                    Stroke::new(1.5_f32, color),
                );
                painter.circle_filled(Pos2::new(px, c.y + ky * s), s * 0.095, color);
            }
        }
        NavSection::Performance => {
            // Telemetry gauge arc + needle
            let r = s * 0.36;
            let mut pts = Vec::with_capacity(13);
            for i in 0..=12 {
                let angle = std::f32::consts::PI * (0.85 + 1.30 * (i as f32 / 12.0));
                pts.push(Pos2::new(c.x + r * angle.cos(), c.y + s * 0.08 + r * angle.sin()));
            }
            painter.add(Shape::line(pts, stroke));
            painter.line_segment(
                [
                    Pos2::new(c.x, c.y + s * 0.12),
                    Pos2::new(c.x + s * 0.22, c.y - s * 0.12),
                ],
                Stroke::new(1.8_f32, color),
            );
            painter.circle_filled(Pos2::new(c.x, c.y + s * 0.12), s * 0.075, color);
        }
        NavSection::Settings => {
            // Clean studio cog ring + 6 teeth
            let r_outer = s * 0.34;
            let r_inner = s * 0.13;
            painter.circle_stroke(c, s * 0.24, stroke);
            painter.circle_stroke(c, r_inner, Stroke::new(1.4_f32, color));
            for i in 0..6 {
                let angle = (i as f32) * std::f32::consts::FRAC_PI_3;
                let p1 = Pos2::new(c.x + angle.cos() * (s * 0.25), c.y + angle.sin() * (s * 0.25));
                let p2 = Pos2::new(c.x + angle.cos() * r_outer, c.y + angle.sin() * r_outer);
                painter.line_segment([p1, p2], Stroke::new(2.0_f32, color));
            }
        }
    }
}

/// Custom animated studio pill toggle switch.
pub fn studio_toggle(ui: &mut Ui, palette: &StudioPalette, on: &mut bool) -> Response {
    let desired_size = Vec2::new(42.0, 22.0);
    let (rect, mut response) = ui.allocate_exact_size(desired_size, Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }

    let how_on = ui.ctx().animate_bool_responsive(response.id, *on);
    let painter = ui.painter();

    let bg = if *on {
        palette.accent
    } else if response.hovered() {
        palette.border_strong
    } else {
        palette.toggle_off_bg
    };

    if *on {
        let halo = rect.expand(2.0);
        painter.rect_filled(
            halo,
            Rounding::same(halo.height() * 0.5),
            Color32::from_rgba_unmultiplied(
                palette.accent.r(),
                palette.accent.g(),
                palette.accent.b(),
                36,
            ),
        );
    }

    painter.rect(
        rect,
        Rounding::same(rect.height() * 0.5),
        bg,
        Stroke::new(
            1.0_f32,
            if *on {
                palette.accent
            } else {
                palette.border_subtle
            },
        ),
    );

    let knob_radius = rect.height() * 0.37;
    let knob_x = egui::lerp((rect.left() + knob_radius + 3.0)..=(rect.right() - knob_radius - 3.0), how_on);
    let knob_center = Pos2::new(knob_x, rect.center().y);
    painter.circle_filled(knob_center, knob_radius, palette.toggle_knob);

    response
}

/// Larger master conversion pill toggle with ON / BYPASS text inside.
pub fn master_conversion_toggle(ui: &mut Ui, palette: &StudioPalette, on: &mut bool) -> Response {
    let desired_size = Vec2::new(112.0, 34.0);
    let (rect, mut response) = ui.allocate_exact_size(desired_size, Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }

    let how_on = ui.ctx().animate_bool_responsive(response.id, *on);
    let painter = ui.painter();

    let (bg, border, text_color) = if *on {
        (palette.accent, palette.accent_hover, palette.text_on_accent)
    } else {
        (
            if response.hovered() {
                palette.bg_card_hover
            } else {
                palette.bg_elevated
            },
            palette.border_strong,
            palette.text_secondary,
        )
    };

    if *on {
        let glow = rect.expand(2.5);
        painter.rect_filled(
            glow,
            Rounding::same(glow.height() * 0.5),
            Color32::from_rgba_unmultiplied(
                palette.accent.r(),
                palette.accent.g(),
                palette.accent.b(),
                40,
            ),
        );
    }

    painter.rect(rect, Rounding::same(rect.height() * 0.5), bg, Stroke::new(1.2_f32, border));

    let knob_r = rect.height() * 0.34;
    let knob_x = egui::lerp(
        (rect.left() + knob_r + 5.0)..=(rect.right() - knob_r - 5.0),
        how_on,
    );
    painter.circle_filled(
        Pos2::new(knob_x, rect.center().y),
        knob_r,
        if *on {
            palette.text_on_accent
        } else {
            palette.text_secondary
        },
    );

    let label = if *on { "ACTIVE" } else { "BYPASS" };
    let text_pos = if *on {
        Pos2::new(rect.left() + 14.0, rect.center().y)
    } else {
        Pos2::new(rect.right() - 12.0, rect.center().y)
    };
    let align = if *on {
        Align2::LEFT_CENTER
    } else {
        Align2::RIGHT_CENTER
    };
    painter.text(
        text_pos,
        align,
        label,
        FontId::proportional(11.5),
        text_color,
    );

    response
}

/// Renders a crisp, tightly-sized color-coded capsule badge with optional left status dot.
/// Uses direct painter measurement so it never stretches inside `right_to_left` layouts.
pub fn badge_pill(
    ui: &mut Ui,
    text: &str,
    fg: Color32,
    bg: Color32,
    dot_color: Option<Color32>,
) {
    let font_id = FontId::proportional(11.5);
    let galley = ui
        .fonts(|f| f.layout_no_wrap(text.to_owned(), font_id, fg));

    let pad_x = 9.0_f32;
    let pad_y = 3.5_f32;
    let dot_w = if dot_color.is_some() { 11.0_f32 } else { 0.0_f32 };
    let total_size = Vec2::new(
        pad_x * 2.0 + dot_w + galley.size().x,
        (galley.size().y + pad_y * 2.0).max(20.0),
    );

    let (rect, _) = ui.allocate_exact_size(total_size, Sense::hover());
    let painter = ui.painter();

    painter.rect(
        rect,
        Rounding::same(rect.height() * 0.5),
        bg,
        Stroke::new(
            1.0_f32,
            Color32::from_rgba_unmultiplied(fg.r(), fg.g(), fg.b(), 80),
        ),
    );

    let mut cursor_x = rect.left() + pad_x;
    if let Some(dc) = dot_color {
        painter.circle_filled(Pos2::new(cursor_x + 3.0, rect.center().y), 3.1, dc);
        cursor_x += dot_w;
    }

    let text_pos = Pos2::new(cursor_x, rect.center().y - galley.size().y * 0.5);
    painter.galley(text_pos, galley, fg);
}

/// Engine status capsule pill (`Converting`, `Bypassed`, `Switching Voice…`, `Loading…`, `Error`).
pub fn status_pill(ui: &mut Ui, palette: &StudioPalette, status: &EngineStatus) {
    let (label, fg, bg) = match status {
        EngineStatus::Converting => ("Converting".to_owned(), palette.success, palette.success_soft),
        EngineStatus::Ready => ("Ready".to_owned(), palette.accent, palette.accent_soft),
        EngineStatus::Bypassed => (
            "Bypassed".to_owned(),
            palette.text_secondary,
            palette.bg_elevated,
        ),
        EngineStatus::LoadingModel { name } => (
            format!("Loading {name}..."),
            palette.warning,
            palette.warning_soft,
        ),
        EngineStatus::SwitchingModel { target } => (
            format!("Switching to {target}..."),
            palette.warning,
            palette.warning_soft,
        ),
        EngineStatus::Error { .. } => ("Engine Error".to_owned(), palette.danger, palette.danger_soft),
    };
    badge_pill(ui, &label, fg, bg, Some(fg));
}

/// Stylized deterministic acoustic waveform avatar badge for voice cards.
pub fn paint_voice_avatar(
    ui: &mut Ui,
    palette: &StudioPalette,
    voice_id: &str,
    gender: VoiceGender,
    active: bool,
    pulse_phase: f32,
    size: f32,
) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    let painter = ui.painter_at(rect);

    let (base_accent, soft_bg) = match gender {
        VoiceGender::Female => (
            Color32::from_rgb(236, 72, 153), // rose/magenta studio accent
            if matches!(palette.resolved, crate::theme::ResolvedTheme::Dark) {
                Color32::from_rgb(56, 24, 48)
            } else {
                Color32::from_rgb(252, 231, 243)
            },
        ),
        VoiceGender::Male => (
            palette.accent,
            palette.accent_soft,
        ),
        VoiceGender::Neutral => (
            palette.accent_secondary,
            palette.accent_secondary_soft,
        ),
    };

    let border_color = if active { palette.accent } else { base_accent };
    painter.rect(
        rect,
        Rounding::same(size * 0.28),
        soft_bg,
        Stroke::new(if active { 1.6_f32 } else { 1.0_f32 }, border_color),
    );

    // Deterministic hash from voice_id for unique waveform silhouette
    let hash = voice_id.bytes().fold(2166136261u32, |acc, b| {
        acc.wrapping_mul(16777619) ^ (b as u32)
    });

    let bars = 5;
    let pad_x = size * 0.21;
    let span = size - pad_x * 2.0;
    let step = span / ((bars - 1) as f32);
    let bar_w = (size * 0.09).clamp(2.2, 4.0);
    let cy = rect.center().y;

    for i in 0..bars {
        let seed = ((hash >> (i * 5)) & 0x1F) as f32 / 31.0;
        let envelope = 1.0 - ((i as f32 - 2.0).abs() * 0.22);
        let base_h = (0.28 + seed * 0.44) * envelope;
        let anim = if active {
            0.08 * (pulse_phase + i as f32 * 0.9).sin()
        } else {
            0.0
        };
        let frac = (base_h + anim).clamp(0.18, 0.80);
        let half_h = size * 0.62 * frac * 0.5;
        let cx = rect.left() + pad_x + i as f32 * step;
        let bar_rect = Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(bar_w, half_h * 2.0));
        painter.rect_filled(bar_rect, Rounding::same(bar_w * 0.5), base_accent);
    }

    response
}

/// Custom painted horizontal studio level meter with RMS fill, peak bar, peak-hold tick, and CLIP LED.
pub fn level_meter_bar(
    ui: &mut Ui,
    palette: &StudioPalette,
    label: &str,
    rms_db: f32,
    peak_db: f32,
    peak_hold_db: f32,
    clipped: bool,
    bar_width: f32,
) {
    let norm = |db: f32| -> f32 { ((db + 60.0) / 60.0).clamp(0.0, 1.0) };

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 7.0;

        ui.add_sized(
            [28.0, 14.0],
            egui::Label::new(
                RichText::new(label)
                    .size(10.5)
                    .strong()
                    .color(palette.text_muted),
            ),
        );

        let bar_height = 9.0;
        let (rect, _) = ui.allocate_exact_size(Vec2::new(bar_width, bar_height), Sense::hover());
        let painter = ui.painter();

        // Track background
        painter.rect(
            rect,
            Rounding::same(4.5),
            palette.meter_track,
            Stroke::new(0.8_f32, palette.border_subtle),
        );

        let peak_frac = norm(peak_db);
        let rms_frac = norm(rms_db);
        let hold_frac = norm(peak_hold_db);

        // Draw segmented green/amber/red peak bar (translucent) and solid RMS bar
        let draw_zones = |frac: f32, alpha: u8| {
            if frac <= 0.005 {
                return;
            }
            let zones: [(f32, f32, Color32); 3] = [
                (0.0, 0.72, palette.meter_low),
                (0.72, 0.90, palette.meter_mid),
                (0.90, 1.0, palette.meter_high),
            ];
            for (z_start, z_end, col) in zones {
                if frac > z_start {
                    let seg_end = frac.min(z_end);
                    let x0 = rect.left() + rect.width() * z_start + 1.0;
                    let x1 = rect.left() + rect.width() * seg_end - 1.0;
                    if x1 > x0 {
                        let seg_rect = Rect::from_min_max(
                            Pos2::new(x0, rect.top() + 1.5),
                            Pos2::new(x1, rect.bottom() - 1.5),
                        );
                        let c = Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), alpha);
                        painter.rect_filled(seg_rect, Rounding::same(2.5), c);
                    }
                }
            }
        };

        draw_zones(peak_frac, 115);
        draw_zones(rms_frac, 245);

        // Peak-hold tick mark
        if hold_frac > 0.02 {
            let hx = rect.left() + rect.width() * hold_frac;
            let hold_color = if hold_frac >= 0.90 {
                palette.meter_high
            } else if hold_frac >= 0.72 {
                palette.meter_mid
            } else {
                palette.text_primary
            };
            painter.line_segment(
                [
                    Pos2::new(hx, rect.top() + 1.0),
                    Pos2::new(hx, rect.bottom() - 1.0),
                ],
                Stroke::new(2.0_f32, hold_color),
            );
        }

        // Numeric dB readout
        let db_text = if peak_db <= -59.5 {
            "-inf".to_owned()
        } else {
            format!("{peak_db:+.0} dB")
        };
        ui.add_sized(
            [44.0, 14.0],
            egui::Label::new(
                RichText::new(db_text)
                    .monospace()
                    .size(10.5)
                    .color(if clipped {
                        palette.danger
                    } else {
                        palette.text_secondary
                    }),
            ),
        );

        // Clip indicator LED
        let (led_rect, _) = ui.allocate_exact_size(Vec2::new(30.0, 14.0), Sense::hover());
        if clipped {
            ui.painter().rect_filled(led_rect, Rounding::same(4.0), palette.danger);
            ui.painter().text(
                led_rect.center(),
                Align2::CENTER_CENTER,
                "CLIP",
                FontId::proportional(9.0),
                Color32::WHITE,
            );
        } else {
            ui.painter().rect(
                led_rect,
                Rounding::same(4.0),
                palette.meter_track,
                Stroke::new(0.8_f32, palette.border_subtle),
            );
            ui.painter().text(
                led_rect.center(),
                Align2::CENTER_CENTER,
                "CLIP",
                FontId::proportional(9.0),
                palette.text_muted,
            );
        }
    });
}

/// Visual headroom bar comparing inference hop time against hop budget.
pub fn hop_budget_bar(
    ui: &mut Ui,
    palette: &StudioPalette,
    inference_ms: f32,
    budget_ms: f32,
) {
    let budget = budget_ms.max(1.0);
    let ratio = (inference_ms / budget).clamp(0.0, 1.2);
    let fill_frac = ratio.min(1.0);

    let bar_color = if ratio < 0.55 {
        palette.success
    } else if ratio < 0.85 {
        palette.warning
    } else {
        palette.danger
    };

    let width = ui.available_width().max(120.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 10.0), Sense::hover());
    let painter = ui.painter();

    painter.rect(
        rect,
        Rounding::same(5.0),
        palette.meter_track,
        Stroke::new(1.0_f32, palette.border_subtle),
    );

    if fill_frac > 0.005 {
        let fill_rect = Rect::from_min_max(
            Pos2::new(rect.left() + 1.0, rect.top() + 1.0),
            Pos2::new(
                rect.left() + 1.0 + (rect.width() - 2.0) * fill_frac,
                rect.bottom() - 1.0,
            ),
        );
        painter.rect_filled(fill_rect, Rounding::same(4.0), bar_color);
    }
}

/// Section header with crisp title and muted subtitle.
pub fn section_header(ui: &mut Ui, palette: &StudioPalette, title: &str, subtitle: &str) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 3.0;
        ui.label(
            RichText::new(title)
                .size(21.0)
                .strong()
                .color(palette.text_primary),
        );
        ui.label(
            RichText::new(subtitle)
                .size(12.5)
                .color(palette.text_secondary),
        );
    });
}

/// Studio slider row with formatted value badge and one-click reset detent button.
pub fn slider_with_reset(
    ui: &mut Ui,
    palette: &StudioPalette,
    label: &str,
    value: &mut f32,
    range: RangeInclusive<f32>,
    default_val: f32,
    unit: &str,
    precision: usize,
) -> bool {
    let mut changed = false;
    let is_modified = (*value - default_val).abs() > 0.01;

    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 4.0;
        ui.horizontal(|ui| {
            ui.label(RichText::new(label).size(12.5).color(palette.text_secondary));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if is_modified {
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
                        *value = default_val;
                        changed = true;
                    }
                }
                let formatted = if precision == 0 {
                    if unit.is_empty() || unit == "%" {
                        format!("{:.0}{}", *value, unit)
                    } else {
                        format!("{:.0} {}", *value, unit.trim())
                    }
                } else if *value > 0.0 && (unit.contains("st") || unit.contains("dB")) {
                    format!("+{:.*} {}", precision, *value, unit.trim())
                } else if unit.is_empty() {
                    format!("{:.*}", precision, *value)
                } else {
                    format!("{:.*} {}", precision, *value, unit.trim())
                };
                ui.label(
                    RichText::new(formatted)
                        .monospace()
                        .size(12.0)
                        .strong()
                        .color(palette.text_primary),
                );
            });
        });

        let slider_w = ui.available_width();
        ui.spacing_mut().slider_width = (slider_w - 8.0).max(80.0);
        let resp = ui.add(
            egui::Slider::new(value, range)
                .show_value(false)
                .trailing_fill(true),
        );
        if resp.double_clicked() {
            *value = default_val;
            changed = true;
        }
        if resp.changed() {
            changed = true;
        }
    });

    changed
}

/// Pill-shaped filter chip button.
pub fn filter_chip(
    ui: &mut Ui,
    palette: &StudioPalette,
    label: &str,
    selected: bool,
) -> Response {
    let fill = if selected {
        palette.accent_soft
    } else {
        palette.bg_elevated
    };
    let stroke = Stroke::new(
        1.0_f32,
        if selected {
            palette.accent
        } else {
            palette.border_subtle
        },
    );
    let text_color = if selected {
        palette.accent
    } else {
        palette.text_secondary
    };

    ui.add(
        egui::Button::new(RichText::new(label).size(12.0).strong().color(text_color))
            .fill(fill)
            .stroke(stroke)
            .rounding(Rounding::same(99.0))
            .min_size(Vec2::new(0.0, 26.0)),
    )
}

/// Primary accent CTA button.
pub fn primary_button(ui: &mut Ui, palette: &StudioPalette, label: &str) -> Response {
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .size(12.5)
                .strong()
                .color(palette.text_on_accent),
        )
        .fill(palette.accent)
        .stroke(Stroke::new(1.0_f32, palette.accent))
        .rounding(Rounding::same(8.0))
        .min_size(Vec2::new(0.0, 30.0)),
    )
}

/// Secondary subtle outline button.
pub fn secondary_button(ui: &mut Ui, palette: &StudioPalette, label: &str) -> Response {
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .size(12.5)
                .color(palette.text_primary),
        )
        .fill(palette.bg_elevated)
        .stroke(Stroke::new(1.0_f32, palette.border_strong))
        .rounding(Rounding::same(8.0))
        .min_size(Vec2::new(0.0, 30.0)),
    )
}

/// Destructive outline/soft button.
pub fn danger_button(ui: &mut Ui, palette: &StudioPalette, label: &str) -> Response {
    ui.add(
        egui::Button::new(RichText::new(label).size(12.0).strong().color(palette.danger))
            .fill(palette.danger_soft)
            .stroke(Stroke::new(1.0_f32, palette.danger))
            .rounding(Rounding::same(8.0))
            .min_size(Vec2::new(0.0, 28.0)),
    )
}
