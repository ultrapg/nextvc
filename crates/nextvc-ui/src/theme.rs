use egui::{Color32, Context, FontFamily, FontId, Rounding, Stroke, Style, TextStyle, Visuals};
use nextvc_core::ThemeMode;
use std::sync::OnceLock;

/// Concrete resolved visual theme (`Dark` or `Light`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResolvedTheme {
    Dark,
    Light,
}

impl ResolvedTheme {
    pub fn label(self) -> &'static str {
        match self {
            Self::Dark => "Dark",
            Self::Light => "Light",
        }
    }
}

/// Complete semantic color palette for NextVC's studio aesthetic.
#[derive(Debug, Clone, Copy)]
pub struct StudioPalette {
    pub resolved: ResolvedTheme,
    pub bg_canvas: Color32,
    pub bg_sidebar: Color32,
    pub bg_card: Color32,
    pub bg_card_hover: Color32,
    pub bg_card_selected: Color32,
    pub bg_elevated: Color32,
    pub bg_input: Color32,
    pub bg_bar: Color32,
    pub border_subtle: Color32,
    pub border_strong: Color32,
    pub border_accent: Color32,
    pub text_primary: Color32,
    pub text_secondary: Color32,
    pub text_muted: Color32,
    pub text_on_accent: Color32,
    pub accent: Color32,
    pub accent_hover: Color32,
    pub accent_soft: Color32,
    pub accent_secondary: Color32,
    pub accent_secondary_soft: Color32,
    pub success: Color32,
    pub success_soft: Color32,
    pub warning: Color32,
    pub warning_soft: Color32,
    pub danger: Color32,
    pub danger_soft: Color32,
    pub meter_low: Color32,
    pub meter_mid: Color32,
    pub meter_high: Color32,
    pub meter_track: Color32,
    pub toggle_off_bg: Color32,
    pub toggle_knob: Color32,
    pub star_active: Color32,
}

impl StudioPalette {
    /// Deep obsidian / slate dark studio theme with electric cyan & indigo accents.
    pub const fn dark() -> Self {
        Self {
            resolved: ResolvedTheme::Dark,
            bg_canvas: Color32::from_rgb(12, 15, 22),
            bg_sidebar: Color32::from_rgb(16, 20, 30),
            bg_card: Color32::from_rgb(22, 28, 41),
            bg_card_hover: Color32::from_rgb(28, 36, 53),
            bg_card_selected: Color32::from_rgb(21, 39, 58),
            bg_elevated: Color32::from_rgb(29, 37, 54),
            bg_input: Color32::from_rgb(15, 20, 30),
            bg_bar: Color32::from_rgb(15, 19, 29),
            border_subtle: Color32::from_rgb(36, 46, 66),
            border_strong: Color32::from_rgb(54, 68, 96),
            border_accent: Color32::from_rgb(34, 211, 238),
            text_primary: Color32::from_rgb(241, 245, 249),
            text_secondary: Color32::from_rgb(156, 172, 196),
            text_muted: Color32::from_rgb(107, 122, 148),
            text_on_accent: Color32::from_rgb(8, 17, 27),
            accent: Color32::from_rgb(34, 211, 238),
            accent_hover: Color32::from_rgb(103, 232, 249),
            accent_soft: Color32::from_rgba_premultiplied(12, 54, 68, 255),
            accent_secondary: Color32::from_rgb(129, 140, 248),
            accent_secondary_soft: Color32::from_rgb(36, 38, 74),
            success: Color32::from_rgb(16, 185, 129),
            success_soft: Color32::from_rgb(13, 52, 43),
            warning: Color32::from_rgb(245, 158, 11),
            warning_soft: Color32::from_rgb(62, 44, 16),
            danger: Color32::from_rgb(244, 63, 94),
            danger_soft: Color32::from_rgb(68, 22, 34),
            meter_low: Color32::from_rgb(16, 185, 129),
            meter_mid: Color32::from_rgb(245, 158, 11),
            meter_high: Color32::from_rgb(244, 63, 94),
            meter_track: Color32::from_rgb(17, 23, 34),
            toggle_off_bg: Color32::from_rgb(46, 57, 79),
            toggle_knob: Color32::from_rgb(248, 250, 252),
            star_active: Color32::from_rgb(251, 191, 36),
        }
    }

    /// Crisp alabaster / warm-gray light studio theme with cobalt & teal accents.
    pub const fn light() -> Self {
        Self {
            resolved: ResolvedTheme::Light,
            bg_canvas: Color32::from_rgb(244, 246, 250),
            bg_sidebar: Color32::from_rgb(235, 239, 246),
            bg_card: Color32::from_rgb(255, 255, 255),
            bg_card_hover: Color32::from_rgb(248, 250, 253),
            bg_card_selected: Color32::from_rgb(236, 244, 255),
            bg_elevated: Color32::from_rgb(241, 245, 251),
            bg_input: Color32::from_rgb(247, 249, 252),
            bg_bar: Color32::from_rgb(255, 255, 255),
            border_subtle: Color32::from_rgb(218, 225, 236),
            border_strong: Color32::from_rgb(186, 197, 214),
            border_accent: Color32::from_rgb(37, 99, 235),
            text_primary: Color32::from_rgb(15, 23, 42),
            text_secondary: Color32::from_rgb(66, 80, 102),
            text_muted: Color32::from_rgb(107, 119, 140),
            text_on_accent: Color32::from_rgb(255, 255, 255),
            accent: Color32::from_rgb(37, 99, 235),
            accent_hover: Color32::from_rgb(29, 78, 216),
            accent_soft: Color32::from_rgb(224, 236, 255),
            accent_secondary: Color32::from_rgb(13, 148, 136),
            accent_secondary_soft: Color32::from_rgb(209, 245, 240),
            success: Color32::from_rgb(5, 150, 105),
            success_soft: Color32::from_rgb(216, 246, 235),
            warning: Color32::from_rgb(217, 119, 6),
            warning_soft: Color32::from_rgb(254, 240, 213),
            danger: Color32::from_rgb(225, 29, 72),
            danger_soft: Color32::from_rgb(254, 226, 232),
            meter_low: Color32::from_rgb(16, 163, 115),
            meter_mid: Color32::from_rgb(217, 119, 6),
            meter_high: Color32::from_rgb(225, 29, 72),
            meter_track: Color32::from_rgb(228, 234, 243),
            toggle_off_bg: Color32::from_rgb(196, 206, 222),
            toggle_knob: Color32::from_rgb(255, 255, 255),
            star_active: Color32::from_rgb(217, 119, 6),
        }
    }

    pub const fn for_resolved(resolved: ResolvedTheme) -> Self {
        match resolved {
            ResolvedTheme::Dark => Self::dark(),
            ResolvedTheme::Light => Self::light(),
        }
    }
}

/// Detects Linux desktop dark/light preference as a fallback when `egui::Context::system_theme`
/// returns `None` (e.g. minimal window managers or headless Xvfb).
pub fn detect_linux_fallback_theme() -> ResolvedTheme {
    static CACHED: OnceLock<ResolvedTheme> = OnceLock::new();
    *CACHED.get_or_init(|| {
        // 1. Check GTK_THEME environment variable (common on Linux desktops)
        if let Ok(gtk_theme) = std::env::var("GTK_THEME") {
            let lower = gtk_theme.to_ascii_lowercase();
            if lower.contains("dark") {
                return ResolvedTheme::Dark;
            }
            if lower.contains("light") {
                return ResolvedTheme::Light;
            }
        }

        // 2. Check GNOME/GTK gsettings color-scheme if available (fast, non-network local query)
        if let Ok(output) = std::process::Command::new("gsettings")
            .args(["get", "org.gnome.desktop.interface", "color-scheme"])
            .output()
        {
            if output.status.success() {
                let s = String::from_utf8_lossy(&output.stdout).to_ascii_lowercase();
                if s.contains("prefer-dark") {
                    return ResolvedTheme::Dark;
                }
                if s.contains("prefer-light") || s.contains("default") {
                    return ResolvedTheme::Light;
                }
            }
        }

        // 3. Check KDE kdeglobals ColorScheme if present
        if let Ok(home) = std::env::var("HOME") {
            let kde_cfg = std::path::PathBuf::from(home).join(".config/kdeglobals");
            if let Ok(contents) = std::fs::read_to_string(kde_cfg) {
                for line in contents.lines() {
                    if let Some(rest) = line.strip_prefix("ColorScheme=") {
                        let lower = rest.to_ascii_lowercase();
                        if lower.contains("dark") {
                            return ResolvedTheme::Dark;
                        }
                        if lower.contains("light") {
                            return ResolvedTheme::Light;
                        }
                    }
                }
            }
        }

        // Default studio fallback
        ResolvedTheme::Dark
    })
}

/// Resolves `ThemeMode` into a concrete `ResolvedTheme`.
pub fn resolve_theme(mode: ThemeMode, ctx: &Context) -> ResolvedTheme {
    match mode {
        ThemeMode::Dark => ResolvedTheme::Dark,
        ThemeMode::Light => ResolvedTheme::Light,
        ThemeMode::System => match ctx.system_theme() {
            Some(egui::Theme::Dark) => ResolvedTheme::Dark,
            Some(egui::Theme::Light) => ResolvedTheme::Light,
            None => detect_linux_fallback_theme(),
        },
    }
}

/// Applies NextVC's custom studio `Visuals` and `Style` to the `egui::Context`.
pub fn apply_theme(ctx: &Context, resolved: ResolvedTheme) -> StudioPalette {
    let p = StudioPalette::for_resolved(resolved);

    let mut style = Style::default();
    let mut visuals = match resolved {
        ResolvedTheme::Dark => Visuals::dark(),
        ResolvedTheme::Light => Visuals::light(),
    };

    visuals.panel_fill = p.bg_canvas;
    visuals.window_fill = p.bg_card;
    visuals.faint_bg_color = p.bg_elevated;
    visuals.extreme_bg_color = p.bg_input;
    visuals.code_bg_color = p.bg_input;
    visuals.override_text_color = Some(p.text_primary);
    visuals.hyperlink_color = p.accent;
    visuals.warn_fg_color = p.warning;
    visuals.error_fg_color = p.danger;

    visuals.window_rounding = Rounding::same(12.0);
    visuals.menu_rounding = Rounding::same(10.0);
    visuals.window_stroke = Stroke::new(1.0_f32, p.border_subtle);
    visuals.popup_shadow = egui::epaint::Shadow {
        offset: egui::vec2(0.0, 6.0),
        blur: 18.0,
        spread: 0.0,
        color: match resolved {
            ResolvedTheme::Dark => Color32::from_black_alpha(120),
            ResolvedTheme::Light => Color32::from_black_alpha(28),
        },
    };
    visuals.window_shadow = visuals.popup_shadow;

    visuals.selection.bg_fill = p.accent_soft;
    visuals.selection.stroke = Stroke::new(1.0_f32, p.accent);

    // Non-interactive surfaces (labels, separators)
    visuals.widgets.noninteractive.bg_fill = p.bg_card;
    visuals.widgets.noninteractive.weak_bg_fill = p.bg_elevated;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, p.border_subtle);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, p.text_primary);
    visuals.widgets.noninteractive.rounding = Rounding::same(8.0);

    // Inactive buttons / dropdowns / inputs
    visuals.widgets.inactive.bg_fill = p.bg_elevated;
    visuals.widgets.inactive.weak_bg_fill = p.bg_elevated;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, p.border_subtle);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.2_f32, p.text_primary);
    visuals.widgets.inactive.rounding = Rounding::same(8.0);

    // Hovered widgets
    visuals.widgets.hovered.bg_fill = p.bg_card_hover;
    visuals.widgets.hovered.weak_bg_fill = p.bg_card_hover;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, p.border_strong);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.4_f32, p.text_primary);
    visuals.widgets.hovered.rounding = Rounding::same(8.0);
    visuals.widgets.hovered.expansion = 0.0;

    // Active / pressed widgets
    visuals.widgets.active.bg_fill = p.bg_card_selected;
    visuals.widgets.active.weak_bg_fill = p.bg_card_selected;
    visuals.widgets.active.bg_stroke = Stroke::new(1.2_f32, p.accent);
    visuals.widgets.active.fg_stroke = Stroke::new(1.5_f32, p.text_primary);
    visuals.widgets.active.rounding = Rounding::same(8.0);
    visuals.widgets.active.expansion = 0.0;

    // Open combo boxes / menus
    visuals.widgets.open.bg_fill = p.bg_card;
    visuals.widgets.open.weak_bg_fill = p.bg_card;
    visuals.widgets.open.bg_stroke = Stroke::new(1.2_f32, p.accent);
    visuals.widgets.open.fg_stroke = Stroke::new(1.2_f32, p.text_primary);
    visuals.widgets.open.rounding = Rounding::same(8.0);

    visuals.slider_trailing_fill = true;

    // Typography hierarchy
    style.text_styles = [
        (TextStyle::Heading, FontId::new(20.0, FontFamily::Proportional)),
        (TextStyle::Body, FontId::new(13.5, FontFamily::Proportional)),
        (TextStyle::Monospace, FontId::new(12.5, FontFamily::Monospace)),
        (TextStyle::Button, FontId::new(13.0, FontFamily::Proportional)),
        (TextStyle::Small, FontId::new(11.5, FontFamily::Proportional)),
    ]
    .into();

    // Generous, clean studio spacing
    style.spacing.item_spacing = egui::vec2(10.0, 8.0);
    style.spacing.button_padding = egui::vec2(12.0, 6.0);
    style.spacing.menu_margin = egui::Margin::same(8.0);
    style.spacing.combo_width = 210.0;
    style.spacing.slider_width = 160.0;
    style.spacing.interact_size = egui::vec2(36.0, 26.0);
    style.spacing.scroll = egui::style::ScrollStyle {
        floating: true,
        bar_width: 6.0,
        handle_min_length: 28.0,
        bar_inner_margin: 4.0,
        bar_outer_margin: 2.0,
        ..egui::style::ScrollStyle::default()
    };

    style.visuals = visuals;
    ctx.set_style(style);

    p
}
