use nextvc_core::ThemeMode;
use nextvc_ui::{
    demo_snapshot, run_native, LaunchOptions, NavSection, ScreenshotPlan, ScreenshotStep, UiBridge,
};
use std::path::PathBuf;

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().collect();

    let mut theme = ThemeMode::Dark;
    let mut section = NavSection::Voices;
    let mut capture_dir: Option<PathBuf> = None;
    let mut initial_size = [1180.0_f32, 740.0_f32];

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--theme" if i + 1 < args.len() => {
                i += 1;
                theme = match args[i].to_ascii_lowercase().as_str() {
                    "light" => ThemeMode::Light,
                    "system" => ThemeMode::System,
                    _ => ThemeMode::Dark,
                };
            }
            "--section" if i + 1 < args.len() => {
                i += 1;
                section = match args[i].to_ascii_lowercase().as_str() {
                    "models" => NavSection::Models,
                    "audio" => NavSection::Audio,
                    "performance" => NavSection::Performance,
                    "settings" => NavSection::Settings,
                    _ => NavSection::Voices,
                };
            }
            "--size" if i + 1 < args.len() => {
                i += 1;
                if let Some((w, h)) = args[i].split_once('x') {
                    if let (Ok(w), Ok(h)) = (w.parse::<f32>(), h.parse::<f32>()) {
                        initial_size = [w, h];
                    }
                }
            }
            "--capture-all" if i + 1 < args.len() => {
                i += 1;
                capture_dir = Some(PathBuf::from(&args[i]));
            }
            _ => {}
        }
        i += 1;
    }

    let snapshot = demo_snapshot(theme);
    let bridge = UiBridge::demo(snapshot);

    let screenshot_plan = capture_dir.map(|dir| ScreenshotPlan {
        settle_frames: 6,
        steps: vec![
            ScreenshotStep {
                section: NavSection::Voices,
                theme: ThemeMode::Dark,
                output_path: dir.join("nextvc_voices_dark.png"),
            },
            ScreenshotStep {
                section: NavSection::Voices,
                theme: ThemeMode::Light,
                output_path: dir.join("nextvc_voices_light.png"),
            },
            ScreenshotStep {
                section: NavSection::Audio,
                theme: ThemeMode::Dark,
                output_path: dir.join("nextvc_audio_dark.png"),
            },
            ScreenshotStep {
                section: NavSection::Audio,
                theme: ThemeMode::Light,
                output_path: dir.join("nextvc_audio_light.png"),
            },
            ScreenshotStep {
                section: NavSection::Performance,
                theme: ThemeMode::Dark,
                output_path: dir.join("nextvc_performance_dark.png"),
            },
            ScreenshotStep {
                section: NavSection::Performance,
                theme: ThemeMode::Light,
                output_path: dir.join("nextvc_performance_light.png"),
            },
            ScreenshotStep {
                section: NavSection::Models,
                theme: ThemeMode::Dark,
                output_path: dir.join("nextvc_models_dark.png"),
            },
            ScreenshotStep {
                section: NavSection::Settings,
                theme: ThemeMode::Dark,
                output_path: dir.join("nextvc_settings_dark.png"),
            },
        ],
    });

    run_native(
        bridge,
        LaunchOptions {
            initial_size,
            initial_section: section,
            screenshot_plan,
            ..LaunchOptions::default()
        },
    )
}
