use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use eframe::egui::{
    self, Align, Color32, Layout, Margin, RichText, Rounding, Sense, Stroke, Vec2,
};
use rtrb::RingBuffer;

use crate::audio::{AudioControls, AudioSystem, TARGET_SAMPLE_RATE};
use crate::dsp::{InputVoice, TargetVoice, VoiceParams, VoiceStyle};
use crate::engine::WorkerCommand;
use crate::neural::{download_models, AiBlockMode, EngineMode, ModelStatus};
use crate::virtual_mic::VirtualMicBridge;

// Studio Dark Theme Palette
const BG_WINDOW: Color32 = Color32::from_rgb(18, 20, 24);       // #121418
const BG_CARD: Color32 = Color32::from_rgb(26, 30, 38);         // #1A1E26
const BG_WIDGET: Color32 = Color32::from_rgb(32, 37, 47);       // #20252F
const BG_WIDGET_HOVER: Color32 = Color32::from_rgb(35, 41, 54); // #232936
const BG_WIDGET_ACTIVE: Color32 = Color32::from_rgb(45, 53, 69);// #2D3545
const BG_TRACK: Color32 = Color32::from_rgb(15, 17, 22);        // #0F1116
const BORDER_SUBTLE: Color32 = Color32::from_rgb(40, 46, 58);   // #282E3A

const TEXT_PRIMARY: Color32 = Color32::from_rgb(243, 244, 246); // #F3F4F6
const TEXT_MUTED: Color32 = Color32::from_rgb(156, 163, 175);   // #9CA3AF
const TEXT_DIM: Color32 = Color32::from_rgb(107, 114, 128);     // #6B7280

const ACCENT_BLUE: Color32 = Color32::from_rgb(59, 130, 246);   // #3B82F6
const STATUS_GREEN: Color32 = Color32::from_rgb(34, 197, 94);   // #22C55E
const STATUS_AMBER: Color32 = Color32::from_rgb(245, 158, 11);  // #F59E0B
const STATUS_RED: Color32 = Color32::from_rgb(239, 68, 68);     // #EF4444

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiTab {
    Voice,
    Formants,
    Engine,
    Audio,
}

pub struct VoiceChangerApp {
    controls: Arc<AudioControls>,
    command_sender: Sender<WorkerCommand>,
    audio_system: Option<AudioSystem>,
    virtual_mic: Option<Arc<Mutex<VirtualMicBridge>>>,
    listener_count: Arc<AtomicUsize>,

    active_tab: UiTab,

    input_devices: Vec<String>,
    output_devices: Vec<String>,
    selected_input: String,
    selected_output: String,

    voice_params: VoiceParams,
    active_style: Option<VoiceStyle>,

    input_gain: f32,
    output_volume: f32,
    noise_gate_db: f32,
    smooth_in_level: f32,
    smooth_out_level: f32,

    status_error: Option<String>,
    engine_name: String,

    models_dir: PathBuf,
    custom_wav_input: String,
    active_custom_wav: Option<String>,
    download_msg: Arc<Mutex<Option<String>>>,
    download_active: Arc<std::sync::atomic::AtomicBool>,
}

impl VoiceChangerApp {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        controls: Arc<AudioControls>,
        command_sender: Sender<WorkerCommand>,
        audio_system: Option<AudioSystem>,
        virtual_mic: Option<Arc<Mutex<VirtualMicBridge>>>,
        listener_count: Arc<AtomicUsize>,
        engine_name: String,
        initial_params: VoiceParams,
        models_dir: PathBuf,
        initial_target_wav: String,
    ) -> Self {
        apply_studio_theme(&cc.egui_ctx);

        let input_gain = controls.input_gain();
        let output_volume = controls.output_volume();
        let noise_gate_db = controls.noise_gate_db();

        let selected_input = audio_system
            .as_ref()
            .map(|a| a.input_device_name.clone())
            .unwrap_or_else(|| "Default".to_string());
        let selected_output = audio_system
            .as_ref()
            .map(|a| a.output_device_name.clone())
            .unwrap_or_else(|| "Default".to_string());

        let active_custom_wav = if !initial_target_wav.is_empty() {
            PathBuf::from(&initial_target_wav)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
        } else {
            None
        };

        let mut app = Self {
            controls,
            command_sender,
            audio_system,
            virtual_mic,
            listener_count,
            active_tab: UiTab::Voice,
            input_devices: Vec::new(),
            output_devices: Vec::new(),
            selected_input,
            selected_output,
            voice_params: initial_params,
            active_style: initial_params.voice_style,
            input_gain,
            output_volume,
            noise_gate_db,
            smooth_in_level: 0.0,
            smooth_out_level: 0.0,
            status_error: None,
            engine_name,
            models_dir,
            custom_wav_input: initial_target_wav,
            active_custom_wav,
            download_msg: Arc::new(Mutex::new(None)),
            download_active: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        app.refresh_devices();
        app.controls.set_input_gain(app.input_gain);
        app.controls.set_output_volume(app.output_volume);
        app.controls.set_noise_gate_db(app.noise_gate_db);
        app.send_voice_params();
        app
    }

    fn apply_engine_settings_preserve(&self, next: &mut VoiceParams) {
        next.engine_mode = self.voice_params.engine_mode;
        next.ai_block_mode = self.voice_params.ai_block_mode;
        next.use_swift_f0 = self.voice_params.use_swift_f0;
        next.ai_silence_skip = self.voice_params.ai_silence_skip;
        next.denoise_strength = self.voice_params.denoise_strength;
    }

    fn send_voice_params(&self) {
        let _ = self
            .command_sender
            .send(WorkerCommand::UpdateVoiceParams(self.voice_params));
    }

    fn reset_preset(&mut self) {
        let mut next = VoiceParams::from_config(
            self.voice_params.input_voice,
            self.voice_params.target_voice,
        );
        self.apply_engine_settings_preserve(&mut next);
        self.voice_params = next;
        self.active_style = None;
        self.send_voice_params();
    }

    fn start_model_download(&self) {
        if self.download_active.swap(true, Ordering::SeqCst) {
            return;
        }
        let dir = self.models_dir.clone();
        let sender = self.command_sender.clone();
        let msg = Arc::clone(&self.download_msg);
        let active = Arc::clone(&self.download_active);
        if let Ok(mut g) = msg.lock() {
            *g = Some("Downloading AI models (~126 MB)...".to_string());
        }
        thread::spawn(move || {
            let res = download_models(&dir);
            match res {
                Ok(()) => {
                    let _ = sender.send(WorkerCommand::ReloadModels(dir));
                    if let Ok(mut g) = msg.lock() {
                        *g = Some("AI models ready!".to_string());
                    }
                }
                Err(e) => {
                    if let Ok(mut g) = msg.lock() {
                        *g = Some(format!("Download failed: {e}"));
                    }
                }
            }
            active.store(false, Ordering::SeqCst);
        });
    }

    fn refresh_devices(&mut self) {
        let vm_mic_name = self
            .virtual_mic
            .as_ref()
            .and_then(|vm| vm.try_lock().ok().map(|guard| guard.config.mic_name.clone()));

        self.input_devices = AudioSystem::list_input_devices()
            .into_iter()
            .filter(|name| vm_mic_name.as_deref() != Some(name.as_str()))
            .collect();
        self.output_devices = AudioSystem::list_output_devices();

        if !self.selected_input.is_empty() && !self.input_devices.contains(&self.selected_input) {
            self.input_devices.insert(0, self.selected_input.clone());
        }
        if !self.selected_output.is_empty() && !self.output_devices.contains(&self.selected_output) {
            self.output_devices.insert(0, self.selected_output.clone());
        }
    }

    fn switch_audio_devices(&mut self, new_input: String, new_output: String) {
        let (in_prod, in_cons) = RingBuffer::<f32>::new(32768);
        let (mut out_prod, out_cons) = RingBuffer::<f32>::new(32768);
        crate::audio::prime_output_buffer(&mut out_prod);

        self.audio_system = None;

        match AudioSystem::init(
            in_prod,
            out_cons,
            Arc::clone(&self.controls),
            Some(&new_input),
            Some(&new_output),
        ) {
            Ok(new_sys) => {
                self.selected_input = new_sys.input_device_name.clone();
                self.selected_output = new_sys.output_device_name.clone();
                self.audio_system = Some(new_sys);
                self.status_error = None;

                let _ = self.command_sender.send(WorkerCommand::ReplaceBuffers {
                    in_consumer: in_cons,
                    out_producer: out_prod,
                });

                if let Some(vm_arc) = &self.virtual_mic {
                    let vm_clone = Arc::clone(vm_arc);
                    thread::spawn(move || {
                        thread::sleep(Duration::from_millis(150));
                        if let Ok(mut vm) = vm_clone.lock() {
                            if vm.is_active {
                                let monitor = vm.monitor_enabled;
                                vm.attach_app_stream(monitor);
                            }
                        }
                    });
                }
            }
            Err(err) => {
                self.status_error = Some(format!("Failed to switch audio device: {err}"));
                let (rec_in_prod, rec_in_cons) = RingBuffer::<f32>::new(32768);
                let (mut rec_out_prod, rec_out_cons) = RingBuffer::<f32>::new(32768);
                crate::audio::prime_output_buffer(&mut rec_out_prod);
                if let Ok(fallback) = AudioSystem::init(
                    rec_in_prod,
                    rec_out_cons,
                    Arc::clone(&self.controls),
                    None,
                    None,
                ) {
                    self.selected_input = fallback.input_device_name.clone();
                    self.selected_output = fallback.output_device_name.clone();
                    self.audio_system = Some(fallback);
                    let _ = self.command_sender.send(WorkerCommand::ReplaceBuffers {
                        in_consumer: rec_in_cons,
                        out_producer: rec_out_prod,
                    });
                }
            }
        }
    }

    fn update_meters(&mut self) {
        let in_target = rms_to_level(self.controls.input_rms());
        let out_target = rms_to_level(self.controls.output_rms());
        self.smooth_in_level = smooth_ballistic(self.smooth_in_level, in_target);
        self.smooth_out_level = smooth_ballistic(self.smooth_out_level, out_target);
    }

    fn draw_voice_tab(&mut self, ui: &mut egui::Ui) {
        // Card 1 — Voice Conversion & Styles
        draw_card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("VOICE CONVERSION")
                        .size(11.0)
                        .strong()
                        .color(TEXT_DIM),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let f0_in = self.controls.detected_f0();
                    let f0_out = self.controls.target_f0();
                    if f0_in > 0.0 && f0_out > 0.0 {
                        let txt = format!("{f0_in:.0} Hz -> {f0_out:.0} Hz");
                        draw_pill_badge(
                            ui,
                            &txt,
                            Color32::from_rgba_unmultiplied(59, 130, 246, 28),
                            ACCENT_BLUE,
                            Color32::from_rgb(147, 197, 253),
                        );
                    } else {
                        ui.label(
                            RichText::new("Listening...")
                                .size(11.0)
                                .monospace()
                                .color(TEXT_DIM),
                        );
                    }
                });
            });

            ui.add_space(4.0);

            // Engine Mode Selector + Live AI Status Pill
            ui.horizontal(|ui| {
                ui.label(RichText::new("Engine Mode").size(12.0).color(TEXT_MUTED));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let ai_ready = self.controls.neural_ready();
                    let models_ok = ModelStatus::detect(&self.models_dir).has_all_models();
                    if ai_ready {
                        draw_pill_badge(
                            ui,
                            "AI Ready",
                            Color32::from_rgba_unmultiplied(34, 197, 94, 24),
                            STATUS_GREEN,
                            STATUS_GREEN,
                        );
                    } else if !models_ok {
                        draw_pill_badge(
                            ui,
                            "Not Downloaded",
                            Color32::from_rgba_unmultiplied(245, 158, 11, 24),
                            STATUS_AMBER,
                            STATUS_AMBER,
                        );
                    } else {
                        draw_pill_badge(
                            ui,
                            "Hybrid / DSP",
                            Color32::from_rgba_unmultiplied(156, 163, 175, 24),
                            BORDER_SUBTLE,
                            TEXT_MUTED,
                        );
                    }
                });
            });

            let mode_choices = [
                (EngineMode::NeuralAi, "Neural AI"),
                (EngineMode::HybridAi, "Hybrid AI"),
                (EngineMode::PureDsp, "Pure DSP"),
            ];
            if let Some(new_mode) =
                draw_segmented_selector(ui, self.voice_params.engine_mode, &mode_choices)
            {
                self.voice_params.engine_mode = new_mode;
                self.send_voice_params();
            }

            ui.add_space(4.0);

            ui.label(
                RichText::new("Your Voice (Input)")
                    .size(12.0)
                    .color(TEXT_MUTED),
            );
            let input_choices = [
                (InputVoice::Male, "Male"),
                (InputVoice::Female, "Female"),
                (InputVoice::Auto, "Auto"),
            ];
            if let Some(new_in) =
                draw_segmented_selector(ui, self.voice_params.input_voice, &input_choices)
            {
                let mut next = VoiceParams::from_config(new_in, self.voice_params.target_voice);
                self.apply_engine_settings_preserve(&mut next);
                self.voice_params = next;
                self.active_style = None;
                self.send_voice_params();
            }

            ui.add_space(4.0);

            ui.label(
                RichText::new("Target Voice (Output)")
                    .size(12.0)
                    .color(TEXT_MUTED),
            );
            let target_choices = [
                (TargetVoice::Male, "Male"),
                (TargetVoice::Female, "Female"),
                (TargetVoice::Natural, "Natural"),
            ];
            if let Some(new_out) =
                draw_segmented_selector(ui, self.voice_params.target_voice, &target_choices)
            {
                let mut next = VoiceParams::from_config(self.voice_params.input_voice, new_out);
                self.apply_engine_settings_preserve(&mut next);
                self.voice_params = next;
                self.active_style = None;
                self.send_voice_params();
            }

            ui.add_space(4.0);
            ui.label(RichText::new("Voice Style").size(12.0).color(TEXT_MUTED));
            let styles = [
                VoiceStyle::SoftFemale,
                VoiceStyle::ClearFemale,
                VoiceStyle::Androgynous,
                VoiceStyle::WarmMale,
                VoiceStyle::DeepMale,
            ];
            ui.columns(styles.len(), |cols| {
                for (idx, &style) in styles.iter().enumerate() {
                    let active = self.active_style == Some(style);
                    let (bg, border, text_color) = if active {
                        (
                            Color32::from_rgba_unmultiplied(59, 130, 246, 40),
                            ACCENT_BLUE,
                            Color32::WHITE,
                        )
                    } else {
                        (BG_WIDGET, BORDER_SUBTLE, TEXT_MUTED)
                    };
                    let btn = egui::Button::new(
                        RichText::new(style.label()).size(11.5).strong().color(text_color),
                    )
                    .fill(bg)
                    .stroke(Stroke::new(1.0_f32, border))
                    .rounding(Rounding::same(6.0))
                    .min_size(Vec2::new(cols[idx].available_width(), 26.0));
                    if cols[idx].add(btn).clicked() {
                        let mut next = VoiceParams::from_style(self.voice_params.input_voice, style);
                        self.apply_engine_settings_preserve(&mut next);
                        self.voice_params = next;
                        self.active_style = Some(style);
                        self.send_voice_params();
                    }
                }
            });

            // Optional Zero-Shot Reference WAV Voice Clone (Neural AI mode)
            if self.voice_params.engine_mode == EngineMode::NeuralAi {
                ui.add_space(5.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Clone WAV:").size(11.5).color(TEXT_MUTED));
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.custom_wav_input)
                            .hint_text("/path/to/reference.wav")
                            .desired_width((ui.available_width() - 98.0).max(90.0)),
                    );
                    let load_btn = egui::Button::new(RichText::new("Load").size(11.0).color(TEXT_PRIMARY))
                        .fill(BG_WIDGET)
                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .rounding(Rounding::same(5.0));
                    let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    if ui.add(load_btn).clicked() || enter {
                        let trimmed = self.custom_wav_input.trim();
                        if !trimmed.is_empty() {
                            let path = PathBuf::from(trimmed);
                            if path.is_file() {
                                self.active_custom_wav = path
                                    .file_name()
                                    .map(|n| n.to_string_lossy().into_owned());
                                self.status_error = None;
                                let _ = self
                                    .command_sender
                                    .send(WorkerCommand::LoadCustomTargetWav(path));
                            } else {
                                self.status_error = Some(format!("WAV not found: {trimmed}"));
                            }
                        }
                    }
                    let clr_btn = egui::Button::new(RichText::new("Clear").size(11.0).color(TEXT_MUTED))
                        .fill(BG_WIDGET)
                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .rounding(Rounding::same(5.0));
                    if ui.add_enabled(self.active_custom_wav.is_some(), clr_btn).clicked() {
                        self.active_custom_wav = None;
                        self.custom_wav_input.clear();
                        let _ = self.command_sender.send(WorkerCommand::ClearCustomTargetWav);
                    }
                });
                if let Some(ref name) = self.active_custom_wav {
                    ui.label(
                        RichText::new(format!("Active cloned target: {name}"))
                            .size(10.5)
                            .color(STATUS_GREEN),
                    );
                }
            }

            ui.add_space(6.0);
            draw_hairline(ui);
            ui.add_space(4.0);

            ui.columns(2, |cols| {
                cols[0].horizontal(|ui| {
                    ui.label(RichText::new("Adaptive Realism").size(12.0).color(TEXT_PRIMARY));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let mut on = self.voice_params.realism > 0.5;
                        if draw_toggle_switch(ui, &mut on).clicked() {
                            self.voice_params.realism = if on { 1.0 } else { 0.0 };
                            self.send_voice_params();
                        }
                    });
                });
                cols[1].horizontal(|ui| {
                    ui.label(RichText::new("Neural Denoise").size(12.0).color(TEXT_PRIMARY));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let mut on = self.voice_params.denoise_strength > 0.05;
                        if draw_toggle_switch(ui, &mut on).clicked() {
                            self.voice_params.denoise_strength = if on { 0.50 } else { 0.0 };
                            self.send_voice_params();
                        }
                    });
                });
            });
        });

        ui.add_space(8.0);

        // Card 2 — Core Voice Tuning
        draw_card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("VOICE TUNING")
                        .size(11.0)
                        .strong()
                        .color(TEXT_DIM),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let reset_btn = egui::Button::new(
                        RichText::new("Reset").size(11.0).color(TEXT_MUTED),
                    )
                    .fill(BG_WIDGET)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .rounding(Rounding::same(5.0));
                    if ui.add(reset_btn).clicked() {
                        self.reset_preset();
                    }
                });
            });
            ui.add_space(4.0);

            let mut changed = false;
            match self.voice_params.target_voice {
                TargetVoice::Female => {
                    let mut fem = self.voice_params.gender_intensity;
                    if draw_labeled_slider(
                        ui,
                        "Femaleness",
                        egui::Slider::new(&mut fem, 0.0..=1.50)
                            .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                            .step_by(0.05),
                    ) {
                        self.voice_params.apply_gender_intensity(fem);
                        changed = true;
                    }
                }
                TargetVoice::Male => {
                    let mut male = self.voice_params.gender_intensity;
                    if draw_labeled_slider(
                        ui,
                        "Maleness",
                        egui::Slider::new(&mut male, 0.0..=1.50)
                            .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                            .step_by(0.05),
                    ) {
                        self.voice_params.apply_gender_intensity(male);
                        changed = true;
                    }
                }
                TargetVoice::Natural => {}
            }
            if self.voice_params.engine_mode == EngineMode::NeuralAi {
                changed |= draw_labeled_slider(
                    ui,
                    "Voice Morph",
                    egui::Slider::new(&mut self.voice_params.neural_strength, 0.0..=1.25)
                        .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                        .step_by(0.05),
                );
            }
            changed |= draw_labeled_slider(
                ui,
                "Pitch",
                egui::Slider::new(&mut self.voice_params.pitch_semitones, -12.0..=12.0)
                    .custom_formatter(|v, _| format!("{v:+.1} st"))
                    .step_by(0.1),
            );
            changed |= draw_labeled_slider(
                ui,
                "Formant",
                egui::Slider::new(&mut self.voice_params.formant_ratio, 0.68..=1.36)
                    .custom_formatter(|v, _| format!("{:+.0}%", (v - 1.0) * 100.0))
                    .step_by(0.01),
            );
            changed |= draw_labeled_slider(
                ui,
                "Timbre",
                egui::Slider::new(&mut self.voice_params.timbre, -1.0..=1.0)
                    .custom_formatter(|v, _| format_timbre(v))
                    .step_by(0.02),
            );
            changed |= draw_labeled_slider(
                ui,
                "Breathiness",
                egui::Slider::new(&mut self.voice_params.breathiness, 0.0..=0.30)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .step_by(0.01),
            );
            if changed {
                self.active_style = None;
                self.send_voice_params();
            }
        });

        ui.add_space(8.0);

        // Card 3 — Compact Live Meters & VAD
        draw_card(ui, |ui| {
            let in_rms = self.controls.input_rms();
            let out_rms = self.controls.output_rms();
            let vad = self.controls.vad_prob();

            ui.horizontal(|ui| {
                ui.label(RichText::new("Input").size(11.5).color(TEXT_MUTED));
                if self.voice_params.denoise_strength > 0.01 {
                    let (vad_txt, vad_col) = if vad > 0.45 {
                        ("SPEECH", STATUS_GREEN)
                    } else {
                        ("IDLE", TEXT_DIM)
                    };
                    draw_pill_badge(ui, vad_txt, BG_WIDGET, BORDER_SUBTLE, vad_col);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(format_db(in_rms))
                            .size(11.0)
                            .monospace()
                            .color(TEXT_MUTED),
                    );
                });
            });
            draw_level_meter(ui, self.smooth_in_level);
            ui.add_space(4.0);

            ui.horizontal(|ui| {
                ui.label(RichText::new("Output").size(11.5).color(TEXT_MUTED));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(format_db(out_rms))
                            .size(11.0)
                            .monospace()
                            .color(TEXT_MUTED),
                    );
                });
            });
            draw_level_meter(ui, self.smooth_out_level);
        });
    }

    fn draw_formants_tab(&mut self, ui: &mut egui::Ui) {
        let (f1, f2, f3) = self.controls.formants_hz();
        let h1_h2 = self.controls.h1_h2_db();

        // Card 1 — Non-Uniform Formant Shaping
        draw_card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("NON-UNIFORM FORMANTS")
                        .size(11.0)
                        .strong()
                        .color(TEXT_DIM),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let reset_btn = egui::Button::new(
                        RichText::new("Reset").size(11.0).color(TEXT_MUTED),
                    )
                    .fill(BG_WIDGET)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .rounding(Rounding::same(5.0));
                    if ui.add(reset_btn).clicked() {
                        self.reset_preset();
                    }
                });
            });

            let telem = format!(
                "F1: {f1:.0} Hz  ·  F2: {f2:.0} Hz  ·  F3: {f3:.0} Hz  ·  H1-H2: {h1_h2:+.1} dB"
            );
            ui.label(RichText::new(telem).size(11.0).monospace().color(TEXT_MUTED));
            ui.add_space(6.0);

            let mut changed = false;
            changed |= draw_labeled_slider(
                ui,
                "F1 Shift (Jaw)",
                egui::Slider::new(&mut self.voice_params.f1_shift, -0.25..=0.25)
                    .custom_formatter(|v, _| format!("{:+.0}%", v * 100.0))
                    .step_by(0.01),
            );
            changed |= draw_labeled_slider(
                ui,
                "F2 Shift (Mouth)",
                egui::Slider::new(&mut self.voice_params.f2_shift, -0.25..=0.30)
                    .custom_formatter(|v, _| format!("{:+.0}%", v * 100.0))
                    .step_by(0.01),
            );
            changed |= draw_labeled_slider(
                ui,
                "F3 Shift (Clarity)",
                egui::Slider::new(&mut self.voice_params.f3_shift, -0.25..=0.25)
                    .custom_formatter(|v, _| format!("{:+.0}%", v * 100.0))
                    .step_by(0.01),
            );
            changed |= draw_labeled_slider(
                ui,
                "Formant Softness",
                egui::Slider::new(&mut self.voice_params.formant_softness, 0.0..=1.0)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .step_by(0.05),
            );
            changed |= draw_labeled_slider(
                ui,
                "LPC Contour",
                egui::Slider::new(&mut self.voice_params.vocal_tract_strength, 0.0..=1.50)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .step_by(0.05),
            );
            if changed {
                self.active_style = None;
                self.send_voice_params();
            }
        });

        ui.add_space(8.0);

        // Card 2 — Glottal & Grain Realism
        draw_card(ui, |ui| {
            ui.label(
                RichText::new("GLOTTAL & GRAIN REALISM")
                    .size(11.0)
                    .strong()
                    .color(TEXT_DIM),
            );
            ui.add_space(6.0);

            let mut changed = false;
            changed |= draw_labeled_slider(
                ui,
                "Grain Interp",
                egui::Slider::new(&mut self.voice_params.grain_interp, 0.0..=1.0)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .step_by(0.05),
            );
            changed |= draw_labeled_slider(
                ui,
                "Glottal Softness",
                egui::Slider::new(&mut self.voice_params.glottal_softness, -6.0..=10.0)
                    .custom_formatter(|v, _| format!("{v:+.1} dB"))
                    .step_by(0.5),
            );
            changed |= draw_labeled_slider(
                ui,
                "Glottal Phase",
                egui::Slider::new(&mut self.voice_params.glottal_phase, 0.0..=1.0)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .step_by(0.05),
            );
            changed |= draw_labeled_slider(
                ui,
                "Humanize",
                egui::Slider::new(&mut self.voice_params.humanize, 0.0..=1.0)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .step_by(0.05),
            );
            if changed {
                self.active_style = None;
                self.send_voice_params();
            }
        });
    }

    fn draw_engine_tab(&mut self, ui: &mut egui::Ui) {
        // Card 0 — Neural AI Engine Controls & CPU Telemetry
        draw_card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("NEURAL AI ENGINE (OPENVOICE V2 + SWIFTF0)")
                        .size(11.0)
                        .strong()
                        .color(TEXT_DIM),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let recal_btn = egui::Button::new(
                        RichText::new("Recalibrate Voice").size(11.0).color(TEXT_MUTED),
                    )
                    .fill(BG_WIDGET)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .rounding(Rounding::same(5.0));
                    if ui.add(recal_btn).clicked() {
                        let _ = self
                            .command_sender
                            .send(WorkerCommand::RecalibrateBasePitch);
                    }
                });
            });

            let infer_ms = self.controls.neural_infer_ms();
            let rtf = self.controls.neural_rtf();
            let cal = if self.controls.source_calibrated() {
                "Auto-Calibrated"
            } else {
                "Calibrating on speech..."
            };
            let ai_info = if self.controls.neural_ready() {
                format!("OpenVoice V2: {infer_ms:.0} ms ({rtf:.2}x RTF) · Source: {cal}")
            } else {
                "OpenVoice V2: Not loaded (using Hybrid / Pure DSP fallback)".to_string()
            };
            ui.label(RichText::new(ai_info).size(11.0).monospace().color(TEXT_MUTED));
            ui.add_space(4.0);

            ui.label(RichText::new("AI Block Size").size(12.0).color(TEXT_MUTED));
            let block_choices = [
                (AiBlockMode::Fast, AiBlockMode::Fast.label()),
                (AiBlockMode::Balanced, AiBlockMode::Balanced.label()),
                (AiBlockMode::Smooth, AiBlockMode::Smooth.label()),
            ];
            if let Some(new_block) =
                draw_segmented_selector(ui, self.voice_params.ai_block_mode, &block_choices)
            {
                self.voice_params.ai_block_mode = new_block;
                self.send_voice_params();
            }

            ui.add_space(6.0);
            ui.columns(2, |cols| {
                cols[0].horizontal(|ui| {
                    ui.label(RichText::new("SwiftF0 Neural Pitch").size(12.0).color(TEXT_PRIMARY));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let mut on = self.voice_params.use_swift_f0;
                        if draw_toggle_switch(ui, &mut on).clicked() {
                            self.voice_params.use_swift_f0 = on;
                            self.send_voice_params();
                        }
                    });
                });
                cols[1].horizontal(|ui| {
                    ui.label(RichText::new("Silence Skip (CPU)").size(12.0).color(TEXT_PRIMARY));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let mut on = self.voice_params.ai_silence_skip;
                        if draw_toggle_switch(ui, &mut on).clicked() {
                            self.voice_params.ai_silence_skip = on;
                            self.send_voice_params();
                        }
                    });
                });
            });
        });

        ui.add_space(8.0);

        // Card 1 — Adaptive Pitch & Prosody
        draw_card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("ADAPTIVE PITCH & PROSODY")
                        .size(11.0)
                        .strong()
                        .color(TEXT_DIM),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let recal_btn = egui::Button::new(
                        RichText::new("Recalibrate").size(11.0).color(TEXT_MUTED),
                    )
                    .fill(BG_WIDGET)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .rounding(Rounding::same(5.0));
                    if ui.add(recal_btn).clicked() {
                        let _ = self
                            .command_sender
                            .send(WorkerCommand::RecalibrateBasePitch);
                    }
                });
            });

            let base_f0 = self.controls.speaker_base_f0();
            let base_txt = if base_f0 > 0.0 {
                format!("Auto-calibrated speaker base F0: {base_f0:.0} Hz")
            } else {
                "Auto-calibrated speaker base F0: -- Hz".to_string()
            };
            ui.label(RichText::new(base_txt).size(11.0).monospace().color(TEXT_MUTED));
            ui.add_space(4.0);

            let mut changed = false;
            changed |= draw_labeled_slider(
                ui,
                "Realism Blend",
                egui::Slider::new(&mut self.voice_params.realism, 0.0..=1.0)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .step_by(0.02),
            );
            changed |= draw_labeled_slider(
                ui,
                "Target Pitch",
                egui::Slider::new(&mut self.voice_params.target_center_hz, 80.0..=280.0)
                    .custom_formatter(|v, _| format!("{v:.0} Hz"))
                    .step_by(1.0),
            );
            changed |= draw_labeled_slider(
                ui,
                "Intonation",
                egui::Slider::new(&mut self.voice_params.intonation, 0.50..=1.50)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .step_by(0.02),
            );
            changed |= draw_labeled_slider(
                ui,
                "Fry Recovery",
                egui::Slider::new(&mut self.voice_params.fry_recovery, 0.0..=1.0)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .step_by(0.05),
            );
            changed |= draw_labeled_slider(
                ui,
                "Voicing Sens.",
                egui::Slider::new(&mut self.voice_params.voicing_threshold, 0.20..=0.65)
                    .custom_formatter(|v, _| format!("{v:.2}"))
                    .step_by(0.01),
            );
            if changed {
                self.active_style = None;
                self.send_voice_params();
            }
        });

        ui.add_space(8.0);

        // Card 2 — Harmonic Split & Tone
        draw_card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("HARMONIC SPLIT & TONE")
                        .size(11.0)
                        .strong()
                        .color(TEXT_DIM),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let reset_btn = egui::Button::new(
                        RichText::new("Reset").size(11.0).color(TEXT_MUTED),
                    )
                    .fill(BG_WIDGET)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .rounding(Rounding::same(5.0));
                    if ui.add(reset_btn).clicked() {
                        self.reset_preset();
                    }
                });
            });
            ui.add_space(4.0);

            let mut changed = false;
            changed |= draw_labeled_slider(
                ui,
                "Harmonic Split",
                egui::Slider::new(&mut self.voice_params.harmonic_split_hz, 1800.0..=6500.0)
                    .custom_formatter(|v, _| format!("{v:.0} Hz"))
                    .step_by(100.0),
            );
            changed |= draw_labeled_slider(
                ui,
                "Air Preserve",
                egui::Slider::new(&mut self.voice_params.air_preserve, 0.0..=1.0)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .step_by(0.05),
            );
            changed |= draw_labeled_slider(
                ui,
                "Chest EQ (180 Hz)",
                egui::Slider::new(&mut self.voice_params.chest_eq_db, -8.0..=8.0)
                    .custom_formatter(|v, _| format!("{v:+.1} dB"))
                    .step_by(0.2),
            );
            changed |= draw_labeled_slider(
                ui,
                "Presence (2.6 kHz)",
                egui::Slider::new(&mut self.voice_params.presence_eq_db, -8.0..=8.0)
                    .custom_formatter(|v, _| format!("{v:+.1} dB"))
                    .step_by(0.2),
            );
            changed |= draw_labeled_slider(
                ui,
                "De-Esser",
                egui::Slider::new(&mut self.voice_params.deesser, 0.0..=1.0)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .step_by(0.05),
            );
            changed |= draw_labeled_slider(
                ui,
                "Rumble HPF",
                egui::Slider::new(&mut self.voice_params.high_pass_hz, 40.0..=180.0)
                    .custom_formatter(|v, _| format!("{v:.0} Hz"))
                    .step_by(5.0),
            );
            changed |= draw_labeled_slider(
                ui,
                "Dry / Wet Mix",
                egui::Slider::new(&mut self.voice_params.mix, 0.0..=1.0)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .step_by(0.02),
            );
            if changed {
                self.active_style = None;
                self.send_voice_params();
            }
        });
    }

    fn draw_audio_tab(&mut self, ui: &mut egui::Ui) {
        // Card 1 — Audio Routing
        draw_card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("AUDIO ROUTING")
                        .size(11.0)
                        .strong()
                        .color(TEXT_DIM),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let refresh_btn = egui::Button::new(
                        RichText::new("Refresh").size(11.5).color(TEXT_MUTED),
                    )
                    .fill(Color32::TRANSPARENT)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .rounding(Rounding::same(6.0));
                    if ui.add(refresh_btn).clicked() {
                        self.refresh_devices();
                    }
                });
            });

            ui.add_space(4.0);

            ui.label(RichText::new("Input Mic").size(12.0).color(TEXT_MUTED));
            let mut chosen_input = self.selected_input.clone();
            egui::ComboBox::from_id_source("input_device_combo")
                .width(ui.available_width())
                .selected_text(&self.selected_input)
                .show_ui(ui, |ui| {
                    for dev in &self.input_devices {
                        ui.selectable_value(&mut chosen_input, dev.clone(), dev);
                    }
                });
            if chosen_input != self.selected_input {
                let out = self.selected_output.clone();
                self.switch_audio_devices(chosen_input, out);
            }

            ui.add_space(4.0);

            ui.label(RichText::new("Output Device").size(12.0).color(TEXT_MUTED));
            let mut chosen_output = self.selected_output.clone();
            egui::ComboBox::from_id_source("output_device_combo")
                .width(ui.available_width())
                .selected_text(&self.selected_output)
                .show_ui(ui, |ui| {
                    for dev in &self.output_devices {
                        ui.selectable_value(&mut chosen_output, dev.clone(), dev);
                    }
                });
            if chosen_output != self.selected_output {
                let inp = self.selected_input.clone();
                self.switch_audio_devices(inp, chosen_output);
            }

            if let Some(vm_arc) = &self.virtual_mic {
                if let Ok(mut vm) = vm_arc.try_lock() {
                    if vm.is_active {
                        ui.add_space(6.0);
                        draw_hairline(ui);
                        ui.add_space(6.0);

                        let listeners = self.listener_count.load(Ordering::Relaxed);
                        ui.horizontal(|ui| {
                            draw_dot(ui, STATUS_GREEN, 3.5);
                            ui.label(
                                RichText::new(&vm.config.mic_name)
                                    .size(12.5)
                                    .strong()
                                    .color(TEXT_PRIMARY),
                            );
                            draw_pill_badge(
                                ui,
                                &vm.active_backend_name,
                                BG_WIDGET,
                                BORDER_SUBTLE,
                                TEXT_MUTED,
                            );

                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if listeners > 0 {
                                    let txt = format!(
                                        "{} app{}",
                                        listeners,
                                        if listeners == 1 { "" } else { "s" }
                                    );
                                    draw_pill_badge(
                                        ui,
                                        &txt,
                                        Color32::from_rgba_unmultiplied(34, 197, 94, 28),
                                        STATUS_GREEN,
                                        Color32::from_rgb(134, 239, 172),
                                    );
                                } else {
                                    draw_pill_badge(
                                        ui,
                                        "Idle",
                                        BG_WIDGET,
                                        BORDER_SUBTLE,
                                        TEXT_DIM,
                                    );
                                }
                            });
                        });

                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Hear Myself (Headphone Monitor)")
                                    .size(12.5)
                                    .color(TEXT_MUTED),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let mut monitor = vm.monitor_enabled;
                                if draw_toggle_switch(ui, &mut monitor).clicked() {
                                    vm.set_monitor(monitor);
                                }
                            });
                        });
                    }
                }
            }

            if let Some(err_msg) = self.status_error.clone() {
                ui.add_space(6.0);
                egui::Frame::none()
                    .fill(Color32::from_rgba_unmultiplied(239, 68, 68, 28))
                    .stroke(Stroke::new(1.0_f32, STATUS_RED))
                    .rounding(Rounding::same(6.0))
                    .inner_margin(Margin::symmetric(8.0, 6.0))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(err_msg)
                                    .size(11.5)
                                    .color(Color32::from_rgb(252, 165, 165)),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.small_button("×").clicked() {
                                    self.status_error = None;
                                }
                            });
                        });
                    });
            }
        });

        ui.add_space(8.0);

        // Card 2 — Input Conditioning & Levels
        draw_card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("INPUT CONDITIONING & LEVELS")
                        .size(11.0)
                        .strong()
                        .color(TEXT_DIM),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let vad = self.controls.vad_prob();
                    let vad_txt = format!("VAD {:.0}%", vad * 100.0);
                    let vad_col = if vad > 0.45 { STATUS_GREEN } else { TEXT_DIM };
                    draw_pill_badge(ui, &vad_txt, BG_WIDGET, BORDER_SUBTLE, vad_col);
                });
            });
            ui.add_space(6.0);

            if draw_labeled_slider(
                ui,
                "Neural Denoise",
                egui::Slider::new(&mut self.voice_params.denoise_strength, 0.0..=1.0)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .step_by(0.05),
            ) {
                self.send_voice_params();
            }

            if draw_labeled_slider(
                ui,
                "Noise Gate",
                egui::Slider::new(&mut self.noise_gate_db, -80.0..=-20.0)
                    .custom_formatter(|v, _| {
                        if v <= -79.0 {
                            "Off".to_string()
                        } else {
                            format!("{v:.0} dB")
                        }
                    })
                    .step_by(1.0),
            ) {
                self.controls.set_noise_gate_db(self.noise_gate_db);
            }

            ui.add_space(4.0);
            draw_hairline(ui);
            ui.add_space(4.0);

            let in_rms = self.controls.input_rms();
            ui.horizontal(|ui| {
                ui.label(RichText::new("Input").size(12.0).strong().color(TEXT_PRIMARY));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(format_db(in_rms))
                            .size(11.0)
                            .monospace()
                            .color(TEXT_MUTED),
                    );
                });
            });
            draw_level_meter(ui, self.smooth_in_level);
            if draw_labeled_slider(
                ui,
                "Input Gain",
                egui::Slider::new(&mut self.input_gain, 0.0..=3.0)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .step_by(0.01),
            ) {
                self.controls.set_input_gain(self.input_gain);
            }

            ui.add_space(4.0);

            let out_rms = self.controls.output_rms();
            ui.horizontal(|ui| {
                ui.label(RichText::new("Output").size(12.0).strong().color(TEXT_PRIMARY));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(format_db(out_rms))
                            .size(11.0)
                            .monospace()
                            .color(TEXT_MUTED),
                    );
                });
            });
            draw_level_meter(ui, self.smooth_out_level);
            if draw_labeled_slider(
                ui,
                "Output Volume",
                egui::Slider::new(&mut self.output_volume, 0.0..=3.0)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .step_by(0.01),
            ) {
                self.controls.set_output_volume(self.output_volume);
            }
        });
    }
}

impl eframe::App for VoiceChangerApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let repaint_ms = if self.voice_params.engine_mode == EngineMode::NeuralAi {
            50
        } else {
            33
        };
        ctx.request_repaint_after(Duration::from_millis(repaint_ms));
        self.update_meters();

        let is_muted = self.controls.is_muted();
        let is_enabled = self.controls.is_enabled();
        let active_engine_label: String = if self.voice_params.engine_mode == EngineMode::NeuralAi
            && self.controls.neural_ready()
        {
            "Neural AI (OpenVoice V2)".to_string()
        } else if self.voice_params.engine_mode != EngineMode::PureDsp {
            if ModelStatus::detect(&self.models_dir).has_swift_f0() {
                "Hybrid AI (SwiftF0)".to_string()
            } else {
                self.engine_name.clone()
            }
        } else {
            "Pure DSP".to_string()
        };

        egui::TopBottomPanel::bottom("footer_panel")
            .frame(
                egui::Frame::none()
                    .fill(BG_WINDOW)
                    .inner_margin(Margin::symmetric(16.0, 8.0)),
            )
            .show_separator_line(false)
            .show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    let latency = self.controls.latency_ms();
                    let footer = format!(
                        "{} kHz  ·  Engine: {}  ·  DSP: {:.2} ms",
                        TARGET_SAMPLE_RATE / 1000,
                        active_engine_label,
                        latency
                    );
                    ui.label(RichText::new(footer).size(11.0).color(TEXT_DIM));
                });
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(BG_WINDOW).inner_margin(Margin::same(14.0)))
            .show(ctx, |ui| {
                // 1. Header
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("NextVC")
                            .size(18.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    draw_pill_badge(
                        ui,
                        &active_engine_label,
                        BG_WIDGET,
                        BORDER_SUBTLE,
                        TEXT_MUTED,
                    );

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let (label, color) = if is_muted {
                            ("MUTED", STATUS_RED)
                        } else if is_enabled {
                            ("LIVE", STATUS_GREEN)
                        } else {
                            ("BYPASS", STATUS_AMBER)
                        };
                        draw_status_pill(ui, label, color);
                    });
                });

                ui.add_space(8.0);

                // 2. Quick-Toggle Row
                ui.columns(2, |cols| {
                    let (mic_label, mic_bg, mic_border, mic_text) = if is_muted {
                        (
                            "Mic Muted",
                            Color32::from_rgba_unmultiplied(239, 68, 68, 36),
                            STATUS_RED,
                            Color32::from_rgb(252, 165, 165),
                        )
                    } else {
                        ("Mic On", BG_WIDGET, BORDER_SUBTLE, TEXT_PRIMARY)
                    };

                    let mic_btn = egui::Button::new(
                        RichText::new(mic_label).size(13.5).strong().color(mic_text),
                    )
                    .fill(mic_bg)
                    .stroke(Stroke::new(1.0_f32, mic_border))
                    .rounding(Rounding::same(8.0))
                    .min_size(Vec2::new(cols[0].available_width(), 34.0));
                    if cols[0].add(mic_btn).clicked() {
                        self.controls.set_muted(!is_muted);
                    }

                    let (eng_label, eng_bg, eng_border, eng_text) = if is_enabled {
                        (
                            "Engine: On",
                            Color32::from_rgba_unmultiplied(34, 197, 94, 30),
                            STATUS_GREEN,
                            Color32::from_rgb(134, 239, 172),
                        )
                    } else {
                        (
                            "Engine: Bypass",
                            Color32::from_rgba_unmultiplied(245, 158, 11, 30),
                            STATUS_AMBER,
                            Color32::from_rgb(253, 230, 138),
                        )
                    };

                    let eng_btn = egui::Button::new(
                        RichText::new(eng_label).size(13.5).strong().color(eng_text),
                    )
                    .fill(eng_bg)
                    .stroke(Stroke::new(1.0_f32, eng_border))
                    .rounding(Rounding::same(8.0))
                    .min_size(Vec2::new(cols[1].available_width(), 34.0));
                    if cols[1].add(eng_btn).clicked() {
                        self.controls.set_enabled(!is_enabled);
                    }
                });

                ui.add_space(8.0);

                // 3. 4-Tab Segmented Navigation Bar
                let tabs = [
                    (UiTab::Voice, "Voice"),
                    (UiTab::Formants, "Formants"),
                    (UiTab::Engine, "Engine"),
                    (UiTab::Audio, "Audio"),
                ];
                if let Some(next_tab) = draw_segmented_selector(ui, self.active_tab, &tabs) {
                    self.active_tab = next_tab;
                }

                let models_ok = ModelStatus::detect(&self.models_dir).has_all_models();
                let dl_busy = self.download_active.load(Ordering::Relaxed);
                if !models_ok || dl_busy {
                    ui.add_space(8.0);
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(245, 158, 11, 18))
                        .stroke(Stroke::new(1.0_f32, STATUS_AMBER))
                        .rounding(Rounding::same(8.0))
                        .inner_margin(Margin::symmetric(10.0, 8.0))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.vertical(|ui| {
                                    let title = if dl_busy {
                                        "Downloading AI models..."
                                    } else {
                                        "AI models not downloaded yet"
                                    };
                                    ui.label(RichText::new(title).size(12.0).strong().color(TEXT_PRIMARY));
                                    let sub = self
                                        .download_msg
                                        .lock()
                                        .ok()
                                        .and_then(|g| g.clone())
                                        .unwrap_or_else(|| {
                                            "Required for Neural AI & Hybrid AI (~126 MB)".to_string()
                                        });
                                    ui.label(RichText::new(sub).size(10.5).color(TEXT_MUTED));
                                });
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let btn_label = if dl_busy { "Downloading..." } else { "Download" };
                                    let btn = egui::Button::new(
                                        RichText::new(btn_label).size(12.0).strong().color(Color32::WHITE),
                                    )
                                    .fill(ACCENT_BLUE)
                                    .rounding(Rounding::same(6.0))
                                    .min_size(Vec2::new(88.0, 28.0));
                                    if ui.add_enabled(!dl_busy, btn).clicked() {
                                        self.start_model_download();
                                    }
                                });
                            });
                        });
                }

                ui.add_space(8.0);

                // 4. Active Tab Body
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| match self.active_tab {
                        UiTab::Voice => self.draw_voice_tab(ui),
                        UiTab::Formants => self.draw_formants_tab(ui),
                        UiTab::Engine => self.draw_engine_tab(ui),
                        UiTab::Audio => self.draw_audio_tab(ui),
                    });
            });
    }
}

fn draw_labeled_slider(ui: &mut egui::Ui, label: &str, slider: egui::Slider<'_>) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(128.0, 20.0),
            Layout::left_to_right(Align::Center),
            |ui| {
                ui.label(RichText::new(label).size(12.0).color(TEXT_MUTED));
            },
        );
        changed = ui.add(slider).changed();
    });
    changed
}

fn format_timbre(v: f64) -> String {
    if v.abs() < 0.02 {
        "Neutral".to_string()
    } else if v > 0.0 {
        format!("Bright +{:.0}%", v * 100.0)
    } else {
        format!("Warm {:.0}%", v * 100.0)
    }
}

fn draw_segmented_selector<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    current: T,
    options: &[(T, &str)],
) -> Option<T> {
    let mut selected = None;
    ui.columns(options.len(), |cols| {
        for (idx, (val, label)) in options.iter().enumerate() {
            let active = *val == current;
            let (bg, border, text_color) = if active {
                (
                    Color32::from_rgba_unmultiplied(59, 130, 246, 40),
                    ACCENT_BLUE,
                    Color32::WHITE,
                )
            } else {
                (BG_WIDGET, BORDER_SUBTLE, TEXT_MUTED)
            };
            let btn = egui::Button::new(RichText::new(*label).size(12.5).strong().color(text_color))
                .fill(bg)
                .stroke(Stroke::new(1.0_f32, border))
                .rounding(Rounding::same(7.0))
                .min_size(Vec2::new(cols[idx].available_width(), 28.0));
            if cols[idx].add(btn).clicked() && !active {
                selected = Some(*val);
            }
        }
    });
    selected
}

fn apply_studio_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    style.spacing.button_padding = Vec2::new(10.0, 5.0);
    style.spacing.slider_width = 225.0;

    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = BG_WINDOW;
    visuals.panel_fill = BG_WINDOW;
    visuals.extreme_bg_color = BG_TRACK;
    visuals.faint_bg_color = BG_CARD;
    visuals.selection.bg_fill = ACCENT_BLUE;
    visuals.selection.stroke = Stroke::new(1.0_f32, Color32::WHITE);

    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_MUTED);
    visuals.widgets.noninteractive.rounding = Rounding::same(8.0);

    visuals.widgets.inactive.bg_fill = BG_WIDGET;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.inactive.rounding = Rounding::same(8.0);

    visuals.widgets.hovered.bg_fill = BG_WIDGET_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, ACCENT_BLUE);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.hovered.rounding = Rounding::same(8.0);

    visuals.widgets.active.bg_fill = BG_WIDGET_ACTIVE;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, ACCENT_BLUE);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    visuals.widgets.active.rounding = Rounding::same(8.0);

    style.visuals = visuals;
    ctx.set_style(style);
}

fn draw_card(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::none()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .rounding(Rounding::same(10.0))
        .inner_margin(Margin::same(12.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add_contents(ui);
        });
}

fn draw_hairline(ui: &mut egui::Ui) {
    let width = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 1.0), Sense::hover());
    ui.painter().rect_filled(rect, Rounding::ZERO, BORDER_SUBTLE);
}

fn draw_dot(ui: &mut egui::Ui, color: Color32, radius: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(radius * 2.0 + 2.0), Sense::hover());
    ui.painter().circle_filled(rect.center(), radius, color);
}

fn draw_pill_badge(
    ui: &mut egui::Ui,
    text: &str,
    bg: Color32,
    border: Color32,
    text_color: Color32,
) {
    egui::Frame::none()
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, border))
        .rounding(Rounding::same(10.0))
        .inner_margin(Margin::symmetric(7.0, 2.0))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(10.5).strong().color(text_color));
        });
}

fn draw_status_pill(ui: &mut egui::Ui, text: &str, color: Color32) {
    let bg = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 26);
    egui::Frame::none()
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, color))
        .rounding(Rounding::same(12.0))
        .inner_margin(Margin::symmetric(9.0, 3.0))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                draw_dot(ui, color, 3.5);
                ui.label(RichText::new(text).size(11.0).strong().color(color));
            });
        });
}

fn draw_toggle_switch(ui: &mut egui::Ui, on: &mut bool) -> egui::Response {
    let desired_size = Vec2::new(38.0, 20.0);
    let (rect, mut response) = ui.allocate_exact_size(desired_size, Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }

    if ui.is_rect_visible(rect) {
        let how_on = ui.ctx().animate_bool(response.id, *on);
        let bg = if *on { ACCENT_BLUE } else { BG_WIDGET };
        let border = if response.hovered() || *on {
            ACCENT_BLUE
        } else {
            BORDER_SUBTLE
        };
        let rounding = Rounding::same(rect.height() * 0.5);
        ui.painter().rect_filled(rect, rounding, bg);
        ui.painter()
            .rect_stroke(rect, rounding, Stroke::new(1.0_f32, border));

        let radius = rect.height() * 0.5 - 3.0;
        let circle_x =
            egui::lerp((rect.left() + radius + 3.0)..=(rect.right() - radius - 3.0), how_on);
        let center = egui::pos2(circle_x, rect.center().y);
        ui.painter().circle_filled(center, radius, Color32::WHITE);
    }

    response
}

fn draw_level_meter(ui: &mut egui::Ui, level: f32) {
    let level = level.clamp(0.0, 1.0);
    let width = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 8.0), Sense::hover());
    let rounding = Rounding::same(4.0);

    ui.painter().rect_filled(rect, rounding, BG_TRACK);
    ui.painter()
        .rect_stroke(rect, rounding, Stroke::new(1.0_f32, BORDER_SUBTLE));

    if level > 0.005 {
        let fill_w = (rect.width() * level).max(6.0).min(rect.width());
        let fill_rect = egui::Rect::from_min_size(rect.min, Vec2::new(fill_w, rect.height()));
        let fill_color = if level < 0.65 {
            STATUS_GREEN
        } else if level < 0.85 {
            STATUS_AMBER
        } else {
            STATUS_RED
        };
        ui.painter().rect_filled(fill_rect, rounding, fill_color);
    }
}

fn rms_to_level(rms: f32) -> f32 {
    if rms <= 1e-5 {
        return 0.0;
    }
    let db = 20.0 * rms.log10();
    ((db + 60.0) / 60.0).clamp(0.0, 1.0)
}

fn smooth_ballistic(current: f32, target: f32) -> f32 {
    if target > current {
        current + (target - current) * 0.65
    } else {
        current * 0.82 + target * 0.18
    }
}

fn format_db(rms: f32) -> String {
    if rms <= 1e-5 {
        "-∞ dB".to_string()
    } else {
        let db = (20.0 * rms.log10()).max(-60.0);
        format!("{db:.1} dB")
    }
}
