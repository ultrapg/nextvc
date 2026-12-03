use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, SampleFormat, Stream, SupportedStreamConfig};
use rtrb::{Consumer, Producer};

pub const TARGET_SAMPLE_RATE: u32 = 48000;
pub const OUTPUT_PREBUFFER_SAMPLES: usize = 1024;

/// Push a small silence jitter cushion into the output ring buffer before stream start.
pub fn prime_output_buffer(producer: &mut Producer<f32>) {
    for _ in 0..OUTPUT_PREBUFFER_SAMPLES {
        if producer.push(0.0).is_err() {
            break;
        }
    }
}

/// Thread-safe metrics and controls shared between audio threads, worker thread, and UI.
#[derive(Debug)]
pub struct AudioControls {
    pub enabled: AtomicBool,
    pub muted: AtomicBool,
    pub input_gain_bits: AtomicU32,
    pub output_volume_bits: AtomicU32,
    pub input_rms_bits: AtomicU32,
    pub output_rms_bits: AtomicU32,
    pub latency_ms_bits: AtomicU32,
    pub detected_f0_bits: AtomicU32,
    pub target_f0_bits: AtomicU32,
    pub speaker_base_f0_bits: AtomicU32,
    pub h1_h2_db_bits: AtomicU32,
    pub noise_gate_db_bits: AtomicU32,
    pub f1_bits: AtomicU32,
    pub f2_bits: AtomicU32,
    pub f3_bits: AtomicU32,
    pub vad_prob_bits: AtomicU32,
    pub neural_infer_ms_bits: AtomicU32,
    pub neural_rtf_bits: AtomicU32,
    pub neural_ready: AtomicBool,
    pub source_calibrated: AtomicBool,
}

impl Default for AudioControls {
    fn default() -> Self {
        Self {
            enabled: AtomicBool::new(true),
            muted: AtomicBool::new(false),
            input_gain_bits: AtomicU32::new(1.0f32.to_bits()),
            output_volume_bits: AtomicU32::new(1.0f32.to_bits()),
            input_rms_bits: AtomicU32::new(0.0f32.to_bits()),
            output_rms_bits: AtomicU32::new(0.0f32.to_bits()),
            latency_ms_bits: AtomicU32::new(0.0f32.to_bits()),
            detected_f0_bits: AtomicU32::new(0.0f32.to_bits()),
            target_f0_bits: AtomicU32::new(0.0f32.to_bits()),
            speaker_base_f0_bits: AtomicU32::new(0.0f32.to_bits()),
            h1_h2_db_bits: AtomicU32::new(0.0f32.to_bits()),
            noise_gate_db_bits: AtomicU32::new((-58.0f32).to_bits()),
            f1_bits: AtomicU32::new(0.0f32.to_bits()),
            f2_bits: AtomicU32::new(0.0f32.to_bits()),
            f3_bits: AtomicU32::new(0.0f32.to_bits()),
            vad_prob_bits: AtomicU32::new(0.0f32.to_bits()),
            neural_infer_ms_bits: AtomicU32::new(0.0f32.to_bits()),
            neural_rtf_bits: AtomicU32::new(0.0f32.to_bits()),
            neural_ready: AtomicBool::new(false),
            source_calibrated: AtomicBool::new(false),
        }
    }
}

impl AudioControls {
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    pub fn set_enabled(&self, val: bool) {
        self.enabled.store(val, Ordering::Relaxed);
    }

    pub fn is_muted(&self) -> bool {
        self.muted.load(Ordering::Relaxed)
    }

    pub fn set_muted(&self, val: bool) {
        self.muted.store(val, Ordering::Relaxed);
    }

    pub fn input_gain(&self) -> f32 {
        f32::from_bits(self.input_gain_bits.load(Ordering::Relaxed))
    }

    pub fn set_input_gain(&self, val: f32) {
        self.input_gain_bits.store(val.to_bits(), Ordering::Relaxed);
    }

    pub fn output_volume(&self) -> f32 {
        f32::from_bits(self.output_volume_bits.load(Ordering::Relaxed))
    }

    pub fn set_output_volume(&self, val: f32) {
        self.output_volume_bits.store(val.to_bits(), Ordering::Relaxed);
    }

    pub fn input_rms(&self) -> f32 {
        f32::from_bits(self.input_rms_bits.load(Ordering::Relaxed))
    }

    pub fn set_input_rms(&self, val: f32) {
        self.input_rms_bits.store(val.to_bits(), Ordering::Relaxed);
    }

    pub fn output_rms(&self) -> f32 {
        f32::from_bits(self.output_rms_bits.load(Ordering::Relaxed))
    }

    pub fn set_output_rms(&self, val: f32) {
        self.output_rms_bits.store(val.to_bits(), Ordering::Relaxed);
    }

    pub fn latency_ms(&self) -> f32 {
        f32::from_bits(self.latency_ms_bits.load(Ordering::Relaxed))
    }

    pub fn set_latency_ms(&self, val: f32) {
        self.latency_ms_bits.store(val.to_bits(), Ordering::Relaxed);
    }

    pub fn detected_f0(&self) -> f32 {
        f32::from_bits(self.detected_f0_bits.load(Ordering::Relaxed))
    }

    pub fn set_detected_f0(&self, val: f32) {
        self.detected_f0_bits.store(val.to_bits(), Ordering::Relaxed);
    }

    pub fn target_f0(&self) -> f32 {
        f32::from_bits(self.target_f0_bits.load(Ordering::Relaxed))
    }

    pub fn set_target_f0(&self, val: f32) {
        self.target_f0_bits.store(val.to_bits(), Ordering::Relaxed);
    }

    pub fn speaker_base_f0(&self) -> f32 {
        f32::from_bits(self.speaker_base_f0_bits.load(Ordering::Relaxed))
    }

    pub fn set_speaker_base_f0(&self, val: f32) {
        self.speaker_base_f0_bits
            .store(val.to_bits(), Ordering::Relaxed);
    }

    pub fn h1_h2_db(&self) -> f32 {
        f32::from_bits(self.h1_h2_db_bits.load(Ordering::Relaxed))
    }

    pub fn set_h1_h2_db(&self, val: f32) {
        self.h1_h2_db_bits.store(val.to_bits(), Ordering::Relaxed);
    }

    pub fn noise_gate_db(&self) -> f32 {
        f32::from_bits(self.noise_gate_db_bits.load(Ordering::Relaxed))
    }

    pub fn set_noise_gate_db(&self, val: f32) {
        self.noise_gate_db_bits
            .store(val.to_bits(), Ordering::Relaxed);
    }

    pub fn formants_hz(&self) -> (f32, f32, f32) {
        (
            f32::from_bits(self.f1_bits.load(Ordering::Relaxed)),
            f32::from_bits(self.f2_bits.load(Ordering::Relaxed)),
            f32::from_bits(self.f3_bits.load(Ordering::Relaxed)),
        )
    }

    pub fn set_formants_hz(&self, f1: f32, f2: f32, f3: f32) {
        self.f1_bits.store(f1.to_bits(), Ordering::Relaxed);
        self.f2_bits.store(f2.to_bits(), Ordering::Relaxed);
        self.f3_bits.store(f3.to_bits(), Ordering::Relaxed);
    }

    pub fn vad_prob(&self) -> f32 {
        f32::from_bits(self.vad_prob_bits.load(Ordering::Relaxed))
    }

    pub fn set_vad_prob(&self, val: f32) {
        self.vad_prob_bits.store(val.to_bits(), Ordering::Relaxed);
    }

    pub fn neural_infer_ms(&self) -> f32 {
        f32::from_bits(self.neural_infer_ms_bits.load(Ordering::Relaxed))
    }

    pub fn set_neural_infer_ms(&self, val: f32) {
        self.neural_infer_ms_bits
            .store(val.to_bits(), Ordering::Relaxed);
    }

    pub fn neural_rtf(&self) -> f32 {
        f32::from_bits(self.neural_rtf_bits.load(Ordering::Relaxed))
    }

    pub fn set_neural_rtf(&self, val: f32) {
        self.neural_rtf_bits.store(val.to_bits(), Ordering::Relaxed);
    }

    pub fn neural_ready(&self) -> bool {
        self.neural_ready.load(Ordering::Relaxed)
    }

    pub fn set_neural_ready(&self, val: bool) {
        self.neural_ready.store(val, Ordering::Relaxed);
    }

    pub fn source_calibrated(&self) -> bool {
        self.source_calibrated.load(Ordering::Relaxed)
    }

    pub fn set_source_calibrated(&self, val: bool) {
        self.source_calibrated.store(val, Ordering::Relaxed);
    }
}

pub struct AudioSystem {
    pub input_stream: Stream,
    pub output_stream: Stream,
    pub input_device_name: String,
    pub output_device_name: String,
}

impl AudioSystem {
    pub fn list_input_devices() -> Vec<String> {
        let host = cpal::default_host();
        let Ok(devices) = host.input_devices() else {
            return Vec::new();
        };
        devices
            .filter_map(|d| d.name().ok())
            .collect()
    }

    pub fn list_output_devices() -> Vec<String> {
        let host = cpal::default_host();
        let Ok(devices) = host.output_devices() else {
            return Vec::new();
        };
        devices
            .filter_map(|d| d.name().ok())
            .collect()
    }

    pub fn init(
        input_producer: Producer<f32>,
        mut output_consumer: Consumer<f32>,
        controls: Arc<AudioControls>,
        custom_input_device: Option<&str>,
        custom_output_device: Option<&str>,
    ) -> Result<Self> {
        let host = cpal::default_host();

        // 1. Select input device (default mic or matching name), avoiding virtual-mic feedback loop
        let input_device = if let Some(dev_name) = custom_input_device {
            host.input_devices()?
                .find(|d| d.name().map(|n| n.contains(dev_name)).unwrap_or(false))
                .context(format!("Could not find input microphone matching '{}'", dev_name))?
        } else {
            let def = host
                .default_input_device()
                .context("No default audio input device (microphone) found")?;
            let def_name = def.name().unwrap_or_default();
            if def_name.contains("NextVCMic") || def_name.contains("NextVCSink") {
                host.input_devices()?
                    .find(|d| {
                        d.name()
                            .map(|n| !n.contains("NextVC"))
                            .unwrap_or(false)
                    })
                    .unwrap_or(def)
            } else {
                def
            }
        };

        let in_dev_name = input_device.name().unwrap_or_else(|_| "Default Microphone".into());
        println!("Selected Input Device (Microphone): {}", in_dev_name);

        // 2. Select output device (default speaker/headphones or matching name)
        let output_device = if let Some(dev_name) = custom_output_device {
            host.output_devices()?
                .find(|d| d.name().map(|n| n.contains(dev_name)).unwrap_or(false))
                .context(format!("Could not find output device matching '{}'", dev_name))?
        } else {
            host.default_output_device()
                .context("No default audio output device (speaker) found")?
        };

        let out_dev_name = output_device.name().unwrap_or_else(|_| "Default Speaker".into());
        println!("Selected Output Device (Speaker): {}", out_dev_name);

        // 3. Configure Input Stream
        let input_config = Self::get_stream_config(&input_device, true)?;
        let in_channels = input_config.channels();
        let in_rate = input_config.sample_rate().0;
        let mut in_producer = input_producer;
        let in_controls = Arc::clone(&controls);

        let mut in_resample_pos = 0.0f64;
        let in_step = in_rate as f64 / TARGET_SAMPLE_RATE as f64;
        let mut prev_mono_sample = 0.0f32;
        let mut gate_env = 0.0f32;
        let mut gate_gain = 1.0f32;
        let mut gate_open = true;
        let mut gate_hold_left: usize = 0;
        let hold_samples = ((in_rate as f32) * 0.18) as usize;
        let attack_alpha = 1.0 - (-1.0 / (0.0015 * in_rate as f32)).exp();
        let release_alpha = 1.0 - (-1.0 / (0.090 * in_rate as f32)).exp();
        let mut smooth_gain = controls.input_gain();

        let input_stream = input_device.build_input_stream(
            &input_config.into(),
            move |data: &[f32], _: &cpal::InputCallbackInfo| {
                let muted = in_controls.is_muted();
                let gain = in_controls.input_gain();
                let gate_db = in_controls.noise_gate_db();
                let gate_active = gate_db > -79.0;
                let gate_thresh = if gate_active {
                    10.0_f32.powf(gate_db / 20.0)
                } else {
                    0.0
                };
                let close_thresh = gate_thresh * 0.45;
                let mut sum_sq = 0.0f32;
                let mut sample_count = 0;

                let num_frames = data.len() / in_channels as usize;
                for frame_idx in 0..num_frames {
                    smooth_gain += (gain - smooth_gain) * 0.002;
                    let mut frame_mono = if muted {
                        0.0
                    } else {
                        let mut sum = 0.0f32;
                        for ch in 0..in_channels as usize {
                            sum += data[frame_idx * in_channels as usize + ch];
                        }
                        (sum / in_channels as f32) * smooth_gain
                    };

                    if !muted && gate_active {
                        let abs_s = frame_mono.abs();
                        if abs_s > gate_env {
                            gate_env += (abs_s - gate_env) * 0.015;
                        } else {
                            gate_env += (abs_s - gate_env) * 0.0004;
                        }
                        if gate_env >= gate_thresh {
                            gate_open = true;
                            gate_hold_left = hold_samples;
                        } else if gate_open {
                            if gate_env >= close_thresh {
                                gate_hold_left = hold_samples;
                            } else if gate_hold_left > 0 {
                                gate_hold_left -= 1;
                            } else {
                                gate_open = false;
                            }
                        }
                        let target_g = if gate_open { 1.0 } else { 0.0 };
                        let alpha = if target_g > gate_gain {
                            attack_alpha
                        } else {
                            release_alpha
                        };
                        gate_gain += (target_g - gate_gain) * alpha;
                        frame_mono *= gate_gain;
                    } else {
                        gate_open = true;
                        gate_hold_left = hold_samples;
                        gate_gain = 1.0;
                    }

                    sum_sq += frame_mono * frame_mono;
                    sample_count += 1;

                    if in_rate == TARGET_SAMPLE_RATE {
                        let _ = in_producer.push(frame_mono);
                    } else {
                        while in_resample_pos < 1.0 {
                            let interpolated = prev_mono_sample + (frame_mono - prev_mono_sample) * (in_resample_pos as f32);
                            let _ = in_producer.push(interpolated);
                            in_resample_pos += in_step;
                        }
                        in_resample_pos -= 1.0;
                        prev_mono_sample = frame_mono;
                    }
                }

                if muted {
                    in_controls.set_input_rms(0.0);
                } else if sample_count > 0 {
                    let rms = (sum_sq / sample_count as f32).sqrt();
                    in_controls.set_input_rms(rms);
                }
            },
            |err| eprintln!("Input audio stream error: {}", err),
            None,
        ).context("Failed to build input audio stream")?;

        // 4. Configure Output Stream (directly to speaker/headphones or virtual sink)
        let output_config = Self::get_stream_config(&output_device, false)?;
        let out_channels = output_config.channels();
        let out_rate = output_config.sample_rate().0;
        let out_controls = Arc::clone(&controls);

        let mut out_resample_pos = 0.0f64;
        let out_step = TARGET_SAMPLE_RATE as f64 / out_rate as f64;
        let mut curr_out_sample = 0.0f32;
        let mut next_out_sample = 0.0f32;
        let mut smooth_volume = controls.output_volume();
        let mut last_raw_sample = 0.0f32;

        let output_stream = output_device.build_output_stream(
            &output_config.into(),
            move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                let volume = out_controls.output_volume();
                let mut sum_sq = 0.0f32;
                let mut sample_count = 0;

                let mut pop_or_decay = || -> f32 {
                    match output_consumer.pop() {
                        Ok(s) => {
                            last_raw_sample = s;
                            s
                        }
                        Err(_) => {
                            last_raw_sample *= 0.96;
                            last_raw_sample
                        }
                    }
                };

                let num_frames = data.len() / out_channels as usize;
                for frame_idx in 0..num_frames {
                    smooth_volume += (volume - smooth_volume) * 0.002;
                    let mut target_sample = if out_rate == TARGET_SAMPLE_RATE {
                        pop_or_decay() * smooth_volume
                    } else {
                        while out_resample_pos >= 1.0 {
                            curr_out_sample = next_out_sample;
                            next_out_sample = pop_or_decay() * smooth_volume;
                            out_resample_pos -= 1.0;
                        }
                        let s = curr_out_sample + (next_out_sample - curr_out_sample) * (out_resample_pos as f32);
                        out_resample_pos += out_step;
                        s
                    };

                    // Hard clamp at +/- 1.0 to preserve unity gain without attenuating normal signals
                    target_sample = target_sample.clamp(-1.0, 1.0);

                    sum_sq += target_sample * target_sample;
                    sample_count += 1;

                    for ch in 0..out_channels as usize {
                        data[frame_idx * out_channels as usize + ch] = target_sample;
                    }
                }

                if sample_count > 0 {
                    let rms = (sum_sq / sample_count as f32).sqrt();
                    out_controls.set_output_rms(rms);
                }
            },
            |err| eprintln!("Output audio stream error: {}", err),
            None,
        ).context("Failed to build output audio stream")?;

        input_stream.play().context("Failed to start input stream")?;
        output_stream.play().context("Failed to start output stream")?;

        println!("Direct audio pipeline running: Mic -> Engine -> Output");

        Ok(Self {
            input_stream,
            output_stream,
            input_device_name: in_dev_name,
            output_device_name: out_dev_name,
        })
    }

    fn get_stream_config(device: &Device, is_input: bool) -> Result<SupportedStreamConfig> {
        if is_input {
            if let Ok(configs) = device.supported_input_configs() {
                for config in configs {
                    if config.sample_format() == SampleFormat::F32
                        && config.min_sample_rate().0 <= TARGET_SAMPLE_RATE
                        && config.max_sample_rate().0 >= TARGET_SAMPLE_RATE
                    {
                        return Ok(config.with_sample_rate(cpal::SampleRate(TARGET_SAMPLE_RATE)));
                    }
                }
            }
            Ok(device.default_input_config()?)
        } else {
            if let Ok(configs) = device.supported_output_configs() {
                for config in configs {
                    if config.sample_format() == SampleFormat::F32
                        && config.min_sample_rate().0 <= TARGET_SAMPLE_RATE
                        && config.max_sample_rate().0 >= TARGET_SAMPLE_RATE
                    {
                        return Ok(config.with_sample_rate(cpal::SampleRate(TARGET_SAMPLE_RATE)));
                    }
                }
            }
            Ok(device.default_output_config()?)
        }
    }
}
