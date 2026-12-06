use std::sync::atomic::Ordering;
use std::sync::Arc;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};

use nextvc_core::{NextVCError, Result};

use crate::backend::{AudioDeviceInfo, AudioDeviceKind, StreamHealthFlags, UnderrunSmoother};
use crate::pipeline::INTERNAL_SAMPLE_RATE;

/// Lists audio devices via `cpal` (ALSA fallback when PulseAudio/PipeWire-Pulse is unavailable).
pub fn list_cpal_devices() -> (Vec<AudioDeviceInfo>, Vec<AudioDeviceInfo>) {
    let host = cpal::default_host();
    let default_in_name = host
        .default_input_device()
        .and_then(|d| d.name().ok());
    let default_out_name = host
        .default_output_device()
        .and_then(|d| d.name().ok());

    let mut inputs = Vec::new();
    if let Ok(devs) = host.input_devices() {
        for dev in devs {
            if let Ok(name) = dev.name() {
                let (sr, ch) = dev
                    .default_input_config()
                    .map(|c| (c.sample_rate().0, c.channels()))
                    .unwrap_or((INTERNAL_SAMPLE_RATE, 1));
                let is_default = default_in_name.as_deref() == Some(name.as_str());
                inputs.push(AudioDeviceInfo {
                    description: name.clone(),
                    id: name,
                    kind: AudioDeviceKind::Input,
                    is_default,
                    sample_rate: sr,
                    channels: ch,
                });
            }
        }
    }

    let mut outputs = Vec::new();
    if let Ok(devs) = host.output_devices() {
        for dev in devs {
            if let Ok(name) = dev.name() {
                let (sr, ch) = dev
                    .default_output_config()
                    .map(|c| (c.sample_rate().0, c.channels()))
                    .unwrap_or((INTERNAL_SAMPLE_RATE, 2));
                let is_default = default_out_name.as_deref() == Some(name.as_str());
                outputs.push(AudioDeviceInfo {
                    description: name.clone(),
                    id: name,
                    kind: AudioDeviceKind::Output,
                    is_default,
                    sample_rate: sr,
                    channels: ch,
                });
            }
        }
    }

    (inputs, outputs)
}

/// Active `cpal` (ALSA) fallback streams adhering strictly to hard real-time callback rules:
/// zero heap allocations, zero mutex locks, zero syscalls/logging inside audio callbacks.
pub struct CpalAudioStreams {
    _capture_stream: Stream,
    _virtual_mic_stream: Option<Stream>,
    _monitor_stream: Option<Stream>,
    input_sample_rate: u32,
    output_sample_rate: u32,
}

// SAFETY: `cpal::Stream` handles are kept alive exclusively on the owning audio controller thread.
unsafe impl Send for CpalAudioStreams {}

impl CpalAudioStreams {
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        input_device: Option<&str>,
        virtual_mic_sink: Option<&str>,
        monitor_device: Option<&str>,
        monitor_enabled: bool,
        capture_prod: rtrb::Producer<f32>,
        virtual_mic_cons: rtrb::Consumer<f32>,
        monitor_cons: Option<rtrb::Consumer<f32>>,
        health: Arc<StreamHealthFlags>,
    ) -> Result<Self> {
        let host = cpal::default_host();

        // Select input device (avoiding any NextVC virtual node on default/None)
        let is_own_node = |name: &str| {
            let n = name.to_ascii_lowercase();
            n.contains("nextvcvirtual") || n.contains("nextvc virtual")
        };
        let in_dev = if let Some(target) = input_device.filter(|t| !is_own_node(t)) {
            host.input_devices()
                .ok()
                .and_then(|mut it| it.find(|d| d.name().ok().as_deref() == Some(target)))
                .or_else(|| host.default_input_device())
        } else {
            host.default_input_device()
                .filter(|d| d.name().map(|n| !is_own_node(&n)).unwrap_or(true))
                .or_else(|| {
                    host.input_devices()
                        .ok()
                        .and_then(|mut it| {
                            it.find(|d| d.name().map(|n| !is_own_node(&n)).unwrap_or(false))
                        })
                })
        }
        .ok_or_else(|| NextVCError::Audio("No ALSA/cpal input device available".into()))?;

        let in_supported = in_dev
            .default_input_config()
            .map_err(|e| NextVCError::Audio(format!("Failed to get input config: {e}")))?;
        let input_sample_rate = in_supported.sample_rate().0;
        let in_channels = in_supported.channels() as usize;
        let in_config: StreamConfig = in_supported.clone().into();

        let capture_stream = build_cpal_input_stream(
            &in_dev,
            &in_config,
            in_supported.sample_format(),
            in_channels.max(1),
            capture_prod,
            Arc::clone(&health),
        )?;
        capture_stream
            .play()
            .map_err(|e| NextVCError::Audio(format!("Failed to start cpal capture: {e}")))?;
        health.capture_alive.store(true, Ordering::Release);

        // Select output device for virtual mic sink (if present by name in ALSA)
        let mut output_sample_rate = INTERNAL_SAMPLE_RATE;
        let virtual_mic_stream = if let Some(target) = virtual_mic_sink {
            if let Some(out_dev) = host
                .output_devices()
                .ok()
                .and_then(|mut it| it.find(|d| d.name().ok().as_deref() == Some(target)))
            {
                if let Ok(sup) = out_dev.default_output_config() {
                    output_sample_rate = sup.sample_rate().0;
                    let ch = sup.channels() as usize;
                    let cfg: StreamConfig = sup.clone().into();
                    match build_cpal_output_stream(
                        &out_dev,
                        &cfg,
                        sup.sample_format(),
                        ch.max(1),
                        virtual_mic_cons,
                        Arc::clone(&health),
                        true,
                    ) {
                        Ok(st) if st.play().is_ok() => {
                            health.virtual_mic_alive.store(true, Ordering::Release);
                            Some(st)
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        // Optional monitoring output stream (never route monitor to NextVC virtual sink)
        let monitor_stream = if monitor_enabled {
            if let Some(cons) = monitor_cons {
                let mon_dev = if let Some(target) = monitor_device.filter(|t| !is_own_node(t)) {
                    host.output_devices()
                        .ok()
                        .and_then(|mut it| it.find(|d| d.name().ok().as_deref() == Some(target)))
                        .or_else(|| host.default_output_device())
                } else {
                    host.default_output_device()
                        .filter(|d| d.name().map(|n| !is_own_node(&n)).unwrap_or(true))
                        .or_else(|| {
                            host.output_devices()
                                .ok()
                                .and_then(|mut it| {
                                    it.find(|d| d.name().map(|n| !is_own_node(&n)).unwrap_or(false))
                                })
                        })
                };
                if let Some(dev) = mon_dev {
                    if let Ok(sup) = dev.default_output_config() {
                        if virtual_mic_stream.is_none() {
                            output_sample_rate = sup.sample_rate().0;
                        }
                        let ch = sup.channels() as usize;
                        let cfg: StreamConfig = sup.clone().into();
                        match build_cpal_output_stream(
                            &dev,
                            &cfg,
                            sup.sample_format(),
                            ch.max(1),
                            cons,
                            Arc::clone(&health),
                            false,
                        ) {
                            Ok(st) if st.play().is_ok() => {
                                health.monitor_alive.store(true, Ordering::Release);
                                Some(st)
                            }
                            _ => None,
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            _capture_stream: capture_stream,
            _virtual_mic_stream: virtual_mic_stream,
            _monitor_stream: monitor_stream,
            input_sample_rate,
            output_sample_rate,
        })
    }

    pub fn input_sample_rate(&self) -> u32 {
        self.input_sample_rate
    }

    pub fn output_sample_rate(&self) -> u32 {
        self.output_sample_rate
    }
}

fn build_cpal_input_stream(
    dev: &cpal::Device,
    config: &StreamConfig,
    format: SampleFormat,
    channels: usize,
    mut producer: rtrb::Producer<f32>,
    health: Arc<StreamHealthFlags>,
) -> Result<Stream> {
    let err_health = Arc::clone(&health);
    let err_fn = move |_err| {
        err_health.capture_alive.store(false, Ordering::Release);
    };

    let inv_ch = 1.0 / (channels as f32);
    let stream = match format {
        SampleFormat::F32 => dev.build_input_stream(
            config,
            move |data: &[f32], _| {
                let mut overrun = false;
                for frame in data.chunks_exact(channels) {
                    let mut sum = 0.0_f32;
                    for &s in frame {
                        sum += s;
                    }
                    if producer.push(sum * inv_ch).is_err() {
                        overrun = true;
                    }
                }
                if overrun {
                    health.capture_xruns.fetch_add(1, Ordering::Relaxed);
                }
            },
            err_fn,
            None,
        ),
        SampleFormat::I16 => dev.build_input_stream(
            config,
            move |data: &[i16], _| {
                let mut overrun = false;
                for frame in data.chunks_exact(channels) {
                    let mut sum = 0.0_f32;
                    for &s in frame {
                        sum += (s as f32) * (1.0 / 32768.0);
                    }
                    if producer.push(sum * inv_ch).is_err() {
                        overrun = true;
                    }
                }
                if overrun {
                    health.capture_xruns.fetch_add(1, Ordering::Relaxed);
                }
            },
            err_fn,
            None,
        ),
        SampleFormat::U16 => dev.build_input_stream(
            config,
            move |data: &[u16], _| {
                let mut overrun = false;
                for frame in data.chunks_exact(channels) {
                    let mut sum = 0.0_f32;
                    for &s in frame {
                        sum += ((s as f32) - 32768.0) * (1.0 / 32768.0);
                    }
                    if producer.push(sum * inv_ch).is_err() {
                        overrun = true;
                    }
                }
                if overrun {
                    health.capture_xruns.fetch_add(1, Ordering::Relaxed);
                }
            },
            err_fn,
            None,
        ),
        other => {
            return Err(NextVCError::Audio(format!(
                "Unsupported cpal input sample format: {other:?}"
            )));
        }
    };

    stream.map_err(|e| NextVCError::Audio(format!("Failed to build cpal input stream: {e}")))
}

fn build_cpal_output_stream(
    dev: &cpal::Device,
    config: &StreamConfig,
    format: SampleFormat,
    channels: usize,
    mut consumer: rtrb::Consumer<f32>,
    health: Arc<StreamHealthFlags>,
    is_virtual_mic: bool,
) -> Result<Stream> {
    let err_health = Arc::clone(&health);
    let err_fn = move |_err| {
        if is_virtual_mic {
            err_health.virtual_mic_alive.store(false, Ordering::Release);
        } else {
            err_health.monitor_alive.store(false, Ordering::Release);
        }
    };

    let mut smoother = UnderrunSmoother::new();
    let stream = match format {
        SampleFormat::F32 => dev.build_output_stream(
            config,
            move |data: &mut [f32], _| {
                let mut had_underrun = false;
                for frame in data.chunks_exact_mut(channels) {
                    let (s, started) = smoother.next_sample(&mut consumer);
                    if started {
                        had_underrun = true;
                    }
                    for out in frame.iter_mut() {
                        *out = s;
                    }
                }
                if had_underrun {
                    let c = if is_virtual_mic {
                        &health.virtual_mic_xruns
                    } else {
                        &health.monitor_xruns
                    };
                    c.fetch_add(1, Ordering::Relaxed);
                }
            },
            err_fn,
            None,
        ),
        SampleFormat::I16 => dev.build_output_stream(
            config,
            move |data: &mut [i16], _| {
                let mut had_underrun = false;
                for frame in data.chunks_exact_mut(channels) {
                    let (s, started) = smoother.next_sample(&mut consumer);
                    if started {
                        had_underrun = true;
                    }
                    let q = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
                    for out in frame.iter_mut() {
                        *out = q;
                    }
                }
                if had_underrun {
                    let c = if is_virtual_mic {
                        &health.virtual_mic_xruns
                    } else {
                        &health.monitor_xruns
                    };
                    c.fetch_add(1, Ordering::Relaxed);
                }
            },
            err_fn,
            None,
        ),
        SampleFormat::U16 => dev.build_output_stream(
            config,
            move |data: &mut [u16], _| {
                let mut had_underrun = false;
                for frame in data.chunks_exact_mut(channels) {
                    let (s, started) = smoother.next_sample(&mut consumer);
                    if started {
                        had_underrun = true;
                    }
                    let q = ((s.clamp(-1.0, 1.0) * 0.5 + 0.5) * 65535.0) as u16;
                    for out in frame.iter_mut() {
                        *out = q;
                    }
                }
                if had_underrun {
                    let c = if is_virtual_mic {
                        &health.virtual_mic_xruns
                    } else {
                        &health.monitor_xruns
                    };
                    c.fetch_add(1, Ordering::Relaxed);
                }
            },
            err_fn,
            None,
        ),
        other => {
            return Err(NextVCError::Audio(format!(
                "Unsupported cpal output sample format: {other:?}"
            )));
        }
    };

    stream.map_err(|e| NextVCError::Audio(format!("Failed to build cpal output stream: {e}")))
}
