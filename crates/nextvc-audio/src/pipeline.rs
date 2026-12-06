use std::time::Instant;

use nextvc_core::{
    AudioConfig, ConversionParams, NextVCError, PerformancePreset, Result,
    StreamingVoiceConverter,
};

use crate::dsp::{
    sanitize_sample, CrossfadeController, GainSmoother, HighPassFilter, LevelMeterProcessor,
    LevelSnapshot, MixMode, ModelSwitchPhase, NoiseGate, NoiseSuppressor, PostVocoderPolish,
    ResamplerQuality, SoftKneeLimiter, StreamingResampler, VocalAutoLeveler, VocalPolishProfile,
};

/// Internal canonical processing sample rate (48 kHz, matching PipeWire and RNNoise).
pub const INTERNAL_SAMPLE_RATE: u32 = 48_000;

/// Internal processing block size in samples at 48 kHz (480 samples = 10 ms).
pub const INTERNAL_BLOCK_SAMPLES: usize = 480;

/// Telemetry computed by one block of `AudioPipeline::process_block`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BlockMetrics {
    pub input_levels: LevelSnapshot,
    pub output_levels: LevelSnapshot,
    pub gate_open: bool,
    pub inference_ms: f32,
    pub hop_budget_ms: f32,
    pub algorithmic_latency_ms: f32,
    pub hops_executed: usize,
}

/// Complete real-time DSP + resampling + voice conversion pipeline.
///
/// Decoupled from OS audio I/O so the exact same code runs both inside the live
/// real-time audio processing thread and deterministically inside `process_buffer_for_qa`.
/// All hot-path scratch buffers are pre-allocated at construction or model attach.
pub struct AudioPipeline {
    input_sample_rate: u32,
    output_sample_rate: u32,
    config: AudioConfig,
    conv_params: ConversionParams,

    // Sample-rate converters (device <-> 48 kHz internal bus)
    in_to_internal: StreamingResampler,
    internal_to_out: StreamingResampler,

    // 48 kHz DSP stages
    input_gain: GainSmoother,
    high_pass: HighPassFilter,
    input_meter: LevelMeterProcessor,
    noise_suppressor: NoiseSuppressor,
    noise_gate: NoiseGate,
    auto_leveler: VocalAutoLeveler,
    auto_leveler_enabled: bool,
    post_polish: PostVocoderPolish,
    crossfade: CrossfadeController,
    output_gain: GainSmoother,
    limiter: SoftKneeLimiter,
    output_meter: LevelMeterProcessor,

    // Model conversion path (48 kHz -> model_in_sr -> hop -> model_out_sr -> 48 kHz)
    converter: Option<Box<dyn StreamingVoiceConverter>>,
    internal_to_model: Option<StreamingResampler>,
    model_to_internal: Option<StreamingResampler>,
    model_in_hop: usize,
    model_out_hop: usize,
    model_in_sr: u32,
    model_out_sr: u32,

    // Pre-allocated scratch buffers (zero allocations in process_block!)
    internal_in_fifo: Vec<f32>,
    internal_in_len: usize,
    work_bypass: Vec<f32>,
    work_leveler: Vec<f32>,
    work_conv: Vec<f32>,
    work_mixed: Vec<f32>,
    model_in_scratch: Vec<f32>,
    model_in_fifo: Vec<f32>,
    model_in_fifo_len: usize,
    model_hop_out: Vec<f32>,
    model_out_48k_scratch: Vec<f32>,
    conv_out_fifo: Vec<f32>,
    conv_out_fifo_len: usize,
    /// Small initial cushion (in 48 kHz samples) absorbing sinc framing & wireless burst jitter.
    conv_cushion_samples: usize,
    conv_primed: bool,
    /// Smooth underrun state preventing harsh 480-sample hard-zero holes if conv_out_fifo ever dips.
    last_conv_sample: f32,
    conv_in_underrun: bool,

    // Exponentially smoothed inference timing
    smoothed_inference_ms: f32,
    hop_budget_ms: f32,
}

impl AudioPipeline {
    /// Creates a new `AudioPipeline` configured for given device sample rates and `AudioConfig`.
    pub fn new(
        input_sample_rate: u32,
        output_sample_rate: u32,
        config: AudioConfig,
        conv_params: ConversionParams,
    ) -> Result<Self> {
        let quality = preset_resampler_quality(config.buffer_preset);
        // Keep ~2.5 ms framing across arbitrary input/output rates (40 @ 16k, 120 @ 48k)
        let in_chunk = ((input_sample_rate as usize) / 400).clamp(32, 120);
        let in_to_internal =
            StreamingResampler::new(input_sample_rate, INTERNAL_SAMPLE_RATE, in_chunk, quality)?;
        let internal_to_out =
            StreamingResampler::new(INTERNAL_SAMPLE_RATE, output_sample_rate, 120, quality)?;

        let initial_mode = if config.conversion_enabled {
            MixMode::Converted
        } else {
            MixMode::Bypass
        };

        let mut pipe = Self {
            input_sample_rate,
            output_sample_rate,
            input_gain: GainSmoother::new(INTERNAL_SAMPLE_RATE, 10.0, config.input_gain_db),
            high_pass: HighPassFilter::new(INTERNAL_SAMPLE_RATE, HighPassFilter::DEFAULT_CUTOFF_HZ),
            input_meter: LevelMeterProcessor::new(INTERNAL_SAMPLE_RATE),
            noise_suppressor: NoiseSuppressor::new(config.noise_suppression),
            noise_gate: NoiseGate::new(
                INTERNAL_SAMPLE_RATE,
                config.noise_gate_enabled,
                config.noise_gate_threshold_db,
            ),
            auto_leveler: VocalAutoLeveler::new(INTERNAL_SAMPLE_RATE),
            auto_leveler_enabled: true,
            post_polish: PostVocoderPolish::new(INTERNAL_SAMPLE_RATE),
            crossfade: CrossfadeController::new(INTERNAL_SAMPLE_RATE, initial_mode),
            output_gain: GainSmoother::new(INTERNAL_SAMPLE_RATE, 10.0, config.output_gain_db),
            limiter: SoftKneeLimiter::new(INTERNAL_SAMPLE_RATE, config.limiter_enabled),
            output_meter: LevelMeterProcessor::new(INTERNAL_SAMPLE_RATE),
            config,
            conv_params,
            in_to_internal,
            internal_to_out,
            converter: None,
            internal_to_model: None,
            model_to_internal: None,
            model_in_hop: 160,
            model_out_hop: 240,
            model_in_sr: 16_000,
            model_out_sr: 24_000,
            internal_in_fifo: Vec::with_capacity(INTERNAL_BLOCK_SAMPLES * 16),
            internal_in_len: 0,
            work_bypass: vec![0.0; INTERNAL_BLOCK_SAMPLES],
            work_leveler: vec![0.0; INTERNAL_BLOCK_SAMPLES],
            work_conv: {
                let mut v = Vec::with_capacity(8192);
                v.resize(INTERNAL_BLOCK_SAMPLES, 0.0);
                v
            },
            work_mixed: vec![0.0; INTERNAL_BLOCK_SAMPLES],
            model_in_scratch: Vec::with_capacity(INTERNAL_BLOCK_SAMPLES * 4),
            model_in_fifo: vec![0.0; 16_384],
            model_in_fifo_len: 0,
            model_hop_out: vec![0.0; 4096],
            model_out_48k_scratch: Vec::with_capacity(16_384),
            conv_out_fifo: vec![0.0; 32_768],
            conv_out_fifo_len: 0,
            conv_cushion_samples: INTERNAL_BLOCK_SAMPLES, // 1 full hop (10 ms @ 48 kHz) prevents fractional 44.1k slips
            conv_primed: false,
            last_conv_sample: 0.0,
            conv_in_underrun: false,
            smoothed_inference_ms: 0.0,
            hop_budget_ms: 10.0,
        };
        pipe.internal_in_fifo.resize(INTERNAL_BLOCK_SAMPLES * 16, 0.0);
        Ok(pipe)
    }

    /// Installs (or replaces) the active voice converter and builds matching pre/post resamplers.
    ///
    /// Called during initialization or on the processing thread after a background load completes.
    pub fn install_converter(
        &mut self,
        mut converter: Box<dyn StreamingVoiceConverter>,
    ) -> Result<()> {
        let in_sr = converter.input_sample_rate();
        let out_sr = converter.output_sample_rate();
        let in_hop = converter.input_hop_samples();
        let out_hop = converter.output_hop_samples();

        if in_sr == 0 || out_sr == 0 || in_hop == 0 || out_hop == 0 {
            return Err(NextVCError::InvalidModel(format!(
                "Invalid converter rates/hops: in={in_sr}Hz/{in_hop}, out={out_sr}Hz/{out_hop}"
            )));
        }

        converter.reset();

        let quality = preset_resampler_quality(self.config.buffer_preset);
        // Choose small chunk sizes that divide 480 (10ms @ 48k) and 240 (10ms @ 24k) cleanly.
        let pre_chunk = 96; // 2.0 ms @ 48 kHz (5 * 96 = 480)
        let post_chunk = if out_hop % 80 == 0 {
            80
        } else {
            (out_hop / 2).clamp(48, 240)
        };

        let needs_new_pre = self
            .internal_to_model
            .as_ref()
            .map(|r| r.out_rate() != in_sr)
            .unwrap_or(true);
        if needs_new_pre {
            self.internal_to_model = Some(StreamingResampler::new(
                INTERNAL_SAMPLE_RATE,
                in_sr,
                pre_chunk,
                quality,
            )?);
        } else if let Some(r) = &mut self.internal_to_model {
            r.reset();
        }

        let needs_new_post = self
            .model_to_internal
            .as_ref()
            .map(|r| r.in_rate() != out_sr)
            .unwrap_or(true);
        if needs_new_post {
            self.model_to_internal = Some(StreamingResampler::new(
                out_sr,
                INTERNAL_SAMPLE_RATE,
                post_chunk,
                quality,
            )?);
        } else if let Some(r) = &mut self.model_to_internal {
            r.reset();
        }

        self.model_in_sr = in_sr;
        self.model_out_sr = out_sr;
        self.model_in_hop = in_hop;
        self.model_out_hop = out_hop;
        self.hop_budget_ms = (in_hop as f32 / in_sr as f32) * 1000.0;

        if self.model_hop_out.len() < out_hop {
            self.model_hop_out.resize(out_hop, 0.0);
        }
        if self.model_in_fifo.len() < in_hop * 8 {
            self.model_in_fifo.resize(in_hop * 8, 0.0);
        }
        let hop_48k = ((out_hop as f64 * INTERNAL_SAMPLE_RATE as f64) / out_sr as f64).ceil() as usize;
        let required_conv_fifo = (hop_48k * 8).max(32_768);
        if self.conv_out_fifo.len() < required_conv_fifo {
            self.conv_out_fifo.resize(required_conv_fifo, 0.0);
        }
        let required_work_conv = (hop_48k * 2 + 512).max(8192);
        if self.work_conv.capacity() < required_work_conv {
            self.work_conv.reserve(required_work_conv - self.work_conv.len());
        }

        self.model_in_fifo_len = 0;
        self.conv_out_fifo_len = 0;
        self.conv_cushion_samples = INTERNAL_BLOCK_SAMPLES; // 1 full hop (10 ms @ 48 kHz) prevents fractional 44.1k slips
        self.conv_primed = false;
        self.last_conv_sample = 0.0;
        self.conv_in_underrun = false;
        self.post_polish.reset();
        self.smoothed_inference_ms = 0.0;
        self.converter = Some(converter);
        Ok(())
    }

    /// Takes ownership of the currently loaded converter (to drop it on a background thread
    /// before loading a replacement model so two models never coexist in RAM).
    pub fn take_converter(&mut self) -> Option<Box<dyn StreamingVoiceConverter>> {
        self.model_in_fifo_len = 0;
        self.conv_out_fifo_len = 0;
        self.conv_primed = false;
        self.last_conv_sample = 0.0;
        self.conv_in_underrun = false;
        self.post_polish.reset();
        if let Some(r) = &mut self.internal_to_model {
            r.reset();
        }
        if let Some(r) = &mut self.model_to_internal {
            r.reset();
        }
        self.converter.take()
    }

    /// Returns whether a converter is currently installed.
    #[inline]
    pub fn has_converter(&self) -> bool {
        self.converter.is_some()
    }

    /// Returns the active backend display name if a converter is installed.
    pub fn active_backend_name(&self) -> &str {
        self.converter
            .as_deref()
            .map(|c| c.active_backend_name())
            .unwrap_or("None")
    }

    /// Updates `AudioConfig` parameters smoothly without glitches or reallocations.
    pub fn update_audio_config(&mut self, config: AudioConfig) -> Result<()> {
        let preset_changed = config.buffer_preset != self.config.buffer_preset;

        self.input_gain.set_target_db(config.input_gain_db);
        self.output_gain.set_target_db(config.output_gain_db);
        self.noise_suppressor.set_enabled(config.noise_suppression);
        self.noise_gate.set_enabled(config.noise_gate_enabled);
        self.noise_gate
            .set_threshold_db(config.noise_gate_threshold_db);
        self.limiter.set_enabled(config.limiter_enabled);
        self.crossfade.set_mode(if config.conversion_enabled {
            MixMode::Converted
        } else {
            MixMode::Bypass
        });

        self.config = config;

        if preset_changed {
            let quality = preset_resampler_quality(self.config.buffer_preset);
            let in_chunk = ((self.input_sample_rate as usize) / 400).clamp(32, 120);
            self.in_to_internal = StreamingResampler::new(
                self.input_sample_rate,
                INTERNAL_SAMPLE_RATE,
                in_chunk,
                quality,
            )?;
            self.internal_to_out = StreamingResampler::new(
                INTERNAL_SAMPLE_RATE,
                self.output_sample_rate,
                120,
                quality,
            )?;
            if self.converter.is_some() {
                let pre_chunk = 96; // 2.0 ms @ 48 kHz (matching install_converter)
                let post_chunk = if self.model_out_hop % 80 == 0 {
                    80
                } else {
                    (self.model_out_hop / 2).clamp(48, 240)
                };
                self.internal_to_model = Some(StreamingResampler::new(
                    INTERNAL_SAMPLE_RATE,
                    self.model_in_sr,
                    pre_chunk,
                    quality,
                )?);
                self.model_to_internal = Some(StreamingResampler::new(
                    self.model_out_sr,
                    INTERNAL_SAMPLE_RATE,
                    post_chunk,
                    quality,
                )?);
            }
            self.internal_in_len = 0;
            self.model_in_fifo_len = 0;
            self.conv_out_fifo_len = 0;
            self.conv_primed = false;
        }
        Ok(())
    }

    /// Selects the post-vocoder vocal polish EQ profile (`StudioSilky` vs `Transparent`).
    pub fn set_polish_profile(&mut self, profile: VocalPolishProfile) {
        if self.post_polish.profile() != profile {
            self.post_polish = PostVocoderPolish::with_profile(INTERNAL_SAMPLE_RATE, profile);
        }
    }

    /// Enables or disables the pre-conversion vocal auto-leveler (AGC).
    pub fn set_auto_leveler_enabled(&mut self, enabled: bool) {
        self.auto_leveler_enabled = enabled;
        if !enabled {
            self.auto_leveler.reset();
        }
    }

    /// Updates live voice conversion parameters (`pitch_semitones`, `formant_shift`, etc.).
    pub fn update_conversion_params(&mut self, params: ConversionParams) {
        self.conv_params = params;
    }

    /// Returns a reference to the current `AudioConfig`.
    #[inline]
    pub fn audio_config(&self) -> &AudioConfig {
        &self.config
    }

    /// Access to crossfade / model-switch state machine.
    #[inline]
    pub fn crossfade(&self) -> &CrossfadeController {
        &self.crossfade
    }

    /// Mutable access to crossfade / model-switch state machine.
    #[inline]
    pub fn crossfade_mut(&mut self) -> &mut CrossfadeController {
        &mut self.crossfade
    }

    /// Resets all stateful DSP and converter buffers cleanly.
    pub fn reset(&mut self) {
        self.in_to_internal.reset();
        self.internal_to_out.reset();
        self.high_pass.reset();
        self.input_meter.reset();
        self.output_meter.reset();
        self.noise_suppressor.reset();
        self.noise_gate.reset();
        self.auto_leveler.reset();
        self.post_polish.reset();
        self.limiter.reset();
        self.internal_in_len = 0;
        self.model_in_fifo_len = 0;
        self.conv_out_fifo_len = 0;
        self.conv_primed = false;
        self.last_conv_sample = 0.0;
        self.conv_in_underrun = false;
        if let Some(r) = &mut self.internal_to_model {
            r.reset();
        }
        if let Some(r) = &mut self.model_to_internal {
            r.reset();
        }
        if let Some(c) = &mut self.converter {
            c.reset();
        }
    }

    /// Estimates the algorithmic DSP + resampler + model hop latency in milliseconds
    /// (excluding hardware capture/playback ring buffers).
    pub fn algorithmic_latency_ms(&self) -> f32 {
        let sr = INTERNAL_SAMPLE_RATE as f32;
        let mut samples_48k = self.in_to_internal.output_delay_samples() as f32
            + self.noise_suppressor.latency_samples() as f32
            + self.limiter.latency_samples() as f32
            + (self.internal_to_out.output_delay_samples() as f32
                * (INTERNAL_SAMPLE_RATE as f32 / self.output_sample_rate as f32));

        if self.config.conversion_enabled && self.converter.is_some() {
            let pre_delay_48k = self
                .internal_to_model
                .as_ref()
                .map(|r| {
                    r.output_delay_samples() as f32
                        * (INTERNAL_SAMPLE_RATE as f32 / self.model_in_sr as f32)
                })
                .unwrap_or(0.0);
            let hop_48k =
                self.model_in_hop as f32 * (INTERNAL_SAMPLE_RATE as f32 / self.model_in_sr as f32);
            let post_delay_48k = self
                .model_to_internal
                .as_ref()
                .map(|r| r.output_delay_samples() as f32)
                .unwrap_or(0.0);
            samples_48k += pre_delay_48k + hop_48k + post_delay_48k + self.conv_cushion_samples as f32;
        }

        (samples_48k / sr) * 1000.0
    }

    /// Processes an arbitrary chunk of mono input samples at `input_sample_rate` and
    /// appends converted/bypassed mono output samples at `output_sample_rate` into `output`.
    ///
    /// Zero heap allocations as long as `output` has adequate pre-allocated capacity.
    pub fn process_chunk(
        &mut self,
        input: &[f32],
        output: &mut Vec<f32>,
    ) -> Result<BlockMetrics> {
        let mut metrics = BlockMetrics {
            gate_open: self.noise_gate.is_open(),
            inference_ms: self.smoothed_inference_ms,
            hop_budget_ms: self.hop_budget_ms,
            algorithmic_latency_ms: self.algorithmic_latency_ms(),
            ..BlockMetrics::default()
        };

        if input.is_empty() {
            return Ok(metrics);
        }

        // 1. Resample input device rate -> 48 kHz internal bus
        self.model_out_48k_scratch.clear();
        self.in_to_internal
            .process(input, &mut self.model_out_48k_scratch)?;

        // Copy resampled input into internal_in_fifo and process in 480-sample (10 ms) blocks
        let mut src_offset = 0;
        let total_resampled = self.model_out_48k_scratch.len();
        while src_offset < total_resampled {
            let space = self.internal_in_fifo.len() - self.internal_in_len;
            let to_copy = (total_resampled - src_offset).min(space);
            self.internal_in_fifo[self.internal_in_len..self.internal_in_len + to_copy]
                .copy_from_slice(&self.model_out_48k_scratch[src_offset..src_offset + to_copy]);
            self.internal_in_len += to_copy;
            src_offset += to_copy;

            while self.internal_in_len >= INTERNAL_BLOCK_SAMPLES {
                self.work_bypass
                    .copy_from_slice(&self.internal_in_fifo[..INTERNAL_BLOCK_SAMPLES]);
                let rem = self.internal_in_len - INTERNAL_BLOCK_SAMPLES;
                if rem > 0 {
                    self.internal_in_fifo
                        .copy_within(INTERNAL_BLOCK_SAMPLES..self.internal_in_len, 0);
                }
                self.internal_in_len = rem;

                let block_m = self.process_internal_48k_block(output)?;
                metrics.input_levels = block_m.input_levels;
                metrics.output_levels = block_m.output_levels;
                metrics.gate_open = block_m.gate_open;
                metrics.inference_ms = block_m.inference_ms;
                metrics.hop_budget_ms = block_m.hop_budget_ms;
                metrics.algorithmic_latency_ms = block_m.algorithmic_latency_ms;
                metrics.hops_executed += block_m.hops_executed;
            }
        }

        Ok(metrics)
    }

    /// Processes exactly one 480-sample (10 ms @ 48 kHz) block in `self.work_bypass`,
    /// writing output samples at `output_sample_rate` into `output`.
    fn process_internal_48k_block(&mut self, output: &mut Vec<f32>) -> Result<BlockMetrics> {
        let n = INTERNAL_BLOCK_SAMPLES;

        // Sanitize input against NaN/Inf/subnormals
        for s in &mut self.work_bypass[..n] {
            *s = sanitize_sample(*s);
        }

        // 2. Smooth Input Gain (-24 dB to +24 dB)
        self.input_gain.process_in_place(&mut self.work_bypass[..n]);

        // 2b. 80 Hz 2nd-Order Butterworth High-Pass Filter (pre-RNNoise, pre-Gate):
        //     strips mic rumble, 50/60 Hz AC hum, desk bumps, and sub-bass before feature extraction.
        self.high_pass.process_in_place(&mut self.work_bypass[..n]);

        // 3. Input Level Meter (post-gain & HPF, pre-gate so users can align gate threshold accurately)
        let input_levels = self.input_meter.process(&self.work_bypass[..n]);

        // 4. Optional Pure-Rust RNNoise Noise Suppression @ 48 kHz
        self.noise_suppressor
            .process_in_place(&mut self.work_bypass[..n]);

        // 5. Configurable Noise Gate with hysteresis + inference silence hint
        self.noise_gate.process_in_place(&mut self.work_bypass[..n]);
        let gate_open = self.noise_gate.is_open();
        let silence_gate_active = self.noise_gate.silence_gate_active();

        // 6. Voice Conversion Path (only run inference when conversion is active/crossfading
        //    and not paused for model switch!)
        let mut hops_executed = 0usize;
        let pause_inference = self.crossfade.should_pause_inference();
        let need_converted = !pause_inference
            && (self.crossfade.is_converted_audible()
                || self.crossfade.switch_phase() == ModelSwitchPhase::FadingOut
                || self.crossfade.switch_phase() == ModelSwitchPhase::FadingIn);

        if need_converted && self.converter.is_some() {
            // 6a. Gentle Pre-Conversion Vocal Auto-Leveler (frozen when gate_open == false)
            //     operates on a dedicated scratch buffer so Bypass stays completely uncolored.
            self.work_leveler[..n].copy_from_slice(&self.work_bypass[..n]);
            if self.auto_leveler_enabled {
                self.auto_leveler
                    .process_in_place(&mut self.work_leveler[..n], gate_open);
            }

            // Downsample 48 kHz -> model input rate (e.g. 16 kHz)
            self.model_in_scratch.clear();
            if let Some(pre) = &mut self.internal_to_model {
                pre.process(&self.work_leveler[..n], &mut self.model_in_scratch)?;
            }

            // Append into model_in_fifo and execute all ready hops
            let mut in_off = 0;
            while in_off < self.model_in_scratch.len() {
                let space = self.model_in_fifo.len() - self.model_in_fifo_len;
                let to_copy = (self.model_in_scratch.len() - in_off).min(space);
                self.model_in_fifo[self.model_in_fifo_len..self.model_in_fifo_len + to_copy]
                    .copy_from_slice(&self.model_in_scratch[in_off..in_off + to_copy]);
                self.model_in_fifo_len += to_copy;
                in_off += to_copy;

                while self.model_in_fifo_len >= self.model_in_hop {
                    let mut effective_params = self.conv_params.clone();
                    effective_params.silence_gate_active = silence_gate_active;

                    let t0 = Instant::now();
                    if let Some(conv) = &mut self.converter {
                        conv.process_hop(
                            &self.model_in_fifo[..self.model_in_hop],
                            &effective_params,
                            &mut self.model_hop_out[..self.model_out_hop],
                        )?;
                    }
                    let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
                    if self.smoothed_inference_ms <= 0.0 {
                        self.smoothed_inference_ms = elapsed_ms;
                    } else {
                        self.smoothed_inference_ms =
                            0.85 * self.smoothed_inference_ms + 0.15 * elapsed_ms;
                    }
                    hops_executed += 1;

                    // Shift remaining model_in_fifo samples
                    let rem = self.model_in_fifo_len - self.model_in_hop;
                    if rem > 0 {
                        self.model_in_fifo
                            .copy_within(self.model_in_hop..self.model_in_fifo_len, 0);
                    }
                    self.model_in_fifo_len = rem;

                    // Sanitize converter output and upsample model output rate -> 48 kHz
                    for s in &mut self.model_hop_out[..self.model_out_hop] {
                        *s = sanitize_sample(*s);
                    }

                    // Reuse work_mixed temporarily? No, use a clean push via model_to_internal
                    // directly into a pre-allocated temporary buffer.
                    // Wait: model_out_48k_scratch is free only after process_chunk loop!
                    // Actually in process_chunk, model_out_48k_scratch STILL holds the outer resampled chunk!
                    // Good catch!! Never alias model_out_48k_scratch here!
                    // Let's push into conv_out_fifo using a dedicated small stack/pre-alloc approach:
                    // We'll use a separate `post_resample_scratch` Vec — let's check: we have
                    // `self.conv_out_fifo`, let's add a tiny dedicated scratch or use `model_in_scratch`?
                    // Wait: `model_in_scratch` is still being iterated in `while in_off < self.model_in_scratch.len()`!
                    // Let's make sure we copy out cleanly without aliasing ANY active buffer!
                    self.push_model_hop_to_conv_fifo()?;
                }
            }

            // Pull exact `n` samples from `conv_out_fifo` into `self.work_conv`
            if !self.conv_primed {
                if self.conv_out_fifo_len >= n + self.conv_cushion_samples {
                    self.conv_primed = true;
                }
            }

            if self.conv_primed && self.conv_out_fifo_len >= n {
                self.work_conv[..n].copy_from_slice(&self.conv_out_fifo[..n]);
                let rem = self.conv_out_fifo_len - n;
                if rem > 0 {
                    self.conv_out_fifo
                        .copy_within(n..self.conv_out_fifo_len, 0);
                }
                self.conv_out_fifo_len = rem;

                // If recovering from a FIFO dip, smoothly fade in over 64 samples (1.33 ms)
                if self.conv_in_underrun {
                    const FADE_LEN: usize = 64;
                    let fade_n = n.min(FADE_LEN);
                    let start = self.last_conv_sample;
                    for i in 0..fade_n {
                        let t = (i + 1) as f32 / fade_n as f32;
                        self.work_conv[i] = start * (1.0 - t) + self.work_conv[i] * t;
                    }
                    self.conv_in_underrun = false;
                }
                self.last_conv_sample = self.work_conv[n - 1];

                // Bound drift if fifo ever grows beyond 4 blocks + cushion
                let max_fifo = n * 4 + self.conv_cushion_samples;
                if self.conv_out_fifo_len > max_fifo {
                    let drop_n = self.conv_out_fifo_len - (n + self.conv_cushion_samples);
                    let keep = self.conv_out_fifo_len - drop_n;
                    self.conv_out_fifo
                        .copy_within(drop_n..self.conv_out_fifo_len, 0);
                    self.conv_out_fifo_len = keep;
                }
            } else if self.conv_primed {
                // Smooth underrun recovery: consume any remaining valid samples and ramp down
                // gracefully over 64 samples (1.33 ms) instead of emitting a hard-zero hole!
                let avail = self.conv_out_fifo_len.min(n);
                if avail > 0 {
                    self.work_conv[..avail].copy_from_slice(&self.conv_out_fifo[..avail]);
                    self.conv_out_fifo_len = 0;
                    self.last_conv_sample = self.work_conv[avail - 1];
                }
                let missing = n - avail;
                let ramp_n = missing.min(64);
                let start = self.last_conv_sample;
                for i in 0..ramp_n {
                    let t = (i + 1) as f32 / ramp_n as f32;
                    let fade = 0.5 + 0.5 * (t * std::f32::consts::PI).cos();
                    self.work_conv[avail + i] = start * fade;
                }
                if avail + ramp_n < n {
                    self.work_conv[avail + ramp_n..n].fill(0.0);
                }
                self.last_conv_sample = self.work_conv[n - 1];
                self.conv_in_underrun = true;
            } else {
                // Waiting for initial hop fill: emit clean silence on converted path
                self.work_conv[..n].fill(0.0);
                self.last_conv_sample = 0.0;
            }

            // 6b. Post-Vocoder De-Hiss & Subtle Studio Vocal Clarity EQ (converted path only;
            //     Bypass remains untouched full-bandwidth 48 kHz).
            self.post_polish
                .process_in_place(&mut self.work_conv[..n], gate_open, silence_gate_active);
        } else {
            // Inference paused (Bypass fully settled, model switching, or no model):
            // converted path outputs strict 0.0 silence (NEVER leaks raw mic!).
            self.work_conv[..n].fill(0.0);
            if pause_inference {
                self.conv_out_fifo_len = 0;
                self.model_in_fifo_len = 0;
                self.conv_primed = false;
            }
        }

        // 7. Equal-power Crossfade (Bypass <-> Converted) + Safe Model Switch Envelope
        //    Guarantee: in Converted mode during model switch, bypass_gain == 0.0 strictly!
        self.crossfade.mix_slices(
            &self.work_bypass[..n],
            &self.work_conv[..n],
            &mut self.work_mixed[..n],
        );

        // 8. Smooth Output Gain (-24 dB to +24 dB)
        self.output_gain.process_in_place(&mut self.work_mixed[..n]);

        // 9. Soft-Knee Lookahead Peak Limiter (strictly <= -0.1 dBFS, NaN/Inf safe)
        self.limiter.process_in_place(&mut self.work_mixed[..n]);

        // 10. Output Level Meter
        let output_levels = self.output_meter.process(&self.work_mixed[..n]);

        // 11. Resample 48 kHz internal bus -> output device rate
        self.internal_to_out
            .process(&self.work_mixed[..n], output)?;

        Ok(BlockMetrics {
            input_levels,
            output_levels,
            gate_open,
            inference_ms: self.smoothed_inference_ms,
            hop_budget_ms: self.hop_budget_ms,
            algorithmic_latency_ms: self.algorithmic_latency_ms(),
            hops_executed,
        })
    }

    /// Upsamples `self.model_hop_out[..self.model_out_hop]` to 48 kHz and appends into `self.conv_out_fifo`.
    fn push_model_hop_to_conv_fifo(&mut self) -> Result<()> {
        // Temporarily reuse `self.work_conv` (which is only filled AFTER this loop!) as scratch.
        // Wait: `work_conv` is a Vec<f32>; ensure capacity is >= max upsampled hop once during install!
        self.work_conv.clear();
        if let Some(post) = &mut self.model_to_internal {
            post.process(
                &self.model_hop_out[..self.model_out_hop],
                &mut self.work_conv,
            )?;
        }

        let produced = self.work_conv.len();
        let space = self.conv_out_fifo.len() - self.conv_out_fifo_len;
        let to_copy = produced.min(space);
        self.conv_out_fifo[self.conv_out_fifo_len..self.conv_out_fifo_len + to_copy]
            .copy_from_slice(&self.work_conv[..to_copy]);
        self.conv_out_fifo_len += to_copy;

        // Restore work_conv length to INTERNAL_BLOCK_SAMPLES (capacity stays large, zero alloc!)
        if self.work_conv.capacity() < INTERNAL_BLOCK_SAMPLES {
            self.work_conv.reserve(INTERNAL_BLOCK_SAMPLES);
        }
        self.work_conv.resize(INTERNAL_BLOCK_SAMPLES, 0.0);
        Ok(())
    }
}

/// Maps `PerformancePreset` to resampler quality tier.
pub fn preset_resampler_quality(preset: PerformancePreset) -> ResamplerQuality {
    match preset {
        PerformancePreset::Eco => ResamplerQuality::Fast,
        PerformancePreset::Balanced => ResamplerQuality::Balanced,
        PerformancePreset::Quality => ResamplerQuality::High,
    }
}

/// Returns target capture and playback buffer durations in milliseconds for each preset.
///
/// Designed to hit 50-100 ms total end-to-end latency in Balanced/Quality while remaining
/// xrun-free on older dual-core Intel laptops.
pub fn preset_buffer_targets_ms(preset: PerformancePreset) -> (u32, u32) {
    match preset {
        // (capture_period_ms, playback_target_ms) — jitter-proof for 16 kHz wireless USB headsets
        PerformancePreset::Eco => (15, 48),
        PerformancePreset::Balanced => (10, 32),
        PerformancePreset::Quality => (10, 24),
    }
}
