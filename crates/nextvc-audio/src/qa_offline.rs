use nextvc_core::{AudioConfig, ConversionParams, Result, StreamingVoiceConverter};

use crate::dsp::VocalPolishProfile;
use crate::pipeline::{AudioPipeline, BlockMetrics};

/// Result returned by `process_buffer_for_qa` for deterministic offline latency & quality QA.
#[derive(Debug, Clone)]
pub struct QaProcessResult {
    /// Output mono f32 PCM samples at `output_sample_rate`.
    pub output: Vec<f32>,
    /// Output sample rate in Hz.
    pub output_sample_rate: u32,
    /// Estimated algorithmic pipeline latency in milliseconds (DSP + resamplers + hop framing).
    pub algorithmic_latency_ms: f32,
    /// Final smoothed per-hop inference duration in milliseconds.
    pub avg_inference_ms: f32,
    /// Total converter hops executed.
    pub hops_executed: usize,
    /// Maximum absolute sample magnitude observed in `output`.
    pub peak_abs: f32,
    /// Count of non-finite (`NaN`/`Inf`) samples (always 0).
    pub non_finite_count: usize,
    /// Final input/output block metrics.
    pub last_metrics: BlockMetrics,
}

/// Deterministic offline wrapper around the exact live `AudioPipeline` for `@qa-eval`
/// benchmarking, scripted bypass transitions, and model-switch zero-leakage testing.
pub struct OfflineAudioPipeline {
    pipeline: AudioPipeline,
    output_sample_rate: u32,
}

impl OfflineAudioPipeline {
    pub fn new(
        input_sample_rate: u32,
        output_sample_rate: u32,
        audio_config: AudioConfig,
        conv_params: ConversionParams,
        converter: Option<Box<dyn StreamingVoiceConverter>>,
    ) -> Result<Self> {
        let mut pipeline =
            AudioPipeline::new(input_sample_rate, output_sample_rate, audio_config, conv_params)?;
        if let Some(conv) = converter {
            pipeline.install_converter(conv)?;
        }
        Ok(Self {
            pipeline,
            output_sample_rate,
        })
    }

    pub fn pipeline_mut(&mut self) -> &mut AudioPipeline {
        &mut self.pipeline
    }

    pub fn update_audio_config(&mut self, config: AudioConfig) -> Result<()> {
        self.pipeline.update_audio_config(config)
    }

    pub fn update_conversion_params(&mut self, params: ConversionParams) {
        self.pipeline.update_conversion_params(params);
    }

    pub fn set_polish_profile(&mut self, profile: VocalPolishProfile) {
        self.pipeline.set_polish_profile(profile);
    }

    pub fn set_auto_leveler_enabled(&mut self, enabled: bool) {
        self.pipeline.set_auto_leveler_enabled(enabled);
    }

    /// Processes a chunk of mono samples at `input_sample_rate` and appends to `output`.
    pub fn process_chunk(&mut self, input: &[f32], output: &mut Vec<f32>) -> Result<BlockMetrics> {
        self.pipeline.process_chunk(input, output)
    }

    pub fn algorithmic_latency_ms(&self) -> f32 {
        self.pipeline.algorithmic_latency_ms()
    }

    pub fn output_sample_rate(&self) -> u32 {
        self.output_sample_rate
    }
}

/// Deterministic helper running a full mono buffer through the exact same real-time DSP +
/// resampler + streaming converter pipeline used in live PipeWire operation.
///
/// Feeds input in realistic 10 ms blocks so framing, noise gate attack/hold/release,
/// RNNoise 480-sample frames, sinc resampling, model hops, crossfading, and peak limiting
/// behave identically to real-time streaming.
pub fn process_buffer_for_qa(
    input: &[f32],
    input_sample_rate: u32,
    output_sample_rate: u32,
    audio_config: &AudioConfig,
    conv_params: &ConversionParams,
    converter: Option<Box<dyn StreamingVoiceConverter>>,
) -> Result<QaProcessResult> {
    let mut offline = OfflineAudioPipeline::new(
        input_sample_rate,
        output_sample_rate,
        audio_config.clone(),
        conv_params.clone(),
        converter,
    )?;

    let expected_out = ((input.len() as u64 * output_sample_rate as u64)
        / input_sample_rate.max(1) as u64) as usize
        + 2048;
    let mut output = Vec::with_capacity(expected_out);

    // Feed in 10 ms streaming blocks matching live audio callback cadence
    let block_len = ((input_sample_rate as usize) / 100).max(64);
    let mut total_hops = 0usize;
    let mut last_metrics = BlockMetrics::default();

    for chunk in input.chunks(block_len) {
        let m = offline.process_chunk(chunk, &mut output)?;
        total_hops += m.hops_executed;
        last_metrics = m;
    }

    let mut peak_abs = 0.0_f32;
    let mut non_finite_count = 0usize;
    for &s in &output {
        if !s.is_finite() {
            non_finite_count += 1;
        } else {
            let a = s.abs();
            if a > peak_abs {
                peak_abs = a;
            }
        }
    }

    Ok(QaProcessResult {
        output,
        output_sample_rate,
        algorithmic_latency_ms: offline.algorithmic_latency_ms(),
        avg_inference_ms: last_metrics.inference_ms,
        hops_executed: total_hops,
        peak_abs,
        non_finite_count,
        last_metrics,
    })
}
