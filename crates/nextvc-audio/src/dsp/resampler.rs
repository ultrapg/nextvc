use nextvc_core::{NextVCError, Result};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};

/// Quality tier controlling sinc kernel length and stopband rejection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResamplerQuality {
    /// Fast, low-CPU sinc kernel (48 taps, ~0.5 ms delay at 48 kHz).
    Fast,
    /// Balanced sinc kernel (64 taps, >80 dB stopband, ~0.67 ms delay at 48 kHz).
    Balanced,
    /// High-precision sinc kernel (96 taps, >95 dB stopband, ~1.0 ms delay at 48 kHz).
    High,
}

/// Low-latency, zero-allocation streaming mono sample-rate converter.
///
/// Handles arbitrary sample-rate conversions (e.g. 44.1k <-> 48k <-> 96k <-> 16k <-> 24k)
/// using `rubato::SincFixedIn` with pre-allocated scratch buffers so `process()` never
/// allocates on the audio processing thread. When `in_rate == out_rate`, takes a
/// zero-latency identity fast path.
pub struct StreamingResampler {
    in_rate: u32,
    out_rate: u32,
    chunk_size: usize,
    resampler: Option<SincFixedIn<f32>>,
    /// Pre-allocated input FIFO accumulating samples until `chunk_size` is ready.
    in_fifo: Vec<f32>,
    in_fifo_len: usize,
    /// Pre-allocated single-channel buffers for `rubato::Resampler::process_into_buffer`.
    in_chunk: [Vec<f32>; 1],
    out_chunk: [Vec<f32>; 1],
}

impl StreamingResampler {
    /// Creates a new streaming resampler from `in_rate` to `out_rate`.
    ///
    /// `chunk_size` controls internal framing (default: 120 samples -> 2.5 ms at 48 kHz,
    /// 5 ms at 24 kHz, 7.5 ms at 16 kHz).
    pub fn new(
        in_rate: u32,
        out_rate: u32,
        chunk_size: usize,
        quality: ResamplerQuality,
    ) -> Result<Self> {
        if in_rate == 0 || out_rate == 0 {
            return Err(NextVCError::Audio(format!(
                "Invalid resampler sample rates: {in_rate} -> {out_rate}"
            )));
        }
        let chunk_size = chunk_size.max(32);

        if in_rate == out_rate {
            return Ok(Self {
                in_rate,
                out_rate,
                chunk_size,
                resampler: None,
                in_fifo: Vec::new(),
                in_fifo_len: 0,
                in_chunk: [Vec::new()],
                out_chunk: [Vec::new()],
            });
        }

        let (sinc_len, oversampling_factor, interpolation) = match quality {
            ResamplerQuality::Fast => (48, 64, SincInterpolationType::Linear),
            ResamplerQuality::Balanced => (64, 128, SincInterpolationType::Linear),
            ResamplerQuality::High => (96, 128, SincInterpolationType::Cubic),
        };

        let ratio = out_rate as f64 / in_rate as f64;
        // Slightly lower cutoff when downsampling for strong anti-aliasing rejection.
        let f_cutoff = if out_rate < in_rate { 0.92 } else { 0.95 };

        let params = SincInterpolationParameters {
            sinc_len,
            f_cutoff,
            interpolation,
            oversampling_factor,
            window: WindowFunction::BlackmanHarris2,
        };

        let resampler = SincFixedIn::<f32>::new(ratio, 1.05, params, chunk_size, 1).map_err(
            |e| NextVCError::Audio(format!("Failed to construct resampler ({in_rate}->{out_rate}): {e}")),
        )?;

        let out_max = resampler.output_frames_max();

        Ok(Self {
            in_rate,
            out_rate,
            chunk_size,
            resampler: Some(resampler),
            in_fifo: vec![0.0; chunk_size * 4],
            in_fifo_len: 0,
            in_chunk: [vec![0.0; chunk_size]],
            out_chunk: [vec![0.0; out_max]],
        })
    }

    #[inline]
    pub fn in_rate(&self) -> u32 {
        self.in_rate
    }

    #[inline]
    pub fn out_rate(&self) -> u32 {
        self.out_rate
    }

    #[inline]
    pub fn is_identity(&self) -> bool {
        self.resampler.is_none()
    }

    /// Approximate algorithmic latency in output samples (filter delay + half framing).
    pub fn output_delay_samples(&self) -> usize {
        match &self.resampler {
            None => 0,
            Some(r) => {
                let ratio = self.out_rate as f64 / self.in_rate as f64;
                let filter_delay_in = r.output_delay() as f64;
                ((filter_delay_in + self.chunk_size as f64 * 0.5) * ratio).round() as usize
            }
        }
    }

    /// Resets internal filter state and FIFO without reallocating.
    pub fn reset(&mut self) {
        self.in_fifo_len = 0;
        if let Some(r) = &mut self.resampler {
            r.reset();
        }
    }

    /// Resamples `input` and appends resulting samples into `output`.
    ///
    /// Performs zero heap allocations as long as `output` has sufficient pre-allocated capacity.
    pub fn process(&mut self, input: &[f32], output: &mut Vec<f32>) -> Result<()> {
        if input.is_empty() {
            return Ok(());
        }

        let Some(resampler) = &mut self.resampler else {
            output.extend_from_slice(input);
            return Ok(());
        };

        let mut read_offset = 0;
        while read_offset < input.len() {
            // Fill internal FIFO up to available space or remaining input
            let space = self.in_fifo.len() - self.in_fifo_len;
            let to_copy = (input.len() - read_offset).min(space);
            self.in_fifo[self.in_fifo_len..self.in_fifo_len + to_copy]
                .copy_from_slice(&input[read_offset..read_offset + to_copy]);
            self.in_fifo_len += to_copy;
            read_offset += to_copy;

            // Drain full chunks through rubato without allocating
            while self.in_fifo_len >= self.chunk_size {
                self.in_chunk[0].copy_from_slice(&self.in_fifo[..self.chunk_size]);
                // Shift remaining FIFO samples to the front
                let rem = self.in_fifo_len - self.chunk_size;
                if rem > 0 {
                    self.in_fifo.copy_within(self.chunk_size..self.in_fifo_len, 0);
                }
                self.in_fifo_len = rem;

                let (_, out_frames) = resampler
                    .process_into_buffer(&self.in_chunk, &mut self.out_chunk, None)
                    .map_err(|e| NextVCError::Audio(format!("Resampler error: {e}")))?;

                output.extend_from_slice(&self.out_chunk[0][..out_frames]);
            }
        }

        Ok(())
    }
}
