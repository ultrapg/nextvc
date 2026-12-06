//! Complete streaming Beatrice v2 (`2.0.0-rc.0`) CPU inference pipeline.
//!
//! Pre-allocates all streaming ring buffers, KV caches, FFT plans, and scratch
//! buffers at initialization so `process_hop` performs **zero heap allocations**.

use std::sync::Arc;

use nextvc_core::{ConversionParams, CpuConfig, NextVCError, Result, StreamingVoiceConverter};

use crate::dsp::{AutoPitchTracker, BeatriceSynthesizer, PitchFeatureExtractor};
use crate::f16::{f16_lut, f16_slice_to_f32};
use crate::kernels::{
    add_inplace, gelu_tanh_inplace, gemv_f16, gemv_f16_acc, gemv_f32, l2_normalize,
    layer_norm_affine_f16_inplace, layer_norm_no_affine, mul_add_f16_slice, rms_norm_inplace,
    silu_inplace, softmax_inplace, weighted_sum_f32, SimdMode,
};
use crate::model::{
    BeatriceModel, Conv1dWeights, ConvNeXtStackWeights, CrossAttentionQOutWeights,
    SelfAttentionWeights, HIDDEN_CHANNELS, IN_HOP_LENGTH, IN_SAMPLE_RATE, KV_SPEAKER_CHANNELS,
    KV_SPEAKER_LEN, OUT_HOP_LENGTH, OUT_SAMPLE_RATE, PHONE_CHANNELS, PITCH_BINS, PRENET_BLOCKS,
    PRENET_HEADS, VQ_CODEBOOK_SIZE,
};
use crate::pool::{set_current_thread_affinity, WorkerPool};

/// Default kNN-VC top-k neighbor count (`6` balances crisp female timbre & smooth vowel transitions).
pub const DEFAULT_VQ_TOPK: usize = 6;

/// Default voiced-only aperiodic scale (`1.0` = pure trained Beatrice v2 glottal breath balance).
pub const DEFAULT_VOICED_AP_SCALE: f32 = 1.0;

/// Bounded KV cache depth per interleaved phase in `PhoneExtractor` self-attention
/// (`256 * 40 ms = 10.24 s` of streaming context per phase).
pub const PHONE_SELF_ATTN_KV_LEN: usize = 256;
/// Number of initial tokens per phase permanently pinned as attention sinks (`slots 0..4`).
/// Ring wraparound overwrites `4..256` so learned attention sinks are never evicted.
pub const PHONE_SELF_ATTN_SINKS: usize = 4;

/// Consecutive silent hops (`150 * 10 ms = 1.5 seconds`) of continuous silence before
/// entering low-CPU deep-sleep, keeping Beatrice 100% warm across every pause between
/// words and sentences for silky-smooth, non-choppy conversational flow.
pub const SILENCE_HANGOVER_HOPS: usize = 150;
/// Input RMS threshold (`-80 dBFS`) for automatic deep-sleep silence detection.
const SILENCE_RMS_THRESHOLD: f32 = 1.0e-4;
/// Input RMS threshold (`~-52 dBFS`) for idle room-noise KV-cache hygiene (strictly above
/// typical `-65..-55 dBFS` mic room noise, strictly below `-48..-44 dBFS` quiet speech/whispers).
pub const IDLE_NOISE_RMS_THRESHOLD: f32 = 2.5e-3;
/// Consecutive low-energy room-noise hops (`150 * 10 ms = 1.5 s`) before arming a clean
/// `PhoneExtractor` self-attention KV reset on the next active speech onset (without gating audio).
pub const IDLE_NOISE_HANGOVER_HOPS: usize = 150;
/// Silky cosine fade-in length (samples @ 24 kHz = ~5.33 ms) when waking after >1.5 s silence.
pub const WAKE_FADE_SAMPLES: usize = 128;

// ============================================================================
// CPU-Optimized Tap-Major Prepared Weights (~3.1 MB)
// ============================================================================

/// Conv1d weights reordered from `[out_c, in_c, K]` to tap-major `[K, out_c, in_c]`.
struct TapMajorConv1d {
    out_c: usize,
    in_c: usize,
    kernel_size: usize,
    /// Flat `[kernel_size * out_c * in_c]` f16 bits
    taps: Vec<u16>,
    bias: Option<Vec<u16>>,
}

impl TapMajorConv1d {
    fn from_conv(w: &Conv1dWeights) -> Self {
        debug_assert_eq!(w.groups, 1);
        let k = w.kernel_size;
        let out_c = w.out_channels;
        let in_c = w.in_channels;
        let mut taps = vec![0u16; k * out_c * in_c];
        for oc in 0..out_c {
            for ic in 0..in_c {
                for t in 0..k {
                    let src = (oc * in_c + ic) * k + t;
                    let dst = (t * out_c + oc) * in_c + ic;
                    taps[dst] = w.weight[src];
                }
            }
        }
        Self {
            out_c,
            in_c,
            kernel_size: k,
            taps,
            bias: w.bias.clone(),
        }
    }

    #[inline]
    fn tap_slice(&self, t: usize) -> &[u16] {
        let stride = self.out_c * self.in_c;
        &self.taps[t * stride..(t + 1) * stride]
    }
}

/// Depthwise Conv1d weights reordered from `[C, K]` to tap-major `[K, C]`.
struct TapMajorDwConv {
    channels: usize,
    /// Flat `[kernel_size * channels]` f16 bits
    taps: Vec<u16>,
    bias_f32: Vec<f32>,
}

impl TapMajorDwConv {
    fn from_dwconv(w: &Conv1dWeights) -> Self {
        debug_assert_eq!(w.groups, w.out_channels);
        let c = w.out_channels;
        let k = w.kernel_size;
        let mut taps = vec![0u16; k * c];
        for ch in 0..c {
            for t in 0..k {
                taps[t * c + ch] = w.weight[ch * k + t];
            }
        }
        let mut bias_f32 = vec![0.0f32; c];
        if let Some(ref b) = w.bias {
            f16_slice_to_f32(b, &mut bias_f32);
        }
        Self {
            channels: c,
            taps,
            bias_f32,
        }
    }

    #[inline]
    fn tap_slice(&self, t: usize) -> &[u16] {
        &self.taps[t * self.channels..(t + 1) * self.channels]
    }
}

struct PreparedStack {
    embed: TapMajorConv1d,
    dwconvs: Vec<TapMajorDwConv>,
}

impl PreparedStack {
    fn from_stack(s: &ConvNeXtStackWeights) -> Self {
        Self {
            embed: TapMajorConv1d::from_conv(&s.embed),
            dwconvs: s
                .blocks
                .iter()
                .map(|b| TapMajorDwConv::from_dwconv(&b.dwconv))
                .collect(),
        }
    }
}

struct CpuPreparedWeights {
    fe_conv1: TapMajorConv1d,
    fe_conv2: TapMajorConv1d,
    fe_conv3: TapMajorConv1d,
    fe_conv4: TapMajorConv1d,
    fe_conv5: TapMajorConv1d,
    phone_backbone: PreparedStack,
    pitch_backbone: PreparedStack,
    vocoder_prenet: PreparedStack,
    vocoder_ir: PreparedStack,
    vocoder_ap: PreparedStack,
    vocoder_pf: PreparedStack,
    ir_window_f32: [f32; 512],
}

impl CpuPreparedWeights {
    fn build(model: &BeatriceModel) -> Self {
        let pe = &model.phone_extractor;
        let pi = &model.pitch_estimator;
        let wg = &model.waveform_generator;
        let mut ir_window_f32 = [0.0f32; 512];
        f16_slice_to_f32(&wg.ir_window, &mut ir_window_f32);

        Self {
            fe_conv1: TapMajorConv1d::from_conv(&pe.conv1),
            fe_conv2: TapMajorConv1d::from_conv(&pe.conv2),
            fe_conv3: TapMajorConv1d::from_conv(&pe.conv3),
            fe_conv4: TapMajorConv1d::from_conv(&pe.conv4),
            fe_conv5: TapMajorConv1d::from_conv(&pe.conv5),
            phone_backbone: PreparedStack::from_stack(&pe.backbone),
            pitch_backbone: PreparedStack::from_stack(&pi.backbone),
            vocoder_prenet: PreparedStack::from_stack(&wg.prenet),
            vocoder_ir: PreparedStack::from_stack(&wg.ir_generator),
            vocoder_ap: PreparedStack::from_stack(&wg.aperiodicity_generator),
            vocoder_pf: PreparedStack::from_stack(&wg.post_filter_generator),
            ir_window_f32,
        }
    }
}

// ============================================================================
// Streaming Ring Buffers & States (Zero-Alloc After Init)
// ============================================================================

/// Causal ring buffer storing `K` frames of `C` channels (`[K, C]`).
struct CausalRingBuffer {
    channels: usize,
    kernel_size: usize,
    buf: Vec<f32>,
    write_pos: usize,
}

impl CausalRingBuffer {
    fn new(channels: usize, kernel_size: usize) -> Self {
        Self {
            channels,
            kernel_size,
            buf: vec![0.0f32; kernel_size * channels],
            write_pos: 0,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write_pos = 0;
    }

    /// Pushes one new frame `[C]` and runs causal Conv1d into `out[out_c]`.
    fn push_and_conv1d(&mut self, mode: SimdMode, conv: &TapMajorConv1d, input: &[f32], out: &mut [f32]) {
        let c = self.channels;
        let k = self.kernel_size;
        debug_assert_eq!(input.len(), c);
        debug_assert_eq!(conv.in_c, c);
        debug_assert_eq!(conv.kernel_size, k);

        let w_off = self.write_pos * c;
        self.buf[w_off..w_off + c].copy_from_slice(input);

        if let Some(ref bias) = conv.bias {
            f16_slice_to_f32(bias, out);
        } else {
            out.fill(0.0);
        }

        // Tap 0 = oldest, Tap k-1 = newest (`write_pos`)
        for t in 0..k {
            let slot = (self.write_pos + 1 + t) % k;
            let frame = &self.buf[slot * c..(slot + 1) * c];
            gemv_f16_acc(mode, conv.tap_slice(t), frame, out, conv.out_c, c);
        }

        self.write_pos = (self.write_pos + 1) % k;
    }

    /// Pushes one new frame `[C]` and runs causal depthwise Conv1d into `out[C]`.
    fn push_and_dwconv(&mut self, mode: SimdMode, dw: &TapMajorDwConv, input: &[f32], out: &mut [f32]) {
        let c = self.channels;
        let k = self.kernel_size;
        debug_assert_eq!(input.len(), c);

        let w_off = self.write_pos * c;
        self.buf[w_off..w_off + c].copy_from_slice(input);

        out.copy_from_slice(&dw.bias_f32);
        for t in 0..k {
            let slot = (self.write_pos + 1 + t) % k;
            let frame = &self.buf[slot * c..(slot + 1) * c];
            mul_add_f16_slice(mode, dw.tap_slice(t), frame, out);
        }

        self.write_pos = (self.write_pos + 1) % k;
    }
}

/// 4-way interleaved causal KV cache for one `PhoneExtractor` ConvNeXtBlock.
struct SelfAttnPhaseCache {
    cap: usize,
    /// Per phase `0..4`: flat `[num_heads * cap * head_dim]`
    k_phases: [Vec<f32>; 4],
    v_phases: [Vec<f32>; 4],
    lens: [usize; 4],
    write_pos: [usize; 4],
}

impl SelfAttnPhaseCache {
    fn new(num_heads: usize, head_dim: usize, cap: usize) -> Self {
        let sz = num_heads * cap * head_dim;
        Self {
            cap,
            k_phases: [vec![0.0; sz], vec![0.0; sz], vec![0.0; sz], vec![0.0; sz]],
            v_phases: [vec![0.0; sz], vec![0.0; sz], vec![0.0; sz], vec![0.0; sz]],
            lens: [0; 4],
            write_pos: [0; 4],
        }
    }

    fn reset(&mut self) {
        for p in 0..4 {
            self.k_phases[p].fill(0.0);
            self.v_phases[p].fill(0.0);
            self.lens[p] = 0;
            self.write_pos[p] = 0;
        }
    }
}

/// Pre-allocated streaming state for a `ConvNeXtStack`.
struct ConvNeXtStackState {
    embed_ring: CausalRingBuffer,
    dw_rings: Vec<CausalRingBuffer>,
    self_attn_caches: Vec<SelfAttnPhaseCache>,
    // Reusable scratch vectors (zero allocation per hop)
    x_buf: Vec<f32>,
    norm_buf: Vec<f32>,
    dw_out: Vec<f32>,
    pw_mid: Vec<f32>,
    pw_out: Vec<f32>,
    qkv_buf: Vec<f32>,
    attn_concat: Vec<f32>,
    attn_scores: Vec<f32>,
}

impl ConvNeXtStackState {
    fn new(stack: &ConvNeXtStackWeights) -> Self {
        let in_c = stack.embed.in_channels;
        let c = stack.embed.out_channels;
        let inter = stack.blocks[0].pwconv1.out_features;
        let embed_ring = CausalRingBuffer::new(in_c, stack.embed.kernel_size);
        let dw_rings = stack
            .blocks
            .iter()
            .map(|b| CausalRingBuffer::new(c, b.dwconv.kernel_size))
            .collect();

        let has_self_attn = stack.blocks.iter().any(|b| b.self_attn.is_some());
        let self_attn_caches = if has_self_attn {
            stack
                .blocks
                .iter()
                .map(|b| {
                    let sa = b.self_attn.as_ref().unwrap();
                    SelfAttnPhaseCache::new(
                        sa.num_heads,
                        sa.embed_dim / sa.num_heads,
                        PHONE_SELF_ATTN_KV_LEN,
                    )
                })
                .collect()
        } else {
            Vec::new()
        };

        let max_scores = PHONE_SELF_ATTN_KV_LEN.max(KV_SPEAKER_LEN);
        Self {
            embed_ring,
            dw_rings,
            self_attn_caches,
            x_buf: vec![0.0; c],
            norm_buf: vec![0.0; c],
            dw_out: vec![0.0; c],
            pw_mid: vec![0.0; inter],
            pw_out: vec![0.0; c],
            qkv_buf: vec![0.0; c * 3],
            attn_concat: vec![0.0; c],
            attn_scores: vec![0.0; max_scores],
        }
    }

    fn reset(&mut self) {
        self.embed_ring.reset();
        for r in &mut self.dw_rings {
            r.reset();
        }
        for c in &mut self.self_attn_caches {
            c.reset();
        }
    }

    /// Runs one streaming frame through the `ConvNeXtStack` into `out[C]`.
    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        mode: SimdMode,
        weights: &ConvNeXtStackWeights,
        prepared: &PreparedStack,
        input: &[f32],
        frame_idx: usize,
        cross_kv: Option<&PreprojectedSpeakerKv>,
        cap_kv_to_sinks: bool,
        out: &mut [f32],
    ) {
        let c = weights.embed.out_channels;
        self.embed_ring
            .push_and_conv1d(mode, &prepared.embed, input, &mut self.x_buf);

        if let Some(ref norm) = weights.norm {
            layer_norm_affine_f16_inplace(mode, &mut self.x_buf, &norm.weight, &norm.bias);
        }

        let phase = frame_idx & 3;
        for (blk_idx, blk) in weights.blocks.iter().enumerate() {
            // Optional Multi-Head Self-Attention (PhoneExtractor)
            if let Some(ref sa) = blk.self_attn {
                run_self_attention(
                    mode,
                    sa,
                    &mut self.self_attn_caches[blk_idx],
                    phase,
                    cap_kv_to_sinks,
                    &mut self.x_buf,
                    &mut self.norm_buf,
                    &mut self.qkv_buf,
                    &mut self.attn_scores,
                    &mut self.attn_concat,
                    &mut self.pw_out,
                );
            }

            // Optional Cross-Attention (Vocoder Prenet)
            if let Some(ref ca) = blk.cross_attn {
                let kv = cross_kv.expect("cross_kv required for prenet CrossAttention");
                run_cross_attention(
                    mode,
                    ca,
                    kv,
                    blk_idx,
                    &mut self.x_buf,
                    &mut self.norm_buf,
                    &mut self.qkv_buf[..ca.qk_channels],
                    &mut self.attn_scores[..KV_SPEAKER_LEN],
                    &mut self.attn_concat[..ca.vo_channels],
                    &mut self.pw_out,
                );
            }

            // Causal Depthwise Conv1d
            self.dw_rings[blk_idx].push_and_dwconv(
                mode,
                &prepared.dwconvs[blk_idx],
                &self.x_buf,
                &mut self.dw_out,
            );

            // Parameterless LayerNorm (when !use_ws; affine params were merged into pwconv1)
            let pw1_in: &[f32] = if !weights.use_ws {
                layer_norm_no_affine(mode, &self.dw_out, &mut self.norm_buf);
                &self.norm_buf
            } else {
                &self.dw_out
            };

            // pwconv1 -> GELU(tanh) -> pwconv2 -> residual add
            gemv_f16(
                mode,
                &blk.pwconv1.weight,
                blk.pwconv1.bias.as_deref(),
                pw1_in,
                &mut self.pw_mid,
                blk.pwconv1.out_features,
                c,
            );
            gelu_tanh_inplace(mode, &mut self.pw_mid);
            gemv_f16(
                mode,
                &blk.pwconv2.weight,
                blk.pwconv2.bias.as_deref(),
                &self.pw_mid,
                &mut self.pw_out,
                c,
                blk.pwconv2.in_features,
            );
            add_inplace(mode, &mut self.x_buf, &self.pw_out);
        }

        if let Some(ref final_norm) = weights.final_norm {
            layer_norm_affine_f16_inplace(
                mode,
                &mut self.x_buf,
                &final_norm.weight,
                &final_norm.bias,
            );
        }

        out.copy_from_slice(&self.x_buf);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_self_attention(
    mode: SimdMode,
    sa: &SelfAttentionWeights,
    cache: &mut SelfAttnPhaseCache,
    phase: usize,
    cap_kv_to_sinks: bool,
    x: &mut [f32],
    norm_buf: &mut [f32],
    qkv_buf: &mut [f32],
    scores_buf: &mut [f32],
    attn_concat: &mut [f32],
    out_buf: &mut [f32],
) {
    let embed_dim = sa.embed_dim;
    let num_heads = sa.num_heads;
    let head_dim = embed_dim / num_heads;

    // attn_norm affine params were merged into in_proj; run parameterless LayerNorm
    layer_norm_no_affine(mode, x, norm_buf);

    // in_proj_weight is [num_heads, 3, head_dim, embed_dim] -> [3*embed_dim, embed_dim]
    gemv_f16(
        mode,
        &sa.in_proj_weight,
        Some(&sa.in_proj_bias),
        norm_buf,
        qkv_buf,
        3 * embed_dim,
        embed_dim,
    );

    let eff_cap = if cap_kv_to_sinks {
        PHONE_SELF_ATTN_SINKS.min(cache.cap)
    } else {
        cache.cap
    };
    let write_slot = cache.write_pos[phase].min(eff_cap - 1);
    let new_len = (cache.lens[phase] + 1).min(eff_cap);
    cache.lens[phase] = new_len;
    let mut next_wp = write_slot + 1;
    if cap_kv_to_sinks {
        if next_wp >= eff_cap {
            next_wp = eff_cap - 1;
        }
    } else if next_wp >= cache.cap {
        next_wp = PHONE_SELF_ATTN_SINKS.min(cache.cap - 1);
    }
    cache.write_pos[phase] = next_wp;

    let cap = cache.cap;
    let k_phase = &mut cache.k_phases[phase];
    let v_phase = &mut cache.v_phases[phase];

    for h in 0..num_heads {
        let base = h * 3 * head_dim;
        let q = &qkv_buf[base..base + head_dim];
        let k = &qkv_buf[base + head_dim..base + 2 * head_dim];
        let v = &qkv_buf[base + 2 * head_dim..base + 3 * head_dim];

        let h_off = h * cap * head_dim;
        let slot_off = h_off + write_slot * head_dim;
        k_phase[slot_off..slot_off + head_dim].copy_from_slice(k);
        v_phase[slot_off..slot_off + head_dim].copy_from_slice(v);

        let k_mat = &k_phase[h_off..h_off + new_len * head_dim];
        let v_mat = &v_phase[h_off..h_off + new_len * head_dim];
        let scores = &mut scores_buf[..new_len];

        // Q and K are already pre-scaled by head_dim^(-1/4) in the .bin weights
        gemv_f32(mode, k_mat, q, scores, new_len, head_dim);
        softmax_inplace(scores);
        weighted_sum_f32(
            mode,
            scores,
            v_mat,
            &mut attn_concat[h * head_dim..(h + 1) * head_dim],
            head_dim,
        );
    }

    gemv_f16(
        mode,
        &sa.out_proj.weight,
        sa.out_proj.bias.as_deref(),
        attn_concat,
        out_buf,
        embed_dim,
        embed_dim,
    );
    add_inplace(mode, x, out_buf);
}

#[allow(clippy::too_many_arguments)]
fn run_cross_attention(
    mode: SimdMode,
    ca: &CrossAttentionQOutWeights,
    kv: &PreprojectedSpeakerKv,
    block_idx: usize,
    x: &mut [f32],
    norm_buf: &mut [f32],
    q_buf: &mut [f32],
    scores_buf: &mut [f32],
    attn_concat: &mut [f32],
    out_buf: &mut [f32],
) {
    let num_heads = ca.num_heads;
    let head_qk = ca.qk_channels / num_heads;
    let head_vo = ca.vo_channels / num_heads;

    // attn_norm affine params were merged into q_proj; run parameterless LayerNorm
    layer_norm_no_affine(mode, x, norm_buf);

    gemv_f16(
        mode,
        &ca.q_proj.weight,
        ca.q_proj.bias.as_deref(),
        norm_buf,
        q_buf,
        ca.qk_channels,
        ca.in_q_channels,
    );

    for h in 0..num_heads {
        let q = &q_buf[h * head_qk..(h + 1) * head_qk];
        let k_mat = kv.k_head(block_idx, h);
        let v_mat = kv.v_head(block_idx, h);

        // Q and K are already pre-scaled by head_qk^(-1/4) in the .bin weights
        gemv_f32(mode, k_mat, q, scores_buf, KV_SPEAKER_LEN, head_qk);
        softmax_inplace(scores_buf);
        weighted_sum_f32(
            mode,
            scores_buf,
            v_mat,
            &mut attn_concat[h * head_vo..(h + 1) * head_vo],
            head_vo,
        );
    }

    gemv_f16(
        mode,
        &ca.out_proj.weight,
        ca.out_proj.bias.as_deref(),
        attn_concat,
        out_buf,
        ca.out_channels,
        ca.vo_channels,
    );
    add_inplace(mode, x, out_buf);
}

/// Pre-projected CrossAttention K and V matrices for the currently active speaker.
/// Recomputed in-place (zero allocations) only when `speaker_id` changes.
struct PreprojectedSpeakerKv {
    active_speaker_id: usize,
    has_vq: bool,
    /// `[PRENET_BLOCKS][PRENET_HEADS][KV_SPEAKER_LEN * 32]`
    k: Vec<f32>,
    v: Vec<f32>,
    tok_scratch: [f32; KV_SPEAKER_CHANNELS],
}

impl PreprojectedSpeakerKv {
    const HEAD_DIM: usize = KV_SPEAKER_CHANNELS / PRENET_HEADS; // 32
    const HEAD_STRIDE: usize = KV_SPEAKER_LEN * Self::HEAD_DIM; // 384 * 32 = 12288
    const BLOCK_STRIDE: usize = PRENET_HEADS * Self::HEAD_STRIDE; // 49152

    fn new() -> Self {
        let total = PRENET_BLOCKS * Self::BLOCK_STRIDE;
        Self {
            active_speaker_id: usize::MAX,
            has_vq: false,
            k: vec![0.0f32; total],
            v: vec![0.0f32; total],
            tok_scratch: [0.0; KV_SPEAKER_CHANNELS],
        }
    }

    fn update_for_speaker(&mut self, mode: SimdMode, model: &BeatriceModel, speaker_id: usize) {
        let spk = speaker_id.min(model.speaker_count().saturating_sub(1));
        if self.active_speaker_id == spk {
            return;
        }
        self.active_speaker_id = spk;
        self.has_vq = model.speaker_embeddings.has_populated_vq(spk);

        let spk_kv = model.speaker_embeddings.kv_speaker_embed(spk);
        for tok in 0..KV_SPEAKER_LEN {
            let tok_f16 = &spk_kv[tok * KV_SPEAKER_CHANNELS..(tok + 1) * KV_SPEAKER_CHANNELS];
            f16_slice_to_f32(tok_f16, &mut self.tok_scratch);

            for (b, blk) in model.embedding_setter.blocks.iter().enumerate() {
                for h in 0..PRENET_HEADS {
                    let off =
                        b * Self::BLOCK_STRIDE + h * Self::HEAD_STRIDE + tok * Self::HEAD_DIM;
                    gemv_f16(
                        mode,
                        &blk.k_weights[h],
                        Some(&blk.k_biases[h]),
                        &self.tok_scratch,
                        &mut self.k[off..off + Self::HEAD_DIM],
                        Self::HEAD_DIM,
                        KV_SPEAKER_CHANNELS,
                    );
                    gemv_f16(
                        mode,
                        &blk.v_weights[h],
                        Some(&blk.v_biases[h]),
                        &self.tok_scratch,
                        &mut self.v[off..off + Self::HEAD_DIM],
                        Self::HEAD_DIM,
                        KV_SPEAKER_CHANNELS,
                    );
                }
            }
        }
    }

    #[inline]
    fn k_head(&self, block_idx: usize, head: usize) -> &[f32] {
        let off = block_idx * Self::BLOCK_STRIDE + head * Self::HEAD_STRIDE;
        &self.k[off..off + Self::HEAD_STRIDE]
    }

    #[inline]
    fn v_head(&self, block_idx: usize, head: usize) -> &[f32] {
        let off = block_idx * Self::BLOCK_STRIDE + head * Self::HEAD_STRIDE;
        &self.v[off..off + Self::HEAD_STRIDE]
    }
}

// ============================================================================
// Sub-Pipeline States (Split so Phone & Pitch, and IR vs AP+PF run in parallel!)
// ============================================================================

struct PhoneBranchState {
    in_buf_240: [f32; 240],
    // FeatureExtractor intermediate frame buffers (time-major `[T, C]`)
    c0_out: [f32; 47 * 16],
    c1_out: [f32; 23 * 32],
    c2_out: [f32; 11 * 64],
    c3_out: [f32; 5 * 128],
    c4_out: [f32; 2 * 128],
    c5_out: [f32; 128],
    proj_norm: [f32; 128],
    backbone_out: [f32; 128],
    backbone: ConvNeXtStackState,
}

impl PhoneBranchState {
    fn new(model: &BeatriceModel) -> Self {
        Self {
            in_buf_240: [0.0; 240],
            c0_out: [0.0; 47 * 16],
            c1_out: [0.0; 23 * 32],
            c2_out: [0.0; 11 * 64],
            c3_out: [0.0; 5 * 128],
            c4_out: [0.0; 2 * 128],
            c5_out: [0.0; 128],
            proj_norm: [0.0; 128],
            backbone_out: [0.0; 128],
            backbone: ConvNeXtStackState::new(&model.phone_extractor.backbone),
        }
    }

    fn reset(&mut self) {
        self.in_buf_240.fill(0.0);
        self.backbone.reset();
    }

    #[inline]
    fn push_silence_hop(&mut self, hop_160: &[f32]) {
        self.in_buf_240.copy_within(IN_HOP_LENGTH..240, 0);
        self.in_buf_240[80..240].copy_from_slice(hop_160);
    }

    fn step(
        &mut self,
        mode: SimdMode,
        model: &BeatriceModel,
        prep: &CpuPreparedWeights,
        hop_160: &[f32],
        frame_idx: usize,
        cap_kv_to_sinks: bool,
        phone_out: &mut [f32; PHONE_CHANNELS],
    ) {
        self.in_buf_240.copy_within(IN_HOP_LENGTH..240, 0);
        self.in_buf_240[80..240].copy_from_slice(hop_160);

        // conv0: (1 -> 16, k=10, s=5) on 240 -> 47 frames
        let lut = f16_lut();
        for t in 0..47 {
            let x_slice = &self.in_buf_240[t * 5..t * 5 + 10];
            let dst = &mut self.c0_out[t * 16..(t + 1) * 16];
            for oc in 0..16 {
                let mut sum = 0.0f32;
                let w_row = &model.phone_extractor.conv0.weight[oc * 10..(oc + 1) * 10];
                for k in 0..10 {
                    sum += lut[w_row[k] as usize] * x_slice[k];
                }
                dst[oc] = sum;
            }
        }
        gelu_tanh_inplace(mode, &mut self.c0_out);

        // conv1..conv5 (strided 2, tap-major GEMV + GELU)
        run_strided_conv(mode, &prep.fe_conv1, &self.c0_out, 2, 23, &mut self.c1_out);
        gelu_tanh_inplace(mode, &mut self.c1_out);

        run_strided_conv(mode, &prep.fe_conv2, &self.c1_out, 2, 11, &mut self.c2_out);
        gelu_tanh_inplace(mode, &mut self.c2_out);

        run_strided_conv(mode, &prep.fe_conv3, &self.c2_out, 2, 5, &mut self.c3_out);
        gelu_tanh_inplace(mode, &mut self.c3_out);

        run_strided_conv(mode, &prep.fe_conv4, &self.c3_out, 2, 2, &mut self.c4_out);
        gelu_tanh_inplace(mode, &mut self.c4_out);

        run_strided_conv(mode, &prep.fe_conv5, &self.c4_out, 2, 1, &mut self.c5_out);
        gelu_tanh_inplace(mode, &mut self.c5_out);

        // FeatureProjection.norm (affine weights merged into backbone.embed)
        layer_norm_no_affine(mode, &self.c5_out, &mut self.proj_norm);

        // 20-block ConvNeXt + 4-way interleaved Self-Attention backbone
        self.backbone.step(
            mode,
            &model.phone_extractor.backbone,
            &prep.phone_backbone,
            &self.proj_norm,
            frame_idx,
            None,
            cap_kv_to_sinks,
            &mut self.backbone_out,
        );

        // PhoneExtractor head: GELU -> Conv1d(128, 128, 1)
        gelu_tanh_inplace(mode, &mut self.backbone_out);
        gemv_f16(
            mode,
            &model.phone_extractor.head.weight,
            model.phone_extractor.head.bias.as_deref(),
            &self.backbone_out,
            phone_out,
            PHONE_CHANNELS,
            PHONE_CHANNELS,
        );
    }
}

fn run_strided_conv(
    mode: SimdMode,
    conv: &TapMajorConv1d,
    input: &[f32],
    stride: usize,
    out_frames: usize,
    output: &mut [f32],
) {
    let in_c = conv.in_c;
    let out_c = conv.out_c;
    let k = conv.kernel_size;
    for t in 0..out_frames {
        let dst = &mut output[t * out_c..(t + 1) * out_c];
        dst.fill(0.0);
        for tap in 0..k {
            let src_idx = t * stride + tap;
            let src = &input[src_idx * in_c..(src_idx + 1) * in_c];
            gemv_f16_acc(mode, conv.tap_slice(tap), src, dst, out_c, in_c);
        }
    }
}

struct PitchBranchState {
    feature_extractor: PitchFeatureExtractor,
    instfreq: [f32; 192],
    corr_diff: [f32; 256],
    if_h0: [f32; 192],
    if_h1: [f32; 192],
    cd_h0: [f32; 192],
    cd_h1: [f32; 192],
    backbone_out: [f32; 192],
    backbone: ConvNeXtStackState,
}

impl PitchBranchState {
    fn new(model: &BeatriceModel) -> Self {
        Self {
            feature_extractor: PitchFeatureExtractor::new(),
            instfreq: [0.0; 192],
            corr_diff: [0.0; 256],
            if_h0: [0.0; 192],
            if_h1: [0.0; 192],
            cd_h0: [0.0; 192],
            cd_h1: [0.0; 192],
            backbone_out: [0.0; 192],
            backbone: ConvNeXtStackState::new(&model.pitch_estimator.backbone),
        }
    }

    fn reset(&mut self) {
        self.feature_extractor.reset();
        self.backbone.reset();
    }

    fn step(
        &mut self,
        mode: SimdMode,
        model: &BeatriceModel,
        prep: &CpuPreparedWeights,
        hop_160: &[f32],
        frame_idx: usize,
        logits_out: &mut [f32; PITCH_BINS],
    ) -> f32 {
        let energy = self.feature_extractor.process_hop(
            mode,
            hop_160,
            &mut self.instfreq,
            &mut self.corr_diff,
        );

        let pe = &model.pitch_estimator;
        gemv_f16(
            mode,
            &pe.instfreq_embed_0.weight,
            pe.instfreq_embed_0.bias.as_deref(),
            &self.instfreq,
            &mut self.if_h0,
            192,
            192,
        );
        gelu_tanh_inplace(mode, &mut self.if_h0);
        gemv_f16(
            mode,
            &pe.instfreq_embed_1.weight,
            pe.instfreq_embed_1.bias.as_deref(),
            &self.if_h0,
            &mut self.if_h1,
            192,
            192,
        );

        gemv_f16(
            mode,
            &pe.corr_embed_0.weight,
            pe.corr_embed_0.bias.as_deref(),
            &self.corr_diff,
            &mut self.cd_h0,
            192,
            256,
        );
        gelu_tanh_inplace(mode, &mut self.cd_h0);
        gemv_f16(
            mode,
            &pe.corr_embed_1.weight,
            pe.corr_embed_1.bias.as_deref(),
            &self.cd_h0,
            &mut self.cd_h1,
            192,
            192,
        );

        add_inplace(mode, &mut self.if_h1, &self.cd_h1);
        gelu_tanh_inplace(mode, &mut self.if_h1);

        self.backbone.step(
            mode,
            &pe.backbone,
            &prep.pitch_backbone,
            &self.if_h1,
            frame_idx,
            None,
            false,
            &mut self.backbone_out,
        );

        gemv_f16(
            mode,
            &pe.head.weight,
            pe.head.bias.as_deref(),
            &self.backbone_out,
            logits_out,
            PITCH_BINS,
            192,
        );

        energy
    }
}

// ============================================================================
// Public CpuConverter (implements nextvc_core::StreamingVoiceConverter)
// ============================================================================

/// Native Rust CPU streaming Beatrice v2 voice converter.
///
/// Supports AVX2+FMA+F16C SIMD with verified scalar fallback, zero per-hop heap
/// allocations, low-overhead multi-threading, optional Linux CPU core affinity,
/// and pop-free silence optimization.
pub struct CpuConverter {
    model: Arc<BeatriceModel>,
    prep: CpuPreparedWeights,
    mode: SimdMode,
    config: CpuConfig,
    pool: WorkerPool,
    backend_name: String,

    // Sub-network states
    phone_branch: PhoneBranchState,
    pitch_branch: PitchBranchState,
    prenet_state: ConvNeXtStackState,
    ir_state: ConvNeXtStackState,
    ap_state: ConvNeXtStackState,
    pf_state: ConvNeXtStackState,
    speaker_kv: PreprojectedSpeakerKv,
    auto_pitch: AutoPitchTracker,
    synthesizer: BeatriceSynthesizer,

    // Pre-allocated inter-stage scratch buffers (zero heap alloc in process_hop!)
    phone_raw: [f32; PHONE_CHANNELS],
    phone_norm: [f32; PHONE_CHANNELS],
    vq_sim: [f32; VQ_CODEBOOK_SIZE],
    vq_phone: [f32; PHONE_CHANNELS],
    pitch_logits: [f32; PITCH_BINS],
    cond_phone: [f32; HIDDEN_CHANNELS],
    cond_pfeat: [f32; HIDDEN_CHANNELS],
    cond_x: [f32; HIDDEN_CHANNELS],
    prenet_out: [f32; HIDDEN_CHANNELS],
    ir_hidden: [f32; HIDDEN_CHANNELS],
    ap_hidden: [f32; HIDDEN_CHANNELS],
    pf_hidden: [f32; HIDDEN_CHANNELS],
    ir_out: [f32; 512],
    ap_out: [f32; OUT_HOP_LENGTH],
    pf_out: [f32; 512],
    synth_out: [f32; OUT_HOP_LENGTH],

    // Streaming counters & silence / idle-noise KV hygiene state
    frame_idx: usize,
    vq_topk: usize,
    auto_formant_enabled: bool,
    voiced_ap_scale: f32,
    silence_opt_enabled: bool,
    silent_hops: usize,
    in_deep_sleep: bool,
    wake_fade_pending: bool,
    kv_noise_guard_enabled: bool,
    idle_noise_hops: usize,
    phone_kv_reset_pending: bool,
}

impl CpuConverter {
    /// Creates a new CPU streaming converter for a loaded Beatrice v2 model.
    pub fn new(model: Arc<BeatriceModel>, config: CpuConfig) -> Result<Self> {
        let mode = SimdMode::detect(config.force_scalar);
        let threads = config.threads.clamp(1, 8);
        let pool = WorkerPool::new(threads, config.core_affinity.as_deref());

        if let Some(ref cores) = config.core_affinity {
            if !cores.is_empty() {
                let _ = set_current_thread_affinity(&cores[..1]);
            }
        }

        let prep = CpuPreparedWeights::build(&model);
        let phone_branch = PhoneBranchState::new(&model);
        let pitch_branch = PitchBranchState::new(&model);
        let prenet_state = ConvNeXtStackState::new(&model.waveform_generator.prenet);
        let ir_state = ConvNeXtStackState::new(&model.waveform_generator.ir_generator);
        let ap_state = ConvNeXtStackState::new(&model.waveform_generator.aperiodicity_generator);
        let pf_state = ConvNeXtStackState::new(&model.waveform_generator.post_filter_generator);

        let mut speaker_kv = PreprojectedSpeakerKv::new();
        speaker_kv.update_for_speaker(mode, &model, 0);

        let backend_name = format!("{} ({}T)", mode.backend_label(), threads);

        Ok(Self {
            model,
            prep,
            mode,
            config,
            pool,
            backend_name,
            phone_branch,
            pitch_branch,
            prenet_state,
            ir_state,
            ap_state,
            pf_state,
            speaker_kv,
            auto_pitch: AutoPitchTracker::new(),
            synthesizer: BeatriceSynthesizer::new(),
            phone_raw: [0.0; PHONE_CHANNELS],
            phone_norm: [0.0; PHONE_CHANNELS],
            vq_sim: [0.0; VQ_CODEBOOK_SIZE],
            vq_phone: [0.0; PHONE_CHANNELS],
            pitch_logits: [0.0; PITCH_BINS],
            cond_phone: [0.0; HIDDEN_CHANNELS],
            cond_pfeat: [0.0; HIDDEN_CHANNELS],
            cond_x: [0.0; HIDDEN_CHANNELS],
            prenet_out: [0.0; HIDDEN_CHANNELS],
            ir_hidden: [0.0; HIDDEN_CHANNELS],
            ap_hidden: [0.0; HIDDEN_CHANNELS],
            pf_hidden: [0.0; HIDDEN_CHANNELS],
            ir_out: [0.0; 512],
            ap_out: [0.0; OUT_HOP_LENGTH],
            pf_out: [0.0; 512],
            synth_out: [0.0; OUT_HOP_LENGTH],
            frame_idx: 0,
            vq_topk: DEFAULT_VQ_TOPK,
            auto_formant_enabled: false,
            voiced_ap_scale: DEFAULT_VOICED_AP_SCALE,
            silence_opt_enabled: true,
            silent_hops: 0,
            in_deep_sleep: false,
            wake_fade_pending: false,
            kv_noise_guard_enabled: true,
            idle_noise_hops: 0,
            phone_kv_reset_pending: false,
        })
    }

    /// Returns a shared handle to the loaded `BeatriceModel`.
    #[inline]
    pub fn model(&self) -> &Arc<BeatriceModel> {
        &self.model
    }

    /// Returns the active SIMD execution mode.
    #[inline]
    pub fn simd_mode(&self) -> SimdMode {
        self.mode
    }

    /// Returns the active `CpuConfig`.
    #[inline]
    pub fn cpu_config(&self) -> &CpuConfig {
        &self.config
    }

    /// Configures the kNN-VC top-k neighbor count (`1..=16`, default `4`).
    pub fn set_vq_topk(&mut self, topk: usize) {
        self.vq_topk = topk.clamp(1, 16);
    }

    /// Enables or disables automatic subtle neural formant conditioning on cross-gender
    /// `auto_pitch` shifts (enabled by default).
    pub fn set_auto_formant(&mut self, enabled: bool) {
        self.auto_formant_enabled = enabled;
    }

    /// Configures voiced-only aperiodic fizz scaling (`0.5..=1.0`, default `0.82`; `1.0` disables).
    /// Unvoiced consonants (`unvoiced_proba >= 0.45`) always keep `1.0x` full crispness.
    pub fn set_voiced_ap_scale(&mut self, scale: f32) {
        self.voiced_ap_scale = scale.clamp(0.5, 1.0);
    }

    /// Configures sustained-vowel F0 micro-jitter smoothing (`alpha`, `max_bins`).
    pub fn set_f0_smoothing(&mut self, alpha: f32, max_bins: f32) {
        self.auto_pitch.set_f0_smoothing(alpha, max_bins);
    }

    /// Enables or disables smart silence deep-sleep optimization (enabled by default).
    /// Disable when running exact full-pipeline CPU-vs-GPU numerical parity tests on quiet inputs.
    pub fn set_silence_optimization(&mut self, enabled: bool) {
        self.silence_opt_enabled = enabled;
        if !enabled {
            self.in_deep_sleep = false;
            self.silent_hops = 0;
        }
    }

    /// Enables or disables idle room-noise `PhoneExtractor` KV-cache hygiene (enabled by default).
    pub fn set_kv_noise_guard(&mut self, enabled: bool) {
        self.kv_noise_guard_enabled = enabled;
        if !enabled {
            self.idle_noise_hops = 0;
            self.phone_kv_reset_pending = false;
        }
    }

    /// Resets converter state with a custom synthesizer PRNG seed (useful for exact CPU-vs-GPU parity).
    pub fn reset_with_seed(&mut self, seed: u64) {
        self.reset();
        self.synthesizer.reset_with_seed(seed);
    }

    /// Returns `true` if the converter is currently in low-CPU deep-sleep silence mode.
    #[inline]
    pub fn is_in_silence_sleep(&self) -> bool {
        self.in_deep_sleep
    }

    /// Last-hop diagnostic tensor views (for PyTorch reference parity verification).
    #[inline]
    pub fn last_phone_raw(&self) -> &[f32; PHONE_CHANNELS] {
        &self.phone_raw
    }
    #[inline]
    pub fn last_phone_norm(&self) -> &[f32; PHONE_CHANNELS] {
        &self.phone_norm
    }
    #[inline]
    pub fn last_pitch_logits(&self) -> &[f32; PITCH_BINS] {
        &self.pitch_logits
    }
    #[inline]
    pub fn last_ir_out(&self) -> &[f32; 512] {
        &self.ir_out
    }
    #[inline]
    pub fn last_ap_out(&self) -> &[f32; OUT_HOP_LENGTH] {
        &self.ap_out
    }
    #[inline]
    pub fn last_pf_out(&self) -> &[f32; 512] {
        &self.pf_out
    }
}

impl StreamingVoiceConverter for CpuConverter {
    fn process_hop(
        &mut self,
        input: &[f32],
        params: &ConversionParams,
        output: &mut [f32],
    ) -> Result<()> {
        if input.len() != IN_HOP_LENGTH {
            return Err(NextVCError::InvalidInput(format!(
                "Expected {IN_HOP_LENGTH} input samples per hop, got {}",
                input.len()
            )));
        }
        if output.len() != OUT_HOP_LENGTH {
            return Err(NextVCError::InvalidInput(format!(
                "Expected {OUT_HOP_LENGTH} output samples per hop, got {}",
                output.len()
            )));
        }

        // Compute hop RMS once for both deep-sleep silence and idle room-noise KV hygiene
        let mut sq = 0.0f32;
        for &s in input {
            sq += s * s;
        }
        let hop_rms = (sq / (IN_HOP_LENGTH as f32)).sqrt();

        // --- Smart silence / inactivity optimization ---
        let mut gated_fade_out_hop = false;
        if self.silence_opt_enabled {
            let is_silent = params.silence_gate_active || hop_rms < SILENCE_RMS_THRESHOLD;

            if is_silent {
                self.silent_hops = self.silent_hops.saturating_add(1);
                if self.silent_hops > SILENCE_HANGOVER_HOPS {
                    if !self.in_deep_sleep {
                        // Transition cleanly into deep-sleep after 1.5 s of sustained silence
                        self.phone_branch.backbone.reset();
                        self.pitch_branch.backbone.reset();
                        self.prenet_state.reset();
                        self.ir_state.reset();
                        self.ap_state.reset();
                        self.pf_state.reset();
                        self.auto_pitch.reset_short_term_history();
                        self.synthesizer.clear_ola_buffers();
                        self.in_deep_sleep = true;
                        self.idle_noise_hops = 0;
                        self.phone_kv_reset_pending = false;
                    }
                    self.phone_branch.push_silence_hop(input);
                    self.pitch_branch.feature_extractor.push_silence_hop(input);
                    self.synthesizer.drain_silence_hop(&mut self.synth_out);
                    output.copy_from_slice(&self.synth_out);
                    self.frame_idx = self.frame_idx.wrapping_add(1);
                    return Ok(());
                } else if self.silent_hops == SILENCE_HANGOVER_HOPS {
                    // Final hangover hop before deep-sleep: smoothly cosine-fade to zero
                    gated_fade_out_hop = true;
                }
            } else {
                if self.in_deep_sleep {
                    self.in_deep_sleep = false;
                    self.wake_fade_pending = true;
                }
                self.silent_hops = 0;
            }
        }

        // --- Idle room-noise PhoneExtractor state hygiene (no audio gating!) ---
        // Real microphones have -65..-54 dBFS idle room noise (> -80 dBFS deep-sleep floor).
        // Because `FeatureProjection.norm` (`LayerNorm`) amplifies idle room noise to unit variance,
        // sustained idle noise fills BOTH `PhoneExtractor`'s 20-layer ConvNeXt `dw_rings` (~3.2 s)
        // AND `self_attn_caches` (10.24 s) with full-scale noise activations, garbling opening words.
        // After >= 1.5 s of continuous low-energy noise, flush `phone_branch` once and feed clean
        // digital zeros into `PhoneExtractor` (capping KV growth to the 4 clean silence sinks) so
        // `PhoneExtractor` rests in its exact training-distribution leading-silence steady state.
        // When speech resumes, NO onset reset shock occurs and all 252 speech KV slots are pristine!
        let mut phone_idle_zero = false;
        if self.kv_noise_guard_enabled {
            let is_idle_noise = params.silence_gate_active || hop_rms < IDLE_NOISE_RMS_THRESHOLD;
            if is_idle_noise {
                self.idle_noise_hops = self.idle_noise_hops.saturating_add(1);
                if self.idle_noise_hops >= IDLE_NOISE_HANGOVER_HOPS {
                    if !self.phone_kv_reset_pending {
                        self.phone_branch.reset();
                        self.phone_kv_reset_pending = true;
                    }
                    phone_idle_zero = true;
                }
            } else {
                if self.phone_kv_reset_pending {
                    // Advance write_pos cleanly to slot `PHONE_SELF_ATTN_SINKS` so the 4 clean
                    // silence attention sinks are preserved while speech fills slots `4..256`.
                    for c in &mut self.phone_branch.backbone.self_attn_caches {
                        for p in 0..4 {
                            if c.lens[p] >= PHONE_SELF_ATTN_SINKS {
                                c.write_pos[p] = PHONE_SELF_ATTN_SINKS.min(c.cap - 1);
                            }
                        }
                    }
                    self.phone_kv_reset_pending = false;
                }
                self.idle_noise_hops = 0;
            }
        }

        let spk = (params.speaker_id as usize).min(self.model.speaker_count().saturating_sub(1));
        self.speaker_kv.update_for_speaker(self.mode, &self.model, spk);

        let mode = self.mode;
        let model = &self.model;
        let prep = &self.prep;
        let frame_idx = self.frame_idx;

        // --- Phase A: PhoneExtractor || PitchEstimator in parallel ---
        const ZERO_HOP: [f32; IN_HOP_LENGTH] = [0.0; IN_HOP_LENGTH];
        let phone_in: &[f32] = if phone_idle_zero { &ZERO_HOP } else { input };
        let phone_branch = &mut self.phone_branch;
        let pitch_branch = &mut self.pitch_branch;
        let phone_raw = &mut self.phone_raw;
        let pitch_logits = &mut self.pitch_logits;

        let ((), energy) = self.pool.join(
            || {
                phone_branch.step(
                    mode,
                    model,
                    prep,
                    phone_in,
                    frame_idx,
                    phone_idle_zero,
                    phone_raw,
                );
            },
            || pitch_branch.step(mode, model, prep, input, frame_idx, pitch_logits),
        );

        // --- Pitch decoding & auto/manual semitone shift ---
        let target_avg_pitch_midi = self
            .model
            .manifest
            .voices
            .get(spk)
            .map(|v| v.average_pitch)
            .unwrap_or(60.0);
        let sampled = self.auto_pitch.sample_pitch_with_auto(
            &self.pitch_logits,
            energy,
            target_avg_pitch_midi,
            params,
        );

        // --- VectorQuantizer (kNN-VC top-4) + RMSNorm ---
        let strength = params.conversion_strength.clamp(0.0, 1.0);
        if strength > 0.0 && self.speaker_kv.has_vq {
            l2_normalize(&self.phone_raw, &mut self.phone_norm);
            let codebook = self.model.speaker_embeddings.vq_codebook(spk);
            gemv_f16(
                mode,
                codebook,
                None,
                &self.phone_norm,
                &mut self.vq_sim,
                VQ_CODEBOOK_SIZE,
                PHONE_CHANNELS,
            );

            // Partial top-k selection (zero allocation, supports k in 1..=16)
            let k = self.vq_topk.clamp(1, 16);
            let mut top_idx = [0usize; 16];
            let mut top_val = [f32::NEG_INFINITY; 16];
            for (idx, &sim) in self.vq_sim.iter().enumerate() {
                if sim > top_val[k - 1] {
                    let mut pos = k - 1;
                    while pos > 0 && sim > top_val[pos - 1] {
                        top_val[pos] = top_val[pos - 1];
                        top_idx[pos] = top_idx[pos - 1];
                        pos -= 1;
                    }
                    top_val[pos] = sim;
                    top_idx[pos] = idx;
                }
            }

            let lut = f16_lut();
            self.vq_phone.fill(0.0);
            let inv_k = 1.0 / (k as f32);
            for &ci in &top_idx[..k] {
                let row = &codebook[ci * PHONE_CHANNELS..(ci + 1) * PHONE_CHANNELS];
                for j in 0..PHONE_CHANNELS {
                    self.vq_phone[j] += lut[row[j] as usize] * inv_k;
                }
            }

            if strength >= 0.999 {
                self.phone_norm.copy_from_slice(&self.vq_phone);
            } else {
                let inv_s = 1.0 - strength;
                for j in 0..PHONE_CHANNELS {
                    self.phone_norm[j] = inv_s * self.phone_norm[j] + strength * self.vq_phone[j];
                }
            }
        } else {
            self.phone_norm.copy_from_slice(&self.phone_raw);
        }
        rms_norm_inplace(&mut self.phone_norm);

        // --- Conditioning Embedding Sum + SiLU ---
        let wg = &self.model.waveform_generator;
        gemv_f16(
            mode,
            &wg.embed_phone.weight,
            wg.embed_phone.bias.as_deref(),
            &self.phone_norm,
            &mut self.cond_phone,
            HIDDEN_CHANNELS,
            PHONE_CHANNELS,
        );

        let pfeat = [
            energy,
            sampled.unvoiced_proba,
            sampled.half_pitch_proba,
            sampled.double_pitch_proba,
        ];
        gemv_f16(
            mode,
            &wg.embed_pitch_features.weight,
            wg.embed_pitch_features.bias.as_deref(),
            &pfeat,
            &mut self.cond_pfeat,
            HIDDEN_CHANNELS,
            4,
        );

        // Smooth formant shift interpolation across the 9 bins (-2.0..=+2.0 in 0.5 st steps).
        // When `auto_pitch` shifts upward across genders, add subtle neural formant conditioning
        // (`~+0.5 st`) on top of user's manual formant slider to eliminate masculine chest-formant bleed.
        let auto_fmt = if params.auto_pitch && self.auto_formant_enabled {
            AutoPitchTracker::auto_formant_shift_semitones(self.auto_pitch.last_auto_shift_semitones())
        } else {
            0.0
        };
        let eff_formant = (params.formant_shift + auto_fmt).clamp(-2.0, 2.0);
        let f_pos = (eff_formant + 2.0) * 2.0;
        let f_lo = (f_pos.floor() as usize).min(8);
        let f_hi = (f_lo + 1).min(8);
        let f_frac = f_pos - f_lo as f32;

        let lut = f16_lut();
        let pitch_emb = &wg.embed_quantized_pitch
            [sampled.quantized_pitch * HIDDEN_CHANNELS..(sampled.quantized_pitch + 1) * HIDDEN_CHANNELS];
        let spk_emb = self.model.speaker_embeddings.speaker_embed(spk);
        let fmt_lo = self.model.speaker_embeddings.formant_embed(f_lo);
        let fmt_hi = self.model.speaker_embeddings.formant_embed(f_hi);

        for c in 0..HIDDEN_CHANNELS {
            let fmt_val = if f_lo == f_hi {
                lut[fmt_lo[c] as usize]
            } else {
                lut[fmt_lo[c] as usize] * (1.0 - f_frac) + lut[fmt_hi[c] as usize] * f_frac
            };
            self.cond_x[c] = self.cond_phone[c]
                + self.cond_pfeat[c]
                + lut[pitch_emb[c] as usize]
                + lut[spk_emb[c] as usize]
                + fmt_val;
        }
        silu_inplace(mode, &mut self.cond_x);

        // --- Vocoder Prenet (4 ConvNeXt + CrossAttention blocks) ---
        self.prenet_state.step(
            mode,
            &wg.prenet,
            &self.prep.vocoder_prenet,
            &self.cond_x,
            frame_idx,
            Some(&self.speaker_kv),
            false,
            &mut self.prenet_out,
        );

        // --- Phase B: IR Generator || (Aperiodicity + Post-Filter Generators) in parallel ---
        let prenet_out = &self.prenet_out;
        let ir_state = &mut self.ir_state;
        let ir_hidden = &mut self.ir_hidden;
        let ir_out = &mut self.ir_out;

        let ap_state = &mut self.ap_state;
        let ap_hidden = &mut self.ap_hidden;
        let ap_out = &mut self.ap_out;

        let pf_state = &mut self.pf_state;
        let pf_hidden = &mut self.pf_hidden;
        let pf_out = &mut self.pf_out;

        self.pool.join(
            || {
                ir_state.step(
                    mode,
                    &wg.ir_generator,
                    &prep.vocoder_ir,
                    prenet_out,
                    frame_idx,
                    None,
                    false,
                    ir_hidden,
                );
                silu_inplace(mode, ir_hidden);
                gemv_f16(
                    mode,
                    &wg.ir_generator_post.weight,
                    wg.ir_generator_post.bias.as_deref(),
                    ir_hidden,
                    ir_out,
                    512,
                    HIDDEN_CHANNELS,
                );
            },
            || {
                ap_state.step(
                    mode,
                    &wg.aperiodicity_generator,
                    &prep.vocoder_ap,
                    prenet_out,
                    frame_idx,
                    None,
                    false,
                    ap_hidden,
                );
                silu_inplace(mode, ap_hidden);
                gemv_f16(
                    mode,
                    &wg.aperiodicity_generator_post.weight,
                    wg.aperiodicity_generator_post.bias.as_deref(),
                    ap_hidden,
                    ap_out,
                    OUT_HOP_LENGTH,
                    HIDDEN_CHANNELS,
                );

                pf_state.step(
                    mode,
                    &wg.post_filter_generator,
                    &prep.vocoder_pf,
                    prenet_out,
                    frame_idx,
                    None,
                    false,
                    pf_hidden,
                );
                silu_inplace(mode, pf_hidden);
                gemv_f16(
                    mode,
                    &wg.post_filter_generator_post.weight,
                    wg.post_filter_generator_post.bias.as_deref(),
                    pf_hidden,
                    pf_out,
                    512,
                    HIDDEN_CHANNELS,
                );
            },
        );

        // Suppress residual vocoder aperiodic hiss only on the final fade-out hop into deep sleep,
        // and gently reduce breathy aperiodic fizz on strongly voiced vowels (`unvoiced_proba < 0.45`)
        // while preserving 100% crispness on unvoiced consonants (`/s/`, `/f/`, `/t/`).
        if gated_fade_out_hop && self.silence_opt_enabled {
            self.ap_out.fill(0.0);
        } else if self.voiced_ap_scale < 0.999 && sampled.unvoiced_proba < 0.45 {
            let t = ((sampled.unvoiced_proba - 0.15) / 0.30).clamp(0.0, 1.0);
            let scale = self.voiced_ap_scale + t * (1.0 - self.voiced_ap_scale);
            for v in &mut self.ap_out {
                *v *= scale;
            }
        }

        // --- 24 kHz Pitch-Synchronous IR OLA + Noise OLA + 768-pt FFT Post-Filter ---
        self.synthesizer.synthesize_hop(
            &self.ir_out,
            &self.prep.ir_window_f32,
            &self.ap_out,
            &self.pf_out,
            sampled.f0_hz,
            &mut self.synth_out,
        );

        // Smooth cosine fade-out on final hangover hop into silence sleep (zero click, zero hiss tail!)
        if gated_fade_out_hop {
            for i in 0..OUT_HOP_LENGTH {
                let g = 0.5
                    * (1.0 + (std::f32::consts::PI * (i as f32) / (OUT_HOP_LENGTH as f32)).cos());
                self.synth_out[i] *= g;
            }
        }

        // Smooth cosine fade-in on first hop after waking from deep-sleep silence (zero onset pop!)
        if self.wake_fade_pending {
            self.wake_fade_pending = false;
            for i in 0..WAKE_FADE_SAMPLES {
                let g = 0.5 * (1.0 - (std::f32::consts::PI * (i as f32) / (WAKE_FADE_SAMPLES as f32)).cos());
                self.synth_out[i] *= g;
            }
        }

        output.copy_from_slice(&self.synth_out);
        self.frame_idx = self.frame_idx.wrapping_add(1);
        Ok(())
    }

    fn reset(&mut self) {
        self.phone_branch.reset();
        self.pitch_branch.reset();
        self.prenet_state.reset();
        self.ir_state.reset();
        self.ap_state.reset();
        self.pf_state.reset();
        self.auto_pitch.reset();
        self.synthesizer.reset();
        self.frame_idx = 0;
        self.silent_hops = 0;
        self.in_deep_sleep = false;
        self.wake_fade_pending = false;
        self.idle_noise_hops = 0;
        self.phone_kv_reset_pending = false;
    }

    #[inline]
    fn input_sample_rate(&self) -> u32 {
        IN_SAMPLE_RATE
    }

    #[inline]
    fn output_sample_rate(&self) -> u32 {
        OUT_SAMPLE_RATE
    }

    #[inline]
    fn input_hop_samples(&self) -> usize {
        IN_HOP_LENGTH
    }

    #[inline]
    fn output_hop_samples(&self) -> usize {
        OUT_HOP_LENGTH
    }

    #[inline]
    fn active_backend_name(&self) -> &str {
        &self.backend_name
    }
}
