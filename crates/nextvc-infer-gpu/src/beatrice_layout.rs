use half::f16;
use nextvc_core::{NextVCError, Result};
use nextvc_infer_cpu::{
    BeatriceModel, Conv1dWeights, ConvNeXtStackWeights, EmbeddingSetterWeights, LayerNormWeights,
    LinearWeights, PHONE_SELF_ATTN_KV_LEN,
};

/// Exact verified Beatrice 2.0.0-rc.0 binary file sizes in bytes.
pub const PHONE_EXTRACTOR_BYTES: usize = 7_244_608;
pub const PITCH_ESTIMATOR_BYTES: usize = 3_499_136;
pub const WAVEFORM_GENERATOR_BYTES: usize = 7_921_664;
pub const EMBEDDING_SETTER_BYTES: usize = 264_192;
pub const SPEAKER_FORMANT_TABLE_BYTES: usize = 4_608;
pub const SPEAKER_ENTRY_BYTES: usize = 229_888;

/// Beatrice 2.0.0-rc.0 architectural constants.
pub const IN_SAMPLE_RATE: u32 = 16_000;
pub const OUT_SAMPLE_RATE: u32 = 24_000;
pub const IN_HOP_SAMPLES: usize = 160;
pub const OUT_HOP_SAMPLES: usize = 240;
pub const PHONE_CHANNELS: usize = 128;
pub const PITCH_HIDDEN_CHANNELS: usize = 192;
pub const PITCH_BINS: usize = 448;
pub const PITCH_BINS_PER_OCTAVE: f32 = 96.0;
pub const VOCODER_CHANNELS: usize = 256;
pub const CODEBOOK_SIZE: usize = 512;
pub const KV_LENGTH: usize = 384;
pub const KV_CHANNELS: usize = 128;
pub const NUM_HEADS: usize = 4;
pub const HEAD_DIM: usize = 32;
pub const PRENET_BLOCKS: usize = 4;
pub const PHONE_BLOCKS: usize = 20;
pub const PITCH_BLOCKS: usize = 9;

/// Matches `nextvc_infer_cpu::PHONE_SELF_ATTN_KV_LEN` (128 tokens = 5.12s per phase).
pub const SELF_ATTN_KV_CACHE_LEN: usize = PHONE_SELF_ATTN_KV_LEN;

/// Raw Beatrice 2.0.0-rc.0 model weight byte slices (little-endian IEEE 754 f16).
#[derive(Clone, Copy)]
pub struct BeatriceRawWeights<'a> {
    pub phone_extractor: &'a [u8],
    pub pitch_estimator: &'a [u8],
    pub waveform_generator: &'a [u8],
    pub embedding_setter: &'a [u8],
    pub speaker_embeddings: &'a [u8],
}

impl<'a> BeatriceRawWeights<'a> {
    /// Validates exact file byte counts and returns `n_speakers`.
    pub fn validate(&self) -> Result<usize> {
        if self.phone_extractor.len() != PHONE_EXTRACTOR_BYTES {
            return Err(NextVCError::InvalidModel(format!(
                "phone_extractor.bin size mismatch: got {} bytes, expected {}",
                self.phone_extractor.len(),
                PHONE_EXTRACTOR_BYTES
            )));
        }
        if self.pitch_estimator.len() != PITCH_ESTIMATOR_BYTES {
            return Err(NextVCError::InvalidModel(format!(
                "pitch_estimator.bin size mismatch: got {} bytes, expected {}",
                self.pitch_estimator.len(),
                PITCH_ESTIMATOR_BYTES
            )));
        }
        if self.waveform_generator.len() != WAVEFORM_GENERATOR_BYTES {
            return Err(NextVCError::InvalidModel(format!(
                "waveform_generator.bin size mismatch: got {} bytes, expected {}",
                self.waveform_generator.len(),
                WAVEFORM_GENERATOR_BYTES
            )));
        }
        if self.embedding_setter.len() != EMBEDDING_SETTER_BYTES {
            return Err(NextVCError::InvalidModel(format!(
                "embedding_setter.bin size mismatch: got {} bytes, expected {}",
                self.embedding_setter.len(),
                EMBEDDING_SETTER_BYTES
            )));
        }
        if self.speaker_embeddings.len() < SPEAKER_FORMANT_TABLE_BYTES + SPEAKER_ENTRY_BYTES
            || (self.speaker_embeddings.len() - SPEAKER_FORMANT_TABLE_BYTES) % SPEAKER_ENTRY_BYTES
                != 0
        {
            return Err(NextVCError::InvalidModel(format!(
                "speaker_embeddings.bin invalid size: {} bytes (expected 4608 + n*229888)",
                self.speaker_embeddings.len()
            )));
        }
        Ok((self.speaker_embeddings.len() - SPEAKER_FORMANT_TABLE_BYTES) / SPEAKER_ENTRY_BYTES)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Conv1dOffsets {
    pub w: u32,
    pub b: Option<u32>,
}

#[derive(Debug, Clone, Copy)]
pub struct LayerNormOffsets {
    pub w: u32,
    pub b: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct SelfAttnOffsets {
    pub in_proj_w: u32,
    pub in_proj_b: u32,
    pub out_proj_w: u32,
    pub out_proj_b: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct CrossAttnQOutOffsets {
    pub q_w: u32,
    pub q_b: u32,
    pub out_w: u32,
    pub out_b: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct ConvNeXtBlockOffsets {
    pub self_attn: Option<SelfAttnOffsets>,
    pub cross_attn: Option<CrossAttnQOutOffsets>,
    pub dwconv: Conv1dOffsets,
    pub pwconv1: Conv1dOffsets,
    pub pwconv2: Conv1dOffsets,
}

#[derive(Debug, Clone)]
pub struct ConvNeXtStackOffsets {
    pub embed: Conv1dOffsets,
    pub norm: Option<LayerNormOffsets>,
    pub blocks: Vec<ConvNeXtBlockOffsets>,
    pub final_norm: Option<LayerNormOffsets>,
}

/// Complete element offsets (in `f16` elements) into the unified GPU packed-f16 weight buffer.
#[derive(Debug, Clone)]
pub struct BeatriceWeightOffsets {
    pub fe_convs: [u32; 6],
    pub phone_backbone: ConvNeXtStackOffsets,
    pub phone_head: Conv1dOffsets,

    pub instfreq_embed_0: Conv1dOffsets,
    pub instfreq_embed_1: Conv1dOffsets,
    pub corr_embed_0: Conv1dOffsets,
    pub corr_embed_1: Conv1dOffsets,
    pub pitch_backbone: ConvNeXtStackOffsets,
    pub pitch_head: Conv1dOffsets,

    pub embed_phone: Conv1dOffsets,
    pub embed_quantized_pitch: u32,
    pub embed_pitch_features: Conv1dOffsets,
    pub prenet: ConvNeXtStackOffsets,
    pub ir_gen: ConvNeXtStackOffsets,
    pub ir_post: Conv1dOffsets,
    pub ir_window: u32,
    pub ap_gen: ConvNeXtStackOffsets,
    pub ap_post: Conv1dOffsets,
    pub pf_gen: ConvNeXtStackOffsets,
    pub pf_post: Conv1dOffsets,

    pub vq_codebooks: u32,
    pub embed_speaker: u32,
    pub embed_formant_shift: u32,
    pub n_speakers: usize,
    pub total_f16_elems: usize,
}

struct Cursor {
    pos: u32,
}

impl Cursor {
    fn new(start: u32) -> Self {
        Self { pos: start }
    }

    fn take(&mut self, elems: usize) -> u32 {
        let p = self.pos;
        self.pos += elems as u32;
        p
    }

    fn take_conv(&mut self, in_c: usize, out_c: usize, k: usize, groups: usize, bias: bool) -> Conv1dOffsets {
        let w = self.take(out_c * (in_c / groups) * k);
        let b = if bias { Some(self.take(out_c)) } else { None };
        Conv1dOffsets { w, b }
    }

    fn take_ln(&mut self, c: usize) -> LayerNormOffsets {
        let w = self.take(c);
        let b = self.take(c);
        LayerNormOffsets { w, b }
    }

    #[allow(clippy::too_many_arguments)]
    fn take_stack(
        &mut self,
        in_c: usize,
        c: usize,
        inter: usize,
        n_blocks: usize,
        embed_k: usize,
        k: usize,
        use_ws: bool,
        use_self_attn: bool,
        use_cross_attn: bool,
        kv_c: usize,
    ) -> ConvNeXtStackOffsets {
        let embed = self.take_conv(in_c, c, embed_k, 1, true);
        let norm = if !use_ws { Some(self.take_ln(c)) } else { None };
        let mut blocks = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            let self_attn = if use_self_attn {
                let in_proj_w = self.take(3 * c * c);
                let in_proj_b = self.take(3 * c);
                let out_proj_w = self.take(c * c);
                let out_proj_b = self.take(c);
                Some(SelfAttnOffsets {
                    in_proj_w,
                    in_proj_b,
                    out_proj_w,
                    out_proj_b,
                })
            } else {
                None
            };
            let cross_attn = if use_cross_attn {
                let q_w = self.take(kv_c * c);
                let q_b = self.take(kv_c);
                let out_w = self.take(c * kv_c);
                let out_b = self.take(c);
                Some(CrossAttnQOutOffsets {
                    q_w,
                    q_b,
                    out_w,
                    out_b,
                })
            } else {
                None
            };
            let dwconv = self.take_conv(c, c, k, c, true);
            let pwconv1 = self.take_conv(c, inter, 1, 1, true);
            let pwconv2 = self.take_conv(inter, c, 1, 1, true);
            blocks.push(ConvNeXtBlockOffsets {
                self_attn,
                cross_attn,
                dwconv,
                pwconv1,
                pwconv2,
            });
        }
        let final_norm = if !use_ws { Some(self.take_ln(c)) } else { None };
        ConvNeXtStackOffsets {
            embed,
            norm,
            blocks,
            final_norm,
        }
    }
}

fn build_standard_offsets(n_speakers: usize) -> BeatriceWeightOffsets {
    let mut cur = Cursor::new(0);

    // 1. PhoneExtractor
    let fe_convs = [
        cur.take(16 * 1 * 10),
        cur.take(32 * 16 * 3),
        cur.take(64 * 32 * 3),
        cur.take(128 * 64 * 3),
        cur.take(128 * 128 * 3),
        cur.take(128 * 128 * 2),
    ];
    let phone_backbone = cur.take_stack(128, 128, 384, PHONE_BLOCKS, 9, 17, false, true, false, 0);
    let phone_head = cur.take_conv(128, 128, 1, 1, true);
    debug_assert_eq!(cur.pos as usize * 2, PHONE_EXTRACTOR_BYTES);

    // 2. PitchEstimator
    let pitch_start = cur.pos;
    let instfreq_embed_0 = cur.take_conv(192, 192, 1, 1, true);
    let instfreq_embed_1 = cur.take_conv(192, 192, 1, 1, true);
    let corr_embed_0 = cur.take_conv(256, 192, 1, 1, true);
    let corr_embed_1 = cur.take_conv(192, 192, 1, 1, true);
    let pitch_backbone = cur.take_stack(192, 192, 384, PITCH_BLOCKS, 3, 33, false, false, false, 0);
    let pitch_head = cur.take_conv(192, 448, 1, 1, true);
    debug_assert_eq!((cur.pos - pitch_start) as usize * 2, PITCH_ESTIMATOR_BYTES);

    // 3. WaveformGenerator
    let wg_start = cur.pos;
    let embed_phone = cur.take_conv(128, 256, 1, 1, true);
    let embed_quantized_pitch = cur.take(448 * 256);
    let embed_pitch_features = cur.take_conv(4, 256, 1, 1, true);
    let prenet = cur.take_stack(256, 256, 512, PRENET_BLOCKS, 7, 33, false, false, true, 128);
    let ir_gen = cur.take_stack(256, 256, 512, 2, 3, 33, true, false, false, 0);
    let ir_post = cur.take_conv(256, 512, 1, 1, true);
    let ir_window = cur.take(512);
    let ap_gen = cur.take_stack(256, 256, 512, 1, 3, 33, true, false, false, 0);
    let ap_post = cur.take_conv(256, 240, 1, 1, false);
    let pf_gen = cur.take_stack(256, 256, 512, 1, 3, 33, true, false, false, 0);
    let pf_post = cur.take_conv(256, 512, 1, 1, false);
    debug_assert_eq!((cur.pos - wg_start) as usize * 2, WAVEFORM_GENERATOR_BYTES);

    // 4. Speaker tables (vq_codebooks, embed_speaker, embed_formant_shift)
    let vq_codebooks = cur.take(n_speakers * CODEBOOK_SIZE * PHONE_CHANNELS);
    let embed_speaker = cur.take(n_speakers * VOCODER_CHANNELS);
    let embed_formant_shift = cur.take(9 * VOCODER_CHANNELS);

    BeatriceWeightOffsets {
        fe_convs,
        phone_backbone,
        phone_head,
        instfreq_embed_0,
        instfreq_embed_1,
        corr_embed_0,
        corr_embed_1,
        pitch_backbone,
        pitch_head,
        embed_phone,
        embed_quantized_pitch,
        embed_pitch_features,
        prenet,
        ir_gen,
        ir_post,
        ir_window,
        ap_gen,
        ap_post,
        pf_gen,
        pf_post,
        vq_codebooks,
        embed_speaker,
        embed_formant_shift,
        n_speakers,
        total_f16_elems: cur.pos as usize,
    }
}

/// Packed GPU weight payload (`u32` words holding 2 little-endian `f16` values each),
/// exact tensor offsets, and speaker KV precomputation tables.
pub struct PackedBeatriceWeights {
    pub gpu_weights_u32: Vec<u32>,
    pub offsets: BeatriceWeightOffsets,
    pub ir_window_f32: Vec<f32>,
    pub embedding_setter_f32: Vec<f32>,
    pub speaker_kv_raw_f16: Vec<u16>,
    pub has_vq_per_speaker: Vec<bool>,
    pub target_avg_pitch_midi: Vec<f32>,
}

fn append_le_f16_as_u32(dst: &mut Vec<u32>, bytes: &[u8]) {
    debug_assert_eq!(bytes.len() % 4, 0);
    dst.reserve(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        dst.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
}

fn append_u16_as_u32(dst: &mut Vec<u32>, vals: &[u16]) {
    debug_assert_eq!(vals.len() % 2, 0);
    dst.reserve(vals.len() / 2);
    for pair in vals.chunks_exact(2) {
        dst.push((pair[0] as u32) | ((pair[1] as u32) << 16));
    }
}

fn append_conv_u16(dst: &mut Vec<u32>, c: &Conv1dWeights) {
    append_u16_as_u32(dst, &c.weight);
    if let Some(ref b) = c.bias {
        append_u16_as_u32(dst, b);
    }
}

fn append_linear_u16(dst: &mut Vec<u32>, l: &LinearWeights) {
    append_u16_as_u32(dst, &l.weight);
    if let Some(ref b) = l.bias {
        append_u16_as_u32(dst, b);
    }
}

fn append_ln_u16(dst: &mut Vec<u32>, ln: &LayerNormWeights) {
    append_u16_as_u32(dst, &ln.weight);
    append_u16_as_u32(dst, &ln.bias);
}

fn append_stack_u16(dst: &mut Vec<u32>, s: &ConvNeXtStackWeights) {
    append_conv_u16(dst, &s.embed);
    if let Some(ref n) = s.norm {
        append_ln_u16(dst, n);
    }
    for blk in &s.blocks {
        if let Some(ref sa) = blk.self_attn {
            append_u16_as_u32(dst, &sa.in_proj_weight);
            append_u16_as_u32(dst, &sa.in_proj_bias);
            append_linear_u16(dst, &sa.out_proj);
        }
        if let Some(ref ca) = blk.cross_attn {
            append_linear_u16(dst, &ca.q_proj);
            append_linear_u16(dst, &ca.out_proj);
        }
        append_conv_u16(dst, &blk.dwconv);
        append_linear_u16(dst, &blk.pwconv1);
        append_linear_u16(dst, &blk.pwconv2);
    }
    if let Some(ref fnm) = s.final_norm {
        append_ln_u16(dst, fnm);
    }
}

fn flatten_embedding_setter_f32(es: &EmbeddingSetterWeights) -> Vec<f32> {
    let mut out = Vec::with_capacity(EMBEDDING_SETTER_BYTES / 2);
    for blk in &es.blocks {
        for h in 0..blk.num_heads {
            out.extend(blk.k_weights[h].iter().map(|&b| f16::from_bits(b).to_f32()));
            out.extend(blk.v_weights[h].iter().map(|&b| f16::from_bits(b).to_f32()));
        }
        for h in 0..blk.num_heads {
            out.extend(blk.k_biases[h].iter().map(|&b| f16::from_bits(b).to_f32()));
            out.extend(blk.v_biases[h].iter().map(|&b| f16::from_bits(b).to_f32()));
        }
    }
    out
}

fn transpose_u32_matrix_inplace(buf: &mut [u32], w_f16_off: u32, out_dim: usize, in_dim: usize) {
    debug_assert_eq!(w_f16_off % 2, 0);
    debug_assert_eq!(in_dim % 2, 0);
    let in_u32 = in_dim / 2;
    let start = (w_f16_off / 2) as usize;
    let len = out_dim * in_u32;
    let src = &buf[start..start + len];
    let mut tmp = vec![0u32; len];
    for r in 0..out_dim {
        let row = &src[r * in_u32..(r + 1) * in_u32];
        for k2 in 0..in_u32 {
            tmp[k2 * out_dim + r] = row[k2];
        }
    }
    buf[start..start + len].copy_from_slice(&tmp);
}

fn transpose_stack_linear_weights(gpu_u32: &mut [u32], stack: &ConvNeXtStackOffsets, c: usize, _inter: usize) {
    for blk in &stack.blocks {
        if let Some(sa) = blk.self_attn {
            // 4 heads, each [96, 128] -> transpose each head independently to [64, 96]
            for h in 0..NUM_HEADS {
                let h_off = sa.in_proj_w + (h * 96 * 128) as u32;
                transpose_u32_matrix_inplace(gpu_u32, h_off, 96, 128);
            }
            transpose_u32_matrix_inplace(gpu_u32, sa.out_proj_w, c, 128);
        }
        if let Some(ca) = blk.cross_attn {
            transpose_u32_matrix_inplace(gpu_u32, ca.out_w, c, 128);
        }
    }
}

/// Transposes Attention `in_proj` and `out_proj` weights in-place from `[out_dim, in_dim/2]`
/// to `[in_dim/2, out_dim]` (`u32` packed f16 pairs) so fused attention kernels achieve
/// 100% coalesced cache-line loads with zero reduction barriers, while general Linear layers
/// stay row-major for high-occupancy `4x16` cooperative GEMV.
fn transpose_all_linear_weights_for_gpu(gpu_u32: &mut [u32], o: &BeatriceWeightOffsets) {
    transpose_stack_linear_weights(gpu_u32, &o.phone_backbone, 128, 384);
    transpose_stack_linear_weights(gpu_u32, &o.prenet, 256, 512);
}

/// Packs an already-validated `nextvc_infer_cpu::BeatriceModel` directly into GPU
/// packed-`f16` (`u32`) buffers — zero redundant disk I/O or parsing!
pub fn pack_beatrice_model(model: &BeatriceModel) -> Result<PackedBeatriceWeights> {
    let n_speakers = model.speaker_count();
    let offsets = build_standard_offsets(n_speakers);
    let mut gpu_weights_u32 = Vec::with_capacity(offsets.total_f16_elems / 2);

    // 1. PhoneExtractor
    let pe = &model.phone_extractor;
    append_conv_u16(&mut gpu_weights_u32, &pe.conv0);
    append_conv_u16(&mut gpu_weights_u32, &pe.conv1);
    append_conv_u16(&mut gpu_weights_u32, &pe.conv2);
    append_conv_u16(&mut gpu_weights_u32, &pe.conv3);
    append_conv_u16(&mut gpu_weights_u32, &pe.conv4);
    append_conv_u16(&mut gpu_weights_u32, &pe.conv5);
    append_stack_u16(&mut gpu_weights_u32, &pe.backbone);
    append_conv_u16(&mut gpu_weights_u32, &pe.head);

    // 2. PitchEstimator
    let pi = &model.pitch_estimator;
    append_conv_u16(&mut gpu_weights_u32, &pi.instfreq_embed_0);
    append_conv_u16(&mut gpu_weights_u32, &pi.instfreq_embed_1);
    append_conv_u16(&mut gpu_weights_u32, &pi.corr_embed_0);
    append_conv_u16(&mut gpu_weights_u32, &pi.corr_embed_1);
    append_stack_u16(&mut gpu_weights_u32, &pi.backbone);
    append_conv_u16(&mut gpu_weights_u32, &pi.head);

    // 3. WaveformGenerator
    let wg = &model.waveform_generator;
    append_conv_u16(&mut gpu_weights_u32, &wg.embed_phone);
    append_u16_as_u32(&mut gpu_weights_u32, &wg.embed_quantized_pitch);
    append_conv_u16(&mut gpu_weights_u32, &wg.embed_pitch_features);
    append_stack_u16(&mut gpu_weights_u32, &wg.prenet);
    append_stack_u16(&mut gpu_weights_u32, &wg.ir_generator);
    append_conv_u16(&mut gpu_weights_u32, &wg.ir_generator_post);
    append_u16_as_u32(&mut gpu_weights_u32, &wg.ir_window);
    append_stack_u16(&mut gpu_weights_u32, &wg.aperiodicity_generator);
    append_conv_u16(&mut gpu_weights_u32, &wg.aperiodicity_generator_post);
    append_stack_u16(&mut gpu_weights_u32, &wg.post_filter_generator);
    append_conv_u16(&mut gpu_weights_u32, &wg.post_filter_generator_post);

    // 4. Speaker tables
    let spk = &model.speaker_embeddings;
    append_u16_as_u32(&mut gpu_weights_u32, &spk.vq_codebooks);
    append_u16_as_u32(&mut gpu_weights_u32, &spk.embed_speaker);
    append_u16_as_u32(&mut gpu_weights_u32, &spk.embed_formant_shift);

    if gpu_weights_u32.len() * 2 != offsets.total_f16_elems {
        return Err(NextVCError::InvalidModel(format!(
            "Packed BeatriceModel element mismatch: got {}, expected {}",
            gpu_weights_u32.len() * 2,
            offsets.total_f16_elems
        )));
    }

    transpose_all_linear_weights_for_gpu(&mut gpu_weights_u32, &offsets);

    let ir_window_f32: Vec<f32> = wg.ir_window.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let embedding_setter_f32 = flatten_embedding_setter_f32(&model.embedding_setter);
    let has_vq_per_speaker = (0..n_speakers)
        .map(|s| spk.has_populated_vq(s))
        .collect();
    let target_avg_pitch_midi = (0..n_speakers)
        .map(|s| {
            model
                .manifest
                .voices
                .get(s)
                .map(|v| v.average_pitch)
                .unwrap_or(60.0)
        })
        .collect();

    Ok(PackedBeatriceWeights {
        gpu_weights_u32,
        offsets,
        ir_window_f32,
        embedding_setter_f32,
        speaker_kv_raw_f16: spk.key_value_speaker_embedding.clone(),
        has_vq_per_speaker,
        target_avg_pitch_midi,
    })
}

/// Validates and packs all 5 raw Beatrice 2.0.0-rc.0 `.bin` slices into GPU packed-`f16` buffers.
pub fn pack_beatrice_weights(raw: BeatriceRawWeights<'_>) -> Result<PackedBeatriceWeights> {
    let n_speakers = raw.validate()?;
    let offsets = build_standard_offsets(n_speakers);

    let wg_start = (PHONE_EXTRACTOR_BYTES + PITCH_ESTIMATOR_BYTES) / 2;
    let ir_win_byte_off = (offsets.ir_window as usize - wg_start) * 2;
    let ir_window_f32: Vec<f32> = raw.waveform_generator[ir_win_byte_off..ir_win_byte_off + 1024]
        .chunks_exact(2)
        .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect();

    let spk_vq_elems = n_speakers * CODEBOOK_SIZE * PHONE_CHANNELS;
    let spk_emb_elems = n_speakers * VOCODER_CHANNELS;
    let spk_formant_elems = 9 * VOCODER_CHANNELS;
    let spk_gpu_bytes = (spk_vq_elems + spk_emb_elems + spk_formant_elems) * 2;

    let mut gpu_weights_u32 = Vec::with_capacity(offsets.total_f16_elems / 2);
    append_le_f16_as_u32(&mut gpu_weights_u32, raw.phone_extractor);
    append_le_f16_as_u32(&mut gpu_weights_u32, raw.pitch_estimator);
    append_le_f16_as_u32(&mut gpu_weights_u32, raw.waveform_generator);
    append_le_f16_as_u32(&mut gpu_weights_u32, &raw.speaker_embeddings[..spk_gpu_bytes]);
    transpose_all_linear_weights_for_gpu(&mut gpu_weights_u32, &offsets);

    let embedding_setter_f32: Vec<f32> = raw
        .embedding_setter
        .chunks_exact(2)
        .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect();

    let speaker_kv_raw_f16: Vec<u16> = raw.speaker_embeddings[spk_gpu_bytes..]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();

    let mut has_vq_per_speaker = Vec::with_capacity(n_speakers);
    let vq_bytes_per_spk = CODEBOOK_SIZE * PHONE_CHANNELS * 2;
    for s in 0..n_speakers {
        let slice = &raw.speaker_embeddings[s * vq_bytes_per_spk..(s + 1) * vq_bytes_per_spk];
        let populated = slice
            .chunks_exact(2)
            .any(|c| (u16::from_le_bytes([c[0], c[1]]) & 0x7FFF) != 0);
        has_vq_per_speaker.push(populated);
    }

    Ok(PackedBeatriceWeights {
        gpu_weights_u32,
        offsets,
        ir_window_f32,
        embedding_setter_f32,
        speaker_kv_raw_f16,
        has_vq_per_speaker,
        target_avg_pitch_midi: vec![60.0; n_speakers],
    })
}

/// Precomputes projected `K` and `V` tensors for all 4 Prenet CrossAttention blocks
/// for `speaker_id`.
///
/// Output layout (`f32`):
/// `[block: 4][head: 4][kv_kind: 2 (0=K, 1=V)][token: 384][head_dim: 32]` (`1.57 MB`).
pub fn precompute_speaker_kv(
    embedding_setter_f32: &[f32],
    speaker_kv_raw_f16: &[u16],
    speaker_id: usize,
) -> Vec<f32> {
    let spk_stride = KV_LENGTH * KV_CHANNELS;
    let spk_slice = &speaker_kv_raw_f16[speaker_id * spk_stride..(speaker_id + 1) * spk_stride];
    let spk_f32: Vec<f32> = spk_slice.iter().map(|&bits| f16::from_bits(bits).to_f32()).collect();

    let block_elems = 4 * (HEAD_DIM * KV_CHANNELS * 2) + 4 * (HEAD_DIM * 2); // 33,024
    let out_len = PRENET_BLOCKS * NUM_HEADS * 2 * KV_LENGTH * HEAD_DIM;
    let mut out = vec![0.0f32; out_len];

    for blk in 0..PRENET_BLOCKS {
        let b_base = blk * block_elems;
        let weights_base = b_base;
        let biases_base = b_base + NUM_HEADS * 2 * HEAD_DIM * KV_CHANNELS;

        for h in 0..NUM_HEADS {
            let kw_off = weights_base + h * (2 * HEAD_DIM * KV_CHANNELS);
            let vw_off = kw_off + HEAD_DIM * KV_CHANNELS;
            let kb_off = biases_base + h * (2 * HEAD_DIM);
            let vb_off = kb_off + HEAD_DIM;

            let kw = &embedding_setter_f32[kw_off..kw_off + HEAD_DIM * KV_CHANNELS];
            let vw = &embedding_setter_f32[vw_off..vw_off + HEAD_DIM * KV_CHANNELS];
            let kb = &embedding_setter_f32[kb_off..kb_off + HEAD_DIM];
            let vb = &embedding_setter_f32[vb_off..vb_off + HEAD_DIM];

            let out_k_base = ((blk * NUM_HEADS + h) * 2) * KV_LENGTH * HEAD_DIM;
            let out_v_base = ((blk * NUM_HEADS + h) * 2 + 1) * KV_LENGTH * HEAD_DIM;

            for t in 0..KV_LENGTH {
                let x = &spk_f32[t * KV_CHANNELS..(t + 1) * KV_CHANNELS];
                let ok_off = out_k_base + t * HEAD_DIM;
                let ov_off = out_v_base + t * HEAD_DIM;
                for d in 0..HEAD_DIM {
                    let kw_row = &kw[d * KV_CHANNELS..(d + 1) * KV_CHANNELS];
                    let vw_row = &vw[d * KV_CHANNELS..(d + 1) * KV_CHANNELS];
                    let mut sk = kb[d];
                    let mut sv = vb[d];
                    for c in 0..KV_CHANNELS {
                        let xc = x[c];
                        sk += kw_row[c] * xc;
                        sv += vw_row[c] * xc;
                    }
                    out[ok_off + d] = sk;
                    out[ov_off + d] = sv;
                }
            }
        }
    }

    out
}

/// GPU streaming state layout (offsets in `f32` elements inside the persistent `state` buffer).
#[derive(Debug, Clone)]
pub struct BeatriceStateOffsets {
    pub phone_embed_ring: u32,
    pub phone_dw_rings: [u32; PHONE_BLOCKS],
    pub phone_kv_caches: [u32; PHONE_BLOCKS],

    pub pitch_embed_ring: u32,
    pub pitch_dw_rings: [u32; PITCH_BLOCKS],

    pub resolved_qpitch: u32,
    pub resolved_f0_hz: u32,

    pub prenet_embed_ring: u32,
    pub prenet_dw_rings: [u32; PRENET_BLOCKS],

    pub ir_embed_ring: u32,
    pub ir_dw_rings: [u32; 2],
    pub ap_embed_ring: u32,
    pub ap_dw_ring: u32,
    pub pf_embed_ring: u32,
    pub pf_dw_ring: u32,

    /// 5 short-term stabilizer & seed floats
    /// (`[prev_voiced_q, pending_jump_frames, prev_voiced_cont_bins, pending_seed_q, outlier_streak]`)
    /// placed immediately before `auto_pitch_state` so silence sleep resets them while
    /// preserving the learned speaker baseline in `auto_pitch_state`.
    pub octave_guard_state: u32,
    /// Trailing 4 floats (`[src_pitch_bins_ema, voiced_frames, resolved_auto_formant_shift, outlier_ema]`)
    /// preserved across silence deep-sleep, cleared only on explicit `reset()`.
    pub auto_pitch_state: u32,

    pub total_f32_elems: usize,
}

impl BeatriceStateOffsets {
    pub fn build() -> Self {
        let mut pos = 0u32;
        let mut alloc = |n: usize| -> u32 {
            let p = pos;
            pos += n as u32;
            p
        };

        let phone_embed_ring = alloc(128 * 8);
        let mut phone_dw_rings = [0u32; PHONE_BLOCKS];
        let mut phone_kv_caches = [0u32; PHONE_BLOCKS];
        let kv_per_block = 4 * SELF_ATTN_KV_CACHE_LEN * NUM_HEADS * 2 * HEAD_DIM;
        for b in 0..PHONE_BLOCKS {
            phone_dw_rings[b] = alloc(128 * 16);
            phone_kv_caches[b] = alloc(kv_per_block);
        }

        let pitch_embed_ring = alloc(192 * 2);
        let mut pitch_dw_rings = [0u32; PITCH_BLOCKS];
        for b in 0..PITCH_BLOCKS {
            pitch_dw_rings[b] = alloc(192 * 32);
        }

        let resolved_qpitch = alloc(1);
        let resolved_f0_hz = alloc(1);

        let prenet_embed_ring = alloc(256 * 6);
        let mut prenet_dw_rings = [0u32; PRENET_BLOCKS];
        for b in 0..PRENET_BLOCKS {
            prenet_dw_rings[b] = alloc(256 * 32);
        }

        let ir_embed_ring = alloc(256 * 2);
        let ir_dw_rings = [alloc(256 * 32), alloc(256 * 32)];
        let ap_embed_ring = alloc(256 * 2);
        let ap_dw_ring = alloc(256 * 32);
        let pf_embed_ring = alloc(256 * 2);
        let pf_dw_ring = alloc(256 * 32);
        // Short-term history cleared on silence deep-sleep:
        // [prev_voiced_q, pending_jump_frames, prev_voiced_cont_bins, pending_seed_q]
        let octave_guard_state = alloc(4);
        // Persistent AutoPitchTracker median histogram preserved across silence sleep:
        // [src_median_bins, hist_total, resolved_auto_formant_shift, hist[320] (bins 32..352)]
        let auto_pitch_state = alloc(3 + 320);

        Self {
            phone_embed_ring,
            phone_dw_rings,
            phone_kv_caches,
            pitch_embed_ring,
            pitch_dw_rings,
            resolved_qpitch,
            resolved_f0_hz,
            prenet_embed_ring,
            prenet_dw_rings,
            ir_embed_ring,
            ir_dw_rings,
            ap_embed_ring,
            ap_dw_ring,
            pf_embed_ring,
            pf_dw_ring,
            octave_guard_state,
            auto_pitch_state,
            total_f32_elems: pos as usize,
        }
    }
}
