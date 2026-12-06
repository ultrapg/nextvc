use std::sync::Arc;

use nextvc_core::{ConversionParams, NextVCError, Result, StreamingVoiceConverter};
use nextvc_infer_cpu::{
    BeatriceModel, BeatriceSynthesizer, PitchFeatureExtractor, SimdMode, DEFAULT_VOICED_AP_SCALE,
    IDLE_NOISE_HANGOVER_HOPS, IDLE_NOISE_RMS_THRESHOLD, PHONE_SELF_ATTN_KV_LEN,
    PHONE_SELF_ATTN_SINKS, SILENCE_HANGOVER_HOPS, WAKE_FADE_SAMPLES,
};
use wgpu::util::DeviceExt;

use crate::beatrice_kernels::{
    pack_op_params, BeatricePipelines, HopControl, OpParams, ACT_GELU_TANH, ACT_NONE, ACT_SILU,
    BUF_A, BUF_B, BUF_C, NO_OFFSET, UNIFORM_STRIDE_BYTES,
};
use crate::beatrice_layout::{
    pack_beatrice_model, pack_beatrice_weights, precompute_speaker_kv, BeatriceRawWeights,
    BeatriceStateOffsets, BeatriceWeightOffsets, ConvNeXtStackOffsets, PackedBeatriceWeights,
    IN_HOP_SAMPLES, IN_SAMPLE_RATE, OUT_HOP_SAMPLES, OUT_SAMPLE_RATE,
};
use crate::device::GpuContext;

/// Disjoint multi-lane activation scratch layout (8192 floats = 32 KiB per buffer):
/// - Inputs in `act_a`: `0..240` audio, `256..448` instfreq, `448..704` corr_diff
/// - Lane 0 (PhoneExtractor / Prenet / IR): `act_a[768..1600]`, `act_b[0..1024]`, `act_c[0..512]`
/// - Lane 1 (PitchEstimator / AP):          `act_a[2048..2688]`, `act_b[1024..1664]`, `act_c[512..1024]`
/// - Lane 2 (PF):                           `act_a[3072..3712]`, `act_b[2048..2688]`, `act_c[1024..1536]`
/// - Persistent slots in `act_a`: `4096` phone, `4224` pfeat, `4352` prenet
/// - Output readback in `act_a`: `5120..6385` (`ir[512] + ap[240] + pf[512] + f0_hz[1]`)
const ACT_BUF_FLOATS: usize = 8192;
const INPUT_AUDIO_OFF: u32 = 0;
const INPUT_INSTFREQ_OFF: u32 = 256;
const INPUT_CORR_OFF: u32 = 448;
const INPUT_UPLOAD_FLOATS: usize = 704;

const SLOT_PHONE_OFF: u32 = 4096;
const SLOT_PFEAT_OFF: u32 = 4224;
const SLOT_PRENET_OFF: u32 = 4352;

const OUT_READBACK_OFF: u32 = 5120;
const OUT_IR_OFF: u32 = 5120;
const OUT_AP_OFF: u32 = 5632;
const OUT_PF_OFF: u32 = 5872;
const OUT_F0_OFF: u32 = 6384;
const OUT_READBACK_FLOATS: usize = 512 + 240 + 512 + 2; // + f0_hz + unvoiced_proba

/// Matches `nextvc-infer-cpu` warm conversational hangover (`150` hops = `1.5 s`) and
/// silky cosine wake fade (`128` samples = `5.33 ms` @ 24 kHz).
const SILENCE_RMS_THRESHOLD: f32 = 1.0e-4; // -80 dBFS

#[derive(Debug, Clone, Copy)]
struct LaneScratch {
    work_a: u32,
    work_b: u32,
    res_c: u32,
}

const LANE_0: LaneScratch = LaneScratch {
    work_a: 768,
    work_b: 0,
    res_c: 0,
};
const LANE_1: LaneScratch = LaneScratch {
    work_a: 2048,
    work_b: 1024,
    res_c: 512,
};
const LANE_2: LaneScratch = LaneScratch {
    work_a: 3072,
    work_b: 2048,
    res_c: 1024,
};

#[derive(Debug, Clone, Copy)]
enum KernelKind {
    StridedConv1dGelu,
    LayerNorm,
    CausalConv1dCompute,
    CausalConv1dPush,
    DwConvLn,
    LinearCoop,
    LnLinearCoop,
    CrossAttn,
    VqKnnRmsNorm,
    PitchPostprocess,
    VocoderCondSilu,
    ElementwiseAddAct,
    FusedLnInprojSelfAttn,
    FusedOutprojDwconvLn,
}

#[derive(Debug, Clone, Copy)]
struct ScheduledOp {
    kind: KernelKind,
    uniform_slot: u32,
    wg_x: u32,
}

/// A wave of mutually independent GPU dispatches executed inside ONE `wgpu::ComputePass`
/// (zero pipeline barrier between ops within the same wave!).
type PassWave = Vec<ScheduledOp>;

struct ParamArena {
    params: Vec<OpParams>,
}

impl ParamArena {
    fn new() -> Self {
        Self {
            params: Vec::with_capacity(260),
        }
    }

    fn alloc(&mut self, kind: KernelKind, p: OpParams, wg_x: u32) -> ScheduledOp {
        let slot = self.params.len() as u32;
        self.params.push(p);
        ScheduledOp {
            kind,
            uniform_slot: slot,
            wg_x,
        }
    }
}

/// Builds a sequential list of `PassWave`s for a `ConvNeXtStack` operating strictly within `lane`.
#[allow(clippy::too_many_arguments)]
fn build_stack_waves(
    arena: &mut ParamArena,
    stack: &ConvNeXtStackOffsets,
    in_c: u32,
    c: u32,
    inter: u32,
    embed_k: u32,
    dw_k: u32,
    use_ws: bool,
    lane: LaneScratch,
    src_buf: u32,
    src_off: u32,
    dst_buf: u32,
    dst_off: u32,
    embed_ring: u32,
    dw_rings: &[u32],
    kv_caches: Option<&[u32]>,
) -> Vec<PassWave> {
    let mut waves: Vec<PassWave> = Vec::with_capacity(stack.blocks.len() * 6 + 4);

    // 1. CausalConv1d embed -> work_b
    let embed_op = arena.alloc(
        KernelKind::CausalConv1dCompute,
        OpParams {
            in_dim: in_c,
            out_dim: c,
            kernel_size: embed_k,
            w_offset: stack.embed.w,
            b_offset: stack.embed.b.unwrap_or(NO_OFFSET),
            state_offset: embed_ring,
            in_offset: src_off,
            out_offset: lane.work_b,
            res_offset: NO_OFFSET,
            activation: ACT_NONE,
            src_buf,
            dst_buf: BUF_B,
            ..Default::default()
        },
        c.div_ceil(8),
    );
    waves.push(vec![embed_op]);

    // push_state only reads (src_buf, src_off) and writes embed_ring in `state` —
    // completely independent of the next op reading (BUF_B, lane.work_b) unless src_buf == BUF_B && src_off == lane.work_b!
    let push_op = arena.alloc(
        KernelKind::CausalConv1dPush,
        OpParams {
            in_dim: in_c,
            kernel_size: embed_k,
            state_offset: embed_ring,
            in_offset: src_off,
            src_buf,
            ..Default::default()
        },
        in_c.div_ceil(64),
    );
    let can_fuse_push_with_next =
        !(src_buf == BUF_A && src_off == lane.work_a) && !(src_buf == BUF_B && src_off == lane.work_b);
    let mut pending_push: Option<ScheduledOp> = if can_fuse_push_with_next {
        Some(push_op)
    } else {
        waves.push(vec![push_op]);
        None
    };

    let mut cur_buf = BUF_B;
    let mut cur_off = lane.work_b;

    // 2. Stack input LayerNorm (if !use_ws)
    if let Some(ln) = stack.norm {
        let ln_op = arena.alloc(
            KernelKind::LayerNorm,
            OpParams {
                in_dim: c,
                w_offset: ln.w,
                b_offset: ln.b,
                in_offset: cur_off,
                out_offset: lane.work_a,
                res_offset: NO_OFFSET,
                src_buf: cur_buf,
                dst_buf: BUF_A,
                ..Default::default()
            },
            1,
        );
        let mut w = vec![ln_op];
        if let Some(po) = pending_push.take() {
            w.push(po);
        }
        waves.push(w);
        cur_buf = BUF_A;
        cur_off = lane.work_a;
    }

    // 3. ConvNeXt blocks
    for (blk_idx, blk) in stack.blocks.iter().enumerate() {
        let (other_buf, other_off) = if cur_buf == BUF_A {
            (BUF_B, lane.work_b)
        } else {
            (BUF_A, lane.work_a)
        };

        // 3a. Fused Self-Attention + Fused OutProj/DWConv/LN (PhoneExtractor: 6 passes -> 4 passes!)
        if let Some(sa) = blk.self_attn {
            let kv_state = kv_caches.expect("kv_caches required")[blk_idx];
            let fused_sa = arena.alloc(
                KernelKind::FusedLnInprojSelfAttn,
                OpParams {
                    in_dim: c,
                    out_dim: c,
                    w_offset: sa.in_proj_w,
                    b_offset: sa.in_proj_b,
                    state_offset: kv_state,
                    in_offset: cur_off,
                    out_offset: other_off,
                    res_offset: lane.res_c,
                    src_buf: cur_buf,
                    dst_buf: other_buf,
                    ..Default::default()
                },
                4, // 4 heads
            );
            let mut w = vec![fused_sa];
            if let Some(po) = pending_push.take() {
                w.push(po);
            }
            waves.push(w);

            // Fused out_proj + residual + dwconv + parameterless LN -> cur_buf @ cur_off
            waves.push(vec![arena.alloc(
                KernelKind::FusedOutprojDwconvLn,
                OpParams {
                    in_dim: c,
                    out_dim: c,
                    kernel_size: dw_k,
                    extra_u32: blk.dwconv.b.unwrap_or(NO_OFFSET),
                    w_offset: sa.out_proj_w,
                    b_offset: sa.out_proj_b,
                    aux_offset: blk.dwconv.w,
                    state_offset: dw_rings[blk_idx],
                    in_offset: other_off,
                    out_offset: cur_off,
                    res_offset: lane.res_c,
                    src_buf: other_buf,
                    dst_buf: cur_buf,
                    ..Default::default()
                },
                1,
            )]);

            // pwconv1 + GELU(tanh) -> other_buf @ other_off
            waves.push(vec![arena.alloc(
                KernelKind::LinearCoop,
                OpParams {
                    in_dim: c,
                    out_dim: inter,
                    w_offset: blk.pwconv1.w,
                    b_offset: blk.pwconv1.b.unwrap_or(NO_OFFSET),
                    in_offset: cur_off,
                    out_offset: other_off,
                    res_offset: NO_OFFSET,
                    activation: ACT_GELU_TANH,
                    src_buf: cur_buf,
                    dst_buf: other_buf,
                    ..Default::default()
                },
                inter.div_ceil(16),
            )]);

            // pwconv2 + residual add from act_c[lane.res_c] -> cur_buf @ cur_off
            waves.push(vec![arena.alloc(
                KernelKind::LinearCoop,
                OpParams {
                    in_dim: inter,
                    out_dim: c,
                    w_offset: blk.pwconv2.w,
                    b_offset: blk.pwconv2.b.unwrap_or(NO_OFFSET),
                    in_offset: other_off,
                    out_offset: cur_off,
                    res_offset: lane.res_c,
                    activation: ACT_NONE,
                    src_buf: other_buf,
                    dst_buf: cur_buf,
                    ..Default::default()
                },
                c.div_ceil(16),
            )]);
            continue;
        }

        // 3b. Cross-Attention + Fused OutProj/DWConv/LN (Vocoder Prenet: 6 passes -> 5 passes!)
        if let Some(ca) = blk.cross_attn {
            let fused_q = arena.alloc(
                KernelKind::LnLinearCoop,
                OpParams {
                    in_dim: c,
                    out_dim: 128,
                    w_offset: ca.q_w,
                    b_offset: ca.q_b,
                    in_offset: cur_off,
                    out_offset: other_off,
                    res_offset: lane.res_c,
                    activation: ACT_NONE,
                    src_buf: cur_buf,
                    dst_buf: other_buf,
                    ..Default::default()
                },
                128u32.div_ceil(16),
            );
            let mut w = vec![fused_q];
            if let Some(po) = pending_push.take() {
                w.push(po);
            }
            waves.push(w);

            waves.push(vec![arena.alloc(
                KernelKind::CrossAttn,
                OpParams {
                    extra_u32: blk_idx as u32,
                    in_offset: other_off,
                    out_offset: cur_off,
                    src_buf: other_buf,
                    dst_buf: cur_buf,
                    ..Default::default()
                },
                4,
            )]);

            // Fused out_proj(128->256) + residual + dwconv(k=33) + parameterless LN -> other_buf @ other_off
            waves.push(vec![arena.alloc(
                KernelKind::FusedOutprojDwconvLn,
                OpParams {
                    in_dim: 128,
                    out_dim: c,
                    kernel_size: dw_k,
                    extra_u32: blk.dwconv.b.unwrap_or(NO_OFFSET),
                    w_offset: ca.out_w,
                    b_offset: ca.out_b,
                    aux_offset: blk.dwconv.w,
                    state_offset: dw_rings[blk_idx],
                    in_offset: cur_off,
                    out_offset: other_off,
                    res_offset: lane.res_c,
                    src_buf: cur_buf,
                    dst_buf: other_buf,
                    ..Default::default()
                },
                1,
            )]);

            // pwconv1 + GELU(tanh) -> cur_buf @ cur_off
            waves.push(vec![arena.alloc(
                KernelKind::LinearCoop,
                OpParams {
                    in_dim: c,
                    out_dim: inter,
                    w_offset: blk.pwconv1.w,
                    b_offset: blk.pwconv1.b.unwrap_or(NO_OFFSET),
                    in_offset: other_off,
                    out_offset: cur_off,
                    res_offset: NO_OFFSET,
                    activation: ACT_GELU_TANH,
                    src_buf: other_buf,
                    dst_buf: cur_buf,
                    ..Default::default()
                },
                inter.div_ceil(16),
            )]);

            // pwconv2 + residual add -> other_buf @ other_off
            waves.push(vec![arena.alloc(
                KernelKind::LinearCoop,
                OpParams {
                    in_dim: inter,
                    out_dim: c,
                    w_offset: blk.pwconv2.w,
                    b_offset: blk.pwconv2.b.unwrap_or(NO_OFFSET),
                    in_offset: cur_off,
                    out_offset: other_off,
                    res_offset: lane.res_c,
                    activation: ACT_NONE,
                    src_buf: cur_buf,
                    dst_buf: other_buf,
                    ..Default::default()
                },
                c.div_ceil(16),
            )]);

            cur_buf = other_buf;
            cur_off = other_off;
            continue;
        }

        // 3c. Standard ConvNeXtBlock (PitchEstimator & Vocoder WS-ConvNeXt heads)
        let dw_op = arena.alloc(
            KernelKind::DwConvLn,
            OpParams {
                in_dim: c,
                kernel_size: dw_k,
                w_offset: blk.dwconv.w,
                b_offset: blk.dwconv.b.unwrap_or(NO_OFFSET),
                state_offset: dw_rings[blk_idx],
                in_offset: cur_off,
                out_offset: other_off,
                res_offset: lane.res_c,
                src_buf: cur_buf,
                dst_buf: other_buf,
                flags: if use_ws { 0 } else { 1 },
                ..Default::default()
            },
            1,
        );
        let mut w = vec![dw_op];
        if let Some(po) = pending_push.take() {
            w.push(po);
        }
        waves.push(w);

        // 3d. pwconv1 + GELU(tanh)
        waves.push(vec![arena.alloc(
            KernelKind::LinearCoop,
            OpParams {
                in_dim: c,
                out_dim: inter,
                w_offset: blk.pwconv1.w,
                b_offset: blk.pwconv1.b.unwrap_or(NO_OFFSET),
                in_offset: other_off,
                out_offset: cur_off,
                res_offset: NO_OFFSET,
                activation: ACT_GELU_TANH,
                src_buf: other_buf,
                dst_buf: cur_buf,
                ..Default::default()
            },
            inter.div_ceil(16),
        )]);

        // 3e. pwconv2 + residual add from act_c[lane.res_c]
        waves.push(vec![arena.alloc(
            KernelKind::LinearCoop,
            OpParams {
                in_dim: inter,
                out_dim: c,
                w_offset: blk.pwconv2.w,
                b_offset: blk.pwconv2.b.unwrap_or(NO_OFFSET),
                in_offset: cur_off,
                out_offset: other_off,
                res_offset: lane.res_c,
                activation: ACT_NONE,
                src_buf: cur_buf,
                dst_buf: other_buf,
                ..Default::default()
            },
            c.div_ceil(16),
        )]);

        cur_buf = other_buf;
        cur_off = other_off;
    }

    if let Some(po) = pending_push.take() {
        waves.push(vec![po]);
    }

    // 4. Final LayerNorm (if !use_ws) or move to destination slot
    if let Some(fln) = stack.final_norm {
        waves.push(vec![arena.alloc(
            KernelKind::LayerNorm,
            OpParams {
                in_dim: c,
                w_offset: fln.w,
                b_offset: fln.b,
                in_offset: cur_off,
                out_offset: dst_off,
                res_offset: NO_OFFSET,
                src_buf: cur_buf,
                dst_buf,
                ..Default::default()
            },
            1,
        )]);
    } else if cur_buf != dst_buf || cur_off != dst_off {
        waves.push(vec![arena.alloc(
            KernelKind::ElementwiseAddAct,
            OpParams {
                in_dim: c,
                in_offset: cur_off,
                out_offset: dst_off,
                res_offset: NO_OFFSET,
                activation: ACT_NONE,
                src_buf: cur_buf,
                dst_buf,
                ..Default::default()
            },
            c.div_ceil(64),
        )]);
    }

    waves
}

/// Zips multiple independent wave streams into shared `ComputePass` waves so independent
/// branches execute concurrently in the same Vulkan ComputePass with zero barriers between them!
fn zip_parallel_waves(streams: Vec<Vec<PassWave>>) -> Vec<PassWave> {
    let max_len = streams.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut merged = Vec::with_capacity(max_len);
    for i in 0..max_len {
        let mut wave = Vec::new();
        for s in &streams {
            if let Some(w) = s.get(i) {
                wave.extend_from_slice(w);
            }
        }
        if !wave.is_empty() {
            merged.push(wave);
        }
    }
    merged
}

/// Compiles the full Beatrice v2 (`2.0.0-rc.0`) neural graph into optimized parallel `PassWave`s.
fn compile_beatrice_waves(
    w: &BeatriceWeightOffsets,
    st: &BeatriceStateOffsets,
) -> (Vec<PassWave>, Vec<OpParams>) {
    let mut arena = ParamArena::new();

    // =========================================================================
    // BRANCH A (Lane 0): PhoneExtractor (FeatureExtractor -> 20-block Backbone -> Head -> VQ/RMSNorm)
    // =========================================================================
    let mut phone_waves: Vec<PassWave> = Vec::with_capacity(140);
    let fe_specs: [(u32, u32, u32, u32, u32, u32, u32, u32, u32, u32); 6] = [
        (1, 16, 10, 5, 240, 47, BUF_A, INPUT_AUDIO_OFF, BUF_B, LANE_0.work_b),
        (16, 32, 3, 2, 47, 23, BUF_B, LANE_0.work_b, BUF_A, LANE_0.work_a),
        (32, 64, 3, 2, 23, 11, BUF_A, LANE_0.work_a, BUF_B, LANE_0.work_b),
        (64, 128, 3, 2, 11, 5, BUF_B, LANE_0.work_b, BUF_A, LANE_0.work_a),
        (128, 128, 3, 2, 5, 2, BUF_A, LANE_0.work_a, BUF_B, LANE_0.work_b),
        (128, 128, 2, 2, 2, 1, BUF_B, LANE_0.work_b, BUF_A, LANE_0.work_a),
    ];
    for (idx, &(ic, oc, k, s, in_len, out_len, sb, so, db, doff)) in fe_specs.iter().enumerate() {
        phone_waves.push(vec![arena.alloc(
            KernelKind::StridedConv1dGelu,
            OpParams {
                in_dim: ic,
                out_dim: oc,
                kernel_size: k,
                extra_u32: s,
                w_offset: w.fe_convs[idx],
                b_offset: NO_OFFSET,
                aux_offset: in_len,
                in_offset: so,
                out_offset: doff,
                src_buf: sb,
                dst_buf: db,
                flags: out_len,
                ..Default::default()
            },
            (oc * out_len).div_ceil(64),
        )]);
    }

    // FeatureProjection.norm -> act_a[LANE_0.work_a] (keep BUF_B free for embed output)
    phone_waves.push(vec![arena.alloc(
        KernelKind::LayerNorm,
        OpParams {
            in_dim: 128,
            w_offset: NO_OFFSET,
            b_offset: NO_OFFSET,
            in_offset: LANE_0.work_a,
            out_offset: LANE_0.work_a,
            res_offset: NO_OFFSET,
            src_buf: BUF_A,
            dst_buf: BUF_A,
            ..Default::default()
        },
        1,
    )]);

    phone_waves.extend(build_stack_waves(
        &mut arena,
        &w.phone_backbone,
        128,
        128,
        384,
        9,
        17,
        false,
        LANE_0,
        BUF_A,
        LANE_0.work_a,
        BUF_B,
        LANE_0.work_b,
        st.phone_embed_ring,
        &st.phone_dw_rings,
        Some(&st.phone_kv_caches),
    ));

    phone_waves.push(vec![arena.alloc(
        KernelKind::LinearCoop,
        OpParams {
            in_dim: 128,
            out_dim: 128,
            w_offset: w.phone_head.w,
            b_offset: w.phone_head.b.unwrap_or(NO_OFFSET),
            in_offset: LANE_0.work_b,
            out_offset: LANE_0.work_a,
            res_offset: NO_OFFSET,
            activation: ACT_NONE,
            pre_act: ACT_GELU_TANH,
            src_buf: BUF_B,
            dst_buf: BUF_A,
            ..Default::default()
        },
        128u32.div_ceil(16),
    )]);

    phone_waves.push(vec![arena.alloc(
        KernelKind::VqKnnRmsNorm,
        OpParams {
            in_offset: LANE_0.work_a,
            out_offset: SLOT_PHONE_OFF,
            src_buf: BUF_A,
            dst_buf: BUF_A,
            ..Default::default()
        },
        1,
    )]);

    // =========================================================================
    // BRANCH B (Lane 1, runs IN PARALLEL with PhoneExtractor!): PitchEstimator
    // =========================================================================
    let mut pitch_waves: Vec<PassWave> = Vec::with_capacity(40);

    // instfreq_embed_0 & corr_embed_0 are mutually independent -> SAME ComputePass!
    let if0 = arena.alloc(
        KernelKind::LinearCoop,
        OpParams {
            in_dim: 192,
            out_dim: 192,
            w_offset: w.instfreq_embed_0.w,
            b_offset: w.instfreq_embed_0.b.unwrap_or(NO_OFFSET),
            in_offset: INPUT_INSTFREQ_OFF,
            out_offset: LANE_1.work_b,
            res_offset: NO_OFFSET,
            activation: ACT_GELU_TANH,
            src_buf: BUF_A,
            dst_buf: BUF_B,
            ..Default::default()
        },
        192u32.div_ceil(16),
    );
    let cd0 = arena.alloc(
        KernelKind::LinearCoop,
        OpParams {
            in_dim: 256,
            out_dim: 192,
            w_offset: w.corr_embed_0.w,
            b_offset: w.corr_embed_0.b.unwrap_or(NO_OFFSET),
            in_offset: INPUT_CORR_OFF,
            out_offset: LANE_1.work_a,
            res_offset: NO_OFFSET,
            activation: ACT_GELU_TANH,
            src_buf: BUF_A,
            dst_buf: BUF_A,
            ..Default::default()
        },
        192u32.div_ceil(16),
    );
    pitch_waves.push(vec![if0, cd0]);

    // instfreq_embed_1 -> act_c[LANE_1.res_c]
    pitch_waves.push(vec![arena.alloc(
        KernelKind::LinearCoop,
        OpParams {
            in_dim: 192,
            out_dim: 192,
            w_offset: w.instfreq_embed_1.w,
            b_offset: w.instfreq_embed_1.b.unwrap_or(NO_OFFSET),
            in_offset: LANE_1.work_b,
            out_offset: LANE_1.res_c,
            res_offset: NO_OFFSET,
            activation: ACT_NONE,
            src_buf: BUF_B,
            dst_buf: BUF_C,
            ..Default::default()
        },
        192u32.div_ceil(16),
    )]);

    // corr_embed_1 + h_if (act_c[LANE_1.res_c]) -> act_b[LANE_1.work_b]
    pitch_waves.push(vec![arena.alloc(
        KernelKind::LinearCoop,
        OpParams {
            in_dim: 192,
            out_dim: 192,
            w_offset: w.corr_embed_1.w,
            b_offset: w.corr_embed_1.b.unwrap_or(NO_OFFSET),
            in_offset: LANE_1.work_a,
            out_offset: LANE_1.work_b,
            res_offset: LANE_1.res_c,
            activation: ACT_NONE,
            src_buf: BUF_A,
            dst_buf: BUF_B,
            ..Default::default()
        },
        192u32.div_ceil(16),
    )]);

    // GELU(tanh)(h_if + h_cd) -> act_a[LANE_1.work_a]
    pitch_waves.push(vec![arena.alloc(
        KernelKind::ElementwiseAddAct,
        OpParams {
            in_dim: 192,
            in_offset: LANE_1.work_b,
            out_offset: LANE_1.work_a,
            res_offset: NO_OFFSET,
            activation: ACT_GELU_TANH,
            src_buf: BUF_B,
            dst_buf: BUF_A,
            ..Default::default()
        },
        192u32.div_ceil(64),
    )]);

    pitch_waves.extend(build_stack_waves(
        &mut arena,
        &w.pitch_backbone,
        192,
        192,
        384,
        3,
        33,
        false,
        LANE_1,
        BUF_A,
        LANE_1.work_a,
        BUF_B,
        LANE_1.work_b,
        st.pitch_embed_ring,
        &st.pitch_dw_rings,
        None,
    ));

    pitch_waves.push(vec![arena.alloc(
        KernelKind::LinearCoop,
        OpParams {
            in_dim: 192,
            out_dim: 448,
            w_offset: w.pitch_head.w,
            b_offset: w.pitch_head.b.unwrap_or(NO_OFFSET),
            in_offset: LANE_1.work_b,
            out_offset: LANE_1.work_a,
            res_offset: NO_OFFSET,
            activation: ACT_NONE,
            src_buf: BUF_B,
            dst_buf: BUF_A,
            ..Default::default()
        },
        448u32.div_ceil(16),
    )]);

    pitch_waves.push(vec![arena.alloc(
        KernelKind::PitchPostprocess,
        OpParams {
            in_offset: LANE_1.work_a,
            out_offset: SLOT_PFEAT_OFF,
            res_offset: OUT_F0_OFF,
            src_buf: BUF_A,
            dst_buf: BUF_A,
            ..Default::default()
        },
        1,
    )]);

    // Merge PhoneExtractor || PitchEstimator into shared ComputePass waves!
    let mut waves = zip_parallel_waves(vec![phone_waves, pitch_waves]);

    // =========================================================================
    // STAGE 3: Vocoder Conditioning + Prenet (4 blocks w/ CrossAttn)
    // =========================================================================
    // embed_phone & embed_pitch_features are independent -> SAME ComputePass!
    let emb_phone = arena.alloc(
        KernelKind::LinearCoop,
        OpParams {
            in_dim: 128,
            out_dim: 256,
            w_offset: w.embed_phone.w,
            b_offset: w.embed_phone.b.unwrap_or(NO_OFFSET),
            in_offset: SLOT_PHONE_OFF,
            out_offset: LANE_0.work_b,
            res_offset: NO_OFFSET,
            activation: ACT_NONE,
            src_buf: BUF_A,
            dst_buf: BUF_B,
            ..Default::default()
        },
        256u32.div_ceil(16),
    );
    let emb_pfeat = arena.alloc(
        KernelKind::LinearCoop,
        OpParams {
            in_dim: 4,
            out_dim: 256,
            w_offset: w.embed_pitch_features.w,
            b_offset: w.embed_pitch_features.b.unwrap_or(NO_OFFSET),
            in_offset: SLOT_PFEAT_OFF,
            out_offset: LANE_0.res_c,
            res_offset: NO_OFFSET,
            activation: ACT_NONE,
            src_buf: BUF_A,
            dst_buf: BUF_C,
            ..Default::default()
        },
        256u32.div_ceil(16),
    );
    waves.push(vec![emb_phone, emb_pfeat]);

    waves.push(vec![arena.alloc(
        KernelKind::VocoderCondSilu,
        OpParams {
            in_offset: LANE_0.work_b,
            res_offset: LANE_0.res_c,
            out_offset: LANE_0.work_a,
            src_buf: BUF_B,
            dst_buf: BUF_A,
            ..Default::default()
        },
        256u32.div_ceil(64),
    )]);

    waves.extend(build_stack_waves(
        &mut arena,
        &w.prenet,
        256,
        256,
        512,
        7,
        33,
        false,
        LANE_0,
        BUF_A,
        LANE_0.work_a,
        BUF_A,
        SLOT_PRENET_OFF,
        st.prenet_embed_ring,
        &st.prenet_dw_rings,
        None,
    ));

    // =========================================================================
    // STAGE 4: 3 Parallel Vocoder Synthesis Heads (IR || AP || PF in shared ComputePasses!)
    // =========================================================================
    let mut ir_waves = build_stack_waves(
        &mut arena,
        &w.ir_gen,
        256,
        256,
        512,
        3,
        33,
        true,
        LANE_0,
        BUF_A,
        SLOT_PRENET_OFF,
        BUF_B,
        LANE_0.work_b,
        st.ir_embed_ring,
        &st.ir_dw_rings,
        None,
    );
    ir_waves.push(vec![arena.alloc(
        KernelKind::LinearCoop,
        OpParams {
            in_dim: 256,
            out_dim: 512,
            w_offset: w.ir_post.w,
            b_offset: w.ir_post.b.unwrap_or(NO_OFFSET),
            in_offset: LANE_0.work_b,
            out_offset: OUT_IR_OFF,
            res_offset: NO_OFFSET,
            activation: ACT_NONE,
            pre_act: ACT_SILU,
            src_buf: BUF_B,
            dst_buf: BUF_A,
            ..Default::default()
        },
        512u32.div_ceil(16),
    )]);

    let mut ap_waves = build_stack_waves(
        &mut arena,
        &w.ap_gen,
        256,
        256,
        512,
        3,
        33,
        true,
        LANE_1,
        BUF_A,
        SLOT_PRENET_OFF,
        BUF_B,
        LANE_1.work_b,
        st.ap_embed_ring,
        &[st.ap_dw_ring],
        None,
    );
    ap_waves.push(vec![arena.alloc(
        KernelKind::LinearCoop,
        OpParams {
            in_dim: 256,
            out_dim: 240,
            w_offset: w.ap_post.w,
            b_offset: NO_OFFSET,
            in_offset: LANE_1.work_b,
            out_offset: OUT_AP_OFF,
            res_offset: NO_OFFSET,
            activation: ACT_NONE,
            pre_act: ACT_SILU,
            src_buf: BUF_B,
            dst_buf: BUF_A,
            ..Default::default()
        },
        240u32.div_ceil(16),
    )]);

    let mut pf_waves = build_stack_waves(
        &mut arena,
        &w.pf_gen,
        256,
        256,
        512,
        3,
        33,
        true,
        LANE_2,
        BUF_A,
        SLOT_PRENET_OFF,
        BUF_B,
        LANE_2.work_b,
        st.pf_embed_ring,
        &[st.pf_dw_ring],
        None,
    );
    pf_waves.push(vec![arena.alloc(
        KernelKind::LinearCoop,
        OpParams {
            in_dim: 256,
            out_dim: 512,
            w_offset: w.pf_post.w,
            b_offset: NO_OFFSET,
            in_offset: LANE_2.work_b,
            out_offset: OUT_PF_OFF,
            res_offset: NO_OFFSET,
            activation: ACT_NONE,
            pre_act: ACT_SILU,
            src_buf: BUF_B,
            dst_buf: BUF_A,
            ..Default::default()
        },
        512u32.div_ceil(16),
    )]);

    waves.extend(zip_parallel_waves(vec![ir_waves, ap_waves, pf_waves]));

    (waves, arena.params)
}

/// Genuine GPU-accelerated streaming Beatrice v2 (`2.0.0-rc.0`) voice converter.
///
/// Shares the exact `BeatriceModel`, `PitchFeatureExtractor`, and `BeatriceSynthesizer`
/// with `nextvc-infer-cpu`, executing the full neural network on Vulkan/wgpu in a
/// single `CommandEncoder` + single `queue.submit()` per 10ms hop.
pub struct GpuBeatriceConverter {
    ctx: GpuContext,
    pipelines: BeatricePipelines,
    bind_group: wgpu::BindGroup,
    waves: Vec<PassWave>,
    total_dispatches: usize,
    weight_offsets: BeatriceWeightOffsets,
    state_offsets: BeatriceStateOffsets,

    // Persistent GPU buffers
    speaker_kv_buf: wgpu::Buffer,
    state_buf: wgpu::Buffer,
    act_a_buf: wgpu::Buffer,
    hop_ctrl_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,

    // Speaker KV & VQ metadata
    embedding_setter_f32: Vec<f32>,
    speaker_kv_raw_f16: Vec<u16>,
    has_vq_per_speaker: Vec<bool>,
    target_avg_pitch_midi: Vec<f32>,
    ir_window_f32: [f32; 512],
    active_speaker_id: usize,

    // Shared DSP front/back-end (zero heap allocation in process_hop)
    fe_prev_80: [f32; 80],
    upload_staging: Vec<f32>,
    pitch_extractor: PitchFeatureExtractor,
    synthesizer: BeatriceSynthesizer,
    simd_mode: SimdMode,
    frame_index: u32,

    // Smart silence sleep, idle room-noise KV hygiene & voiced cleanliness state (matching nextvc-infer-cpu)
    silence_opt_enabled: bool,
    kv_noise_guard_enabled: bool,
    voiced_ap_scale: f32,
    silent_hops: usize,
    in_deep_sleep: bool,
    wake_fade_pending: bool,
    idle_noise_hops: usize,
    phone_kv_reset_pending: bool,
    phone_kv_lens: [u32; 4],
    phone_kv_write_pos: [u32; 4],

    backend_label: String,
    vram_bytes: usize,
}

impl GpuBeatriceConverter {
    /// Initializes from an already-validated `nextvc_infer_cpu::BeatriceModel` (recommended).
    pub fn from_model(device_index: usize, model: Arc<BeatriceModel>) -> Result<Self> {
        let ctx = GpuContext::open(device_index)?;
        let packed = pack_beatrice_model(&model)?;
        Self::from_packed(ctx, packed)
    }

    /// Initializes from raw Beatrice `2.0.0-rc.0` byte slices.
    pub fn new(device_index: usize, raw: BeatriceRawWeights<'_>) -> Result<Self> {
        let ctx = GpuContext::open(device_index)?;
        let packed = pack_beatrice_weights(raw)?;
        Self::from_packed(ctx, packed)
    }

    /// Initializes from an already-opened `GpuContext` and raw weight slices.
    pub fn from_context(ctx: GpuContext, raw: BeatriceRawWeights<'_>) -> Result<Self> {
        let packed = pack_beatrice_weights(raw)?;
        Self::from_packed(ctx, packed)
    }

    fn from_packed(ctx: GpuContext, packed: PackedBeatriceWeights) -> Result<Self> {
        let state_offsets = BeatriceStateOffsets::build();
        let (waves, op_params) = compile_beatrice_waves(&packed.offsets, &state_offsets);
        let total_dispatches = waves.iter().map(|w| w.len()).sum();
        let pipelines = BeatricePipelines::new(&ctx);

        let weights_bytes: &[u8] = bytemuck::cast_slice(&packed.gpu_weights_u32);
        let weights_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("beatrice-weights-f16"),
                contents: weights_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });

        let initial_spk_kv = precompute_speaker_kv(
            &packed.embedding_setter_f32,
            &packed.speaker_kv_raw_f16,
            0,
        );
        let spk_kv_bytes: &[u8] = bytemuck::cast_slice(&initial_spk_kv);
        let speaker_kv_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("beatrice-speaker-kv"),
                contents: spk_kv_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });

        let state_bytes_len = (state_offsets.total_f32_elems * 4) as u64;
        let state_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("beatrice-state"),
            size: state_bytes_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let act_bytes_len = (ACT_BUF_FLOATS * 4) as u64;
        let act_a_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("beatrice-act-a"),
            size: act_bytes_len,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let act_b_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("beatrice-act-b"),
            size: act_bytes_len,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let act_c_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("beatrice-act-c"),
            size: act_bytes_len,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let uniform_arena = pack_op_params(&op_params);
        let op_params_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("beatrice-op-params"),
                contents: &uniform_arena,
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let hop_ctrl_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("beatrice-hop-ctrl"),
            size: std::mem::size_of::<HopControl>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let readback_bytes = (OUT_READBACK_FLOATS * 4) as u64;
        let readback_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("beatrice-readback"),
            size: readback_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("beatrice-v2-bg"),
            layout: &pipelines.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: speaker_kv_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: act_a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: act_b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: act_c_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &op_params_buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<OpParams>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: hop_ctrl_buf.as_entire_binding(),
                },
            ],
        });

        let vram_bytes = weights_bytes.len()
            + spk_kv_bytes.len()
            + state_bytes_len as usize
            + (act_bytes_len as usize * 3)
            + uniform_arena.len()
            + readback_bytes as usize;

        let backend_label = format!("GPU ({}: {})", ctx.info.backend_api, ctx.info.name);
        let mut ir_window_f32 = [0.0f32; 512];
        let copy_len = packed.ir_window_f32.len().min(512);
        ir_window_f32[..copy_len].copy_from_slice(&packed.ir_window_f32[..copy_len]);

        let mut converter = Self {
            ctx,
            pipelines,
            bind_group,
            waves,
            total_dispatches,
            weight_offsets: packed.offsets,
            state_offsets,
            speaker_kv_buf,
            state_buf,
            act_a_buf,
            hop_ctrl_buf,
            readback_buf,
            embedding_setter_f32: packed.embedding_setter_f32,
            speaker_kv_raw_f16: packed.speaker_kv_raw_f16,
            has_vq_per_speaker: packed.has_vq_per_speaker,
            target_avg_pitch_midi: packed.target_avg_pitch_midi,
            ir_window_f32,
            active_speaker_id: 0,
            fe_prev_80: [0.0; 80],
            upload_staging: vec![0.0; INPUT_UPLOAD_FLOATS],
            pitch_extractor: PitchFeatureExtractor::new(),
            synthesizer: BeatriceSynthesizer::new(),
            simd_mode: SimdMode::detect(false),
            frame_index: 0,
            silence_opt_enabled: true,
            kv_noise_guard_enabled: true,
            voiced_ap_scale: DEFAULT_VOICED_AP_SCALE,
            silent_hops: 0,
            in_deep_sleep: false,
            wake_fade_pending: false,
            idle_noise_hops: 0,
            phone_kv_reset_pending: false,
            phone_kv_lens: [0; 4],
            phone_kv_write_pos: [0; 4],
            backend_label,
            vram_bytes,
        };
        converter.clear_gpu_state();
        Ok(converter)
    }

    /// Approximate GPU buffer memory footprint in bytes.
    pub fn vram_usage_bytes(&self) -> usize {
        self.vram_bytes
    }

    /// Number of Vulkan ComputePasses recorded into the single CommandEncoder per hop (`1`).
    pub fn compute_pass_count(&self) -> usize {
        1
    }

    /// Total WGSL kernel dispatches per hop across all parallel ComputePasses.
    pub fn scheduled_dispatch_count(&self) -> usize {
        self.total_dispatches
    }

    /// Exposes the underlying `GpuContext` (for diagnostics and device-loss testing).
    pub fn gpu_context(&self) -> &GpuContext {
        &self.ctx
    }

    /// Enables or disables automatic silence deep-sleep (disable for deterministic parity tests).
    pub fn set_silence_optimization(&mut self, enabled: bool) {
        self.silence_opt_enabled = enabled;
        if !enabled {
            self.silent_hops = 0;
            self.in_deep_sleep = false;
            self.wake_fade_pending = false;
        }
    }

    /// Enables or disables idle room-noise `PhoneExtractor` KV hygiene (matching `CpuConverter::set_kv_noise_guard`).
    pub fn set_kv_noise_guard(&mut self, enabled: bool) {
        self.kv_noise_guard_enabled = enabled;
        if !enabled {
            self.idle_noise_hops = 0;
            self.phone_kv_reset_pending = false;
        }
    }

    /// Sets voiced-only aperiodic noise scaling (`0.5..=1.0`, default [`DEFAULT_VOICED_AP_SCALE`])
    /// matching [`nextvc_infer_cpu::CpuConverter::set_voiced_ap_scale`].
    pub fn set_voiced_ap_scale(&mut self, scale: f32) {
        self.voiced_ap_scale = scale.clamp(0.5, 1.0);
    }

    /// Returns true if currently in zero-GPU-submit silence sleep mode.
    pub fn is_in_silence_sleep(&self) -> bool {
        self.in_deep_sleep
    }

    /// Resets all streaming state and sets a deterministic noise PRNG seed (for CPU-vs-GPU parity).
    pub fn reset_with_seed(&mut self, seed: u64) {
        self.fe_prev_80.fill(0.0);
        self.pitch_extractor.reset();
        self.synthesizer.reset_with_seed(seed);
        self.frame_index = 0;
        self.silent_hops = 0;
        self.in_deep_sleep = false;
        self.wake_fade_pending = false;
        self.idle_noise_hops = 0;
        self.phone_kv_reset_pending = false;
        self.phone_kv_lens = [0; 4];
        self.phone_kv_write_pos = [0; 4];
        self.clear_gpu_state();
    }

    fn clear_gpu_state(&mut self) {
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("beatrice-reset-state"),
            });
        encoder.clear_buffer(&self.state_buf, 0, None);
        self.ctx.queue.submit(Some(encoder.finish()));
    }

    /// Clears ONLY `PhoneExtractor` GPU state (`phone_embed_ring`, all 20 `phone_dw_rings`,
    /// and all 20 `phone_kv_caches`), matching `PhoneBranchState::reset()` during idle room-noise
    /// hygiene while leaving `PitchEstimator`, `WaveformGenerator`, and `AutoPitchTracker` 100% warm!
    fn clear_gpu_phone_branch_state(&mut self) {
        self.fe_prev_80.fill(0.0);
        self.phone_kv_lens = [0; 4];
        self.phone_kv_write_pos = [0; 4];
        let phone_bytes = (self.state_offsets.pitch_embed_ring as u64) * 4;
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("beatrice-reset-phone-branch"),
            });
        encoder.clear_buffer(&self.state_buf, 0, Some(phone_bytes));
        self.ctx.queue.submit(Some(encoder.finish()));
    }

    /// Clears neural ring/KV states for silence deep-sleep while preserving the tracked
    /// `AutoPitchTracker` baseline (matching `CpuConverter` silence sleep behavior).
    fn clear_gpu_neural_state_preserve_auto_pitch(&mut self) {
        let neural_bytes = (self.state_offsets.auto_pitch_state as u64) * 4;
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("beatrice-sleep-state"),
            });
        encoder.clear_buffer(&self.state_buf, 0, Some(neural_bytes));
        self.ctx.queue.submit(Some(encoder.finish()));
    }

    fn ensure_speaker_loaded(&mut self, speaker_id: usize) {
        let clamped = speaker_id.min(self.weight_offsets.n_speakers.saturating_sub(1));
        if clamped != self.active_speaker_id {
            let kv = precompute_speaker_kv(
                &self.embedding_setter_f32,
                &self.speaker_kv_raw_f16,
                clamped,
            );
            self.ctx
                .queue
                .write_buffer(&self.speaker_kv_buf, 0, bytemuck::cast_slice(&kv));
            self.active_speaker_id = clamped;
        }
    }

    fn pipeline_for(&self, kind: KernelKind) -> &wgpu::ComputePipeline {
        match kind {
            KernelKind::StridedConv1dGelu => &self.pipelines.strided_conv1d_f16_gelu,
            KernelKind::LayerNorm => &self.pipelines.layer_norm_f16,
            KernelKind::CausalConv1dCompute => &self.pipelines.causal_conv1d_f16_compute,
            KernelKind::CausalConv1dPush => &self.pipelines.causal_conv1d_push_state,
            KernelKind::DwConvLn => &self.pipelines.dwconv_ln_f16_step,
            KernelKind::LinearCoop => &self.pipelines.linear_f16_coop,
            KernelKind::LnLinearCoop => &self.pipelines.ln_linear_f16_coop,
            KernelKind::CrossAttn => &self.pipelines.cross_attn_step,
            KernelKind::VqKnnRmsNorm => &self.pipelines.vq_knn_rmsnorm,
            KernelKind::PitchPostprocess => &self.pipelines.pitch_postprocess,
            KernelKind::VocoderCondSilu => &self.pipelines.vocoder_cond_silu,
            KernelKind::ElementwiseAddAct => &self.pipelines.elementwise_add_act,
            KernelKind::FusedLnInprojSelfAttn => &self.pipelines.fused_ln_inproj_self_attn_f16,
            KernelKind::FusedOutprojDwconvLn => &self.pipelines.fused_outproj_dwconv_ln_f16,
        }
    }

    /// Runs the single-encoder GPU neural pass and returns `(ir[512], ap[240], pf[512], f0_hz)`.
    pub fn run_neural_hop(
        &mut self,
        input: &[f32],
        params: &ConversionParams,
        ir_out: &mut [f32; 512],
        ap_out: &mut [f32; 240],
        pf_out: &mut [f32; 512],
    ) -> Result<f32> {
        self.run_neural_hop_with_phone_input(input, input, false, params, ir_out, ap_out, pf_out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_neural_hop_with_phone_input(
        &mut self,
        phone_input: &[f32],
        pitch_input: &[f32],
        cap_kv_to_sinks: bool,
        params: &ConversionParams,
        ir_out: &mut [f32; 512],
        ap_out: &mut [f32; 240],
        pf_out: &mut [f32; 512],
    ) -> Result<f32> {
        if phone_input.len() != IN_HOP_SAMPLES || pitch_input.len() != IN_HOP_SAMPLES {
            return Err(NextVCError::InvalidInput(format!(
                "Expected {IN_HOP_SAMPLES} input samples, got {}",
                pitch_input.len()
            )));
        }
        if self.ctx.is_device_lost() {
            return Err(NextVCError::Inference(
                self.ctx
                    .last_error_message()
                    .unwrap_or_else(|| "Vulkan GPU device lost".to_string()),
            ));
        }

        self.ensure_speaker_loaded(params.speaker_id as usize);

        // 1. Prepare 240-sample FeatureExtractor window + shared CPU PitchFeatureExtractor
        self.upload_staging[0..80].copy_from_slice(&self.fe_prev_80);
        self.upload_staging[80..240].copy_from_slice(phone_input);
        self.fe_prev_80.copy_from_slice(&phone_input[80..160]);

        let mut instfreq = [0.0f32; 192];
        let mut corr_diff = [0.0f32; 256];
        let energy_now = self.pitch_extractor.process_hop(
            self.simd_mode,
            pitch_input,
            &mut instfreq,
            &mut corr_diff,
        );
        self.upload_staging[INPUT_INSTFREQ_OFF as usize..INPUT_INSTFREQ_OFF as usize + 192]
            .copy_from_slice(&instfreq);
        self.upload_staging[INPUT_CORR_OFF as usize..INPUT_CORR_OFF as usize + 256]
            .copy_from_slice(&corr_diff);

        // Advance host-tracked sink-preserving KV indices matching `CpuConverter::run_self_attention`
        let phase = (self.frame_index & 3) as usize;
        let cap = PHONE_SELF_ATTN_KV_LEN as u32;
        let sinks = (PHONE_SELF_ATTN_SINKS as u32).min(cap);
        let eff_cap = if cap_kv_to_sinks { sinks } else { cap };
        let kv_write_slot = self.phone_kv_write_pos[phase].min(eff_cap - 1);
        let kv_valid_len = (self.phone_kv_lens[phase] + 1).min(eff_cap);
        self.phone_kv_lens[phase] = kv_valid_len;
        let mut next_wp = kv_write_slot + 1;
        if cap_kv_to_sinks {
            if next_wp >= eff_cap {
                next_wp = eff_cap - 1;
            }
        } else if next_wp >= cap {
            next_wp = sinks.min(cap - 1);
        }
        self.phone_kv_write_pos[phase] = next_wp;

        let has_vq = self
            .has_vq_per_speaker
            .get(self.active_speaker_id)
            .copied()
            .unwrap_or(false);
        let target_avg_pitch_midi = self
            .target_avg_pitch_midi
            .get(self.active_speaker_id)
            .copied()
            .unwrap_or(60.0);

        let hop_ctrl = HopControl {
            frame_index: self.frame_index,
            speaker_id: self.active_speaker_id as u32,
            has_vq: if has_vq { 1 } else { 0 },
            auto_pitch_enabled: if params.auto_pitch { 1 } else { 0 },
            pitch_shift_semitones: params.pitch_semitones.clamp(-24.0, 24.0),
            formant_shift: params.formant_shift.clamp(-2.0, 2.0),
            conversion_strength: params.conversion_strength.clamp(0.0, 1.0),
            energy_now,
            vq_codebooks_offset: self.weight_offsets.vq_codebooks,
            embed_speaker_offset: self.weight_offsets.embed_speaker,
            embed_formant_offset: self.weight_offsets.embed_formant_shift,
            embed_qpitch_offset: self.weight_offsets.embed_quantized_pitch,
            resolved_qpitch_state: self.state_offsets.resolved_qpitch,
            resolved_f0_state: self.state_offsets.resolved_f0_hz,
            target_avg_pitch_midi,
            auto_pitch_state: self.state_offsets.auto_pitch_state,
            kv_write_slot,
            kv_valid_len,
            _pad0: 0,
            _pad1: 0,
        };

        // 2. Upload tiny per-hop inputs (64 B control + 2.75 KB features)
        self.ctx
            .queue
            .write_buffer(&self.hop_ctrl_buf, 0, bytemuck::bytes_of(&hop_ctrl));
        self.ctx.queue.write_buffer(
            &self.act_a_buf,
            0,
            bytemuck::cast_slice(&self.upload_staging),
        );

        // 3. Record ALL parallel ComputePass waves into ONE CommandEncoder and ONE ComputePass!
        //    wgpu tracks STORAGE_READ_WRITE hazards across dispatches within a ComputePass,
        //    avoiding 127 redundant ComputePass setup/teardown cycles on CPU & Mesa ANV.
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("beatrice-v2-hop"),
            });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            let mut last_kind: Option<KernelKind> = None;
            for wave in &self.waves {
                for op in wave {
                    if last_kind.map(|k| std::mem::discriminant(&k) != std::mem::discriminant(&op.kind)).unwrap_or(true) {
                        pass.set_pipeline(self.pipeline_for(op.kind));
                        last_kind = Some(op.kind);
                    }
                    let dyn_offset = op.uniform_slot * (UNIFORM_STRIDE_BYTES as u32);
                    pass.set_bind_group(0, &self.bind_group, &[dyn_offset]);
                    pass.dispatch_workgroups(op.wg_x, 1, 1);
                }
            }
        }

        // Copy only the 1,265 output floats (ir + ap + pf + f0_hz) to staging buffer
        encoder.copy_buffer_to_buffer(
            &self.act_a_buf,
            (OUT_READBACK_OFF as u64) * 4,
            &self.readback_buf,
            0,
            (OUT_READBACK_FLOATS as u64) * 4,
        );

        // 4. Single queue submit + single poll!
        self.ctx.queue.submit(Some(encoder.finish()));

        let slice = self.readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.ctx.device.poll(wgpu::Maintain::Wait);

        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                return Err(NextVCError::Inference(format!(
                    "GPU readback map_async failed: {e}"
                )));
            }
            Err(_) => {
                return Err(NextVCError::Inference(
                    "GPU readback callback channel closed unexpectedly".to_string(),
                ));
            }
        }

        let (f0_hz, unvoiced_proba) = {
            let view = slice.get_mapped_range();
            let data: &[f32] = bytemuck::cast_slice(&view);
            ir_out.copy_from_slice(&data[0..512]);
            ap_out.copy_from_slice(&data[512..752]);
            pf_out.copy_from_slice(&data[752..1264]);
            (data[1264], data[1265])
        };
        self.readback_buf.unmap();

        // Mirror `CpuConverter` smooth voiced-only aperiodic fizz reduction (`unvoiced_proba < 0.45`)
        if self.voiced_ap_scale < 0.999 && unvoiced_proba < 0.45 {
            let t = ((unvoiced_proba - 0.15) / 0.30).clamp(0.0, 1.0);
            let scale = self.voiced_ap_scale + t * (1.0 - self.voiced_ap_scale);
            for v in ap_out.iter_mut() {
                *v *= scale;
            }
        }

        if self.ctx.is_device_lost() {
            return Err(NextVCError::Inference(
                self.ctx
                    .last_error_message()
                    .unwrap_or_else(|| "Vulkan GPU device lost during hop".to_string()),
            ));
        }

        self.frame_index = self.frame_index.wrapping_add(1);
        Ok(f0_hz)
    }
}

impl StreamingVoiceConverter for GpuBeatriceConverter {
    fn process_hop(
        &mut self,
        input: &[f32],
        params: &ConversionParams,
        output: &mut [f32],
    ) -> Result<()> {
        if input.len() != IN_HOP_SAMPLES {
            return Err(NextVCError::InvalidInput(format!(
                "Expected {IN_HOP_SAMPLES} input samples, got {}",
                input.len()
            )));
        }
        if output.len() != OUT_HOP_SAMPLES {
            return Err(NextVCError::InvalidInput(format!(
                "Expected {OUT_HOP_SAMPLES} output samples, got {}",
                output.len()
            )));
        }

        // Compute hop RMS once for both deep-sleep silence and idle room-noise KV hygiene
        let mut sq = 0.0f32;
        for &s in input {
            sq += s * s;
        }
        let hop_rms = (sq / (IN_HOP_SAMPLES as f32)).sqrt();

        // Smart silence / inactivity optimization: stay 100% warm across 1.5 s conversational pauses,
        // then smoothly fade out and skip GPU submits during sustained silence!
        let mut gated_fade_out_hop = false;
        if self.silence_opt_enabled {
            let is_silent = params.silence_gate_active || hop_rms < SILENCE_RMS_THRESHOLD;

            if is_silent {
                self.silent_hops = self.silent_hops.saturating_add(1);
                if self.silent_hops > SILENCE_HANGOVER_HOPS {
                    if !self.in_deep_sleep {
                        self.clear_gpu_neural_state_preserve_auto_pitch();
                        self.synthesizer.clear_ola_buffers();
                        self.in_deep_sleep = true;
                        self.phone_kv_lens = [0; 4];
                        self.phone_kv_write_pos = [0; 4];
                        self.idle_noise_hops = 0;
                        self.phone_kv_reset_pending = false;
                    }
                    self.fe_prev_80.copy_from_slice(&input[80..160]);
                    self.pitch_extractor.push_silence_hop(input);
                    let mut synth_out = [0.0f32; OUT_HOP_SAMPLES];
                    self.synthesizer.drain_silence_hop(&mut synth_out);
                    output.copy_from_slice(&synth_out);
                    self.frame_index = self.frame_index.wrapping_add(1);
                    return Ok(());
                } else if self.silent_hops == SILENCE_HANGOVER_HOPS {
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

        // Idle room-noise PhoneExtractor state hygiene (matching CpuConverter bit-for-bit, zero audio gating!)
        let mut phone_idle_zero = false;
        if self.kv_noise_guard_enabled {
            let is_idle_noise = params.silence_gate_active || hop_rms < IDLE_NOISE_RMS_THRESHOLD;
            if is_idle_noise {
                self.idle_noise_hops = self.idle_noise_hops.saturating_add(1);
                if self.idle_noise_hops >= IDLE_NOISE_HANGOVER_HOPS {
                    if !self.phone_kv_reset_pending {
                        self.clear_gpu_phone_branch_state();
                        self.phone_kv_reset_pending = true;
                    }
                    phone_idle_zero = true;
                }
            } else {
                if self.phone_kv_reset_pending {
                    let sinks = (PHONE_SELF_ATTN_SINKS as u32)
                        .min((PHONE_SELF_ATTN_KV_LEN as u32) - 1);
                    for p in 0..4 {
                        if self.phone_kv_lens[p] >= PHONE_SELF_ATTN_SINKS as u32 {
                            self.phone_kv_write_pos[p] = sinks;
                        }
                    }
                    self.phone_kv_reset_pending = false;
                }
                self.idle_noise_hops = 0;
            }
        }

        const ZERO_HOP: [f32; IN_HOP_SAMPLES] = [0.0; IN_HOP_SAMPLES];
        let phone_in: &[f32] = if phone_idle_zero { &ZERO_HOP } else { input };

        let mut ir = [0.0f32; 512];
        let mut ap = [0.0f32; 240];
        let mut pf = [0.0f32; 512];
        let f0_hz = self.run_neural_hop_with_phone_input(
            phone_in,
            input,
            phone_idle_zero,
            params,
            &mut ir,
            &mut ap,
            &mut pf,
        )?;

        // Suppress residual vocoder aperiodic hiss only on the final fade-out hop into deep sleep,
        // keeping natural breath and consonant tails untouched across normal conversational pauses.
        if gated_fade_out_hop && self.silence_opt_enabled {
            ap.fill(0.0);
        }

        let mut synth_out = [0.0f32; OUT_HOP_SAMPLES];
        self.synthesizer
            .synthesize_hop(&ir, &self.ir_window_f32, &ap, &pf, f0_hz, &mut synth_out);

        if gated_fade_out_hop {
            for i in 0..OUT_HOP_SAMPLES {
                let g = 0.5
                    * (1.0
                        + (std::f32::consts::PI * (i as f32) / (OUT_HOP_SAMPLES as f32)).cos());
                synth_out[i] *= g;
            }
        }

        if self.wake_fade_pending {
            self.wake_fade_pending = false;
            for i in 0..WAKE_FADE_SAMPLES {
                let g = 0.5
                    * (1.0
                        - (std::f32::consts::PI * (i as f32) / (WAKE_FADE_SAMPLES as f32)).cos());
                synth_out[i] *= g;
            }
        }
        output.copy_from_slice(&synth_out);

        Ok(())
    }

    fn reset(&mut self) {
        self.fe_prev_80.fill(0.0);
        self.pitch_extractor.reset();
        self.synthesizer.reset();
        self.frame_index = 0;
        self.silent_hops = 0;
        self.in_deep_sleep = false;
        self.wake_fade_pending = false;
        self.idle_noise_hops = 0;
        self.phone_kv_reset_pending = false;
        self.phone_kv_lens = [0; 4];
        self.phone_kv_write_pos = [0; 4];
        self.clear_gpu_state();
    }

    fn input_sample_rate(&self) -> u32 {
        IN_SAMPLE_RATE
    }

    fn output_sample_rate(&self) -> u32 {
        OUT_SAMPLE_RATE
    }

    fn input_hop_samples(&self) -> usize {
        IN_HOP_SAMPLES
    }

    fn output_hop_samples(&self) -> usize {
        OUT_HOP_SAMPLES
    }

    fn active_backend_name(&self) -> &str {
        &self.backend_label
    }
}
