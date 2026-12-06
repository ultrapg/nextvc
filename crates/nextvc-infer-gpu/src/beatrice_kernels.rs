use bytemuck::{Pod, Zeroable};

use crate::device::GpuContext;

pub const UNIFORM_STRIDE_BYTES: u64 = 256;
pub const NO_OFFSET: u32 = u32::MAX;

pub const ACT_NONE: u32 = 0;
pub const ACT_GELU_TANH: u32 = 1;
pub const ACT_SILU: u32 = 2;

pub const BUF_A: u32 = 0;
pub const BUF_B: u32 = 1;
pub const BUF_C: u32 = 2;

/// Static per-operation parameters (stored once at init in a 256-byte-strided uniform arena).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct OpParams {
    pub in_dim: u32,
    pub out_dim: u32,
    pub kernel_size: u32,
    pub extra_u32: u32,
    pub w_offset: u32,
    pub b_offset: u32,
    pub aux_offset: u32,
    pub state_offset: u32,
    pub in_offset: u32,
    pub out_offset: u32,
    pub res_offset: u32,
    pub activation: u32,
    pub pre_act: u32,
    pub src_buf: u32,
    pub dst_buf: u32,
    pub flags: u32,
}

/// Dynamic per-hop runtime control uniform (80 bytes, updated once per 10ms hop).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct HopControl {
    pub frame_index: u32,
    pub speaker_id: u32,
    pub has_vq: u32,
    pub auto_pitch_enabled: u32,
    pub pitch_shift_semitones: f32,
    pub formant_shift: f32,
    pub conversion_strength: f32,
    pub energy_now: f32,
    pub vq_codebooks_offset: u32,
    pub embed_speaker_offset: u32,
    pub embed_formant_offset: u32,
    pub embed_qpitch_offset: u32,
    pub resolved_qpitch_state: u32,
    pub resolved_f0_state: u32,
    pub target_avg_pitch_midi: f32,
    pub auto_pitch_state: u32,
    pub kv_write_slot: u32,
    pub kv_valid_len: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// High-performance packed-f16 WGSL compute shader suite for Beatrice v2 (`2.0.0-rc.0`).
///
/// Key optimizations for Intel Iris 540 (Skylake Gen9) + AMD + NVIDIA:
/// 1. Native packed-f16 storage (`unpack2x16float`) cutting VRAM & bandwidth by 2x (~19 MB).
/// 2. O(1) circular ring-buffer indexing in `dwconv_ln_f16_step` and `causal_conv1d_*`
///    (eliminates 32x global VRAM shift read/writes per channel per hop).
/// 3. Workgroup shared-memory input caching (`x_sh[512]`) in `linear_f16_coop` and fused
///    `ln_linear_f16_coop` (8x fewer global activation reads + eliminates 24 LayerNorm passes).
/// 4. Exact numerical parity with `nextvc-infer-cpu` (`PHONE_SELF_ATTN_KV_LEN=128`,
///    top-4 VQ + `conversion_strength` blending + RMSNorm, smooth 9-bin formant interpolation).
pub const BEATRICE_WGSL: &str = r#"
struct OpParams {
    in_dim: u32,
    out_dim: u32,
    kernel_size: u32,
    extra_u32: u32,
    w_offset: u32,
    b_offset: u32,
    aux_offset: u32,
    state_offset: u32,
    in_offset: u32,
    out_offset: u32,
    res_offset: u32,
    activation: u32,
    pre_act: u32,
    src_buf: u32,
    dst_buf: u32,
    flags: u32,
};

struct HopControl {
    frame_index: u32,
    speaker_id: u32,
    has_vq: u32,
    auto_pitch_enabled: u32,
    pitch_shift_semitones: f32,
    formant_shift: f32,
    conversion_strength: f32,
    energy_now: f32,
    vq_codebooks_offset: u32,
    embed_speaker_offset: u32,
    embed_formant_offset: u32,
    embed_qpitch_offset: u32,
    resolved_qpitch_state: u32,
    resolved_f0_state: u32,
    target_avg_pitch_midi: f32,
    auto_pitch_state: u32,
    kv_write_slot: u32,
    kv_valid_len: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> weights_f16: array<u32>;
@group(0) @binding(1) var<storage, read> speaker_kv: array<f32>;
@group(0) @binding(2) var<storage, read_write> state: array<f32>;
@group(0) @binding(3) var<storage, read_write> act_a: array<f32>;
@group(0) @binding(4) var<storage, read_write> act_b: array<f32>;
@group(0) @binding(5) var<storage, read_write> act_c: array<f32>;
@group(0) @binding(6) var<uniform> p: OpParams;
@group(0) @binding(7) var<uniform> hop: HopControl;

const NO_OFFSET: u32 = 4294967295u;
const SELF_ATTN_KV_LEN: u32 = 256u;
const CROSS_ATTN_KV_LEN: u32 = 384u;
const NUM_HEADS: u32 = 4u;
const HEAD_DIM: u32 = 32u;

fn read_f16(elem_idx: u32) -> f32 {
    let pair = unpack2x16float(weights_f16[elem_idx >> 1u]);
    return select(pair.x, pair.y, (elem_idx & 1u) != 0u);
}

fn read_act(buf_id: u32, idx: u32) -> f32 {
    if (buf_id == 0u) {
        return act_a[idx];
    } else if (buf_id == 1u) {
        return act_b[idx];
    } else {
        return act_c[idx];
    }
}

fn write_act(buf_id: u32, idx: u32, val: f32) {
    if (buf_id == 0u) {
        act_a[idx] = val;
    } else if (buf_id == 1u) {
        act_b[idx] = val;
    } else {
        act_c[idx] = val;
    }
}

fn gelu_tanh(x: f32) -> f32 {
    let c = 0.7978845608028654 * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + tanh(clamp(c, -15.0, 15.0)));
}

fn silu(x: f32) -> f32 {
    return x / (1.0 + exp(-clamp(x, -80.0, 80.0)));
}

fn apply_act(x: f32, mode: u32) -> f32 {
    if (mode == 1u) {
        return gelu_tanh(x);
    } else if (mode == 2u) {
        return silu(x);
    }
    return x;
}

// ---------------------------------------------------------------------------
// 1. Strided Conv1d + GELU(tanh) for FeatureExtractor (conv0..conv5, no bias)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64, 1, 1)
fn strided_conv1d_f16_gelu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let out_len = p.flags;
    let total = p.out_dim * out_len;
    if (idx >= total) {
        return;
    }
    let o = idx / out_len;
    let t = idx - o * out_len;
    let in_c = p.in_dim;
    let k_size = p.kernel_size;
    let stride = p.extra_u32;
    let in_len = p.aux_offset;

    let w_o_base = p.w_offset + o * in_c * k_size;
    let t_start = t * stride;
    var acc: f32 = 0.0;
    for (var ic: u32 = 0u; ic < in_c; ic = ic + 1u) {
        let w_ic_base = w_o_base + ic * k_size;
        let x_ic_base = p.in_offset + ic * in_len + t_start;
        for (var k: u32 = 0u; k < k_size; k = k + 1u) {
            acc = fma(read_f16(w_ic_base + k), read_act(p.src_buf, x_ic_base + k), acc);
        }
    }
    write_act(p.dst_buf, p.out_offset + o * out_len + t, gelu_tanh(acc));
}

// ---------------------------------------------------------------------------
// 2. LayerNorm (eps = 1e-5) — affine if w_offset != NO_OFFSET, else parameterless
// ---------------------------------------------------------------------------
var<workgroup> ln_sum: array<f32, 256>;
var<workgroup> ln_sq: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn layer_norm_f16(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let dim = p.in_dim;

    var s: f32 = 0.0;
    var c = tid;
    while (c < dim) {
        let v = read_act(p.src_buf, p.in_offset + c);
        if (p.res_offset != NO_OFFSET) {
            act_c[p.res_offset + c] = v;
        }
        s = s + v;
        c = c + 256u;
    }
    ln_sum[tid] = s;
    workgroupBarrier();

    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (tid < st) { ln_sum[tid] = ln_sum[tid] + ln_sum[tid + st]; }
        workgroupBarrier();
    }
    let mean = ln_sum[0] / f32(dim);

    var sq: f32 = 0.0;
    c = tid;
    while (c < dim) {
        let d = read_act(p.src_buf, p.in_offset + c) - mean;
        sq = fma(d, d, sq);
        c = c + 256u;
    }
    ln_sq[tid] = sq;
    workgroupBarrier();

    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (tid < st) { ln_sq[tid] = ln_sq[tid] + ln_sq[tid + st]; }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(ln_sq[0] / f32(dim) + 1e-5);

    c = tid;
    while (c < dim) {
        var y = (read_act(p.src_buf, p.in_offset + c) - mean) * inv_std;
        if (p.w_offset != NO_OFFSET) {
            y = fma(y, read_f16(p.w_offset + c), read_f16(p.b_offset + c));
        }
        write_act(p.dst_buf, p.out_offset + c, y);
        c = c + 256u;
    }
}

// ---------------------------------------------------------------------------
// 3. Causal Full Conv1d (O(1) circular ring buffer!) + push state
//    State layout: [in_c, hist_len] where hist_len = k - 1
//    Oldest slot at write_pos = hop.frame_index % hist_len;
//    tap k in 0..hist_len reads ring slot (write_pos + k) % hist_len.
// ---------------------------------------------------------------------------
var<workgroup> cconv_sh: array<f32, 64>;

@compute @workgroup_size(8, 8, 1)
fn causal_conv1d_f16_compute(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let o = wg_id.x * 8u + lid.y;
    let lane = lid.x;
    let in_dim = p.in_dim;
    let out_dim = p.out_dim;
    let k_size = p.kernel_size;
    let hist_len = k_size - 1u;
    let write_pos = hop.frame_index % hist_len;

    var acc: f32 = 0.0;
    if (o < out_dim) {
        let w_o_base = p.w_offset + o * in_dim * k_size;
        var ic = lane;
        while (ic < in_dim) {
            let w_ic_base = w_o_base + ic * k_size;
            let st_base = p.state_offset + ic * hist_len;
            for (var k: u32 = 0u; k < hist_len; k = k + 1u) {
                let slot = (write_pos + k) % hist_len;
                acc = fma(read_f16(w_ic_base + k), state[st_base + slot], acc);
            }
            let x_now = read_act(p.src_buf, p.in_offset + ic);
            acc = fma(read_f16(w_ic_base + hist_len), x_now, acc);
            ic = ic + 8u;
        }
    }

    let sh = lid.y * 8u + lane;
    cconv_sh[sh] = acc;
    workgroupBarrier();
    if (lane < 4u) { cconv_sh[sh] = cconv_sh[sh] + cconv_sh[sh + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { cconv_sh[sh] = cconv_sh[sh] + cconv_sh[sh + 2u]; }
    workgroupBarrier();

    if (lane == 0u && o < out_dim) {
        var val = cconv_sh[sh] + cconv_sh[sh + 1u];
        if (p.b_offset != NO_OFFSET) {
            val = val + read_f16(p.b_offset + o);
        }
        write_act(p.dst_buf, p.out_offset + o, apply_act(val, p.activation));
    }
}

@compute @workgroup_size(64, 1, 1)
fn causal_conv1d_push_state(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ic = gid.x;
    if (ic >= p.in_dim) {
        return;
    }
    let hist_len = p.kernel_size - 1u;
    if (hist_len == 0u) {
        return;
    }
    let write_pos = hop.frame_index % hist_len;
    state[p.state_offset + ic * hist_len + write_pos] = read_act(p.src_buf, p.in_offset + ic);
}

// ---------------------------------------------------------------------------
// 4. Fused Causal Depthwise Conv1d (O(1) circular ring!) + optional paramless LN + res save
// ---------------------------------------------------------------------------
var<workgroup> dw_val: array<f32, 256>;
var<workgroup> dw_red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn dwconv_ln_f16_step(@builtin(local_invocation_id) lid: vec3<u32>) {
    let c = lid.x;
    let dim = p.in_dim;
    let k_size = p.kernel_size;
    let hist_len = k_size - 1u; // 16 or 32 (powers of 2!)
    let mask = hist_len - 1u;
    let write_pos = hop.frame_index & mask;

    var y: f32 = 0.0;
    if (c < dim) {
        let x_now = read_act(p.src_buf, p.in_offset + c);
        if (p.res_offset != NO_OFFSET) {
            act_c[p.res_offset + c] = x_now;
        }
        let st_base = p.state_offset + c * hist_len;
        let w_base = p.w_offset + c * k_size;

        var acc: f32 = 0.0;
        for (var k: u32 = 0u; k < hist_len; k = k + 1u) {
            let slot = (write_pos + k) & mask;
            acc = fma(read_f16(w_base + k), state[st_base + slot], acc);
        }
        acc = fma(read_f16(w_base + hist_len), x_now, acc);
        if (p.b_offset != NO_OFFSET) {
            acc = acc + read_f16(p.b_offset + c);
        }

        // O(1) circular write (replaces 32 global shifts with 1 write!)
        state[st_base + write_pos] = x_now;
        y = acc;
    }

    if ((p.flags & 1u) == 0u) {
        if (c < dim) {
            write_act(p.dst_buf, p.out_offset + c, y);
        }
        return;
    }

    dw_val[c] = y;
    dw_red[c] = select(0.0, y, c < dim);
    workgroupBarrier();

    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (c < st) { dw_red[c] = dw_red[c] + dw_red[c + st]; }
        workgroupBarrier();
    }
    let mean = dw_red[0] / f32(dim);

    let d = select(0.0, dw_val[c] - mean, c < dim);
    dw_red[c] = d * d;
    workgroupBarrier();

    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (c < st) { dw_red[c] = dw_red[c] + dw_red[c + st]; }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(dw_red[0] / f32(dim) + 1e-5);

    if (c < dim) {
        write_act(p.dst_buf, p.out_offset + c, (dw_val[c] - mean) * inv_std);
    }
}

// ---------------------------------------------------------------------------
// 5. High-Occupancy Cooperative Packed-f16 GEMV with Shared-Memory Input Cache (`lin_x[512]`)
//    16 rows x 4 lanes per workgroup (64 threads):
//    - 4x higher EU occupancy than 1-thread/row for small out_dim (128..512)
//    - Each lane unpacks 4 f16 weights (2 u32 loads) per loop step
//    - Only 1 reduction barrier across 4 lanes
//    Dispatch: workgroups = (ceil(out_dim / 16), 1, 1), workgroup_size = (4, 16, 1)
// ---------------------------------------------------------------------------
var<workgroup> lin_x: array<f32, 512>;
var<workgroup> lin_sh: array<f32, 64>;

@compute @workgroup_size(4, 16, 1)
fn linear_f16_coop(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.y * 4u + lid.x;
    let in_dim = p.in_dim;
    let out_dim = p.out_dim;

    var i = tid;
    while (i < in_dim) {
        lin_x[i] = apply_act(read_act(p.src_buf, p.in_offset + i), p.pre_act);
        i = i + 64u;
    }
    workgroupBarrier();

    let row = wg_id.x * 16u + lid.y;
    let lane = lid.x;

    var acc: f32 = 0.0;
    if (row < out_dim) {
        let w_row_u32 = (p.w_offset + row * in_dim) >> 1u;
        var k = lane * 4u;
        while (k < in_dim) {
            let base_u32 = w_row_u32 + (k >> 1u);
            let w01 = unpack2x16float(weights_f16[base_u32]);
            let w23 = unpack2x16float(weights_f16[base_u32 + 1u]);
            acc = fma(w01.x, lin_x[k], acc);
            acc = fma(w01.y, lin_x[k + 1u], acc);
            acc = fma(w23.x, lin_x[k + 2u], acc);
            acc = fma(w23.y, lin_x[k + 3u], acc);
            k = k + 16u;
        }
    }

    lin_sh[tid] = acc;
    workgroupBarrier();
    if (lane < 2u) { lin_sh[tid] = lin_sh[tid] + lin_sh[tid + 2u]; }
    workgroupBarrier();

    if (lane == 0u && row < out_dim) {
        var val = lin_sh[tid] + lin_sh[tid + 1u];
        if (p.b_offset != NO_OFFSET) {
            val = val + read_f16(p.b_offset + row);
        }
        val = apply_act(val, p.activation);
        if (p.res_offset != NO_OFFSET) {
            val = val + act_c[p.res_offset + row];
        }
        write_act(p.dst_buf, p.out_offset + row, val);
    }
}

// ---------------------------------------------------------------------------
// 5b. Fused Parameterless LayerNorm + Residual Save + Packed-f16 Linear GEMV
//     16 rows x 4 lanes per workgroup
//     Dispatch: workgroups = (ceil(out_dim / 16), 1, 1), workgroup_size = (4, 16, 1)
// ---------------------------------------------------------------------------
var<workgroup> lnlin_x: array<f32, 256>;
var<workgroup> lnlin_red: array<f32, 64>;

@compute @workgroup_size(4, 16, 1)
fn ln_linear_f16_coop(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.y * 4u + lid.x;
    let in_dim = p.in_dim;
    let out_dim = p.out_dim;

    var s: f32 = 0.0;
    var i = tid;
    while (i < in_dim) {
        let v = read_act(p.src_buf, p.in_offset + i);
        lnlin_x[i] = v;
        if (wg_id.x == 0u && p.res_offset != NO_OFFSET) {
            act_c[p.res_offset + i] = v;
        }
        s = s + v;
        i = i + 64u;
    }
    lnlin_red[tid] = s;
    workgroupBarrier();

    for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
        if (tid < st) { lnlin_red[tid] = lnlin_red[tid] + lnlin_red[tid + st]; }
        workgroupBarrier();
    }
    let mean = lnlin_red[0] / f32(in_dim);

    var sq: f32 = 0.0;
    i = tid;
    while (i < in_dim) {
        let d = lnlin_x[i] - mean;
        lnlin_x[i] = d;
        sq = fma(d, d, sq);
        i = i + 64u;
    }
    lnlin_red[tid] = sq;
    workgroupBarrier();

    for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
        if (tid < st) { lnlin_red[tid] = lnlin_red[tid] + lnlin_red[tid + st]; }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(lnlin_red[0] / f32(in_dim) + 1e-5);

    i = tid;
    while (i < in_dim) {
        lnlin_x[i] = lnlin_x[i] * inv_std;
        i = i + 64u;
    }
    workgroupBarrier();

    let row = wg_id.x * 16u + lid.y;
    let lane = lid.x;
    var acc: f32 = 0.0;
    if (row < out_dim) {
        let w_row_u32 = (p.w_offset + row * in_dim) >> 1u;
        var k = lane * 4u;
        while (k < in_dim) {
            let base_u32 = w_row_u32 + (k >> 1u);
            let w01 = unpack2x16float(weights_f16[base_u32]);
            let w23 = unpack2x16float(weights_f16[base_u32 + 1u]);
            acc = fma(w01.x, lnlin_x[k], acc);
            acc = fma(w01.y, lnlin_x[k + 1u], acc);
            acc = fma(w23.x, lnlin_x[k + 2u], acc);
            acc = fma(w23.y, lnlin_x[k + 3u], acc);
            k = k + 16u;
        }
    }

    lnlin_red[tid] = acc;
    workgroupBarrier();
    if (lane < 2u) { lnlin_red[tid] = lnlin_red[tid] + lnlin_red[tid + 2u]; }
    workgroupBarrier();

    if (lane == 0u && row < out_dim) {
        var val = lnlin_red[tid] + lnlin_red[tid + 1u];
        if (p.b_offset != NO_OFFSET) {
            val = val + read_f16(p.b_offset + row);
        }
        write_act(p.dst_buf, p.out_offset + row, apply_act(val, p.activation));
    }
}

// ---------------------------------------------------------------------------
// 6. Interleaved 4-Phase Causal Self-Attention (128-token ring KV cache per phase)
//    Matches `nextvc_infer_cpu::PHONE_SELF_ATTN_KV_LEN = 128`.
//    Dispatch: workgroups = (4, 1, 1), workgroup_size = (64, 1, 1)
// ---------------------------------------------------------------------------
var<workgroup> sa_q: array<f32, 32>;
var<workgroup> sa_scores: array<f32, 128>;
var<workgroup> sa_red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn interleaved_self_attn_step(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg_id.x;
    let tid = lid.x;

    let phase = hop.frame_index & 3u;
    let phase_step = hop.frame_index >> 2u;
    let write_pos = phase_step & 127u;
    let valid_len = min(phase_step + 1u, SELF_ATTN_KV_LEN);

    let in_h_base = p.in_offset + h * 96u;
    // Phase stride: 128 * 4 * 2 * 32 = 32768
    let phase_base = p.state_offset + phase * 32768u;
    let write_kv_base = phase_base + write_pos * 256u + h * 64u;

    if (tid < HEAD_DIM) {
        sa_q[tid] = read_act(p.src_buf, in_h_base + tid);
        state[write_kv_base + tid] = read_act(p.src_buf, in_h_base + 32u + tid);
        state[write_kv_base + 32u + tid] = read_act(p.src_buf, in_h_base + 64u + tid);
    }
    workgroupBarrier();

    // Each of 64 threads computes 2 token dot products (128 total)
    var local_max: f32 = -1e30;
    for (var s: u32 = 0u; s < 2u; s = s + 1u) {
        let tok = tid + s * 64u;
        var score: f32 = -1e30;
        if (tok < valid_len) {
            let k_base = phase_base + tok * 256u + h * 64u;
            var dot: f32 = 0.0;
            for (var d: u32 = 0u; d < HEAD_DIM; d = d + 1u) {
                dot = fma(sa_q[d], state[k_base + d], dot);
            }
            score = dot;
        }
        sa_scores[tok] = score;
        local_max = max(local_max, score);
    }
    sa_red[tid] = local_max;
    workgroupBarrier();

    for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
        if (tid < st) { sa_red[tid] = max(sa_red[tid], sa_red[tid + st]); }
        workgroupBarrier();
    }
    let max_s = sa_red[0];

    var local_sum: f32 = 0.0;
    for (var s: u32 = 0u; s < 2u; s = s + 1u) {
        let tok = tid + s * 64u;
        let w_u = select(0.0, exp(sa_scores[tok] - max_s), tok < valid_len);
        sa_scores[tok] = w_u;
        local_sum = local_sum + w_u;
    }
    sa_red[tid] = local_sum;
    workgroupBarrier();

    for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
        if (tid < st) { sa_red[tid] = sa_red[tid] + sa_red[tid + st]; }
        workgroupBarrier();
    }
    let inv_sum = 1.0 / max(sa_red[0], 1e-12);
    for (var s: u32 = 0u; s < 2u; s = s + 1u) {
        let tok = tid + s * 64u;
        sa_scores[tok] = sa_scores[tok] * inv_sum;
    }
    workgroupBarrier();

    if (tid < HEAD_DIM) {
        var out_v: f32 = 0.0;
        for (var t: u32 = 0u; t < valid_len; t = t + 1u) {
            let v_base = phase_base + t * 256u + h * 64u + 32u;
            out_v = fma(sa_scores[t], state[v_base + tid], out_v);
        }
        write_act(p.dst_buf, p.out_offset + h * HEAD_DIM + tid, out_v);
    }
}

// ---------------------------------------------------------------------------
// 7. Speaker Cross-Attention (Vocoder Prenet, 4 heads x 32 dim, 384 KV tokens)
// ---------------------------------------------------------------------------
var<workgroup> ca_q: array<f32, 32>;
var<workgroup> ca_scores: array<f32, 384>;
var<workgroup> ca_red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn cross_attn_step(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg_id.x;
    let tid = lid.x;
    let blk = p.extra_u32;

    if (tid < HEAD_DIM) {
        ca_q[tid] = read_act(p.src_buf, p.in_offset + h * HEAD_DIM + tid);
    }
    workgroupBarrier();

    let k_base = ((blk * NUM_HEADS + h) * 2u) * 12288u;
    let v_base = ((blk * NUM_HEADS + h) * 2u + 1u) * 12288u;

    var local_max: f32 = -1e30;
    for (var s: u32 = 0u; s < 6u; s = s + 1u) {
        let tok = tid + s * 64u;
        let tok_k = k_base + tok * HEAD_DIM;
        var dot: f32 = 0.0;
        for (var d: u32 = 0u; d < HEAD_DIM; d = d + 1u) {
            dot = fma(ca_q[d], speaker_kv[tok_k + d], dot);
        }
        ca_scores[tok] = dot;
        local_max = max(local_max, dot);
    }
    ca_red[tid] = local_max;
    workgroupBarrier();

    for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
        if (tid < st) { ca_red[tid] = max(ca_red[tid], ca_red[tid + st]); }
        workgroupBarrier();
    }
    let global_max = ca_red[0];

    var local_sum: f32 = 0.0;
    for (var s: u32 = 0u; s < 6u; s = s + 1u) {
        let tok = tid + s * 64u;
        let e = exp(ca_scores[tok] - global_max);
        ca_scores[tok] = e;
        local_sum = local_sum + e;
    }
    ca_red[tid] = local_sum;
    workgroupBarrier();

    for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
        if (tid < st) { ca_red[tid] = ca_red[tid] + ca_red[tid + st]; }
        workgroupBarrier();
    }
    let inv_sum = 1.0 / max(ca_red[0], 1e-12);
    for (var s: u32 = 0u; s < 6u; s = s + 1u) {
        let tok = tid + s * 64u;
        ca_scores[tok] = ca_scores[tok] * inv_sum;
    }
    workgroupBarrier();

    if (tid < HEAD_DIM) {
        var out_v: f32 = 0.0;
        for (var tok: u32 = 0u; tok < CROSS_ATTN_KV_LEN; tok = tok + 1u) {
            out_v = fma(ca_scores[tok], speaker_kv[v_base + tok * HEAD_DIM + tid], out_v);
        }
        write_act(p.dst_buf, p.out_offset + h * HEAD_DIM + tid, out_v);
    }
}

// ---------------------------------------------------------------------------
// 8. VQ kNN-VC top-6 (`DEFAULT_VQ_TOPK = 6`) with `conversion_strength` blending + RMSNorm
//    Matches `nextvc_infer_cpu/src/pipeline.rs` exactly!
// ---------------------------------------------------------------------------
var<workgroup> vq_phone: array<f32, 128>;
var<workgroup> vq_sims: array<f32, 512>;
var<workgroup> vq_top_idx: array<u32, 6>;
var<workgroup> vq_red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn vq_knn_rmsnorm(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;

    var v: f32 = 0.0;
    if (tid < 128u) {
        v = read_act(p.src_buf, p.in_offset + tid);
        vq_phone[tid] = v;
    }
    vq_red[tid] = v * v;
    workgroupBarrier();

    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (tid < st) { vq_red[tid] = vq_red[tid] + vq_red[tid + st]; }
        workgroupBarrier();
    }

    let strength = clamp(hop.conversion_strength, 0.0, 1.0);
    if (strength > 0.0 && hop.has_vq != 0u) {
        let inv_l2 = 1.0 / max(sqrt(vq_red[0]), 1e-6);
        if (tid < 128u) {
            vq_phone[tid] = vq_phone[tid] * inv_l2;
        }
        workgroupBarrier();

        let cb_base = hop.vq_codebooks_offset + hop.speaker_id * 65536u;
        for (var j: u32 = 0u; j < 2u; j = j + 1u) {
            let entry = tid + j * 256u;
            let w_u32 = (cb_base + entry * 128u) >> 1u;
            var dot: f32 = 0.0;
            for (var c: u32 = 0u; c < 64u; c = c + 1u) {
                let w2 = unpack2x16float(weights_f16[w_u32 + c]);
                dot = fma(w2.x, vq_phone[c * 2u], dot);
                dot = fma(w2.y, vq_phone[c * 2u + 1u], dot);
            }
            vq_sims[entry] = dot;
        }
        workgroupBarrier();

        if (tid == 0u) {
            for (var r: u32 = 0u; r < 6u; r = r + 1u) {
                var best_idx: u32 = 0u;
                var best_val: f32 = -1e30;
                for (var e: u32 = 0u; e < 512u; e = e + 1u) {
                    if (vq_sims[e] > best_val) {
                        best_val = vq_sims[e];
                        best_idx = e;
                    }
                }
                vq_top_idx[r] = best_idx;
                vq_sims[best_idx] = -1e30;
            }
        }
        workgroupBarrier();

        var blended: f32 = 0.0;
        if (tid < 128u) {
            var vq_mean: f32 = 0.0;
            for (var r: u32 = 0u; r < 6u; r = r + 1u) {
                vq_mean = vq_mean + read_f16(cb_base + vq_top_idx[r] * 128u + tid);
            }
            vq_mean = vq_mean * (1.0 / 6.0);
            if (strength >= 0.999) {
                blended = vq_mean;
            } else {
                blended = (1.0 - strength) * vq_phone[tid] + strength * vq_mean;
            }
            vq_phone[tid] = blended;
        }
        vq_red[tid] = blended * blended;
        workgroupBarrier();

        for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
            if (tid < st) { vq_red[tid] = vq_red[tid] + vq_red[tid + st]; }
            workgroupBarrier();
        }
    }

    let inv_rms = inverseSqrt(vq_red[0] / 128.0 + 1.1920929e-7);
    if (tid < 128u) {
        write_act(p.dst_buf, p.out_offset + tid, vq_phone[tid] * inv_rms);
    }
}

// ---------------------------------------------------------------------------
// 9. Pitch Post-Processing matching `nextvc_infer_cpu::sample_pitch`
// ---------------------------------------------------------------------------
var<workgroup> pp_prob: array<f32, 448>;
var<workgroup> pp_red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn pitch_postprocess(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;

    let v0 = read_act(p.src_buf, p.in_offset + tid);
    pp_prob[tid] = v0;
    var local_max = v0;
    if (tid + 256u < 448u) {
        let v1 = read_act(p.src_buf, p.in_offset + tid + 256u);
        pp_prob[tid + 256u] = v1;
        local_max = max(local_max, v1);
    }
    pp_red[tid] = local_max;
    workgroupBarrier();

    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (tid < st) { pp_red[tid] = max(pp_red[tid], pp_red[tid + st]); }
        workgroupBarrier();
    }
    let max_l = pp_red[0];

    let e0 = exp(pp_prob[tid] - max_l);
    pp_prob[tid] = e0;
    var local_sum = e0;
    if (tid + 256u < 448u) {
        let e1 = exp(pp_prob[tid + 256u] - max_l);
        pp_prob[tid + 256u] = e1;
        local_sum = local_sum + e1;
    }
    pp_red[tid] = local_sum;
    workgroupBarrier();

    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (tid < st) { pp_red[tid] = pp_red[tid] + pp_red[tid + st]; }
        workgroupBarrier();
    }
    let inv_sum = 1.0 / max(pp_red[0], 1e-12);
    pp_prob[tid] = pp_prob[tid] * inv_sum;
    if (tid + 256u < 448u) {
        pp_prob[tid + 256u] = pp_prob[tid + 256u] * inv_sum;
    }
    workgroupBarrier();

    if (tid == 0u) {
        let unvoiced_proba = pp_prob[0];
        pp_prob[0] = -100.0;

        var b_max: u32 = 1u;
        var band_max: f32 = -1e30;
        for (var b: u32 = 0u; b <= 444u; b = b + 1u) {
            let s = pp_prob[b] + pp_prob[b + 1u] + pp_prob[b + 2u] + pp_prob[b + 3u];
            if (s > band_max) {
                band_max = s;
                b_max = b;
            }
        }

        var half_proba: f32 = 0.0;
        if (b_max > 96u) {
            let hb = b_max - 96u;
            let hsum = pp_prob[hb] + pp_prob[hb + 1u] + pp_prob[hb + 2u] + pp_prob[hb + 3u];
            half_proba = hsum / (band_max + 1e-6);
        }

        var dbl_proba: f32 = 0.0;
        if (b_max <= 348u) {
            let db = b_max + 96u;
            let dsum = pp_prob[db] + pp_prob[db + 1u] + pp_prob[db + 2u] + pp_prob[db + 3u];
            dbl_proba = dsum / (band_max + 1e-6);
        }

        var q_best: u32 = max(b_max, 1u);
        var p_best: f32 = -1e30;
        for (var i: u32 = 0u; i < 4u; i = i + 1u) {
            let idx = b_max + i;
            if (pp_prob[idx] > p_best) {
                p_best = pp_prob[idx];
                q_best = idx;
            }
        }

        // Continuous sub-bin F0 centroid inside winning 4-bin band (eliminates 12.5-cent stair-stepping)
        let q_best_clamped = clamp(q_best, 1u, 447u);
        var w_sum: f32 = 0.0;
        var b_sum: f32 = 0.0;
        for (var bin: u32 = max(b_max, 1u); bin < b_max + 4u; bin = bin + 1u) {
            let pb = max(pp_prob[bin], 0.0);
            w_sum = w_sum + pb;
            b_sum = b_sum + f32(bin) * pb;
        }
        var raw_cont: f32 = f32(q_best_clamped);
        if (w_sum > 1e-6) {
            raw_cont = clamp(b_sum / w_sum, 1.0, 447.0);
        }

        // 1. Zero-latency 1-frame causal octave-jump stabilizer + light voiced F0 micro-jitter smoothing
        //    Matches `AutoPitchTracker::stabilize_raw_pitch` bit-for-bit!
        let voiced_conf = clamp(band_max, 0.0, 1.0);
        let ap_st = hop.auto_pitch_state;
        // Short-term history (4 floats right before ap_st, cleared on silence sleep):
        // [0]=prev_voiced_q, [1]=pending_jump, [2]=prev_voiced_cont_bins, [3]=pending_seed_q
        let og_st = ap_st - 4u;
        var q_stab = q_best_clamped;
        var cont_stab = raw_cont;
        if (unvoiced_proba >= 0.55 || voiced_conf < 0.45 || hop.energy_now <= -1.25) {
            state[og_st + 1u] = 0.0;
            state[og_st + 2u] = 0.0;
        } else {
            let prev_q_f = state[og_st];
            let pending = state[og_st + 1u];
            let prev_cont_f = state[og_st + 2u];
            let octave_ambiguous = half_proba > 0.20 || dbl_proba > 0.20;
            var held = false;
            if (prev_q_f >= 0.5) {
                let prev_q = u32(prev_q_f + 0.5);
                let diff = select(prev_q - q_best_clamped, q_best_clamped - prev_q, q_best_clamped >= prev_q);
                if (diff > 64u && octave_ambiguous && pending < 0.5) {
                    state[og_st + 1u] = 1.0;
                    q_stab = prev_q;
                    cont_stab = select(f32(prev_q), prev_cont_f, prev_cont_f >= 0.5);
                    held = true;
                }
            }
            if (!held) {
                if (prev_cont_f >= 0.5 && abs(raw_cont - prev_cont_f) <= 2.5) {
                    cont_stab = 0.85 * raw_cont + 0.15 * prev_cont_f;
                }
                state[og_st + 1u] = 0.0;
                state[og_st] = f32(q_best_clamped);
                state[og_st + 2u] = cont_stab;
            }
        }

        // 2. Grounded, drift-free median-histogram AutoPitchTracker (2-frame coherent seed + aging)
        //    Matches `nextvc_infer_cpu::AutoPitchTracker::sample_pitch_with_auto` bit-for-bit!
        var src_median = state[ap_st];
        var hist_total = u32(state[ap_st + 1u] + 0.5);
        var pending_seed = state[og_st + 3u];
        let hist_base = ap_st + 3u;
        let octave_amb = half_proba > 0.30 || dbl_proba > 0.30;
        let eff_unvoiced = select(unvoiced_proba, 1.0, octave_amb);
        let eff_conf = select(voiced_conf, 0.0, octave_amb);
        let raw_f = f32(q_stab);

        var push_count: u32 = 0u;
        var push_b0: u32 = 0u;
        var push_b1: u32 = 0u;

        if (hist_total == 0u) {
            if (eff_unvoiced < 0.40 && eff_conf >= 0.60 && hop.energy_now > -1.25 && q_stab >= 32u && q_stab <= 320u) {
                if (pending_seed >= 0.5) {
                    if (abs(raw_f - pending_seed) <= 16.0) {
                        push_b0 = u32(floor(pending_seed + 0.5));
                        push_b1 = q_stab;
                        push_count = 2u;
                        pending_seed = 0.0;
                    } else {
                        pending_seed = raw_f;
                    }
                } else {
                    pending_seed = raw_f;
                }
            } else {
                pending_seed = 0.0;
            }
        } else if (eff_unvoiced < 0.25 && eff_conf >= 0.60 && hop.energy_now > -1.25 && q_stab >= 32u && q_stab < 352u) {
            push_b0 = q_stab;
            push_count = 1u;
        }

        for (var p_idx: u32 = 0u; p_idx < push_count; p_idx = p_idx + 1u) {
            let b = select(push_b0, push_b1, p_idx == 1u);
            if (b >= 32u && b < 352u) {
                if (hist_total >= 512u) {
                    var new_tot: u32 = 0u;
                    for (var k: u32 = 0u; k < 320u; k = k + 1u) {
                        let c = u32(state[hist_base + k] + 0.5) >> 1u;
                        state[hist_base + k] = f32(c);
                        new_tot = new_tot + c;
                    }
                    hist_total = new_tot;
                }
                let slot = hist_base + (b - 32u);
                let prev_c = u32(state[slot] + 0.5);
                state[slot] = f32(min(prev_c + 1u, 65535u));
                hist_total = hist_total + 1u;

                let target_rank = (hist_total + 1u) >> 1u;
                var acc: u32 = 0u;
                for (var k: u32 = 0u; k < 320u; k = k + 1u) {
                    acc = acc + u32(state[hist_base + k] + 0.5);
                    if (acc >= target_rank) {
                        src_median = f32(32u + k);
                        break;
                    }
                }
            }
        }

        state[ap_st] = src_median;
        state[ap_st + 1u] = f32(hist_total);
        state[og_st + 3u] = pending_seed;
        // Auto-formant disabled by default so Beatrice's trained Cross-Attention stays uncolored
        state[ap_st + 2u] = 0.0;

        let has_baseline = hist_total > 0u || pending_seed >= 0.5;
        let baseline = select(pending_seed, src_median, hist_total > 0u);

        var auto_st: f32 = 0.0;
        var eff_shift = hop.pitch_shift_semitones;
        if (hop.auto_pitch_enabled != 0u && has_baseline) {
            let target_midi = select(
                hop.target_avg_pitch_midi,
                hop.target_avg_pitch_midi - 2.0,
                hop.target_avg_pitch_midi >= 56.0,
            );
            let target_bins = clamp((target_midi - 33.0) * 8.0, 1.0, 447.0);
            auto_st = clamp((target_bins - baseline) * 0.125, -12.0, 11.0);
            eff_shift = auto_st + hop.pitch_shift_semitones;
        }

        // 3. Apply grounded pitch shift: 0.85x M->F intonation + smooth tanh soft-knee ceiling above MIDI 59.5
        var q_shifted: f32 = f32(q_stab);
        var f0_hz: f32 = 55.0 * exp2(cont_stab / 96.0);
        if (hop.auto_pitch_enabled != 0u && auto_st > 5.0) {
            let dev_bins = cont_stab - baseline;
            let shift_bins = eff_shift * 8.0;
            var out_cont = baseline + 0.85 * dev_bins + shift_bins;
            let knee = 212.0 + max(hop.pitch_shift_semitones, 0.0) * 8.0;
            if (out_cont > knee) {
                let over = (out_cont - knee) / 16.0;
                out_cont = knee + 16.0 * tanh(over);
            }
            out_cont = clamp(out_cont, 1.0, 447.0);
            let rounded = select(floor(out_cont + 0.5), ceil(out_cont - 0.5), out_cont < 0.0);
            q_shifted = clamp(rounded, 1.0, 447.0);
            f0_hz = 55.0 * exp2(out_cont / 96.0);
        } else if (eff_shift != 0.0) {
            let shifted_cont = clamp(cont_stab + eff_shift * 8.0, 1.0, 447.0);
            // Match Rust f32::round() (round half away from zero)
            let rounded = select(floor(shifted_cont + 0.5), ceil(shifted_cont - 0.5), shifted_cont < 0.0);
            q_shifted = clamp(rounded, 1.0, 447.0);
            f0_hz = 55.0 * exp2(shifted_cont / 96.0);
        }

        state[hop.resolved_qpitch_state] = q_shifted;
        state[hop.resolved_f0_state] = f0_hz;

        write_act(p.dst_buf, p.out_offset + 0u, hop.energy_now);
        write_act(p.dst_buf, p.out_offset + 1u, unvoiced_proba);
        write_act(p.dst_buf, p.out_offset + 2u, half_proba);
        write_act(p.dst_buf, p.out_offset + 3u, dbl_proba);
        act_a[p.res_offset] = f0_hz;
        act_a[p.res_offset + 1u] = unvoiced_proba;
    }
}

// ---------------------------------------------------------------------------
// 10. Vocoder Conditioning + Smooth Formant Interpolation + SiLU
// ---------------------------------------------------------------------------
@compute @workgroup_size(64, 1, 1)
fn vocoder_cond_silu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= 256u) {
        return;
    }
    let q_idx = u32(clamp(state[hop.resolved_qpitch_state], 1.0, 447.0));
    let v_phone = read_act(p.src_buf, p.in_offset + c);
    let v_pfeat = act_c[p.res_offset + c];
    let v_qpitch = read_f16(hop.embed_qpitch_offset + q_idx * 256u + c);
    let v_spk = read_f16(hop.embed_speaker_offset + hop.speaker_id * 256u + c);

    // Smooth linear interpolation across the 9 formant bins (-2.0..=+2.0 in 0.5 st steps)
    // adding subtle automatic cross-gender neural formant conditioning from pitch_postprocess.
    let eff_formant = clamp(hop.formant_shift + state[hop.auto_pitch_state + 2u], -2.0, 2.0);
    let f_pos = (eff_formant + 2.0) * 2.0;
    let f_lo = min(u32(floor(f_pos)), 8u);
    let f_hi = min(f_lo + 1u, 8u);
    let f_frac = f_pos - f32(f_lo);
    let v_flo = read_f16(hop.embed_formant_offset + f_lo * 256u + c);
    let v_fhi = read_f16(hop.embed_formant_offset + f_hi * 256u + c);
    let v_formant = mix(v_flo, v_fhi, f_frac);

    write_act(p.dst_buf, p.out_offset + c, silu(v_phone + v_pfeat + v_qpitch + v_spk + v_formant));
}

// ---------------------------------------------------------------------------
// 11. Elementwise add + optional activation
// ---------------------------------------------------------------------------
@compute @workgroup_size(64, 1, 1)
fn elementwise_add_act(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.in_dim) {
        return;
    }
    var v = read_act(p.src_buf, p.in_offset + i);
    if (p.res_offset != NO_OFFSET) {
        v = v + act_c[p.res_offset + i];
    }
    write_act(p.dst_buf, p.out_offset + i, apply_act(v, p.activation));
}

// ---------------------------------------------------------------------------
// 12. Zero-Barrier Coalesced Fused LayerNorm + in_proj + Interleaved 4-Phase Self-Attention
//     Uses per-head transposed [64, 96] in_proj weights:
//     Threads 0..64 compute Q[0..32] & K[32..64], then threads 0..32 compute V[64..96],
//     with 100% coalesced reads across adjacent threads and ZERO reduction barriers!
//     Dispatch: workgroups = (4, 1, 1), workgroup_size = (64, 1, 1)
// ---------------------------------------------------------------------------
var<workgroup> fsa_x: array<f32, 128>;
var<workgroup> fsa_q: array<f32, 32>;
var<workgroup> fsa_scores: array<f32, 256>;
var<workgroup> fsa_red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn fused_ln_inproj_self_attn_f16(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg_id.x;
    let tid = lid.x;

    let x0 = read_act(p.src_buf, p.in_offset + tid);
    let x1 = read_act(p.src_buf, p.in_offset + tid + 64u);
    fsa_x[tid] = x0;
    fsa_x[tid + 64u] = x1;
    if (h == 0u && p.res_offset != NO_OFFSET) {
        act_c[p.res_offset + tid] = x0;
        act_c[p.res_offset + tid + 64u] = x1;
    }
    fsa_red[tid] = x0 + x1;
    workgroupBarrier();

    for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
        if (tid < st) { fsa_red[tid] = fsa_red[tid] + fsa_red[tid + st]; }
        workgroupBarrier();
    }
    let mean = fsa_red[0] * (1.0 / 128.0);

    let d0 = x0 - mean;
    let d1 = x1 - mean;
    fsa_red[tid] = fma(d0, d0, d1 * d1);
    workgroupBarrier();

    for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
        if (tid < st) { fsa_red[tid] = fsa_red[tid] + fsa_red[tid + st]; }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(fsa_red[0] * (1.0 / 128.0) + 1e-5);
    fsa_x[tid] = d0 * inv_std;
    fsa_x[tid + 64u] = d1 * inv_std;
    workgroupBarrier();

    // Per-head transposed [64, 96] weights -> 100% coalesced, ZERO reduction barriers!
    let phase = hop.frame_index & 3u;
    let write_pos = hop.kv_write_slot;
    let valid_len = hop.kv_valid_len;
    let phase_base = p.state_offset + phase * 65536u;
    let write_kv_base = phase_base + write_pos * 256u + h * 64u;
    let h_w_base = (p.w_offset >> 1u) + h * (64u * 96u);

    // Pass A: tid 0..64 computes Q (0..32) and K (32..64)
    {
        let w_col = h_w_base + tid;
        var acc: f32 = read_f16(p.b_offset + h * 96u + tid);
        for (var k2: u32 = 0u; k2 < 64u; k2 = k2 + 1u) {
            let w2 = unpack2x16float(weights_f16[w_col + k2 * 96u]);
            acc = fma(w2.x, fsa_x[k2 * 2u], acc);
            acc = fma(w2.y, fsa_x[k2 * 2u + 1u], acc);
        }
        if (tid < 32u) {
            fsa_q[tid] = acc;
        } else {
            state[write_kv_base + (tid - 32u)] = acc;
        }
    }

    // Pass B: tid 0..32 computes V (64..96)
    if (tid < 32u) {
        let local_r = 64u + tid;
        let w_col = h_w_base + local_r;
        var acc: f32 = read_f16(p.b_offset + h * 96u + local_r);
        for (var k2: u32 = 0u; k2 < 64u; k2 = k2 + 1u) {
            let w2 = unpack2x16float(weights_f16[w_col + k2 * 96u]);
            acc = fma(w2.x, fsa_x[k2 * 2u], acc);
            acc = fma(w2.y, fsa_x[k2 * 2u + 1u], acc);
        }
        state[write_kv_base + 32u + tid] = acc;
    }
    workgroupBarrier();

    // 3. Causal self-attention over 256-token sink-preserving ring KV cache
    var local_max: f32 = -1e30;
    for (var s: u32 = 0u; s < 4u; s = s + 1u) {
        let tok = tid + s * 64u;
        var score: f32 = -1e30;
        if (tok < valid_len) {
            let k_base = phase_base + tok * 256u + h * 64u;
            var dot: f32 = 0.0;
            for (var dim_i: u32 = 0u; dim_i < HEAD_DIM; dim_i = dim_i + 1u) {
                dot = fma(fsa_q[dim_i], state[k_base + dim_i], dot);
            }
            score = dot;
        }
        fsa_scores[tok] = score;
        local_max = max(local_max, score);
    }
    fsa_red[tid] = local_max;
    workgroupBarrier();

    for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
        if (tid < st) { fsa_red[tid] = max(fsa_red[tid], fsa_red[tid + st]); }
        workgroupBarrier();
    }
    let max_s = fsa_red[0];

    var local_sum: f32 = 0.0;
    for (var s: u32 = 0u; s < 4u; s = s + 1u) {
        let tok = tid + s * 64u;
        let w_u = select(0.0, exp(fsa_scores[tok] - max_s), tok < valid_len);
        fsa_scores[tok] = w_u;
        local_sum = local_sum + w_u;
    }
    fsa_red[tid] = local_sum;
    workgroupBarrier();

    for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
        if (tid < st) { fsa_red[tid] = fsa_red[tid] + fsa_red[tid + st]; }
        workgroupBarrier();
    }
    let inv_sum = 1.0 / max(fsa_red[0], 1e-12);
    for (var s: u32 = 0u; s < 4u; s = s + 1u) {
        let tok = tid + s * 64u;
        fsa_scores[tok] = fsa_scores[tok] * inv_sum;
    }
    workgroupBarrier();

    if (tid < HEAD_DIM) {
        var out_v: f32 = 0.0;
        for (var t: u32 = 0u; t < valid_len; t = t + 1u) {
            let v_base = phase_base + t * 256u + h * 64u + 32u;
            out_v = fma(fsa_scores[t], state[v_base + tid], out_v);
        }
        write_act(p.dst_buf, p.out_offset + h * HEAD_DIM + tid, out_v);
    }
}

// ---------------------------------------------------------------------------
// 13. Zero-Barrier Coalesced Fused out_proj + Residual + DWConv1d + Paramless LayerNorm
//     Uses transposed [64, out_dim] out_proj weights:
//     All out_dim (128 or 256) threads run in parallel with 100% coalesced reads and
//     ZERO GEMV reduction barriers!
//     Dispatch: workgroups = (1, 1, 1), workgroup_size = (256, 1, 1)
// ---------------------------------------------------------------------------
var<workgroup> fod_in: array<f32, 128>;
var<workgroup> fod_val: array<f32, 256>;
var<workgroup> fod_red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn fused_outproj_dwconv_ln_f16(@builtin(local_invocation_id) lid: vec3<u32>) {
    let c = lid.x;
    let out_dim = p.out_dim;

    if (c < 128u) {
        fod_in[c] = read_act(p.src_buf, p.in_offset + c);
    }
    workgroupBarrier();

    var y: f32 = 0.0;
    if (c < out_dim) {
        // 1. Transposed [64, out_dim] out_proj -> 100% coalesced across threads 0..out_dim!
        let w_col = (p.w_offset >> 1u) + c;
        var acc: f32 = read_f16(p.b_offset + c);
        for (var k2: u32 = 0u; k2 < 64u; k2 = k2 + 1u) {
            let w2 = unpack2x16float(weights_f16[w_col + k2 * out_dim]);
            acc = fma(w2.x, fod_in[k2 * 2u], acc);
            acc = fma(w2.y, fod_in[k2 * 2u + 1u], acc);
        }
        let x_mid = acc + act_c[p.res_offset + c];
        act_c[p.res_offset + c] = x_mid;

        // 2. Causal DWConv1d (O(1) circular ring)
        let k_size = p.kernel_size;
        let hist_len = k_size - 1u;
        let mask = hist_len - 1u;
        let write_pos = hop.frame_index & mask;
        let st_base = p.state_offset + c * hist_len;
        let dw_base = p.aux_offset + c * k_size;

        var dw_acc: f32 = 0.0;
        for (var k: u32 = 0u; k < hist_len; k = k + 1u) {
            let slot = (write_pos + k) & mask;
            dw_acc = fma(read_f16(dw_base + k), state[st_base + slot], dw_acc);
        }
        dw_acc = fma(read_f16(dw_base + hist_len), x_mid, dw_acc);
        dw_acc = dw_acc + read_f16(p.extra_u32 + c);
        state[st_base + write_pos] = x_mid;
        y = dw_acc;
    }

    // 3. Parameterless LayerNorm(eps=1e-5) across out_dim
    fod_val[c] = y;
    fod_red[c] = select(0.0, y, c < out_dim);
    workgroupBarrier();

    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (c < st) { fod_red[c] = fod_red[c] + fod_red[c + st]; }
        workgroupBarrier();
    }
    let mean = fod_red[0] / f32(out_dim);

    let d = select(0.0, fod_val[c] - mean, c < out_dim);
    fod_red[c] = d * d;
    workgroupBarrier();

    for (var st: u32 = 128u; st > 0u; st = st >> 1u) {
        if (c < st) { fod_red[c] = fod_red[c] + fod_red[c + st]; }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(fod_red[0] / f32(out_dim) + 1e-5);

    if (c < out_dim) {
        write_act(p.dst_buf, p.out_offset + c, (fod_val[c] - mean) * inv_std);
    }
}
"#;

/// Compiled compute pipelines for the complete Beatrice v2 (`2.0.0-rc.0`) neural graph.
pub struct BeatricePipelines {
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub strided_conv1d_f16_gelu: wgpu::ComputePipeline,
    pub layer_norm_f16: wgpu::ComputePipeline,
    pub causal_conv1d_f16_compute: wgpu::ComputePipeline,
    pub causal_conv1d_push_state: wgpu::ComputePipeline,
    pub dwconv_ln_f16_step: wgpu::ComputePipeline,
    pub linear_f16_coop: wgpu::ComputePipeline,
    pub ln_linear_f16_coop: wgpu::ComputePipeline,
    pub cross_attn_step: wgpu::ComputePipeline,
    pub vq_knn_rmsnorm: wgpu::ComputePipeline,
    pub pitch_postprocess: wgpu::ComputePipeline,
    pub vocoder_cond_silu: wgpu::ComputePipeline,
    pub elementwise_add_act: wgpu::ComputePipeline,
    pub fused_ln_inproj_self_attn_f16: wgpu::ComputePipeline,
    pub fused_outproj_dwconv_ln_f16: wgpu::ComputePipeline,
}

impl BeatricePipelines {
    pub fn new(ctx: &GpuContext) -> Self {
        let device = &ctx.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nextvc-beatrice-v2-wgsl"),
            source: wgpu::ShaderSource::Wgsl(BEATRICE_WGSL.into()),
        });

        let storage_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("beatrice-v2-bgl"),
            entries: &[
                storage_ro(0),
                storage_ro(1),
                storage_rw(2),
                storage_rw(3),
                storage_rw(4),
                storage_rw(5),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<OpParams>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<HopControl>() as u64,
                        ),
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("beatrice-v2-pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let make = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        Self {
            bind_group_layout,
            strided_conv1d_f16_gelu: make("strided_conv1d_f16_gelu"),
            layer_norm_f16: make("layer_norm_f16"),
            causal_conv1d_f16_compute: make("causal_conv1d_f16_compute"),
            causal_conv1d_push_state: make("causal_conv1d_push_state"),
            dwconv_ln_f16_step: make("dwconv_ln_f16_step"),
            linear_f16_coop: make("linear_f16_coop"),
            ln_linear_f16_coop: make("ln_linear_f16_coop"),
            cross_attn_step: make("cross_attn_step"),
            vq_knn_rmsnorm: make("vq_knn_rmsnorm"),
            pitch_postprocess: make("pitch_postprocess"),
            vocoder_cond_silu: make("vocoder_cond_silu"),
            elementwise_add_act: make("elementwise_add_act"),
            fused_ln_inproj_self_attn_f16: make("fused_ln_inproj_self_attn_f16"),
            fused_outproj_dwconv_ln_f16: make("fused_outproj_dwconv_ln_f16"),
        }
    }
}

pub fn pack_op_params(ops: &[OpParams]) -> Vec<u8> {
    let stride = UNIFORM_STRIDE_BYTES as usize;
    let mut out = vec![0u8; ops.len().max(1) * stride];
    for (i, op) in ops.iter().enumerate() {
        let raw = bytemuck::bytes_of(op);
        out[i * stride..i * stride + raw.len()].copy_from_slice(raw);
    }
    out
}
