//! Runtime-dispatched AVX2 + FMA + F16C SIMD kernels with verified non-AVX2 scalar fallback.
//!
//! Portable x86-64 builds MUST NOT require `-C target-cpu=native`. All AVX2/FMA/F16C
//! routines are guarded by runtime `is_x86_feature_detected!` checks and can be
//! bypassed via `CpuConfig::force_scalar = true` for pre-Haswell CPUs and parity tests.

use crate::f16::f16_lut;

/// Selected SIMD execution path for CPU inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdMode {
    Avx2FmaF16c,
    Scalar,
}

impl SimdMode {
    /// Detects runtime AVX2 + FMA + F16C support.
    #[inline]
    pub fn detect(force_scalar: bool) -> Self {
        if force_scalar {
            return Self::Scalar;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                return Self::Avx2FmaF16c;
            }
        }
        Self::Scalar
    }

    #[inline]
    pub fn backend_label(self) -> &'static str {
        match self {
            Self::Avx2FmaF16c => "CPU (AVX2+FMA+F16C)",
            Self::Scalar => "CPU (Scalar)",
        }
    }
}

/// Computes `y[row] = bias[row] + dot(w_f16[row], x)` for `row in 0..out_c`.
/// `w_f16` has shape `[out_c, in_c]` (row-major IEEE f16 bit patterns).
#[inline]
pub fn gemv_f16(
    mode: SimdMode,
    w_f16: &[u16],
    bias_f16: Option<&[u16]>,
    x: &[f32],
    y: &mut [f32],
    out_c: usize,
    in_c: usize,
) {
    debug_assert_eq!(w_f16.len(), out_c * in_c);
    debug_assert_eq!(x.len(), in_c);
    debug_assert_eq!(y.len(), out_c);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if mode == SimdMode::Avx2FmaF16c {
        // SAFETY: `SimdMode::Avx2FmaF16c` is only constructed when runtime feature detection succeeds.
        unsafe {
            gemv_f16_avx2(w_f16, bias_f16, x, y, out_c, in_c, false);
        }
        return;
    }

    gemv_f16_scalar(w_f16, bias_f16, x, y, out_c, in_c, false);
}

/// Computes `y[row] += dot(w_f16[row], x)` for `row in 0..out_c` (no bias).
#[inline]
pub fn gemv_f16_acc(
    mode: SimdMode,
    w_f16: &[u16],
    x: &[f32],
    y: &mut [f32],
    out_c: usize,
    in_c: usize,
) {
    debug_assert_eq!(w_f16.len(), out_c * in_c);
    debug_assert_eq!(x.len(), in_c);
    debug_assert_eq!(y.len(), out_c);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if mode == SimdMode::Avx2FmaF16c {
        unsafe {
            gemv_f16_avx2(w_f16, None, x, y, out_c, in_c, true);
        }
        return;
    }

    gemv_f16_scalar(w_f16, None, x, y, out_c, in_c, true);
}

/// Computes `y[r] = dot(w_f32[r], x)` for `r in 0..out_c`.
#[inline]
pub fn gemv_f32(
    mode: SimdMode,
    w_f32: &[f32],
    x: &[f32],
    y: &mut [f32],
    out_c: usize,
    in_c: usize,
) {
    debug_assert_eq!(w_f32.len(), out_c * in_c);
    debug_assert_eq!(x.len(), in_c);
    debug_assert_eq!(y.len(), out_c);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if mode == SimdMode::Avx2FmaF16c {
        unsafe {
            gemv_f32_avx2(w_f32, x, y, out_c, in_c);
        }
        return;
    }

    gemv_f32_scalar(w_f32, x, y, out_c, in_c);
}

/// Computes `out[d] = sum_{t=0..n_tokens} weights[t] * values[t * dim + d]`.
/// Optimized for attention output (`dim = 32` or multiple of 8).
#[inline]
pub fn weighted_sum_f32(
    mode: SimdMode,
    weights: &[f32],
    values: &[f32],
    out: &mut [f32],
    dim: usize,
) {
    let n = weights.len();
    debug_assert!(values.len() >= n * dim);
    debug_assert_eq!(out.len(), dim);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if mode == SimdMode::Avx2FmaF16c && dim == 32 {
        unsafe {
            weighted_sum_32_avx2(weights, values, out);
        }
        return;
    }

    out.fill(0.0);
    for (t, &w) in weights.iter().enumerate() {
        let v_row = &values[t * dim..(t + 1) * dim];
        for (o, &v) in out.iter_mut().zip(v_row.iter()) {
            *o += w * v;
        }
    }
}

/// Depthwise 1D convolution tap accumulation: `y[i] += w_f16[i] * x[i]`.
#[inline]
pub fn mul_add_f16_slice(mode: SimdMode, w_f16: &[u16], x: &[f32], y: &mut [f32]) {
    let n = y.len();
    debug_assert_eq!(w_f16.len(), n);
    debug_assert_eq!(x.len(), n);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if mode == SimdMode::Avx2FmaF16c {
        unsafe {
            mul_add_f16_avx2(w_f16, x, y);
        }
        return;
    }

    let lut = f16_lut();
    for i in 0..n {
        y[i] += lut[w_f16[i] as usize] * x[i];
    }
}

/// Adds `src` into `dst` element-wise: `dst[i] += src[i]`.
#[inline]
pub fn add_inplace(mode: SimdMode, dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if mode == SimdMode::Avx2FmaF16c {
        unsafe {
            add_inplace_avx2(dst, src);
        }
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

/// Parameterless LayerNorm (`eps = 1e-5`): `out[i] = (x[i] - mean) * inv_std`.
#[inline]
pub fn layer_norm_no_affine(mode: SimdMode, x: &[f32], out: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(out.len(), n);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if mode == SimdMode::Avx2FmaF16c && n >= 8 {
        unsafe {
            layer_norm_no_affine_avx2(x, out);
        }
        return;
    }
    let inv_n = 1.0 / (n as f32);
    let mut sum = 0.0f32;
    for &v in x {
        sum += v;
    }
    let mean = sum * inv_n;
    let mut var = 0.0f32;
    for &v in x {
        let d = v - mean;
        var += d * d;
    }
    let inv_std = 1.0 / (var * inv_n + 1e-5).sqrt();
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = (v - mean) * inv_std;
    }
}

/// Affine LayerNorm (`eps = 1e-5`) with f16 weight & bias, in-place.
#[inline]
pub fn layer_norm_affine_f16_inplace(
    mode: SimdMode,
    x: &mut [f32],
    weight_f16: &[u16],
    bias_f16: &[u16],
) {
    let n = x.len();
    debug_assert_eq!(weight_f16.len(), n);
    debug_assert_eq!(bias_f16.len(), n);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if mode == SimdMode::Avx2FmaF16c && n >= 8 {
        unsafe {
            layer_norm_affine_f16_inplace_avx2(x, weight_f16, bias_f16);
        }
        return;
    }

    let lut = f16_lut();
    let inv_n = 1.0 / (n as f32);
    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += v;
    }
    let mean = sum * inv_n;
    let mut var = 0.0f32;
    for &v in x.iter() {
        let d = v - mean;
        var += d * d;
    }
    let inv_std = 1.0 / (var * inv_n + 1e-5).sqrt();
    for i in 0..n {
        let w = lut[weight_f16[i] as usize];
        let b = lut[bias_f16[i] as usize];
        x[i] = (x[i] - mean) * inv_std * w + b;
    }
}

/// RMSNorm matching PyTorch `ConverterNetwork`:
/// `x *= 1.0 / sqrt(mean(x^2) + f32::EPSILON)`.
#[inline]
pub fn rms_norm_inplace(x: &mut [f32]) {
    let n = x.len() as f32;
    let mut sq = 0.0f32;
    for &v in x.iter() {
        sq += v * v;
    }
    let scale = 1.0 / (sq / n + f32::EPSILON).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
}

/// L2 normalization matching PyTorch `F.normalize(x, dim=1, eps=1e-6)`.
#[inline]
pub fn l2_normalize(src: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    let mut sq = 0.0f32;
    for &v in src {
        sq += v * v;
    }
    let inv = 1.0 / sq.sqrt().max(1e-6);
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = s * inv;
    }
}

/// GELU with tanh approximation (`F.gelu(x, approximate="tanh")`) in-place.
#[inline]
pub fn gelu_tanh_inplace(mode: SimdMode, x: &mut [f32]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if mode == SimdMode::Avx2FmaF16c && x.len() >= 8 {
        unsafe {
            gelu_tanh_inplace_avx2(x);
        }
        return;
    }
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044_715;
    for v in x.iter_mut() {
        let a = *v;
        let inner = SQRT_2_OVER_PI * (a + COEFF * a * a * a);
        *v = 0.5 * a * (1.0 + inner.tanh());
    }
}

/// SiLU (`x * sigmoid(x)`) in-place.
#[inline]
pub fn silu_inplace(mode: SimdMode, x: &mut [f32]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if mode == SimdMode::Avx2FmaF16c && x.len() >= 8 {
        unsafe {
            silu_inplace_avx2(x);
        }
        return;
    }
    for v in x.iter_mut() {
        let a = *v;
        *v = a / (1.0 + (-a).exp());
    }
}

/// Numerically stable in-place softmax.
#[inline]
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-30);
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Computes the 256 pitch squared-difference features from a 560-sample frame:
/// `out[k] = sqrt(max(sum_{j=0..304} (frame[256 + j] - frame[256 + j - (k + 1)])^2, 0) * (2.0 / 304.0))`.
#[inline]
pub fn corr_diff_560(mode: SimdMode, frame: &[f32; 560], out: &mut [f32; 256]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if mode == SimdMode::Avx2FmaF16c {
        unsafe {
            corr_diff_560_avx2(frame, out);
        }
        return;
    }

    const SCALE: f32 = 2.0 / 304.0;
    let reference = &frame[256..560];
    for k in 0..256 {
        let tau = k + 1;
        let lag = &frame[256 - tau..560 - tau];
        let mut sum = 0.0f32;
        for j in 0..304 {
            let d = reference[j] - lag[j];
            sum += d * d;
        }
        out[k] = (sum * SCALE).sqrt();
    }
}

// ============================================================================
// Scalar Fallback Implementations
// ============================================================================

fn gemv_f16_scalar(
    w_f16: &[u16],
    bias_f16: Option<&[u16]>,
    x: &[f32],
    y: &mut [f32],
    out_c: usize,
    in_c: usize,
    accumulate: bool,
) {
    let lut = f16_lut();
    let in_c4 = in_c & !3;
    for r in 0..out_c {
        let row = &w_f16[r * in_c..(r + 1) * in_c];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut j = 0;
        while j < in_c4 {
            s0 += lut[row[j] as usize] * x[j];
            s1 += lut[row[j + 1] as usize] * x[j + 1];
            s2 += lut[row[j + 2] as usize] * x[j + 2];
            s3 += lut[row[j + 3] as usize] * x[j + 3];
            j += 4;
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        while j < in_c {
            sum += lut[row[j] as usize] * x[j];
            j += 1;
        }
        if accumulate {
            y[r] += sum;
        } else {
            let b = bias_f16.map_or(0.0, |bs| lut[bs[r] as usize]);
            y[r] = sum + b;
        }
    }
}

fn gemv_f32_scalar(w_f32: &[f32], x: &[f32], y: &mut [f32], out_c: usize, in_c: usize) {
    let in_c4 = in_c & !3;
    for r in 0..out_c {
        let row = &w_f32[r * in_c..(r + 1) * in_c];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut j = 0;
        while j < in_c4 {
            s0 += row[j] * x[j];
            s1 += row[j + 1] * x[j + 1];
            s2 += row[j + 2] * x[j + 2];
            s3 += row[j + 3] * x[j + 3];
            j += 4;
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        while j < in_c {
            sum += row[j] * x[j];
            j += 1;
        }
        y[r] = sum;
    }
}

// ============================================================================
// AVX2 + FMA + F16C Implementations
// ============================================================================

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// 4-row parallel horizontal sum: reduces `(v0, v1, v2, v3)` into 4 `f32` scalars in one `__m128`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn hsum4_256_ps(
    v0: std::arch::x86_64::__m256,
    v1: std::arch::x86_64::__m256,
    v2: std::arch::x86_64::__m256,
    v3: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let h01 = _mm256_hadd_ps(v0, v1);
    let h23 = _mm256_hadd_ps(v2, v3);
    let h0123 = _mm256_hadd_ps(h01, h23);
    let lo = _mm256_castps256_ps128(h0123);
    let hi = _mm256_extractf128_ps(h0123, 1);
    _mm_add_ps(lo, hi)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_f16_avx2(
    w_f16: &[u16],
    bias_f16: Option<&[u16]>,
    x: &[f32],
    y: &mut [f32],
    out_c: usize,
    in_c: usize,
    accumulate: bool,
) {
    use std::arch::x86_64::*;

    let w_ptr = w_f16.as_ptr();
    let x_ptr = x.as_ptr();
    let y_ptr = y.as_mut_ptr();
    let lut = f16_lut();

    let in_c16 = in_c & !15;
    let in_c8 = in_c & !7;
    let out_c4 = out_c & !3;

    let mut r = 0;
    while r < out_c4 {
        let r0 = w_ptr.add(r * in_c);
        let r1 = w_ptr.add((r + 1) * in_c);
        let r2 = w_ptr.add((r + 2) * in_c);
        let r3 = w_ptr.add((r + 3) * in_c);

        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut b0 = _mm256_setzero_ps();
        let mut b1 = _mm256_setzero_ps();
        let mut b2 = _mm256_setzero_ps();
        let mut b3 = _mm256_setzero_ps();

        let mut j = 0;
        while j < in_c16 {
            let vx0 = _mm256_loadu_ps(x_ptr.add(j));
            let vx1 = _mm256_loadu_ps(x_ptr.add(j + 8));

            let w00 = _mm256_cvtph_ps(_mm_loadu_si128(r0.add(j) as *const __m128i));
            let w01 = _mm256_cvtph_ps(_mm_loadu_si128(r0.add(j + 8) as *const __m128i));
            a0 = _mm256_fmadd_ps(w00, vx0, a0);
            b0 = _mm256_fmadd_ps(w01, vx1, b0);

            let w10 = _mm256_cvtph_ps(_mm_loadu_si128(r1.add(j) as *const __m128i));
            let w11 = _mm256_cvtph_ps(_mm_loadu_si128(r1.add(j + 8) as *const __m128i));
            a1 = _mm256_fmadd_ps(w10, vx0, a1);
            b1 = _mm256_fmadd_ps(w11, vx1, b1);

            let w20 = _mm256_cvtph_ps(_mm_loadu_si128(r2.add(j) as *const __m128i));
            let w21 = _mm256_cvtph_ps(_mm_loadu_si128(r2.add(j + 8) as *const __m128i));
            a2 = _mm256_fmadd_ps(w20, vx0, a2);
            b2 = _mm256_fmadd_ps(w21, vx1, b2);

            let w30 = _mm256_cvtph_ps(_mm_loadu_si128(r3.add(j) as *const __m128i));
            let w31 = _mm256_cvtph_ps(_mm_loadu_si128(r3.add(j + 8) as *const __m128i));
            a3 = _mm256_fmadd_ps(w30, vx0, a3);
            b3 = _mm256_fmadd_ps(w31, vx1, b3);

            j += 16;
        }

        a0 = _mm256_add_ps(a0, b0);
        a1 = _mm256_add_ps(a1, b1);
        a2 = _mm256_add_ps(a2, b2);
        a3 = _mm256_add_ps(a3, b3);

        while j < in_c8 {
            let vx = _mm256_loadu_ps(x_ptr.add(j));
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(r0.add(j) as *const __m128i)), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(r1.add(j) as *const __m128i)), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(r2.add(j) as *const __m128i)), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(r3.add(j) as *const __m128i)), vx, a3);
            j += 8;
        }

        let mut sums = hsum4_256_ps(a0, a1, a2, a3);
        if j < in_c {
            let mut t = [0.0f32; 4];
            _mm_storeu_ps(t.as_mut_ptr(), sums);
            while j < in_c {
                let xv = *x_ptr.add(j);
                t[0] += lut[*r0.add(j) as usize] * xv;
                t[1] += lut[*r1.add(j) as usize] * xv;
                t[2] += lut[*r2.add(j) as usize] * xv;
                t[3] += lut[*r3.add(j) as usize] * xv;
                j += 1;
            }
            sums = _mm_loadu_ps(t.as_ptr());
        }

        if accumulate {
            let prev = _mm_loadu_ps(y_ptr.add(r));
            _mm_storeu_ps(y_ptr.add(r), _mm_add_ps(prev, sums));
        } else if let Some(bs) = bias_f16 {
            let b_half = _mm_loadl_epi64(bs.as_ptr().add(r) as *const __m128i);
            let b_ps = _mm_cvtph_ps(b_half);
            _mm_storeu_ps(y_ptr.add(r), _mm_add_ps(sums, b_ps));
        } else {
            _mm_storeu_ps(y_ptr.add(r), sums);
        }

        r += 4;
    }

    while r < out_c {
        let r0 = w_ptr.add(r * in_c);
        let mut a0 = _mm256_setzero_ps();
        let mut j = 0;
        while j < in_c8 {
            let vx = _mm256_loadu_ps(x_ptr.add(j));
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(r0.add(j) as *const __m128i));
            a0 = _mm256_fmadd_ps(w0, vx, a0);
            j += 8;
        }
        let mut sum = hsum256_ps(a0);
        while j < in_c {
            sum += lut[*r0.add(j) as usize] * *x_ptr.add(j);
            j += 1;
        }
        if accumulate {
            *y_ptr.add(r) += sum;
        } else {
            let b = bias_f16.map_or(0.0, |bs| lut[bs[r] as usize]);
            *y_ptr.add(r) = sum + b;
        }
        r += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_f32_avx2(w_f32: &[f32], x: &[f32], y: &mut [f32], out_c: usize, in_c: usize) {
    use std::arch::x86_64::*;

    let w_ptr = w_f32.as_ptr();
    let x_ptr = x.as_ptr();
    let y_ptr = y.as_mut_ptr();

    let in_c8 = in_c & !7;
    let out_c4 = out_c & !3;

    let mut r = 0;
    while r < out_c4 {
        let r0 = w_ptr.add(r * in_c);
        let r1 = w_ptr.add((r + 1) * in_c);
        let r2 = w_ptr.add((r + 2) * in_c);
        let r3 = w_ptr.add((r + 3) * in_c);

        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();

        let mut j = 0;
        while j < in_c8 {
            let vx = _mm256_loadu_ps(x_ptr.add(j));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(j)), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(j)), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(j)), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(j)), vx, a3);
            j += 8;
        }

        let mut sums = hsum4_256_ps(a0, a1, a2, a3);
        if j < in_c {
            let mut t = [0.0f32; 4];
            _mm_storeu_ps(t.as_mut_ptr(), sums);
            while j < in_c {
                let xv = *x_ptr.add(j);
                t[0] += *r0.add(j) * xv;
                t[1] += *r1.add(j) * xv;
                t[2] += *r2.add(j) * xv;
                t[3] += *r3.add(j) * xv;
                j += 1;
            }
            sums = _mm_loadu_ps(t.as_ptr());
        }
        _mm_storeu_ps(y_ptr.add(r), sums);
        r += 4;
    }

    while r < out_c {
        let r0 = w_ptr.add(r * in_c);
        let mut a0 = _mm256_setzero_ps();
        let mut j = 0;
        while j < in_c8 {
            let vx = _mm256_loadu_ps(x_ptr.add(j));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(j)), vx, a0);
            j += 8;
        }
        let mut sum = hsum256_ps(a0);
        while j < in_c {
            sum += *r0.add(j) * *x_ptr.add(j);
            j += 1;
        }
        *y_ptr.add(r) = sum;
        r += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn weighted_sum_32_avx2(weights: &[f32], values: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;

    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();

    let v_ptr = values.as_ptr();
    for (t, &w) in weights.iter().enumerate() {
        let vw = _mm256_set1_ps(w);
        let row = v_ptr.add(t * 32);
        a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(row), a0);
        a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(row.add(8)), a1);
        a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(row.add(16)), a2);
        a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(row.add(24)), a3);
    }

    let o_ptr = out.as_mut_ptr();
    _mm256_storeu_ps(o_ptr, a0);
    _mm256_storeu_ps(o_ptr.add(8), a1);
    _mm256_storeu_ps(o_ptr.add(16), a2);
    _mm256_storeu_ps(o_ptr.add(24), a3);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn mul_add_f16_avx2(w_f16: &[u16], x: &[f32], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = y.len();
    let n16 = n & !15;
    let n8 = n & !7;
    let wp = w_f16.as_ptr();
    let xp = x.as_ptr();
    let yp = y.as_mut_ptr();
    let mut i = 0;
    while i < n16 {
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i) as *const __m128i));
        let w1 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i + 8) as *const __m128i));
        let x0 = _mm256_loadu_ps(xp.add(i));
        let x1 = _mm256_loadu_ps(xp.add(i + 8));
        let y0 = _mm256_loadu_ps(yp.add(i));
        let y1 = _mm256_loadu_ps(yp.add(i + 8));
        _mm256_storeu_ps(yp.add(i), _mm256_fmadd_ps(w0, x0, y0));
        _mm256_storeu_ps(yp.add(i + 8), _mm256_fmadd_ps(w1, x1, y1));
        i += 16;
    }
    while i < n8 {
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i) as *const __m128i));
        let x0 = _mm256_loadu_ps(xp.add(i));
        let y0 = _mm256_loadu_ps(yp.add(i));
        _mm256_storeu_ps(yp.add(i), _mm256_fmadd_ps(w0, x0, y0));
        i += 8;
    }
    let lut = f16_lut();
    while i < n {
        *yp.add(i) += lut[*wp.add(i) as usize] * *xp.add(i);
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn add_inplace_avx2(dst: &mut [f32], src: &[f32]) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let n8 = n & !7;
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0;
    while i < n8 {
        let d = _mm256_loadu_ps(dp.add(i));
        let s = _mm256_loadu_ps(sp.add(i));
        _mm256_storeu_ps(dp.add(i), _mm256_add_ps(d, s));
        i += 8;
    }
    while i < n {
        *dp.add(i) += *sp.add(i);
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn layer_norm_no_affine_avx2(x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let n8 = n & !7;
    let xp = x.as_ptr();
    let op = out.as_mut_ptr();

    let mut vsum = _mm256_setzero_ps();
    let mut i = 0;
    while i < n8 {
        vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(xp.add(i)));
        i += 8;
    }
    let mut sum = hsum256_ps(vsum);
    while i < n {
        sum += *xp.add(i);
        i += 1;
    }
    let inv_n = 1.0 / (n as f32);
    let mean = sum * inv_n;
    let vmean = _mm256_set1_ps(mean);

    let mut vvar = _mm256_setzero_ps();
    i = 0;
    while i < n8 {
        let d = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), vmean);
        vvar = _mm256_fmadd_ps(d, d, vvar);
        i += 8;
    }
    let mut var = hsum256_ps(vvar);
    while i < n {
        let d = *xp.add(i) - mean;
        var += d * d;
        i += 1;
    }
    let inv_std = 1.0 / (var * inv_n + 1e-5).sqrt();
    let vinv = _mm256_set1_ps(inv_std);

    i = 0;
    while i < n8 {
        let d = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), vmean);
        _mm256_storeu_ps(op.add(i), _mm256_mul_ps(d, vinv));
        i += 8;
    }
    while i < n {
        *op.add(i) = (*xp.add(i) - mean) * inv_std;
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn layer_norm_affine_f16_inplace_avx2(
    x: &mut [f32],
    weight_f16: &[u16],
    bias_f16: &[u16],
) {
    use std::arch::x86_64::*;
    let n = x.len();
    let n8 = n & !7;
    let xp = x.as_mut_ptr();
    let wp = weight_f16.as_ptr();
    let bp = bias_f16.as_ptr();

    let mut vsum = _mm256_setzero_ps();
    let mut i = 0;
    while i < n8 {
        vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(xp.add(i)));
        i += 8;
    }
    let mut sum = hsum256_ps(vsum);
    while i < n {
        sum += *xp.add(i);
        i += 1;
    }
    let inv_n = 1.0 / (n as f32);
    let mean = sum * inv_n;
    let vmean = _mm256_set1_ps(mean);

    let mut vvar = _mm256_setzero_ps();
    i = 0;
    while i < n8 {
        let d = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), vmean);
        vvar = _mm256_fmadd_ps(d, d, vvar);
        i += 8;
    }
    let mut var = hsum256_ps(vvar);
    while i < n {
        let d = *xp.add(i) - mean;
        var += d * d;
        i += 1;
    }
    let inv_std = 1.0 / (var * inv_n + 1e-5).sqrt();
    let vinv = _mm256_set1_ps(inv_std);

    i = 0;
    while i < n8 {
        let d = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), vmean), vinv);
        let w = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i) as *const __m128i));
        let b = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(i) as *const __m128i));
        _mm256_storeu_ps(xp.add(i), _mm256_fmadd_ps(d, w, b));
        i += 8;
    }
    let lut = f16_lut();
    while i < n {
        let w = lut[*wp.add(i) as usize];
        let b = lut[*bp.add(i) as usize];
        *xp.add(i) = (*xp.add(i) - mean) * inv_std * w + b;
        i += 1;
    }
}

/// Fast accurate AVX2 `exp(x)` (~1e-6 relative accuracy for `x in [-88, 88]`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn exp256_ps(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_max_ps(_mm256_set1_ps(-88.0), _mm256_min_ps(_mm256_set1_ps(88.0), x));
    let log2e = _mm256_set1_ps(1.442_695_040_888_963_4);
    let ln2_hi = _mm256_set1_ps(0.693_359_375);
    let ln2_lo = _mm256_set1_ps(-2.121_944_4e-4);

    let fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    // r = x - fx * ln2
    let r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, x));

    // Degree-5 minimax polynomial for exp(r) on [-ln2/2, ln2/2]
    let c5 = _mm256_set1_ps(1.388_889e-3);
    let c4 = _mm256_set1_ps(8.333_334e-3);
    let c3 = _mm256_set1_ps(4.166_666_8e-2);
    let c2 = _mm256_set1_ps(1.666_666_7e-1);
    let c1 = _mm256_set1_ps(5.0e-1);
    let one = _mm256_set1_ps(1.0);

    let mut p = _mm256_fmadd_ps(c5, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, c1);
    let r2 = _mm256_mul_ps(r, r);
    p = _mm256_fmadd_ps(p, r2, _mm256_add_ps(r, one));

    // Scale by 2^fx via IEEE-754 exponent bits
    let ki = _mm256_cvtps_epi32(fx);
    let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
    _mm256_mul_ps(p, pow2)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gelu_tanh_inplace_avx2(x: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let n8 = n & !7;
    let xp = x.as_mut_ptr();

    let sqrt_2_pi = _mm256_set1_ps(0.797_884_6);
    let coeff = _mm256_set1_ps(0.044_715);
    let neg_two = _mm256_set1_ps(-2.0);
    let one = _mm256_set1_ps(1.0);
    let clamp_hi = _mm256_set1_ps(10.0);
    let clamp_lo = _mm256_set1_ps(-10.0);

    let mut i = 0;
    while i < n8 {
        let v = _mm256_loadu_ps(xp.add(i));
        let v2 = _mm256_mul_ps(v, v);
        let v3 = _mm256_mul_ps(v2, v);
        let inner = _mm256_mul_ps(sqrt_2_pi, _mm256_fmadd_ps(coeff, v3, v));
        // 0.5 * (1 + tanh(u)) = 1 / (1 + exp(-2u))
        let u = _mm256_max_ps(clamp_lo, _mm256_min_ps(clamp_hi, inner));
        let em2u = exp256_ps(_mm256_mul_ps(neg_two, u));
        let sig = _mm256_div_ps(one, _mm256_add_ps(one, em2u));
        _mm256_storeu_ps(xp.add(i), _mm256_mul_ps(v, sig));
        i += 8;
    }
    while i < n {
        let a = *xp.add(i);
        let inner = 0.797_884_6 * (a + 0.044_715 * a * a * a);
        *xp.add(i) = 0.5 * a * (1.0 + inner.tanh());
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn silu_inplace_avx2(x: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let n8 = n & !7;
    let xp = x.as_mut_ptr();
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();

    let mut i = 0;
    while i < n8 {
        let v = _mm256_loadu_ps(xp.add(i));
        let em = exp256_ps(_mm256_sub_ps(zero, v));
        let out = _mm256_div_ps(v, _mm256_add_ps(one, em));
        _mm256_storeu_ps(xp.add(i), out);
        i += 8;
    }
    while i < n {
        let a = *xp.add(i);
        *xp.add(i) = a / (1.0 + (-a).exp());
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn corr_diff_560_avx2(frame: &[f32; 560], out: &mut [f32; 256]) {
    use std::arch::x86_64::*;

    let fp = frame.as_ptr();
    let ref_p = fp.add(256);
    let op = out.as_mut_ptr();
    let scale = _mm_set1_ps(2.0 / 304.0);

    // 304 = 38 * 8, 256 = 64 * 4
    let mut k = 0;
    while k < 256 {
        let l0 = fp.add(255 - k);
        let l1 = fp.add(254 - k);
        let l2 = fp.add(253 - k);
        let l3 = fp.add(252 - k);

        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut s2 = _mm256_setzero_ps();
        let mut s3 = _mm256_setzero_ps();

        let mut j = 0;
        while j < 304 {
            let vr = _mm256_loadu_ps(ref_p.add(j));
            let d0 = _mm256_sub_ps(vr, _mm256_loadu_ps(l0.add(j)));
            let d1 = _mm256_sub_ps(vr, _mm256_loadu_ps(l1.add(j)));
            let d2 = _mm256_sub_ps(vr, _mm256_loadu_ps(l2.add(j)));
            let d3 = _mm256_sub_ps(vr, _mm256_loadu_ps(l3.add(j)));
            s0 = _mm256_fmadd_ps(d0, d0, s0);
            s1 = _mm256_fmadd_ps(d1, d1, s1);
            s2 = _mm256_fmadd_ps(d2, d2, s2);
            s3 = _mm256_fmadd_ps(d3, d3, s3);
            j += 8;
        }

        let sums = hsum4_256_ps(s0, s1, s2, s3);
        let res = _mm_sqrt_ps(_mm_mul_ps(sums, scale));
        _mm_storeu_ps(op.add(k), res);
        k += 4;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f16::f32_to_f16;

    #[test]
    fn avx2_vs_scalar_parity() {
        let avx = SimdMode::detect(false);
        let sca = SimdMode::Scalar;

        // GEMV f16
        let out_c = 131;
        let in_c = 128;
        let w: Vec<u16> = (0..out_c * in_c)
            .map(|i| f32_to_f16(((i as f32 * 0.13).sin()) * 0.5))
            .collect();
        let b: Vec<u16> = (0..out_c)
            .map(|i| f32_to_f16(((i as f32 * 0.07).cos()) * 0.1))
            .collect();
        let x: Vec<f32> = (0..in_c).map(|i| (i as f32 * 0.21).sin()).collect();
        let mut y_avx = vec![0.0; out_c];
        let mut y_sca = vec![0.0; out_c];
        gemv_f16(avx, &w, Some(&b), &x, &mut y_avx, out_c, in_c);
        gemv_f16(sca, &w, Some(&b), &x, &mut y_sca, out_c, in_c);
        for (a, s) in y_avx.iter().zip(y_sca.iter()) {
            assert!((a - s).abs() < 1e-4, "gemv mismatch: avx={a}, sca={s}");
        }

        // GELU & SiLU
        let mut g_avx: Vec<f32> = (-64..64).map(|i| i as f32 * 0.15).collect();
        let mut g_sca = g_avx.clone();
        gelu_tanh_inplace(avx, &mut g_avx);
        gelu_tanh_inplace(sca, &mut g_sca);
        for (a, s) in g_avx.iter().zip(g_sca.iter()) {
            assert!((a - s).abs() < 1e-4, "gelu mismatch: avx={a}, sca={s}");
        }

        let mut s_avx: Vec<f32> = (-64..64).map(|i| i as f32 * 0.15).collect();
        let mut s_sca = s_avx.clone();
        silu_inplace(avx, &mut s_avx);
        silu_inplace(sca, &mut s_sca);
        for (a, s) in s_avx.iter().zip(s_sca.iter()) {
            assert!((a - s).abs() < 1e-4, "silu mismatch: avx={a}, sca={s}");
        }

        // corr_diff_560
        let mut frame = [0.0f32; 560];
        for (i, v) in frame.iter_mut().enumerate() {
            *v = (i as f32 * 0.1).sin() * 0.7 + (i as f32 * 0.23).cos() * 0.2;
        }
        let mut c_avx = [0.0f32; 256];
        let mut c_sca = [0.0f32; 256];
        corr_diff_560(avx, &frame, &mut c_avx);
        corr_diff_560(sca, &frame, &mut c_sca);
        for (a, s) in c_avx.iter().zip(c_sca.iter()) {
            assert!((a - s).abs() < 1e-5, "corr_diff mismatch: avx={a}, sca={s}");
        }
    }
}
