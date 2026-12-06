//! Zero-dependency IEEE 754 binary16 (`f16`) conversion and validation utilities.
//!
//! Includes a precomputed 64K lookup table (`256 KiB`) for high-throughput
//! scalar fallback paths on pre-Haswell CPUs lacking hardware `F16C`.

use std::sync::OnceLock;

/// Raw IEEE 754 binary16 bit pattern (little-endian when deserialized from `.bin`).
pub type F16Bits = u16;

/// Returns `true` if the `f16` bit pattern represents NaN or +/-Infinity.
#[inline]
pub const fn is_non_finite_f16(bits: u16) -> bool {
    (bits & 0x7C00) == 0x7C00
}

/// Converts an IEEE 754 binary16 bit pattern to `f32` in pure Rust.
#[inline]
pub const fn f16_to_f32_const(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits & 0x7C00) >> 10) as u32;
    let mant = (bits & 0x03FF) as u32;

    let f32_bits = if exp == 0 {
        if mant == 0 {
            // +/- 0.0
            sign
        } else {
            // Subnormal binary16 -> normal binary32
            let mut m = mant;
            let mut e: u32 = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        // Inf or NaN
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        // Normal binary16
        let e = exp + (127 - 15);
        sign | (e << 23) | (mant << 13)
    };

    f32::from_bits(f32_bits)
}

/// Converts an `f32` value to IEEE 754 binary16 bit pattern (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        // Inf or NaN
        if mant == 0 {
            return sign | 0x7C00;
        }
        let nan_mant = ((mant >> 13) as u16).max(1);
        return sign | 0x7C00 | nan_mant;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow -> Inf
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        // Underflow -> zero
        return sign;
    }
    if unbiased < -14 {
        // Subnormal f16
        let shift = (-14 - unbiased) as u32;
        let full_mant = mant | 0x0080_0000;
        let round_bit = 1u32 << (shift + 12);
        let mut h_mant = full_mant >> (shift + 13);
        let rem = full_mant & ((round_bit << 1) - 1);
        if rem > round_bit || (rem == round_bit && (h_mant & 1) != 0) {
            h_mant += 1;
        }
        // Check if rounding carried into normal exponent 1
        return sign | (h_mant as u16);
    }

    // Normal f16
    let mut h_exp = (unbiased + 15) as u32;
    let mut h_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7C00;
            }
        }
    }
    sign | ((h_exp as u16) << 10) | (h_mant as u16)
}

/// Global 64K lookup table mapping every `u16` IEEE f16 bit pattern to `f32`.
static F16_LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();

/// Returns a reference to the 64K `f16 -> f32` lookup table.
#[inline]
pub fn f16_lut() -> &'static [f32; 65536] {
    F16_LUT.get_or_init(|| {
        let mut table = vec![0.0f32; 65536].into_boxed_slice();
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = f16_to_f32_const(i as u16);
        }
        table
            .try_into()
            .expect("65536 boxed slice converts to fixed array")
    })
}

/// Fast `f16 -> f32` lookup via the precomputed 64K table.
#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    f16_lut()[bits as usize]
}

/// Converts a slice of little-endian `f16` bytes into `Vec<u16>`, validating
/// that all values are finite (no NaN / Inf).
pub fn parse_f16_le_bytes(bytes: &[u8], label: &str) -> Result<Vec<u16>, String> {
    if bytes.len() % 2 != 0 {
        return Err(format!(
            "{label}: byte length {} is odd (expected IEEE-754 f16 stream)",
            bytes.len()
        ));
    }
    let count = bytes.len() / 2;
    let mut out = Vec::with_capacity(count);
    for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        if is_non_finite_f16(bits) {
            return Err(format!(
                "{label}: non-finite f16 value (0x{bits:04x}) at element index {idx}"
            ));
        }
        out.push(bits);
    }
    Ok(out)
}

/// Converts a slice of `f16` bit patterns to `Vec<f32>`.
pub fn f16_slice_to_f32_vec(src: &[u16]) -> Vec<f32> {
    let lut = f16_lut();
    src.iter().map(|&b| lut[b as usize]).collect()
}

/// Converts a slice of `f16` bit patterns into a destination `f32` slice.
#[inline]
pub fn f16_slice_to_f32(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    let lut = f16_lut();
    for (&b, d) in src.iter().zip(dst.iter_mut()) {
        *d = lut[b as usize];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_common_values() {
        let vals = [
            0.0f32, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 3.140625, 65504.0, -65504.0, 0.000061035156,
            1e-5, -1e-5,
        ];
        for &v in &vals {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!(
                (v - back).abs() <= v.abs() * 1e-3 + 1e-6,
                "v={v}, h=0x{h:04x}, back={back}"
            );
        }
        assert!(is_non_finite_f16(0x7C00)); // +Inf
        assert!(is_non_finite_f16(0xFC00)); // -Inf
        assert!(is_non_finite_f16(0x7E00)); // NaN
        assert!(!is_non_finite_f16(0x7BFF)); // max finite 65504.0
    }
}
