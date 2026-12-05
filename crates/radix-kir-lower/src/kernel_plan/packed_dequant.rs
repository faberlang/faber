//! Host reference arithmetic for `Q5_K` and `Q6_K` packed weight superblocks.
//!
//! The decoders borrow one complete little-endian stored block and return 256 owned f32 values
//! in logical weight order. The bytes are not self-describing: callers select the decoder, and
//! only the byte count is validated. Every scale/quant bit pattern is accepted, including
//! non-finite half scales. `packed.rs` owns layout admission, other decoders, and the public
//! `dequant_packed_block` dispatcher; [`PackedStorageLayout`] owns stored block geometry.
//!
//! No MIR arenas or side tables are needed. The dense GEMM probe consumes already-expanded
//! weights in output-major row order; it does not stream or dequantize them. All results are
//! in-memory, with no file access, diagnostic emission, external tools, or device execution.
//! Wrong block lengths return [`PackedDequantError`] before indexing. The scale-table and GEMM
//! helpers instead require caller-supplied index/shape bounds and can panic on misuse.
//!
//! `packed_dequant_test.rs` checks synthetic `Q5_K` values, a dot product, and both size refusals.
//! Complete external-format conformance and successful `Q6_K` value decoding are not verified
//! by those fixtures; they are not device-execution proofs.

use super::packed::PackedDequantError;
use radix_mir::abi::PackedStorageLayout;

/// Expand IEEE-754 binary16 bits into binary32 without floating-point arithmetic.
///
/// Every finite half is represented exactly, including subnormals and signed zero. Infinities
/// retain their sign; NaN fraction bits are shifted into the binary32 payload without
/// canonicalization or explicit quieting. All 16-bit inputs are accepted; byte order must be
/// handled before calling this function. This is a bit conversion, not validation that a scale
/// is finite or positive.
#[must_use]
pub fn half_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) & 0x1;
    let exp = u32::from(bits >> 10) & 0x1f;
    let frac = u32::from(bits & 0x3ff);
    let bits32 = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // Half subnormals have no implicit leading one; normalize the fraction before
            // constructing the binary32 exponent and removing that leading bit.
            let p = 32 - frac.leading_zeros();
            (sign << 31) | ((p + 102) << 23) | ((frac << (24 - p)) - (1 << 23))
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits32)
}

/// Decode one unsigned six-bit `(scale, minimum)` pair from a packed scale table.
///
/// The `Q4_K`/`Q5_K` table has 12 bytes encoding eight pairs. Callers supply `index` in `0..8`
/// and at least 12 bytes; trailing bytes are ignored. Pairs 0 through 3 take their low six bits
/// directly; pairs 4 through 7 combine nibbles with high bits stored in the earlier bytes. Both
/// returned components are in `0..=63`; their multiplication by the block's half scales is left
/// to the decoder.
///
/// # Panics
///
/// Panics if a byte indexed by the selected pair is absent. Indices outside `0..8` are unsupported;
/// they can panic on indexing or arithmetic overflow and are not rejected with a typed error.
#[must_use]
pub fn get_scale_min_k4(index: usize, scales: &[u8]) -> (u8, u8) {
    if index < 4 {
        (scales[index] & 63, scales[index + 4] & 63)
    } else {
        (
            (scales[index + 4] & 0x0f) | ((scales[index - 4] >> 6) << 4),
            (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4),
        )
    }
}

/// Decode one 176-byte `Q5_K` superblock into 256 logical f32 weights.
///
/// The layout is two little-endian half scales (`d`, `dmin`), 12 packed scale/minimum bytes, 32
/// high-bit bytes, and 128 nibble bytes. Each group of 32 values uses `d * scale * quant - dmin *
/// minimum`, with a five-bit unsigned quant. The eight scale/minimum pairs each govern 32
/// consecutive logical weights. Output order is the logical element order, not byte order in the
/// nibble array; the input is not modified.
///
/// # Errors
///
/// Returns [`PackedDequantError::BlockBytesMismatch`] unless `block` is exactly 176 bytes.
/// Length is checked before any slices or indexing. Payload values, including non-finite scales,
/// are not otherwise validated.
pub fn dequant_q5_k(block: &[u8]) -> Result<[f32; 256], PackedDequantError> {
    let want = PackedStorageLayout::Q5_K.block_bytes() as usize;
    if block.len() != want {
        return Err(PackedDequantError::BlockBytesMismatch {
            expected: PackedStorageLayout::Q5_K.block_bytes(),
            actual: block.len(),
        });
    }
    let d = half_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let min = half_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qh = &block[16..48];
    let qs = &block[48..176];
    let mut y = [0.0f32; 256];
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;
    let mut ql_off = 0usize;
    let mut is = 0usize;
    let mut out = 0usize;
    // Each nibble byte serves two adjacent 32-element groups. Successive pairs reuse the same
    // high-bit bytes with the next two bit planes, preserving logical order.
    for _pair in 0..4 {
        let (sc, m) = get_scale_min_k4(is, scales);
        let d1 = d * f32::from(sc);
        let m1 = min * f32::from(m);
        let (sc, m) = get_scale_min_k4(is + 1, scales);
        let d2 = d * f32::from(sc);
        let m2 = min * f32::from(m);
        for l in 0..32usize {
            let q = qs[ql_off + l];
            let lo = (q & 0x0f) + u8::from(qh[l] & u1 != 0) * 16;
            y[out + l] = d1 * f32::from(lo) - m1;
        }
        for l in 0..32usize {
            let q = qs[ql_off + l];
            let hi = (q >> 4) + u8::from(qh[l] & u2 != 0) * 16;
            y[out + 32 + l] = d2 * f32::from(hi) - m2;
        }
        ql_off += 32;
        is += 2;
        out += 64;
        u1 <<= 2;
        u2 <<= 2;
    }
    Ok(y)
}

/// Decode one 210-byte `Q6_K` superblock into 256 logical f32 weights.
///
/// The layout is 128 low-nibble bytes, 64 high-bit bytes, 16 signed scale bytes, and one
/// little-endian half scale `d`. Six-bit quants are biased by 32 to obtain `-32..=31`; each
/// 16-element group is multiplied by its signed scale and `d`. The returned array restores logical
/// weight order without modifying the input.
///
/// # Errors
///
/// Returns [`PackedDequantError::BlockBytesMismatch`] unless `block` is exactly 210 bytes.
/// Length is checked before any slices or indexing. Payload values, including non-finite scales,
/// are not otherwise validated.
#[allow(clippy::cast_possible_truncation)]
pub fn dequant_q6_k(block: &[u8]) -> Result<[f32; 256], PackedDequantError> {
    let want = PackedStorageLayout::Q6_K.block_bytes() as usize;
    if block.len() != want {
        return Err(PackedDequantError::BlockBytesMismatch {
            expected: PackedStorageLayout::Q6_K.block_bytes(),
            actual: block.len(),
        });
    }
    let d = half_to_f32(u16::from_le_bytes([block[208], block[209]]));
    let ql = &block[0..128];
    let qh = &block[128..192];
    let sc = &block[192..208];
    let mut y = [0.0f32; 256];
    // A 128-value half-block interleaves four 32-value bands in the low/high arrays. The scale
    // index advances every 16 values, independently of those band boundaries.
    for n in [0usize, 128] {
        let sc_base = n / 16;
        let ql_off = n / 2;
        let qh_byte_off = n / 4;
        for l in 0..32usize {
            let is = l / 16;
            let q1 = i32::from((ql[ql_off + l] & 0x0f) | ((qh[qh_byte_off + l] & 3) << 4)) - 32;
            let q2 =
                i32::from((ql[ql_off + l + 32] & 0x0f) | (((qh[qh_byte_off + l] >> 2) & 3) << 4))
                    - 32;
            let q3 =
                i32::from((ql[ql_off + l] >> 4) | (((qh[qh_byte_off + l] >> 4) & 3) << 4)) - 32;
            let q4 =
                i32::from((ql[ql_off + l + 32] >> 4) | (((qh[qh_byte_off + l] >> 6) & 3) << 4))
                    - 32;
            // Scale bytes are signed multipliers; treating them as unsigned changes the format even
            // though the six-bit quant itself was reconstructed unsigned.
            let sc0 = f32::from(sc[sc_base + is].cast_signed());
            let sc2 = f32::from(sc[sc_base + is + 2].cast_signed());
            let sc4 = f32::from(sc[sc_base + is + 4].cast_signed());
            let sc6 = f32::from(sc[sc_base + is + 6].cast_signed());
            y[n + l] = d * sc0 * f32::from(q1 as i8);
            y[n + l + 32] = d * sc2 * f32::from(q2 as i8);
            y[n + l + 64] = d * sc4 * f32::from(q3 as i8);
            y[n + l + 96] = d * sc6 * f32::from(q4 as i8);
        }
    }
    Ok(y)
}

/// Compute a dense f32 reference product using output-major stored weight rows.
///
/// `left` is row-major `[m, k]`, `right` is row-major `[n, k]`, and the owned result is row-major
/// `[m, n]`: `out[row, col] = sum(left[row, kk] * right[col, kk])`. Thus `right` is the container's
/// `[out, in]` weight order, not a conventional row-major `[k, n]` matrix. The caller supplies
/// already-dequantized weights; this helper imposes no per-block size limit.
///
/// Supply at least `m * k` left elements and `n * k` right elements, with all dimension products
/// and indices representable in `usize`. Extra elements are ignored. Zero `m` or `n` returns an
/// empty vector; zero `k` returns a zero-filled output. Accumulation follows increasing `kk` in f32
/// with no explicit fused multiply-add, compensation, or non-finite-value checks. The function
/// allocates only the result vector and borrows both inputs for the duration of the computation.
///
/// # Panics
///
/// Panics on an accessed out-of-bounds input, an unrepresentable output allocation, or index
/// arithmetic overflow when overflow checks are enabled. Saturating the allocation length is
/// not input-shape validation.
#[must_use]
pub fn packed_gemm_f32(left: &[f32], right: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m.saturating_mul(n)];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += left[row * k + kk] * right[col * k + kk];
            }
            out[row * n + col] = acc;
        }
    }
    out
}

/// Construct a deterministic `Q5_K` superblock whose 256 decoded values are all `1.0`.
///
/// The owned bytes use half scales `d = 1`, `dmin = 0`, unit group scales and nibbles, and zero
/// high bits. This is a small arithmetic fixture, not representative coverage of signed,
/// non-finite, high-bit, or nonzero-minimum cases.
#[must_use]
pub fn synthetic_q5_k_ones_block() -> [u8; 176] {
    let mut block = [0u8; 176];
    // Encode the half scale directly so the fixture does not depend on a float-to-half helper. A
    // zero minimum and zero high-bit planes isolate nibble/scale reconstruction.
    block[0] = 0x00;
    block[1] = 0x3c;
    block[2] = 0x00;
    block[3] = 0x00;
    // Upper scale bits stay zero. Unit low nibbles supply scales for the later four groups without
    // also setting their packed minimum fields.
    for i in 0..4 {
        block[4 + i] = 1;
        block[12 + i] = 1;
    }
    // Populate both nibble planes so neither group of a 64-value pair is left zero.
    for byte in &mut block[48..176] {
        *byte = 0x11;
    }
    block
}

#[cfg(test)]
#[path = "packed_dequant_test.rs"]
mod tests;
