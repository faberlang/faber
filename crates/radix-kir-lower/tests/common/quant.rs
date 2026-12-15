//! Test-side packed weights: random blocks of each layout and an independent
//! closed-form decoder written from the reference dequantization loops of the
//! `GGML` formats (`ggml-quants.c`), with no code shared with the recipe.
use radix_mir::abi::PackedStorageLayout as Layout;

/// A xorshift generator: deterministic, no dependencies.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub fn byte(&mut self) -> u8 {
        (self.next() >> 24) as u8
    }

    /// A float in `[-1, 1)`.
    pub fn unit(&mut self) -> f32 {
        ((self.next() >> 11) as f64 / (1u64 << 52) as f64 * 2.0 - 1.0) as f32
    }

    /// Binary16 bits of a normal number with magnitude in `[2^-6, 2^-1]`: a
    /// plausible quantization scale, and never a subnormal, infinity or NaN.
    pub fn scale_bits(&mut self) -> u16 {
        let sign = u16::from(self.byte() & 1) << 15;
        let exponent = 9 + u16::from(self.byte() % 14);
        let mantissa = (self.next() >> 20) as u16 & 0x3ff;
        sign | (exponent << 10) | mantissa
    }
}

pub fn half(bits: u16) -> f64 {
    let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f64::from(bits & 0x3ff);
    match exponent {
        0 => sign * mantissa * 2f64.powi(-24),
        0x1f => {
            if mantissa == 0.0 {
                sign * f64::INFINITY
            } else {
                f64::NAN
            }
        }
        e => sign * (1.0 + mantissa / 1024.0) * 2f64.powi(e - 15),
    }
}

fn le16(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[0], bytes[1]])
}

/// A random block of `layout`: random payload bytes, plausible scales.
pub fn random_block(layout: Layout, rng: &mut Rng) -> Vec<u8> {
    let mut block: Vec<u8> = (0..layout.block_bytes()).map(|_| rng.byte()).collect();
    let mut put = |at: usize, rng: &mut Rng| {
        let bits = rng.scale_bits().to_le_bytes();
        block[at] = bits[0];
        block[at + 1] = bits[1];
    };
    match layout {
        Layout::Q8_0 | Layout::Q5_0 => put(0, rng),
        Layout::Q4_K | Layout::Q5_K => {
            put(0, rng);
            put(2, rng);
        }
        Layout::Q6_K => put(208, rng),
        Layout::F16 => put(0, rng),
        Layout::Bf16 => {
            // A bfloat16 of magnitude near one.
            let value = rng.unit() * 2.0;
            block.copy_from_slice(&(value.to_bits() >> 16).to_le_bytes()[..2]);
        }
        Layout::MXFP4 | Layout::F32 => unreachable!("not a layout under test"),
    }
    block
}

/// The scale and minimum of sub-block `j` of a K-quant superblock's 12 scale
/// bytes (ggml's `get_scale_min_k4`).
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// The values of one block, by the reference dequantization loops.
pub fn dequantize(layout: Layout, block: &[u8]) -> Vec<f64> {
    match layout {
        Layout::Q8_0 => {
            let d = half(le16(block));
            block[2..34]
                .iter()
                .map(|&q| d * f64::from(q as i8))
                .collect()
        }
        Layout::Q5_0 => {
            let d = half(le16(block));
            let qh = u32::from_le_bytes(block[2..6].try_into().unwrap());
            let qs = &block[6..22];
            let mut y = vec![0.0; 32];
            for j in 0..16 {
                let xh0 = ((qh >> j) << 4) & 0x10;
                let xh1 = (qh >> (j + 12)) & 0x10;
                let x0 = i32::from(qs[j] & 0x0f | xh0 as u8) - 16;
                let x1 = i32::from(qs[j] >> 4 | xh1 as u8) - 16;
                y[j] = f64::from(x0) * d;
                y[j + 16] = f64::from(x1) * d;
            }
            y
        }
        Layout::Q4_K => {
            let d = half(le16(block));
            let min = half(le16(&block[2..]));
            let scales = &block[4..16];
            let mut q = &block[16..144];
            let mut y = Vec::new();
            let mut is = 0;
            for _ in (0..256).step_by(64) {
                let (sc, m) = scale_min_k4(is, scales);
                let (d1, m1) = (d * f64::from(sc), min * f64::from(m));
                let (sc, m) = scale_min_k4(is + 1, scales);
                let (d2, m2) = (d * f64::from(sc), min * f64::from(m));
                for l in 0..32 {
                    y.push(d1 * f64::from(q[l] & 0xf) - m1);
                }
                for l in 0..32 {
                    y.push(d2 * f64::from(q[l] >> 4) - m2);
                }
                q = &q[32..];
                is += 2;
            }
            y
        }
        Layout::Q5_K => {
            let d = half(le16(block));
            let min = half(le16(&block[2..]));
            let scales = &block[4..16];
            let qh = &block[16..48];
            let mut ql = &block[48..176];
            let mut y = Vec::new();
            let (mut is, mut u1, mut u2) = (0, 1u8, 2u8);
            for _ in (0..256).step_by(64) {
                let (sc, m) = scale_min_k4(is, scales);
                let (d1, m1) = (d * f64::from(sc), min * f64::from(m));
                let (sc, m) = scale_min_k4(is + 1, scales);
                let (d2, m2) = (d * f64::from(sc), min * f64::from(m));
                for l in 0..32 {
                    let high = if qh[l] & u1 != 0 { 16.0 } else { 0.0 };
                    y.push(d1 * (f64::from(ql[l] & 0xf) + high) - m1);
                }
                for l in 0..32 {
                    let high = if qh[l] & u2 != 0 { 16.0 } else { 0.0 };
                    y.push(d2 * (f64::from(ql[l] >> 4) + high) - m2);
                }
                ql = &ql[32..];
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
            y
        }
        Layout::Q6_K => {
            let d = half(le16(&block[208..]));
            let (mut ql, mut qh, mut sc) = (&block[0..128], &block[128..192], &block[192..208]);
            let mut y = vec![0.0; 256];
            for n in (0..256).step_by(128) {
                for l in 0..32 {
                    let is = l / 16;
                    let q = |lo: u8, shift: u8| -> f64 {
                        f64::from(i32::from(lo | (((qh[l] >> shift) & 3) << 4)) - 32)
                    };
                    let q1 = q(ql[l] & 0xf, 0);
                    let q2 = q(ql[l + 32] & 0xf, 2);
                    let q3 = q(ql[l] >> 4, 4);
                    let q4 = q(ql[l + 32] >> 4, 6);
                    let s = |i: usize| f64::from(sc[is + i] as i8);
                    y[n + l] = d * s(0) * q1;
                    y[n + l + 32] = d * s(2) * q2;
                    y[n + l + 64] = d * s(4) * q3;
                    y[n + l + 96] = d * s(6) * q4;
                }
                ql = &ql[64..];
                qh = &qh[32..];
                sc = &sc[8..];
            }
            y
        }
        Layout::F16 => vec![half(le16(block))],
        Layout::Bf16 => vec![f64::from(f32::from_bits(u32::from(le16(block)) << 16))],
        Layout::MXFP4 | Layout::F32 => unreachable!("not a layout under test"),
    }
}

/// A random weight matrix `[n, k]` of `layout`: its packed bytes and its
/// dequantized values (row-major).
pub fn random_weights(layout: Layout, n: usize, k: usize, rng: &mut Rng) -> (Vec<u8>, Vec<f64>) {
    let per_block = layout.block_elements() as usize;
    assert_eq!(k % per_block, 0);
    let mut bytes = Vec::new();
    let mut values = Vec::new();
    for _ in 0..n * (k / per_block) {
        let block = random_block(layout, rng);
        values.extend(dequantize(layout, &block));
        bytes.extend(block);
    }
    (bytes, values)
}
