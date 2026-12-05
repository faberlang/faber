//! Quantized products through KIR: `out[m, n] = sum over k of left[m, k] *
//! weight[n, k]`, where the weight rows are stored in a packed layout and
//! dequantized in the kernel.
//!
//! # Forms
//!
//! [`build`] takes the layouts today's Metal bodies implement: `Q8_0`, `Q5_0`,
//! `Q4_K`, `Q5_K`, `Q6_K`, and the native 16-bit `F16` and `Bf16` (one value
//! per two-byte block). Any other layout (`MXFP4`, the unpacked `F32`) is
//! refused by name ([`LowerError::NotYet`]); the caller keeps its existing
//! body. The weight is bound as a [`Packed`] buffer and read only through
//! `PackedLoad`; every byte offset, scale and nibble below is this module's
//! decoding of the layout, the same bytes the old bodies read. The element
//! formulas are the old bodies' per element (`(d * sc) * q - dmin * mn` for
//! the K-quants with minimums, `d * sc * q` otherwise), so the dequantized
//! weights are bit-identical to them. The compiler learns no format: it sees
//! packed bytes, `FloatFromBits`, and ordinary arithmetic.
//!
//! # The body
//!
//! For `M > 1`, each subgroup computes up to four rows of one column,
//! sharing decoded weights across the rows. Workgroup unit `u = tile_row *
//! columns + column_block` owns a row-major tile through
//! `SplitWorkgroupsTiled`. `M == 1` keeps the contiguous split. Dead rows
//! and columns read safe operands and never store. The `outs` window limits
//! workgroups, including the last partial tile.
//!
//! The reduction over `K` sums units of 32 consecutive values (16-bit
//! layouts: one value). Each lane accumulates units `lane, lane + width, ...`
//! in ascending order, separately for each row. A barrier precedes the
//! defined-order subgroup folds of the shared partial planes. Decoded weights
//! and packed words are bound once per unit. The per-output association stays
//! unchanged; the error against the exact (`f64`) oracle stays within
//! `sqrt(n) * 2^-24 * sum(|x|)`.
//!
//! The geometry is static: the plan states `M`, `K` and `N` as literals, so
//! the program takes no extents and states one class that always applies.
//!
//! # What the integer dot is for
//!
//! `IntDot` serves a product whose activations are quantized too (the
//! `Q8_0`-by-`Q8_0` block product). Today's quantized products take `f32`
//! activations, so [`build`] writes no integer dot: converting an activation
//! to 8 bits would change the result by far more than the reduction bound.
//! `IntDot` is checked on its own, bit for bit, in the tests of this crate.

use crate::LowerError;
use radix_kir::build::expr::{
    add, and, bit_and, bit_or, convert, div, eq, float_from_bits, ge, group_x, index, lit_f32,
    lit_i32, lit_u32, lit_u64, lt, mul, ne, rem, select, shr, sub, thread_x,
};
use radix_kir::build::{BufferRef, KernelBuilder, ProgramBuilder};
use radix_kir::ir::{ArithOp, FloatBits};
use radix_kir::types::{AccessWidth, ElemType, Packed};
use radix_kir::{
    Access, Determinism, Expr, FoldOp, FoldOrder, FoldScope, KernelTier, Launch, OwnedWrite,
    Program, ScalarType, Size, StageSpan, Target, WriteTarget, WriteTile,
};
use radix_mir::abi::{PackedStorageLayout, RUNTIME_SHAPED_ELEMENT_COUNT};

/// Lanes of a workgroup.
pub const GROUP_LANES: u32 = 128;

/// The name of the outputs window, the `Range` parameter the program reads.
pub const OUTPUT_WINDOW: &str = "outs";

/// Everything a quantized-product program is built from.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedSpec {
    pub name: String,
    pub layout: PackedStorageLayout,
    /// Left rows `M`, contracted extent `K`, right columns `N`.
    pub m: u64,
    pub k: u64,
    pub n: u64,
    /// The activation buffer and its element type (`f32` or storage-only
    /// `bf16`, which loads widen exactly).
    pub left: (String, ScalarType),
    /// The packed weight buffer.
    pub right: String,
    /// The output buffer and its element type (`f32` or `bf16`).
    pub output: (String, ScalarType),
    pub determinism: Determinism,
}

/// The geometry of a layout the builder takes.
struct Format {
    /// `PackedLoad` geometry: bits per value and values per scale block.
    packed: Packed,
    /// Stored bytes per block.
    block_bytes: u32,
    /// `K` values per fold unit.
    unit: u32,
}

/// The layout's geometry, or its refusal by name. Even block strides and
/// field offsets do not prove alignment of the packed buffer's base.
fn format(layout: PackedStorageLayout) -> Result<Format, LowerError> {
    let block = |bits, block, block_bytes, unit| Format {
        packed: Packed { bits, block },
        block_bytes,
        unit,
    };
    Ok(match layout {
        PackedStorageLayout::Q8_0 => block(8, 32, 34, 32),
        PackedStorageLayout::Q5_0 => block(5, 32, 22, 32),
        PackedStorageLayout::Q4_K => block(4, 256, 144, 32),
        PackedStorageLayout::Q5_K => block(5, 256, 176, 32),
        PackedStorageLayout::Q6_K => block(6, 256, 210, 32),
        PackedStorageLayout::F16 | PackedStorageLayout::Bf16 => block(16, 1, 2, 1),
        PackedStorageLayout::MXFP4 => {
            return Err(LowerError::NotYet {
                recipe: "quantized matmul of the MXFP4 layout",
            });
        }
        PackedStorageLayout::F32 => {
            return Err(LowerError::NotYet {
                recipe: "quantized matmul of the unpacked F32 layout",
            });
        }
    })
}

/// A value of a float buffer operand: `f32` or storage-only `bf16`.
fn is_float_operand(ty: ScalarType) -> bool {
    matches!(ty, ScalarType::F32 | ScalarType::Bf16)
}

/// `base + relative`, `relative` a literal. A byte offset of the packed
/// weight, inside the buffer's index domain, so the ring word is exact —
/// and a fold element cannot host the checked sum's fault.
fn at(base: &Expr, relative: u64) -> Expr {
    Expr::arith(ArithOp::WrapAdd, base.clone(), lit_u64(relative))
}

/// `base + relative`, `relative` a `u32` value: an offset within one row, stated
/// as the 32-bit index it is. A byte offset of the packed weight, inside the
/// buffer's index domain, so the ring word is exact — and a fold element
/// cannot host the checked sum's fault.
fn at_value(base: &Expr, relative: Expr) -> Expr {
    Expr::arith(
        ArithOp::WrapAdd,
        base.clone(),
        convert(index(relative), ScalarType::U64),
    )
}

/// A decoded integer that is small by construction (a nibble, a scale, a bit
/// selector, a byte's high bits): the `u32` word it is, stated so its
/// arithmetic stays at 32 bits.
fn word(value: Expr) -> Expr {
    convert(value, ScalarType::U32)
}

/// A small signed decoded integer, as the `i32` it is.
fn signed_word(value: Expr) -> Expr {
    convert(value, ScalarType::I32)
}

/// A signed byte as an `i32`.
fn signed(byte: Expr) -> Expr {
    let value = convert(byte, ScalarType::I32);
    select(
        ge(value.clone(), lit_i32(128)),
        signed_word(sub(value.clone(), lit_i32(256))),
        value,
    )
}

fn float(value: Expr) -> Expr {
    convert(value, ScalarType::F32)
}

/// Select one byte from a little-endian packed word.
fn packed_byte(value: Expr, offset: Expr) -> Expr {
    bit_and(shr(value, mul(offset, lit_u32(8))), lit_u32(255))
}

/// The scale and minimum of a Q4_K or Q5_K sub-block.
fn scale_min(
    kernel: &mut KernelBuilder,
    weights: &BufferRef,
    scales: &Expr,
    is: &Expr,
) -> (Expr, Expr) {
    let words: Vec<_> = (0..3)
        .map(|i| kernel.bind(weights.packed_load(at(scales, i * 4), AccessWidth::W4)))
        .collect();
    let b = |relative: Expr| {
        let w = select(
            lt(relative.clone(), lit_u32(4)),
            words[0].clone(),
            select(
                lt(relative.clone(), lit_u32(8)),
                words[1].clone(),
                words[2].clone(),
            ),
        );
        packed_byte(w, bit_and(relative, lit_u32(3)))
    };
    let plus = kernel.bind(add(is.clone(), lit_u32(4)));
    let low = lt(is.clone(), lit_u32(4));
    let partner = kernel.bind(bit_and(plus.clone(), lit_u32(7)));
    let is_byte = kernel.bind(b(is.clone()));
    let plus_byte = kernel.bind(b(plus));
    let partner_byte = kernel.bind(b(partner));
    // is < 4: the low six bits of scales[is] and scales[is + 4].
    // is >= 4: the low nibbles of scales[is + 4] (scale) and its high nibble
    // (minimum), each topped with the high two bits of scales[is - 4]
    // (scale) and scales[is] (minimum).
    let sc = select(
        low.clone(),
        bit_and(is_byte.clone(), lit_u32(63)),
        bit_or(
            bit_and(plus_byte.clone(), lit_u32(15)),
            word(mul(shr(partner_byte, lit_u32(6)), lit_u32(16))),
        ),
    );
    let mn = select(
        low,
        bit_and(plus_byte.clone(), lit_u32(63)),
        bit_or(
            shr(plus_byte, lit_u32(4)),
            word(mul(shr(is_byte, lit_u32(6)), lit_u32(16))),
        ),
    );
    (sc, mn)
}

/// The decoded weight `l` of one unit, and how to build the unit's value:
/// `unit(i)` is `sum over l < unit size of activation(i * size + l) * weight(l)`
/// in ascending `l`.
struct Body<'a> {
    format: &'a Format,
    layout: PackedStorageLayout,
    weights: &'a BufferRef,
    /// The weight row's first byte (`u64`).
    row: Expr,
    /// The activation rows' first elements (`u64`).
    arows: Vec<Expr>,
    left: &'a BufferRef,
}

impl Body<'_> {
    fn activation(&self, arow: &Expr, unit: &Expr, l: u32) -> Expr {
        // `unit * unit_size + l` is below the contracted `K` extent. The
        // fold element cannot host a checked-arithmetic fault, so this exact
        // in-range index uses ring arithmetic.
        let k = Expr::arith(
            ArithOp::WrapAdd,
            Expr::arith(ArithOp::WrapMul, unit.clone(), lit_u32(self.format.unit)),
            lit_u32(l),
        );
        self.left.load(at_value(arow, k))
    }

    /// Decode the weights of one unit in ascending order.
    fn sum(&self, _unit: &Expr, weight: &mut dyn FnMut(u32) -> Expr) -> Vec<Expr> {
        (0..self.format.unit).map(weight).collect()
    }

    /// Fold element `i`: the contribution of unit `i`. Every subterm the
    /// element uses more than once is bound, so a repeated block header or
    /// packed word is one load, not one per use site.
    fn unit(&self, kernel: &mut KernelBuilder, i: &Expr) -> Vec<Expr> {
        let w = self.weights;
        let block_bytes = u64::from(self.format.block_bytes);
        let weights = match self.layout {
            PackedStorageLayout::Q8_0 => {
                // A byte offset of the packed weight, inside the buffer's
                // index domain, so the ring word is exact; a fold element
                // cannot host a fault.
                let base = kernel.bind(Expr::arith(
                    ArithOp::WrapAdd,
                    self.row.clone(),
                    Expr::arith(
                        ArithOp::WrapMul,
                        convert(i.clone(), ScalarType::U64),
                        lit_u64(block_bytes),
                    ),
                ));
                let d = kernel.bind(float_from_bits(
                    w.packed_load(base.clone(), AccessWidth::W2),
                    FloatBits::Half,
                ));
                // Four bytes per unaligned word; mask before sign extension so
                // neighbouring values cannot affect a decoded signed byte.
                let qs: Vec<_> = (0..8)
                    .map(|word| {
                        kernel.bind(w.packed_load(at(&base, 2 + 4 * word), AccessWidth::W4))
                    })
                    .collect();
                self.sum(i, &mut |l| {
                    let q = bit_and(
                        shr(qs[l as usize / 4].clone(), lit_u32((l & 3) * 8)),
                        lit_u32(255),
                    );
                    mul(float(signed(q)), d.clone())
                })
            }
            PackedStorageLayout::Q5_0 => {
                let base = kernel.bind(Expr::arith(
                    ArithOp::WrapAdd,
                    self.row.clone(),
                    Expr::arith(
                        ArithOp::WrapMul,
                        convert(i.clone(), ScalarType::U64),
                        lit_u64(block_bytes),
                    ),
                ));
                let d = kernel.bind(float_from_bits(
                    w.packed_load(at(&base, 0), AccessWidth::W2),
                    FloatBits::Half,
                ));
                // The five high bits of the 32 values, bit `l` for value `l`.
                let qh = kernel.bind(w.packed_load(at(&base, 2), AccessWidth::W4));
                // Each word supplies four low-nibble bytes, reused by both
                // halves of the block. Packed loads permit unaligned offsets.
                let qs: Vec<_> = (0..4)
                    .map(|word| {
                        kernel.bind(w.packed_load(at(&base, 6 + 4 * word), AccessWidth::W4))
                    })
                    .collect();
                self.sum(i, &mut |l| {
                    let qs = shr(qs[(l as usize & 15) / 4].clone(), lit_u32((l & 3) * 8));
                    let nibble = if l < 16 {
                        bit_and(qs, lit_u32(15))
                    } else {
                        bit_and(shr(qs, lit_u32(4)), lit_u32(15))
                    };
                    let high = word(mul(
                        bit_and(shr(qh.clone(), lit_u32(l)), lit_u32(1)),
                        lit_u32(16),
                    ));
                    let q = signed_word(sub(
                        convert(bit_or(nibble, high), ScalarType::I32),
                        lit_i32(16),
                    ));
                    mul(float(q), d.clone())
                })
            }
            PackedStorageLayout::Q4_K | PackedStorageLayout::Q5_K => {
                let q5 = self.layout == PackedStorageLayout::Q5_K;
                let sb = shr(i.clone(), lit_u32(3));
                let is = kernel.bind(bit_and(i.clone(), lit_u32(7)));
                let base = kernel.bind(Expr::arith(
                    ArithOp::WrapAdd,
                    self.row.clone(),
                    Expr::arith(
                        ArithOp::WrapMul,
                        convert(sb, ScalarType::U64),
                        lit_u64(block_bytes),
                    ),
                ));
                let half = |relative| {
                    float_from_bits(
                        w.packed_load(at(&base, relative), AccessWidth::W2),
                        FloatBits::Half,
                    )
                };
                let d = kernel.bind(half(0));
                let dmin = kernel.bind(half(2));
                let (sc, mn) = scale_min(kernel, w, &at(&base, 4), &is);
                let scale = kernel.bind(mul(d, float(sc)));
                let minimum = kernel.bind(mul(dmin, float(mn)));
                let even = kernel.bind(eq(bit_and(is.clone(), lit_u32(1)), lit_u32(0)));
                // The 32 bytes of nibbles of this pair of sub-blocks; even
                // sub-blocks take the low nibble, odd ones the high.
                let qs = kernel.bind(at_value(
                    &at(&base, if q5 { 48 } else { 16 }),
                    mul(shr(is.clone(), lit_u32(1)), lit_u32(32)),
                ));
                let words: Vec<_> = (0..8)
                    .map(|j| kernel.bind(w.packed_load(at(&qs, j * 4), AccessWidth::W4)))
                    .collect();
                let high_words: Vec<_> = if q5 {
                    (0..8)
                        .map(|j| kernel.bind(w.packed_load(at(&base, 16 + j * 4), AccessWidth::W4)))
                        .collect()
                } else {
                    Vec::new()
                };
                self.sum(i, &mut |l| {
                    let qv =
                        kernel.bind(packed_byte(words[l as usize / 4].clone(), lit_u32(l & 3)));
                    let nibble = select(
                        even.clone(),
                        bit_and(qv.clone(), lit_u32(15)),
                        shr(qv, lit_u32(4)),
                    );
                    if q5 {
                        // Sub-block `is` keeps its high bit at bit `is` of
                        // the 32 high-bit bytes.
                        let high_byte = kernel.bind(packed_byte(
                            high_words[l as usize / 4].clone(),
                            lit_u32(l & 3),
                        ));
                        let high = select(
                            ne(bit_and(shr(high_byte, is.clone()), lit_u32(1)), lit_u32(0)),
                            lit_u32(16),
                            lit_u32(0),
                        );
                        sub(
                            mul(scale.clone(), float(word(add(nibble, high)))),
                            minimum.clone(),
                        )
                    } else {
                        sub(mul(scale.clone(), float(nibble)), minimum.clone())
                    }
                })
            }
            PackedStorageLayout::Q6_K => {
                let sb = shr(i.clone(), lit_u32(3));
                let r = kernel.bind(bit_and(i.clone(), lit_u32(7)));
                // Which 128-value half of the superblock, and which 32-value
                // lane of it, the unit is.
                let h = kernel.bind(shr(r.clone(), lit_u32(2)));
                let lane = kernel.bind(bit_and(r, lit_u32(3)));
                let base = kernel.bind(Expr::arith(
                    ArithOp::WrapAdd,
                    self.row.clone(),
                    Expr::arith(
                        ArithOp::WrapMul,
                        convert(sb, ScalarType::U64),
                        lit_u64(block_bytes),
                    ),
                ));
                let d = kernel.bind(float_from_bits(
                    w.packed_load(at(&base, 208), AccessWidth::W2),
                    FloatBits::Half,
                ));
                let ql = kernel.bind(at_value(&base, mul(h.clone(), lit_u32(64))));
                let qh = kernel.bind(at_value(&at(&base, 128), mul(h.clone(), lit_u32(32))));
                let scales = kernel.bind(at_value(
                    &at(&base, 192),
                    add(mul(h, lit_u32(8)), mul(lane.clone(), lit_u32(2))),
                ));
                // Lanes 1 and 3 read the second 32 bytes of the half.
                let ql_select = kernel.bind(select(
                    eq(bit_and(lane.clone(), lit_u32(1)), lit_u32(0)),
                    lit_u32(0),
                    lit_u32(32),
                ));
                let ql_base = kernel.bind(at_value(&ql, ql_select));
                let ql_words: Vec<_> = (0..8)
                    .map(|j| kernel.bind(w.packed_load(at(&ql_base, j * 4), AccessWidth::W4)))
                    .collect();
                let qh_words: Vec<_> = (0..8)
                    .map(|j| kernel.bind(w.packed_load(at(&qh, j * 4), AccessWidth::W4)))
                    .collect();
                // Only two scale bytes remain in the final sub-block; a W4
                // load there would also read the following half-scale.
                let scale_pair = kernel.bind(w.packed_load(scales, AccessWidth::W2));
                self.sum(i, &mut |l| {
                    let ql0 = kernel.bind(packed_byte(
                        ql_words[l as usize / 4].clone(),
                        lit_u32(l & 3),
                    ));
                    let nibble = select(
                        lt(lane.clone(), lit_u32(2)),
                        bit_and(ql0.clone(), lit_u32(15)),
                        shr(ql0, lit_u32(4)),
                    );
                    let high_byte = kernel.bind(packed_byte(
                        qh_words[l as usize / 4].clone(),
                        lit_u32(l & 3),
                    ));
                    // Two bits at bit `2 * lane` of the high byte.
                    let bits2 =
                        |shift: u32| bit_and(shr(high_byte.clone(), lit_u32(shift)), lit_u32(3));
                    let high = select(
                        eq(lane.clone(), lit_u32(0)),
                        bits2(0),
                        select(
                            eq(lane.clone(), lit_u32(1)),
                            bits2(2),
                            select(eq(lane.clone(), lit_u32(2)), bits2(4), bits2(6)),
                        ),
                    );
                    let q = signed_word(sub(
                        convert(
                            bit_or(nibble, word(mul(high, lit_u32(16)))),
                            ScalarType::I32,
                        ),
                        lit_i32(32),
                    ));
                    let scales_byte = kernel.bind(packed_byte(scale_pair.clone(), lit_u32(l / 16)));
                    let sc = kernel.bind(signed(scales_byte));
                    mul(mul(d.clone(), float(sc)), float(q))
                })
            }
            PackedStorageLayout::F16 | PackedStorageLayout::Bf16 => {
                // The byte offset of element `i` of a row of 16-bit values: a
                // row of more than 2^31 of them passes 32 bits, so it is
                // computed in 64.
                let bits = w.packed_load(
                    Expr::arith(
                        ArithOp::WrapAdd,
                        self.row.clone(),
                        Expr::arith(
                            ArithOp::WrapMul,
                            convert(i.clone(), ScalarType::U64),
                            lit_u64(2),
                        ),
                    ),
                    AccessWidth::W2,
                );
                let format = if self.layout == PackedStorageLayout::F16 {
                    FloatBits::Half
                } else {
                    FloatBits::Brain
                };
                let weight = float_from_bits(bits, format);
                self.sum(i, &mut |_| weight.clone())
            }
            PackedStorageLayout::MXFP4 | PackedStorageLayout::F32 => {
                unreachable!("the layout was refused before the body")
            }
        };
        let weights: Vec<_> = weights.into_iter().map(|w| kernel.bind(w)).collect();
        self.arows
            .iter()
            .map(|arow| {
                weights
                    .iter()
                    .enumerate()
                    .map(|(l, w)| mul(self.activation(arow, i, l as u32), w.clone()))
                    .reduce(add)
                    .expect("a unit holds at least one value")
            })
            .collect()
    }
}

/// The program of `spec` for `target` at `tier`: one class, always selected.
///
/// # Errors
///
/// [`LowerError::NotYet`] for a layout the builder does not take;
/// [`LowerError::Shape`] for operands that do not fit the product (a
/// non-float activation or output, an empty or oversized shape, a `K` that is
/// not a whole number of blocks or whose last reduction index would wrap the
/// `u32` loop counter, a target whose subgroup width does not divide the
/// workgroup).
pub fn build(
    spec: &QuantizedSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Impossible,
    };
    let layout = format(spec.layout)?;
    if !is_float_operand(spec.left.1) || !is_float_operand(spec.output.1) {
        return Err(shape("a quantized product operand that is not f32 or bf16"));
    }
    if spec.m == 0 || spec.k == 0 || spec.n == 0 {
        return Err(shape("an empty quantized product"));
    }
    let block = u64::from(spec.layout.block_elements());
    if !spec.k.is_multiple_of(block) {
        return Err(shape(
            "a contracted extent that is not a whole number of blocks",
        ));
    }
    let total = spec
        .m
        .checked_mul(spec.n)
        .and_then(|total| u32::try_from(total).ok())
        .ok_or(shape("a quantized product with more than 2^32 - 1 outputs"))?;
    u32::try_from(spec.k).map_err(|_| shape("a contracted extent above 2^32 - 1"))?;
    // `N` divides into `total`, so it fits too.
    let n32 = u32::try_from(spec.n).map_err(|_| shape("more than 2^32 - 1 columns"))?;
    let simd = target.subgroup_width;
    if simd == 0 || !GROUP_LANES.is_multiple_of(simd) || !simd.is_power_of_two() {
        return Err(shape("a subgroup width that does not divide the workgroup"));
    }
    let per_group = GROUP_LANES / simd;
    let tm: u32 = if spec.m > 1 { 4 } else { 1 };
    let columns = n32.div_ceil(per_group);
    let units = if tm == 1 {
        total.div_ceil(per_group)
    } else {
        u32::try_from(spec.m.div_ceil(u64::from(tm)) * u64::from(columns))
            .map_err(|_| shape("too many tiled workgroups"))?
    };

    let mut kernel = KernelBuilder::new(&spec.name);
    let left = kernel.buffer(&spec.left.0, spec.left.1, Access::Read);
    let right = kernel.buffer(&spec.right, ElemType::Packed(layout.packed), Access::Read);
    let out = kernel.buffer(&spec.output.0, spec.output.1, Access::Write);
    let window = kernel.range(OUTPUT_WINDOW);
    let window_lane = |lane| Expr::Extract {
        vector: Box::new(window.clone()),
        lane,
    };
    let unit = kernel.bind(index(add(window_lane(0), group_x())));
    let end = kernel.bind(select(
        lt(window_lane(1), lit_u32(units)),
        window_lane(1),
        lit_u32(units),
    ));
    let sub_group = div(thread_x(), lit_u32(simd));
    let lane = kernel.bind(rem(thread_x(), lit_u32(simd)));
    let blocks = spec.k / block;
    let (row, arows, outputs, lives) = if tm == 1 {
        let element = kernel.bind(index(add(
            mul(unit.clone(), lit_u32(per_group)),
            sub_group.clone(),
        )));
        let live = kernel.bind(and(
            lt(unit.clone(), end.clone()),
            lt(element.clone(), lit_u32(total)),
        ));
        let element = kernel.bind(select(live.clone(), element, lit_u32(0)));
        let m = kernel.bind(div(element.clone(), lit_u32(n32)));
        let n = kernel.bind(rem(element.clone(), lit_u32(n32)));
        let row = kernel.bind(mul(
            convert(n, ScalarType::U64),
            lit_u64(blocks * u64::from(layout.block_bytes)),
        ));
        let arow = kernel.bind(mul(convert(m, ScalarType::U64), lit_u64(spec.k)));
        (row, vec![arow], vec![element], vec![live])
    } else {
        let in_window = kernel.bind(lt(unit.clone(), end.clone()));
        let safe_unit = kernel.bind(select(in_window.clone(), unit.clone(), lit_u32(0)));
        let tile_row = kernel.bind(div(safe_unit.clone(), lit_u32(columns)));
        let col = kernel.bind(rem(safe_unit, lit_u32(columns)));
        // Compute columns in u64: the final inactive subgroup can exceed u32::MAX.
        let n = kernel.bind(add(
            mul(convert(col, ScalarType::U64), lit_u64(u64::from(per_group))),
            convert(sub_group.clone(), ScalarType::U64),
        ));
        let n_live = kernel.bind(lt(n.clone(), lit_u64(spec.n)));
        let n_safe = kernel.bind(select(n_live.clone(), n.clone(), lit_u64(0)));
        let row = kernel.bind(mul(n_safe, lit_u64(blocks * u64::from(layout.block_bytes))));
        let mut arows = Vec::new();
        let mut outputs = Vec::new();
        let mut lives = Vec::new();
        for t in 0..tm {
            let m = kernel.bind(add(
                mul(
                    convert(tile_row.clone(), ScalarType::U64),
                    lit_u64(u64::from(tm)),
                ),
                lit_u64(u64::from(t)),
            ));
            let m_live = kernel.bind(lt(m.clone(), lit_u64(spec.m)));
            let safe_m = kernel.bind(select(m_live.clone(), m.clone(), lit_u64(0)));
            arows.push(kernel.bind(mul(safe_m, lit_u64(spec.k))));
            outputs.push(kernel.bind(add(mul(m, lit_u64(spec.n)), n.clone())));
            lives.push(kernel.bind(and(in_window.clone(), and(m_live, n_live.clone()))));
        }
        (row, arows, outputs, lives)
    };
    let body = Body {
        format: &layout,
        layout: spec.layout,
        weights: &right,
        row,
        arows,
        left: &left,
    };
    let count = u32::try_from(spec.k / u64::from(layout.unit))
        .map_err(|_| shape("a contracted extent above 2^32 - 1"))?;
    // The loop index is a `u32` the subgroup width steps: a `count` whose
    // last in-range index plus the step passes `u32::MAX` wraps on the
    // device (the printers emit the native `+=`) and the lane never leaves
    // the loop, while the oracle saturates and exits. Refuse the extent
    // instead. Only the 16-bit layouts can reach the bound - the block
    // layouts divide `K` by at least 32 - and the dispatcher's
    // `INDEX_LIMIT` is far below it, so no dispatchable plan is refused.
    if u64::from(count) + u64::from(simd) > u64::from(u32::MAX) + 1 {
        return Err(shape(
            "a contracted extent whose reduction loop index wraps",
        ));
    }
    // Each lane sums the units `lane, lane + simd, ...` ascending; the
    // accumulators go to a shared partial array, and the subgroup folds its
    // `simd` partials in the defined order, so the element association is
    // exactly the fold's defined interleaving.
    let acc: Vec<_> = (0..tm)
        .map(|_| kernel.var(ScalarType::F32, lit_f32(0.0)))
        .collect();
    kernel.for_range(
        lane.clone(),
        lit_u32(count),
        Size::lit(u64::from(simd)),
        |k, lane_i| {
            let values = body.unit(k, &lane_i);
            for (acc, value) in acc.iter().zip(values) {
                k.assign(*acc, add(acc.get(), value));
            }
        },
    );
    let partial = kernel.shared(
        "partial",
        ScalarType::F32,
        Size::lit(u64::from(GROUP_LANES) * u64::from(tm)),
    );
    for (t, acc) in acc.iter().enumerate() {
        kernel.store(
            partial.at(index(add(lit_u32(t as u32 * GROUP_LANES), thread_x()))),
            acc.get(),
        );
    }
    kernel.barrier();
    for t in 0..tm {
        let value = kernel.fold(
            FoldOp::Sum,
            ScalarType::F32,
            FoldScope::Subgroup,
            FoldOrder::defined(simd),
            Size::lit(u64::from(simd)),
            |i| {
                partial.load(index(add(
                    lit_u32(t * GROUP_LANES),
                    add(mul(sub_group.clone(), lit_u32(simd)), i),
                )))
            },
        );
        kernel.if_then(
            and(lives[t as usize].clone(), eq(lane.clone(), lit_u32(0))),
            |k| {
                k.store(out.at(outputs[t as usize].clone()), value.clone());
            },
        );
    }

    let out_bytes = u64::from(spec.output.1.size_bytes());
    let mut program = ProgramBuilder::new(&spec.name, target, tier);
    program.determinism(spec.determinism);
    program.stage(
        kernel.finish(),
        Launch::linear(
            Size::lit(u64::from(GROUP_LANES)),
            Size::lit(u64::from(units)),
        ),
    );
    let owned = vec![OwnedWrite {
        target: WriteTarget::Buffer(spec.output.0.clone()),
        order: radix_kir::UnitOrder::Ascending,
        bytes_per_unit: Size::lit(u64::from(per_group) * out_bytes),
        total_bytes: Size::lit(u64::from(total) * out_bytes),
    }];
    if tm == 1 {
        program.span(StageSpan::SplitWorkgroups {
            range: OUTPUT_WINDOW.to_owned(),
            workgroups_per_unit: 1,
            owned,
            reads: Vec::new(),
        });
    } else {
        program.span(StageSpan::SplitWorkgroupsTiled {
            range: OUTPUT_WINDOW.to_owned(),
            workgroups_per_unit: 1,
            tile: WriteTile {
                rows: tm,
                columns,
                stride_bytes: Size::lit(spec.n * out_bytes),
            },
            owned,
            reads: Vec::new(),
        });
    }
    Ok(program.build())
}

// ---------------------------------------------------------------------------
// From a kernel's emitted body to a spec
// ---------------------------------------------------------------------------

use crate::CollectionKernelPlan;
use crate::KernelEmission;
use crate::recipes::{buffer_name, recipe_name};
use radix_mir::{
    MirCollectionOp, MirConstant, MirIntrinsic, MirKernelResource, MirKernelResourceKind,
    MirOperand, MirPlace, MirPlaceBase, MirStatementKind, MirTempId, MirTerminatorKind,
    MirValueKind,
};
use std::collections::BTreeMap;

/// The resources a quantized product binds, by MIR binding number. Every
/// buffer parameter of the program is named [`buffer_name`]`(binding)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizedOperands {
    pub left: u32,
    pub right: u32,
    pub output: u32,
}

/// The temp an operand reads whole.
fn temp_of(place: &MirPlace) -> Option<MirTempId> {
    match place {
        MirPlace {
            base: MirPlaceBase::Temp(temp),
            projections,
        } if projections.is_empty() => Some(*temp),
        _ => None,
    }
}

/// Whether `place` is the local `local` unprojected.
fn is_local(place: &MirPlace, local: Option<radix_mir::MirLocalId>) -> bool {
    matches!(
        place,
        MirPlace { base: MirPlaceBase::Local(l), projections }
            if projections.is_empty() && Some(*l) == local
    )
}

/// The operand bindings of a quantized-product kernel from the body and
/// signature it was emitted from.
///
/// The body must be exactly one `TensorQuantizedMatMul` call whose operands
/// are the kernel's own resources (through their source locals) and whose
/// result reaches the output unchanged: written to the output's source
/// local, or into a temp that is moved there or returned. The call's trailing
/// layout constant must name the plan's layout. A larger body (a fused
/// activation, an operation on the result, control flow) is a form this
/// lowering does not take yet, refused by name; it moves with lane-kernel
/// lowering.
///
/// # Errors
///
/// [`LowerError::NotYet`] for another plan or a fused form;
/// [`LowerError::Shape`] when the body or signature does not match the plan.
pub fn quantized_operands(
    emission: &KernelEmission,
    plan: &CollectionKernelPlan,
) -> Result<QuantizedOperands, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    };
    let fused = || LowerError::NotYet {
        recipe: "a quantized product inside a larger kernel body",
    };
    let CollectionKernelPlan::QuantizedMatMul(plan) = plan else {
        return Err(LowerError::NotYet {
            recipe: recipe_name(plan),
        });
    };
    let [block] = emission.function.blocks.as_slice() else {
        return Err(fused());
    };
    let signature = &emission.signature;
    if !signature.extra_outputs.is_empty() {
        return Err(LowerError::NotYet {
            recipe: "a quantized product with windowed outputs",
        });
    }
    let output_local = signature.output.source_local;
    let mut call = None;
    let mut moves: Vec<(&MirPlace, &MirOperand)> = Vec::new();
    for statement in &block.statements {
        match &statement.kind {
            MirStatementKind::Assign { place, value } => match &value.kind {
                MirValueKind::Operand(operand) => moves.push((place, operand)),
                _ => return Err(fused()),
            },
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call: runtime,
            } if runtime.intrinsic
                == MirIntrinsic::Collection(MirCollectionOp::TensorQuantizedMatMul) =>
            {
                if call.replace((destination, runtime)).is_some() {
                    return Err(fused());
                }
            }
            _ => return Err(fused()),
        }
    }
    let (destination, call) = call.ok_or(shape("the kernel body holds no quantized product"))?;
    let [left, right, MirOperand::Constant(layout)] = call.args.as_slice() else {
        return Err(shape(
            "a quantized product call that is not (left, right, layout)",
        ));
    };
    // The layout id is an integer constant of either signedness.
    let layout = match layout {
        MirConstant::Int(layout) => Some(*layout),
        MirConstant::UInt(layout) => i64::try_from(*layout).ok(),
        _ => None,
    }
    .ok_or(shape(
        "a quantized product call that is not (left, right, layout)",
    ))?;
    if layout != i64::from(plan.layout.ggml_type_id()) {
        return Err(shape("a layout constant that disagrees with the plan"));
    }
    // The result reaches the output unchanged.
    let result_temp = temp_of(destination);
    let reads_result = |operand: &MirOperand| match (operand, result_temp) {
        (MirOperand::Temp(temp), Some(result)) => *temp == result,
        (MirOperand::Place(place), Some(result)) => temp_of(place) == Some(result),
        (MirOperand::Place(place), None) => place == destination,
        _ => false,
    };
    let returned = matches!(
        &block.terminator.kind,
        MirTerminatorKind::Return(Some(operand)) if reads_result(operand)
    );
    if !matches!(&block.terminator.kind, MirTerminatorKind::Return(_)) {
        return Err(fused());
    }
    let mut stored = is_local(destination, output_local);
    for (place, operand) in &moves {
        if !(is_local(place, output_local) && reads_result(operand)) {
            return Err(fused());
        }
        stored = true;
    }
    if !(stored || returned) {
        return Err(LowerError::NotYet {
            recipe: "a quantized product whose result does not reach the kernel output unchanged",
        });
    }
    let resources: Vec<_> = std::iter::once(&signature.input)
        .chain(&signature.extra_inputs)
        .collect();
    let resource_of = |operand: &MirOperand| -> Result<&MirKernelResource, LowerError> {
        let local = match operand {
            MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(local),
                projections,
            }) if projections.is_empty() => *local,
            _ => return Err(fused()),
        };
        resources
            .iter()
            .find(|r| {
                r.kind == MirKernelResourceKind::StorageBuffer && r.source_local == Some(local)
            })
            .copied()
            .ok_or_else(fused)
    };
    let (left, right) = (resource_of(left)?, resource_of(right)?);
    let output = &signature.output;
    let operands = QuantizedOperands {
        left: left.binding,
        right: right.binding,
        output: output.binding,
    };
    if operands.left == operands.right
        || operands.left == operands.output
        || operands.right == operands.output
    {
        return Err(shape("a quantized product whose operands share a buffer"));
    }
    // The left and output operands are whole buffers of the plan's extents (the
    // packed right operand's count is in blocks, so it has no such check).
    let whole =
        |count: u64, expected: u64| count == RUNTIME_SHAPED_ELEMENT_COUNT || count == expected;
    if !whole(left.element_count, plan.m.saturating_mul(plan.k))
        || !whole(output.element_count, plan.m.saturating_mul(plan.n))
    {
        return Err(LowerError::NotYet {
            recipe: "a quantized product over a window of a larger buffer",
        });
    }
    Ok(operands)
}

/// Lower a quantized-product kernel to its KIR class list (one class, always
/// selected), its operands typed by `elems`.
///
/// # Errors
///
/// [`LowerError::NotYet`] for another plan or a layout the builder does not
/// take; otherwise as [`build`], and [`LowerError::Shape`] for an activation
/// or output whose element type is not known.
pub fn lower_quantized_kernel(
    name: &str,
    plan: &CollectionKernelPlan,
    operands: &QuantizedOperands,
    elems: &BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Vec<Program>, LowerError> {
    let CollectionKernelPlan::QuantizedMatMul(plan) = plan else {
        return Err(LowerError::NotYet {
            recipe: recipe_name(plan),
        });
    };
    let elem = |binding: u32| {
        elems.get(&binding).copied().ok_or(LowerError::Shape {
            reason: "a quantized operand whose element type is not known",
            class: crate::RefusalClass::Internal,
        })
    };
    let spec = QuantizedSpec {
        name: name.to_owned(),
        layout: plan.layout,
        m: plan.m,
        k: plan.k,
        n: plan.n,
        left: (buffer_name(operands.left), elem(operands.left)?),
        right: buffer_name(operands.right),
        output: (buffer_name(operands.output), elem(operands.output)?),
        determinism,
    };
    Ok(vec![build(&spec, target, tier)?])
}
