//! The bit-packed read of a read-only `tensor<uK|iK>` parameter (prior work
//! Phase 2, wave 2).
//!
//! A packed tensor's storage is what `DenseStorage::PackedWords` holds (the
//! prior work ABI): contiguous LSB-first 32-bit words, each inner row padded to
//! whole words — `row_words = (inner_cols * K + 31) >> 5`, the same count as
//! `radix_types::packed_tensor_word_count`. The projection therefore binds
//! the parameter as one `Buffer<U32>` of `outer_rows * row_words` words, and
//! every read of an element is decoded here, in ordinary integer KIR, once
//! for every printer: no text printer changes with it.
//!
//! # The decode
//!
//! A read of flat element `index` (already bounds-checked, or proven, at the
//! element count) splits over the row-padded layout:
//!
//! ```text
//! row = index / inner_cols        col = index % inner_cols      (rank >= 2)
//! bit_pos = col * K               word_off = bit_pos / 32       shift = bit_pos & 31
//! word_idx = row * row_words + word_off
//! val = (buf[word_idx] >> shift) [| higher words] & ((1 << K) - 1)
//! ```
//!
//! Every intermediate stays inside the exact signed carrier: each stitched
//! word is masked to the bits the element needs *before* its left shift, so
//! no partial value ever reaches `2^K` (and `K <= 63`). The decode uses only
//! what every printer already prints — `Shr` (an exact right shift of a
//! non-negative value), `WrapShl` (the 64-bit ring shift; every shift here is
//! exact, so the ring never reduces), `BitAnd`, `BitOr`, `Add`, `Sub`, `Mul`,
//! `Div`, `Rem` and one-element `Load`s. An exact `Shl` is deliberately not
//! used: the Metal and PTX printers refuse it, while both print the two forms
//! above.
//!
//! # The three width regimes
//!
//! * **`K in {1, 2, 4}`** (a divisor of 32): `shift + K <= 32` always, so a
//!   single word holds the whole element. No straddle branch is emitted at
//!   all — one load, one shift, one mask.
//! * **Other `K <= 32`**: the element may straddle a word boundary. The second
//!   word is loaded only under `shift + K > 32`, which is exactly when the
//!   element's bits reach it — so the end of a row (whole words of padding
//!   after the last element) never loads past the row, and the padded row
//!   always holds the word when the branch is taken.
//! * **`K > 32`**: the element always spans its second word (`shift + K >=
//!   33`), which row padding always holds, so that load needs no branch; the
//!   value is assembled in the 64-bit carrier (the *values* are 64-bit-sized,
//!   not the operations — every partial stays below `2^K <= 2^63`). A third
//!   word is loaded only under `shift + K > 64` (possible once `K >= 34`),
//!   again exactly when the element's bits reach it.
//!
//! # Sign extension, rows at run-time shape
//!
//! A signed `iK` element is sign-extended from bit `K - 1` after the mask, as
//! `(val ^ half) - half` with `half = 1 << (K - 1)` — the issue's
//! `(val << (64 - K)) >>_s (64 - K)` rearranged so no partial leaves the
//! signed carrier (for `K` near 63 the shift form's first word would pass
//! `i64::MAX` before the second shift brings it back). Both forms compute the
//! same two's-complement value.
//!
//! `inner_cols` is the shape's last axis: a literal for a static extent, or
//! the buffer's run-time `Extent` for a `size`-shaped tensor (the projection
//! declares that extent when MIR did not; see `lane::extents`). `row_words`
//! is then computed in KIR from the extent with the same
//! `(inner * K + 31) / 32`. The division and remainder that split the flat
//! index name the zero-extent fault a user division names (an empty tensor
//! never reads, so the guard never fires for a shape the launch honors).
//!
//! Stores are not decoded: `mut tensor<uK|iK>` is refused at the projection
//! (the semantic `kernel_legality` gate already refuses it; the refusal there
//! is this lowering's fail-closed backstop).
//!
//! # Carrier admission
//!
//! Every partial of the decode stays inside the exact signed carrier, and the
//! capability analysis proves it whenever the flat index's range is provable
//! (a literal index folds to constants; a launch-bounded lane coordinate
//! carries its extent facts). An index whose range nothing proves (read from
//! memory and never checked into a composite the analysis recognizes) leaves
//! the `col * K` product an unlanded `i64` site, and the target's carrier
//! capability refuses the print by name — the same refusal a plain unlanded
//! `index * K` expression of any lane body gets today; widening that
//! recognition is the device wave's seam, not this lowering's.

use super::super::types::{Carrier, non_native_width, resolve};
use super::{Body, Val, convert, exact, int_const};
use crate::{LowerError, RefusalClass};
use radix_kir::ir::{ArithOp, CompareOp};
use radix_kir::param::AlignFact;
use radix_kir::types::AccessWidth;
use radix_kir::{Expr, Place, ScalarType, Stmt};
use radix_mir::{MirType, MirValidationContext};
use radix_types::{IndexExpr, Type};

/// A read-only bit-packed tensor parameter's decode facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::lane) struct PackedTensor {
    /// The exact element bit width (1..=63, never a native width).
    pub bits: u8,
    /// Two's-complement signed elements (`iK`).
    pub signed: bool,
    /// The element's lowered carrier (`Carrier::UInt` for raw `bits[W]`,
    /// `Carrier::Int` for `uK`/`iK`).
    pub carrier: Carrier,
    /// The tensor's axis count.
    pub rank: u8,
    /// The inner (last-axis) extent the row stride is taken from.
    pub inner: PackedExtent,
    /// The element's exact `K`-bit mask `(1 << K) - 1` as a positive `i64`,
    /// taken once here so no decode site re-derives it.
    pub mask: i64,
    /// The sign-extension pivot `1 << (K - 1)` of a signed element.
    pub half: i64,
}

/// The inner extent of a packed row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::lane) enum PackedExtent {
    /// A literal static extent.
    Literal(u64),
    /// The run-time extent of `axis` of the buffer (a `size`-shaped tensor).
    Axis(u8),
}

impl PackedTensor {
    /// The words one inner row occupies: `(inner * K + 31) >> 5`, the count
    /// `radix_types::packed_tensor_word_count` states for a whole shape.
    ///
    /// # Errors
    ///
    /// [`LowerError::Unsupported`] (class [`RefusalClass::Impossible`]) when
    /// the row's word count does not fit `i64`.
    pub(in crate::lane) fn row_words(&self, inner: u64) -> Result<i64, LowerError> {
        let words = (u128::from(inner) * u128::from(self.bits) + 31) / 32;
        i64::try_from(words).map_err(|_| LowerError::Unsupported {
            form: "a packed tensor row whose word count exceeds i64::MAX".into(),
            class: RefusalClass::Impossible,
        })
    }
}

/// The packed-decode facts of the tensor type `ty`, or `None` when its element
/// is not a supported packed width. The inner extent is a literal for a
/// static last axis and the run-time extent of that axis otherwise.
///
/// # Errors
///
/// [`LowerError::Unsupported`] for a shape whose rank, or inner axis, cannot
/// be taken.
pub(in crate::lane) fn packed_tensor(
    context: &MirValidationContext<'_>,
    ty: MirType,
) -> Result<Option<PackedTensor>, LowerError> {
    let types = context.types.as_table();
    let Type::Tensor(element, shape) = types.get(resolve(&types, ty)) else {
        return Ok(None);
    };
    let element_ty = MirType::semantic(*element);
    let format = super::super::types::param_float_format(&types, element_ty);
    let Some((bits, signed)) = format
        .map(|format| (format.total_bits(), false))
        .or_else(|| non_native_width(&types, element_ty))
    else {
        return Ok(None);
    };
    let carrier =
        if format.is_some() || matches!(types.get(resolve(&types, element_ty)), Type::Bits(_)) {
            Carrier::UInt
        } else {
            Carrier::Int
        };
    let internal = |what: &str| LowerError::Unsupported {
        form: format!("a packed tensor with {what}"),
        class: RefusalClass::Internal,
    };
    let impossible = |what: &str| LowerError::Unsupported {
        form: format!("a packed tensor with {what}"),
        class: RefusalClass::Impossible,
    };
    // A scalar-shaped index (a literal, a size parameter or an expression) is
    // one axis; a tuple names one axis per dimension.
    let (rank, last): (usize, radix_types::IndexId) = match types.get_index(*shape) {
        IndexExpr::Tuple(dims) => {
            let Some(last) = dims.last().copied() else {
                return Err(internal("an empty axis tuple"));
            };
            (dims.len(), last)
        }
        IndexExpr::Infer(_) | IndexExpr::Unspecified => {
            return Err(internal("a shape still to be inferred or omitted"));
        }
        _ => (1, *shape),
    };
    let rank = u8::try_from(rank).map_err(|_| impossible("an axis count above 255"))?;
    let inner = match types.get_index(last) {
        IndexExpr::Literal(inner) => {
            if i64::try_from(*inner).is_err() {
                return Err(impossible("an inner extent above i64::MAX"));
            }
            PackedExtent::Literal(*inner)
        }
        // A symbolic or computed last axis is read at run time; the projection
        // declares the buffer's extent for it (see `lane::extents`). A nested
        // tuple axis cannot name a scalar extent and is refused.
        IndexExpr::Runtime(_)
        | IndexExpr::Param(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Divide { .. } => PackedExtent::Axis(rank.saturating_sub(1)),
        IndexExpr::Tuple(_) => {
            return Err(internal("a nested tuple as an inner axis"));
        }
        IndexExpr::Infer(_) | IndexExpr::Unspecified => {
            return Err(internal("an inner axis still to be inferred or omitted"));
        }
    };
    // The element's mask and sign-extension pivot, taken once: an admitted
    // width (1..=63 by `non_native_int_width`) always fits, so the error is
    // the fail-closed backstop of that admission, never a live path.
    let exact = |value: i128, what: &str| {
        i64::try_from(value).map_err(|_| internal(&format!("a {what} outside the signed carrier")))
    };
    let mask = exact((1_i128 << bits) - 1, "packed element mask")?;
    let half = exact(1_i128 << (bits - 1), "packed element sign pivot")?;
    Ok(Some(PackedTensor {
        bits,
        signed,
        carrier,
        rank,
        inner,
        mask,
        half,
    }))
}

/// Integer arithmetic of the decode, at the exact signed carrier.
fn arith(op: ArithOp, a: Expr, b: Expr) -> Expr {
    Expr::Arith(op, Box::new(a), Box::new(b))
}

/// One word of the packed buffer, widened exactly to the signed carrier.
fn word_load(buffer: &str, index: Expr) -> Expr {
    exact(
        Expr::Load {
            from: Place::Buffer {
                param: buffer.to_owned(),
                index: Box::new(index),
            },
            width: AccessWidth::W1,
            align: AlignFact::Element,
        },
        Carrier::Int,
        ScalarType::U32,
    )
}

impl<'a> Body<'a> {
    /// Decode the element at flat `index` of the packed `buffer`, pushing the
    /// decode's statements at the current position and returning the element's
    /// value on the exact signed carrier (sign-extended for an `iK` element).
    pub(super) fn packed_read(
        &mut self,
        packed: &PackedTensor,
        buffer: &str,
        index: Val,
    ) -> Result<Val, LowerError> {
        let bits = u8::from(packed.bits);
        let int = |value: i64| int_const(value);
        let val = |expr: Expr| Val {
            expr,
            carrier: Carrier::Int,
        };
        // The inner extent, and the zero-extent fault a division by it names.
        // A literal extent of zero belongs to an empty tensor, whose cells no
        // launch reads, so no guard is written for it.
        let inner = match packed.inner {
            PackedExtent::Literal(inner) => val(int(i64::try_from(inner).unwrap_or(i64::MAX))),
            PackedExtent::Axis(axis) => {
                let extent = self.bind(val(convert(
                    Expr::ExtentOf {
                        buffer: buffer.to_owned(),
                        axis,
                    },
                    ScalarType::I64,
                )));
                self.fault_if(Expr::compare(CompareOp::Eq, extent.expr.clone(), int(0)));
                extent
            }
        };
        // The flat element index, the row it falls in and the column within
        // the row (the split is the padding the layout adds between rows). An
        // unsigned index expression widens to the signed carrier the decode's
        // arithmetic runs in.
        let index = if index.carrier == Carrier::UInt {
            self.bind(Val {
                expr: convert(index.expr, ScalarType::I64),
                carrier: Carrier::Int,
            })
        } else {
            self.bind(index)
        };
        let (row, col) = if packed.rank == 1 {
            (None, index)
        } else {
            let row = self.bind(val(arith(
                ArithOp::Div,
                index.expr.clone(),
                inner.expr.clone(),
            )));
            let col = self.bind(val(arith(
                ArithOp::Rem,
                index.expr.clone(),
                inner.expr.clone(),
            )));
            (Some(row), col)
        };
        let bit_pos = self.bind(val(arith(
            ArithOp::Mul,
            col.expr.clone(),
            int(i64::from(bits)),
        )));
        // The word offset as a division, not a shift: the range analysis
        // tracks `Div` (so the decode's arithmetic provably stays inside the
        // signed carrier), while a `Shr` result is range-unknown.
        let word_off = self.bind(val(arith(ArithOp::Div, bit_pos.expr.clone(), int(32))));
        let shift = self.bind(val(arith(ArithOp::BitAnd, bit_pos.expr.clone(), int(31))));
        let word_idx = match row {
            // Rank one: the row is the whole buffer and the offset is the
            // word index.
            None => word_off.expr.clone(),
            Some(row) => {
                let row_words = match packed.inner {
                    PackedExtent::Literal(inner) => int(packed.row_words(inner)?),
                    PackedExtent::Axis(_) => {
                        self.bind(val(arith(
                            ArithOp::Div,
                            arith(
                                ArithOp::Add,
                                arith(ArithOp::Mul, inner.expr.clone(), int(i64::from(bits))),
                                int(31),
                            ),
                            int(32),
                        )))
                        .expr
                    }
                };
                self.bind(val(arith(
                    ArithOp::Add,
                    arith(ArithOp::Mul, row.expr.clone(), row_words),
                    word_off.expr.clone(),
                )))
                .expr
            }
        };
        // The accumulator the higher words stitch into; it is a mutable local
        // because a guarded load can only be assigned inside its branch.
        let acc = self.declare_var(Carrier::Int);
        // A word's needed bits are the low `n` of the element's K (`n =
        // shift + K - word_from`), so their mask is the full K-bit mask
        // shifted down by `K - n = word_from - shift`: the shifted constant
        // keeps the range analysis honest (no ring-word subtraction, whose
        // interval would need a wide carrier). The left shift that places the
        // masked word is the ring shift, whose exact result here always fits.
        // When `n` passes the word's own width (only for the second word of a
        // `K > 32` element that also reaches a third), the mask over-covers —
        // harmless, the word has no such bits — and the placement shift has
        // already fallen below 31, so the stitch still fits the carrier.
        let word_mask = |word_from: i64| {
            arith(
                ArithOp::Shr,
                int(packed.mask),
                arith(ArithOp::Sub, int(word_from), shift.expr.clone()),
            )
        };
        let stitch = |word: Expr, mask: Expr, from: i64| {
            arith(
                ArithOp::WrapShl,
                arith(ArithOp::BitAnd, word, mask),
                arith(ArithOp::Sub, int(from), shift.expr.clone()),
            )
        };
        // The low word's contribution: `shift < 32` and the word is
        // non-negative, so the exact right shift is the logical one.
        let low = arith(
            ArithOp::Shr,
            word_load(buffer, word_idx.clone()),
            shift.expr.clone(),
        );
        if bits > 32 {
            // The element always spans its second word; row padding always
            // holds it (bit_pos + K <= inner * K <= row_words * 32), so the
            // load needs no branch.
            let w1 = self.bind(val(word_load(
                buffer,
                arith(ArithOp::Add, word_idx.clone(), int(1)),
            )));
            self.push(Stmt::Assign {
                var: acc,
                value: arith(
                    ArithOp::BitOr,
                    low,
                    stitch(w1.expr.clone(), word_mask(32), 32),
                ),
            });
            if bits >= 34 {
                // A third word only when the element's bits reach past the
                // second (`shift + K > 64`, impossible for K <= 33).
                let cond = Expr::compare(
                    CompareOp::Gt,
                    arith(ArithOp::Add, shift.expr.clone(), int(i64::from(bits))),
                    int(64),
                );
                let then_block = self.nested(|body| {
                    let w2 = body.bind(val(word_load(
                        buffer,
                        arith(ArithOp::Add, word_idx.clone(), int(2)),
                    )));
                    body.push(Stmt::Assign {
                        var: acc,
                        value: arith(
                            ArithOp::BitOr,
                            Expr::Var(acc),
                            stitch(w2.expr.clone(), word_mask(64), 64),
                        ),
                    });
                    Ok(())
                })?;
                self.push(Stmt::If {
                    cond,
                    then_block,
                    else_block: Vec::new(),
                });
            }
        } else {
            self.push(Stmt::Assign {
                var: acc,
                value: low,
            });
            if bits != 1 && bits != 2 && bits != 4 {
                // The element straddles only under `shift + K > 32`, which is
                // exactly when its bits reach the next word, so the end of a
                // row never loads past it. The divisor widths {1, 2, 4} (and
                // the native 8, 16, 32, which are never packed) elide this
                // branch whole.
                let cond = Expr::compare(
                    CompareOp::Gt,
                    arith(ArithOp::Add, shift.expr.clone(), int(i64::from(bits))),
                    int(32),
                );
                let then_block = self.nested(|body| {
                    let w1 = body.bind(val(word_load(
                        buffer,
                        arith(ArithOp::Add, word_idx.clone(), int(1)),
                    )));
                    body.push(Stmt::Assign {
                        var: acc,
                        value: arith(
                            ArithOp::BitOr,
                            Expr::Var(acc),
                            stitch(w1.expr.clone(), word_mask(32), 32),
                        ),
                    });
                    Ok(())
                })?;
                self.push(Stmt::If {
                    cond,
                    then_block,
                    else_block: Vec::new(),
                });
            }
        }
        // The exact K bits of the element.
        let masked = self.bind(val(arith(
            ArithOp::BitAnd,
            Expr::Var(acc),
            int(packed.mask),
        )));
        if packed.signed {
            // Sign-extension from bit K - 1: `(val ^ half) - half` keeps every
            // partial inside the signed carrier (see the module charter).
            Ok(self.bind(val(arith(
                ArithOp::Sub,
                arith(ArithOp::BitXor, masked.expr.clone(), int(packed.half)),
                int(packed.half),
            ))))
        } else if packed.carrier == Carrier::UInt {
            // Raw `bits[W]` elements travel on the unsigned carrier so bit ops
            // (`∼`, shifts, bitcasts) see unsigned width-masked semantics.
            Ok(self.bind(Val {
                expr: convert(masked.expr, ScalarType::U64),
                carrier: Carrier::UInt,
            }))
        } else {
            Ok(masked)
        }
    }
}
