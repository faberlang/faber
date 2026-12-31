//! Proven integer interval lookup, intersection, and narrowing-check elision for LIR lowering.
//!
//! Consults [`radix_mir_core::MirValidationContext::proven_int_ranges`] (in-memory, fail-closed)
//! for unprojected `Temp` and `Local` operands so provably safe arithmetic, division, shifts,
//! and narrowing conversions skip redundant traps and software overflow checks.

use super::{
    BlockCursor, FnLowerer, LowerError, LoweredValue, ResolvedPlace, ScalarInfo,
    ScalarOverflowTrap, ScalarPolicy,
};
use radix_lir::{Block, ConvertOp, Inst, MemFlags, Op, ValId};
use radix_mir_core::{MirBinOp, MirIntRange, MirOperand, MirPlaceBase};

/// Intersect a carrier interval with a proven interval, failing closed to `carrier` if
/// the two intervals are disjoint or malformed.
pub(super) fn intersect_i128(
    carrier: Option<(i128, i128)>,
    proven: Option<MirIntRange>,
) -> Option<(i128, i128)> {
    match (carrier, proven) {
        (Some((c_lo, c_hi)), Some(p)) if p.min <= p.max => {
            let lo = c_lo.max(p.min);
            let hi = c_hi.min(p.max);
            if lo <= hi {
                Some((lo, hi))
            } else {
                Some((c_lo, c_hi))
            }
        }
        (Some(c), _) => Some(c),
        (None, Some(p)) if p.min <= p.max => Some((p.min, p.max)),
        _ => None,
    }
}

/// Return `true` iff `proven` is valid and lies completely within `[lo, hi]`.
pub(super) const fn proven_fits_in(proven: Option<MirIntRange>, lo: i128, hi: i128) -> bool {
    match proven {
        Some(r) => r.min <= r.max && r.min >= lo && r.max <= hi,
        None => false,
    }
}

/// Return `true` iff `proven` proves the operand is strictly nonzero (`>= 1` or `<= -1`).
pub(super) const fn proven_nonzero(proven: Option<MirIntRange>) -> bool {
    match proven {
        Some(r) => r.min <= r.max && (r.min >= 1 || r.max <= -1),
        None => false,
    }
}

/// Return `true` iff `proven` proves the operand cannot equal `-1`.
pub(super) const fn proven_not_neg_one(proven: Option<MirIntRange>) -> bool {
    match proven {
        Some(r) => r.min <= r.max && (r.min > -1 || r.max < -1),
        None => false,
    }
}

/// Return `true` iff `proven` proves the operand is non-negative (`>= 0`).
pub(super) const fn proven_non_negative(proven: Option<MirIntRange>) -> bool {
    match proven {
        Some(r) => r.min <= r.max && r.min >= 0,
        None => false,
    }
}

/// Return `true` iff `proven` proves `0 <= count < width`.
pub(super) fn proven_shift_within_width(proven: Option<MirIntRange>, width: u16) -> bool {
    match proven {
        Some(r) => r.min <= r.max && r.min >= 0 && r.max < i128::from(width),
        None => false,
    }
}

/// Compute a proven `i128` output range for `Div` / `Mod` when the divisor is proven
/// strictly positive (`rhs.min >= 1`).
pub(super) fn proven_pos_div_mod_range(
    base_op: MirBinOp,
    lhs_info: ScalarInfo,
    op_info: ScalarInfo,
    lhs_proven: Option<MirIntRange>,
    rhs_proven: Option<MirIntRange>,
) -> Option<(i128, i128)> {
    let rhs = rhs_proven?;
    if rhs.min < 1 || rhs.min > rhs.max || op_info.is_raw_bits() {
        return None;
    }
    match base_op {
        MirBinOp::Mod => Some((0, rhs.max - 1)),
        MirBinOp::Div => {
            if lhs_info.is_raw_bits() {
                return None;
            }
            let (l_lo, l_hi) = intersect_i128(lhs_info.int_range(), lhs_proven)?;
            let corners = [
                l_lo.checked_div_euclid(rhs.min)?,
                l_lo.checked_div_euclid(rhs.max)?,
                l_hi.checked_div_euclid(rhs.min)?,
                l_hi.checked_div_euclid(rhs.max)?,
            ];
            let lo = *corners.iter().min()?;
            let hi = *corners.iter().max()?;
            Some((lo, hi))
        }
        _ => None,
    }
}

impl FnLowerer<'_> {
    /// Look up the proven finite `i128` interval for an unprojected `Temp` or `Local` operand.
    pub(super) fn proven_operand_range(&self, op: &MirOperand) -> Option<MirIntRange> {
        let fn_ranges = self.proven_int_ranges?;
        let range = match op {
            MirOperand::Temp(t) => fn_ranges.temps.get(t).copied(),
            MirOperand::Place(place) if place.projections.is_empty() => match place.base {
                MirPlaceBase::Temp(t) => fn_ranges.temps.get(&t).copied(),
                MirPlaceBase::Local(l) => fn_ranges.locals.get(&l).copied(),
            },
            MirOperand::Place(_) | MirOperand::Value(_) | MirOperand::Constant(_) => None,
        }?;
        (range.min <= range.max).then_some(range)
    }

    /// Convert an integer `MirIntrinsic::Convert` argument using its proven range when present.
    pub(super) fn finish_conv(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        src: ValId,
        infos: (ScalarInfo, ScalarInfo),
        overflow_trap: ScalarOverflowTrap<'_>,
        arg: &MirOperand,
    ) -> ValId {
        let proven = self.proven_operand_range(arg);
        self.finish_scalar_to_dst_with_proven(
            cursor,
            completed,
            src,
            infos.0,
            infos.1,
            overflow_trap,
            proven,
        )
    }

    /// Lower a scalar [`MirValueKind::Operand`] copy to `dst_info`.
    ///
    /// WHY: An already-typed MIR operand satisfies its carrier's range and canonical
    /// representation invariant (unlike an unchecked arithmetic result). Same-type
    /// copies skip range traps and redundant canonicalization shifts/masks; cross-type
    /// copies intersect `src_proven` with `src_info.int_range()` so widening copies
    /// also skip impossible traps.
    pub(super) fn finish_operand_copy(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        val: ValId,
        src_info: ScalarInfo,
        dst_info: ScalarInfo,
        src_proven: Option<MirIntRange>,
    ) -> ValId {
        if src_info == dst_info {
            return val;
        }
        let effective_proven = intersect_i128(src_info.int_range(), src_proven)
            .map(|(min, max)| MirIntRange { min, max });
        self.finish_scalar_to_dst_with_proven(
            cursor,
            completed,
            val,
            src_info,
            dst_info,
            ScalarOverflowTrap::Bare,
            effective_proven,
        )
    }

    /// Write an assigned value to `dest`, skipping the store-side re-check in
    /// `write_resolved_place` when the value came from an already-checked
    /// [`MirValueKind::Operand`] copy.
    ///
    /// WHY: `write_resolved_place` unconditionally calls `finish_scalar_to_dst`,
    /// which would re-emit a redundant sub-carrier range trap and canonicalization
    /// shift/mask even after `finish_operand_copy` already satisfied `info`.
    /// Non-copy expressions keep the existing `write_resolved_place` path intact.
    pub(super) fn write_assigned_place(
        &mut self,
        dest: ResolvedPlace,
        value: LoweredValue,
        is_operand_copy: bool,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if is_operand_copy
            && let (
                ResolvedPlace::Scalar { addr, offset, info },
                LoweredValue::Scalar(val, val_info),
            ) = (&dest, &value)
        {
            let val = self.finish_operand_copy(cursor, completed, *val, *val_info, *info, None);
            cursor.insts.push(Inst {
                results: vec![],
                op: Op::Store {
                    addr: *addr,
                    offset: *offset,
                    val,
                    flags: MemFlags::natural(),
                },
            });
            return Ok(());
        }
        self.write_resolved_place(dest, value, cursor, completed)
    }

    /// Like `finish_scalar_to_dst_with_store`, but consults `src_proven` to elide
    /// impossible sign checks, narrow-width range traps, and narrowing store checks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_scalar_to_dst_with_proven(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        val: ValId,
        op_info: ScalarInfo,
        dst_info: ScalarInfo,
        store_trap: ScalarOverflowTrap<'_>,
        src_proven: Option<MirIntRange>,
    ) -> ValId {
        let Some(range) = src_proven.filter(|r| r.min <= r.max) else {
            return self.finish_scalar_to_dst_with_store(
                cursor, completed, val, op_info, dst_info, store_trap,
            );
        };

        if op_info.ty == dst_info.ty {
            let need_sign_check = op_info.is_signed_int() != dst_info.is_signed_int()
                && op_info.ty.is_int()
                && op_info.policy != ScalarPolicy::Bits
                && dst_info.policy != ScalarPolicy::Bits
                && !proven_non_negative(Some(range));
            if need_sign_check {
                return self.finish_scalar_to_dst_with_store(
                    cursor, completed, val, op_info, dst_info, store_trap,
                );
            }
            let fits_dst = dst_info
                .int_range()
                .is_some_and(|(lo, hi)| range.min >= lo && range.max <= hi);
            return match dst_info.policy {
                ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned if fits_dst => {
                    self.canonicalize(&mut cursor.insts, val, dst_info)
                }
                ScalarPolicy::SaturatingSigned | ScalarPolicy::SaturatingUnsigned if fits_dst => {
                    val
                }
                _ => self.finish_scalar_to_dst_with_store(
                    cursor, completed, val, op_info, dst_info, store_trap,
                ),
            };
        }

        if let (Some(op_bits), Some(dst_bits)) = (op_info.ty.int_bits(), dst_info.ty.int_bits()) {
            if op_bits < dst_bits
                && (!(op_info.is_signed_int() && dst_info.is_unsigned())
                    || proven_non_negative(Some(range)))
            {
                let widened = self.widen_scalar(&mut cursor.insts, val, op_info, dst_info.ty);
                return self.finish_scalar_to_dst_with_proven(
                    cursor,
                    completed,
                    widened,
                    ScalarInfo {
                        ty: dst_info.ty,
                        policy: dst_info.policy,
                        bit_width: dst_info.bit_width,
                    },
                    dst_info,
                    store_trap,
                    Some(range),
                );
            }
            if op_bits > dst_bits
                && matches!(
                    dst_info.policy,
                    ScalarPolicy::TrappingSigned
                        | ScalarPolicy::TrappingUnsigned
                        | ScalarPolicy::SaturatingSigned
                        | ScalarPolicy::SaturatingUnsigned
                )
                && dst_info
                    .int_range()
                    .is_some_and(|(lo, hi)| proven_fits_in(Some(range), lo, hi))
            {
                let narrowed =
                    self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, val, dst_info.ty);
                return self.canonicalize(&mut cursor.insts, narrowed, dst_info);
            }
        }

        // Fall back for float conversions, wrapping, or unproven narrowing checks.
        if let Some((lo, hi)) = dst_info.int_range()
            && matches!(
                dst_info.policy,
                ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned
            )
            && op_info.ty == dst_info.ty
            && proven_fits_in(Some(range), lo, hi)
        {
            return self.canonicalize(&mut cursor.insts, val, dst_info);
        }
        self.finish_scalar_to_dst_with_store(cursor, completed, val, op_info, dst_info, store_trap)
    }
}

#[cfg(test)]
#[path = "proven_range_test.rs"]
mod proven_range_test;
