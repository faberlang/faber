//! Scalar unary math, float remainder, unreachable MIR block filtering,
//! checked wrapping products, mixed-sign carrier widening, wide exact
//! `Primitive::Int` slot promotion, and `list<u64>.sum()` lowering.

use crate::aggregate::LoweredValue;
use crate::closures::{SlotKey, SpecialSlots};
use crate::layout::peel_aliases;
use crate::{BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarPolicy, scalar};
use radix_abi::TRAP_KIND_PROGRAM_LOGIC;
use radix_lir::{
    BitOp, Block, CmpOp, Constant, ConvertOp, FloatBinOp, Inst, IntOvfOp, Op, TrapKind, Ty, ValId,
};
use radix_mir_core::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirFunction, MirIntrinsic, MirLocalId, MirOperand,
    MirPlace, MirPlaceBase, MirRuntimeCall, MirStatementKind, MirTempId, MirTerminatorKind,
    MirUnOp, MirValidationContext, MirValue, MirValueKind,
};
use radix_runtime_contract::trap::text::{
    EXP_OVERFLOW, LOG_NON_FINITE_RESULT, LOG_REQUIRES_POSITIVE_INPUT, NUMERUS_OVERFLOW,
    SQRT_OF_NEGATIVE_FLOAT,
};
use radix_types::{MirCollectionOp, NumericWidth, Primitive, Type, TypeId, TypeTable};
use std::collections::{HashMap, HashSet, VecDeque};

/// Return the next larger signed integer carrier for mixed-sign arithmetic.
pub(crate) const fn next_signed_carrier(ty: Ty) -> Ty {
    match ty {
        Ty::I8 => Ty::I16,
        Ty::I16 => Ty::I32,
        Ty::I32 => Ty::I64,
        Ty::I64 => Ty::I128,
        other => other,
    }
}

/// Choose the widest integer carrier across operands and destination. When signed
/// and unsigned operands/destinations meet at the widest carrier width (`< 128`),
/// widen to the next larger signed carrier so values like `i64::MAX - u64::MAX`
/// evaluate without false overflow.
pub(crate) fn widest_int_op_info(lhs: ScalarInfo, rhs: ScalarInfo, dst: ScalarInfo) -> ScalarInfo {
    let lhs_bits = lhs.ty.int_bits().unwrap_or(0);
    let rhs_bits = rhs.ty.int_bits().unwrap_or(0);
    let dst_bits = dst.ty.int_bits().unwrap_or(0);
    let max_bits = lhs_bits.max(rhs_bits).max(dst_bits);
    let widest = [lhs.ty, rhs.ty, dst.ty]
        .into_iter()
        .max_by_key(|ty| ty.int_bits().unwrap_or(0))
        .unwrap_or(dst.ty);
    let mixed = (lhs.is_signed_int() && rhs.is_unsigned())
        || (lhs.is_unsigned() && rhs.is_signed_int())
        || (dst.is_signed_int() && (lhs.is_unsigned() || rhs.is_unsigned()))
        || (dst.is_unsigned() && (lhs.is_signed_int() || rhs.is_signed_int()));
    let needs_signed_widen = mixed
        && !lhs.is_raw_bits()
        && !rhs.is_raw_bits()
        && !dst.is_raw_bits()
        && lhs.policy != ScalarPolicy::Bool
        && rhs.policy != ScalarPolicy::Bool
        && dst.policy != ScalarPolicy::Bool
        && max_bits < 128
        && ((lhs_bits == max_bits && lhs.is_unsigned())
            || (rhs_bits == max_bits && rhs.is_unsigned()));
    let target_ty = if needs_signed_widen {
        next_signed_carrier(widest)
    } else {
        widest
    };
    let fits_dst_width = dst.bit_width >= lhs.bit_width && dst.bit_width >= rhs.bit_width;
    let signedness_ok = dst.is_raw_bits()
        || dst.policy == ScalarPolicy::Bool
        || if dst.is_unsigned() {
            !lhs.is_signed_int() && !rhs.is_signed_int()
        } else if dst.is_signed_int() {
            (!lhs.is_unsigned() || dst.bit_width > lhs.bit_width)
                && (!rhs.is_unsigned() || dst.bit_width > rhs.bit_width)
        } else {
            true
        };
    if target_ty == dst.ty && !needs_signed_widen && fits_dst_width && signedness_ok {
        return dst;
    }
    let unsigned = !needs_signed_widen && lhs.is_unsigned() && rhs.is_unsigned();
    let policy = match (dst.policy, unsigned) {
        (ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned, true) => {
            ScalarPolicy::TrappingUnsigned
        }
        (ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned, false) => {
            ScalarPolicy::TrappingSigned
        }
        (ScalarPolicy::SaturatingSigned | ScalarPolicy::SaturatingUnsigned, true) => {
            ScalarPolicy::SaturatingUnsigned
        }
        (ScalarPolicy::SaturatingSigned | ScalarPolicy::SaturatingUnsigned, false) => {
            ScalarPolicy::SaturatingSigned
        }
        (ScalarPolicy::WrappingSigned | ScalarPolicy::WrappingUnsigned, true) => {
            ScalarPolicy::WrappingUnsigned
        }
        (ScalarPolicy::WrappingSigned | ScalarPolicy::WrappingUnsigned, false) => {
            ScalarPolicy::WrappingSigned
        }
        (other, _) => other,
    };
    let bits = u16::try_from(target_ty.int_bits().unwrap_or(64)).unwrap_or(64);
    scalar(target_ty, policy, bits)
}

/// BFS over MIR blocks reachable from `func.blocks[0]`, following every terminator
/// successor and every `MirConversion::recovery_block` in reachable statements.
pub(crate) fn compute_reachable_blocks(func: &MirFunction) -> HashSet<MirBlockId> {
    let mut reachable = HashSet::new();
    let Some(entry) = func.blocks.first() else {
        return reachable;
    };
    let block_map: HashMap<MirBlockId, &MirBlock> = func.blocks.iter().map(|b| (b.id, b)).collect();
    let mut queue = VecDeque::new();
    queue.push_back(entry.id);
    reachable.insert(entry.id);
    while let Some(id) = queue.pop_front() {
        let Some(block) = block_map.get(&id) else {
            continue;
        };
        let mut push = |succ: MirBlockId| {
            if reachable.insert(succ) {
                queue.push_back(succ);
            }
        };
        match &block.terminator.kind {
            MirTerminatorKind::Goto(target) => push(*target),
            MirTerminatorKind::Branch {
                then_block,
                else_block,
                ..
            } => {
                push(*then_block);
                push(*else_block);
            }
            MirTerminatorKind::Switch { cases, default, .. } => {
                for case in cases {
                    push(case.target);
                }
                push(*default);
            }
            MirTerminatorKind::TryCall {
                ok_block,
                error_block,
                ..
            } => {
                push(*ok_block);
                push(*error_block);
            }
            MirTerminatorKind::Return(_)
            | MirTerminatorKind::ReturnError(_)
            | MirTerminatorKind::Unreachable => {}
        }
        for stmt in &block.statements {
            if let MirStatementKind::RuntimeCall {
                call:
                    MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(conv),
                        ..
                    },
                ..
            } = &stmt.kind
                && let Some(rec) = conv.recovery_block
            {
                push(rec);
            }
        }
    }
    reachable
}

/// Precompute the store-rooted wrapping destination width claimed for each MIR temporary.
pub(crate) fn compute_wrapping_temps(
    func: &MirFunction,
    types: &TypeTable,
) -> HashMap<MirTempId, NumericWidth> {
    let mut map = HashMap::new();
    for region in radix_mir_core::wrapping_store_regions(func, types) {
        for temp in region.temps {
            map.entry(temp).or_insert(region.width);
        }
    }
    map
}

/// Whether `ty_id` resolves (through aliases) to a 64-bit unsigned integer scalar.
pub(crate) fn is_u64_exact_type(mir_ctx: &MirValidationContext<'_>, ty_id: TypeId) -> bool {
    let Some(peeled) = peel_aliases(mir_ctx, ty_id) else {
        return false;
    };
    matches!(
        mir_ctx.types.as_table().get(peeled),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U64)
            | Type::ModularWord(NumericWidth::U64)
            | Type::SaturatingWord(NumericWidth::U64)
            | Type::RangedInt {
                width: NumericWidth::U64,
                ..
            }
            | Type::WitnessRangedInt {
                width: NumericWidth::U64,
                ..
            }
    )
}

fn is_primitive_int_type(mir_ctx: &MirValidationContext<'_>, ty_id: TypeId) -> bool {
    let Some(peeled) = peel_aliases(mir_ctx, ty_id) else {
        return false;
    };
    matches!(
        mir_ctx.types.as_table().get(peeled),
        Type::Primitive(Primitive::Int | Primitive::Signed)
    )
}

fn is_list_of_u64_exact(mir_ctx: &MirValidationContext<'_>, ty_id: TypeId) -> bool {
    let Some(peeled) = peel_aliases(mir_ctx, ty_id) else {
        return false;
    };
    match mir_ctx.types.as_table().get(peeled) {
        Type::Array(elem) | Type::RangedArray { element: elem, .. } => {
            is_u64_exact_type(mir_ctx, *elem)
        }
        _ => false,
    }
}

fn is_list_of_ranged_u64(mir_ctx: &MirValidationContext<'_>, ty_id: TypeId) -> bool {
    let Some(peeled) = peel_aliases(mir_ctx, ty_id) else {
        return false;
    };
    let elem = match mir_ctx.types.as_table().get(peeled) {
        Type::Array(elem) | Type::RangedArray { element: elem, .. } => *elem,
        _ => return false,
    };
    peel_aliases(mir_ctx, elem).is_some_and(|e| {
        matches!(
            mir_ctx.types.as_table().get(e),
            Type::RangedInt {
                width: NumericWidth::U64,
                ..
            } | Type::WitnessRangedInt {
                width: NumericWidth::U64,
                ..
            }
        )
    })
}

fn is_wide_constant_shl(lhs: &MirOperand, rhs: &MirOperand) -> bool {
    let (MirOperand::Constant(MirConstant::Int(l)), MirOperand::Constant(MirConstant::Int(r))) =
        (lhs, rhs)
    else {
        return false;
    };
    if *l <= 0 || !(0..=63).contains(r) {
        return false;
    }
    let Ok(shift) = u32::try_from(*r) else {
        return false;
    };
    let Some(exact) = i128::from(*l).checked_shl(shift) else {
        return false;
    };
    exact > i128::from(i64::MAX) && exact <= i128::from(u64::MAX)
}

pub(crate) fn is_wide_propagating_binop(op: MirBinOp) -> bool {
    matches!(
        op.without_word_route(),
        MirBinOp::Add
            | MirBinOp::Sub
            | MirBinOp::Mul
            | MirBinOp::Div
            | MirBinOp::Mod
            | MirBinOp::BitAnd
            | MirBinOp::BitOr
            | MirBinOp::BitXor
            | MirBinOp::Shl
            | MirBinOp::Shr
    )
}

fn is_wide_propagating_value(kind: &MirValueKind) -> bool {
    match kind {
        MirValueKind::Operand(_) => true,
        MirValueKind::Binary { op, .. } => is_wide_propagating_binop(*op),
        MirValueKind::Unary {
            op: MirUnOp::Neg | MirUnOp::BitNot,
            ..
        } => true,
        _ => false,
    }
}

fn operand_slot_key(op: &MirOperand) -> Option<SlotKey> {
    match op {
        MirOperand::Temp(id) => Some(SlotKey::Temp(*id)),
        MirOperand::Place(place) if place.projections.is_empty() => {
            Some(SlotKey::from_base(&place.base))
        }
        _ => None,
    }
}

fn operand_type_id(
    op: &MirOperand,
    local_tys: &HashMap<MirLocalId, TypeId>,
    temp_tys: &HashMap<MirTempId, TypeId>,
) -> Option<TypeId> {
    match op {
        MirOperand::Temp(id) => temp_tys.get(id).copied(),
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Local(id) => local_tys.get(&id).copied(),
            MirPlaceBase::Temp(id) => temp_tys.get(&id).copied(),
        },
        _ => None,
    }
}

/// Identify non-param, non-cell, non-env, non-fused `Primitive::Int` locals and temps
/// that must be promoted to a 16-byte `Ty::I128` signed slot so values up to `u64::MAX`
/// (or wide `list<u64>.sum()` totals) are never truncated on assignment.
pub(crate) fn analyze_wide_exact_slots(
    func: &MirFunction,
    mir_ctx: &MirValidationContext<'_>,
    special_slots: &SpecialSlots,
    fused_temps: &HashSet<MirTempId>,
) -> HashSet<SlotKey> {
    let param_locals: HashSet<MirLocalId> = func.params.iter().map(|p| p.local).collect();
    let local_tys: HashMap<MirLocalId, TypeId> = func
        .locals
        .iter()
        .map(|l| (l.id, l.ty.semantic_id()))
        .collect();
    let temp_tys: HashMap<MirTempId, TypeId> = func
        .temps
        .iter()
        .map(|t| (t.id, t.ty.semantic_id()))
        .collect();

    let mut eligible = HashSet::new();
    for local in &func.locals {
        if !param_locals.contains(&local.id)
            && special_slots.get_local(local.id).is_none()
            && is_primitive_int_type(mir_ctx, local.ty.semantic_id())
        {
            eligible.insert(SlotKey::Local(local.id));
        }
    }
    let mut ranged_u64_sum_temps = HashSet::new();
    for block in &func.blocks {
        for stmt in &block.statements {
            if let MirStatementKind::RuntimeCall {
                destination: Some(place),
                call,
            } = &stmt.kind
                && place.projections.is_empty()
                && let MirPlaceBase::Temp(tid) = place.base
                && matches!(
                    call.intrinsic,
                    MirIntrinsic::Collection(MirCollectionOp::Sum)
                )
                && let Some(first) = call.args.first()
                && operand_type_id(first, &local_tys, &temp_tys)
                    .is_some_and(|ty| is_list_of_ranged_u64(mir_ctx, ty))
            {
                ranged_u64_sum_temps.insert(tid);
            }
        }
    }
    for temp in &func.temps {
        if !fused_temps.contains(&temp.id)
            && special_slots.get_temp(temp.id).is_none()
            && (is_primitive_int_type(mir_ctx, temp.ty.semantic_id())
                || (ranged_u64_sum_temps.contains(&temp.id)
                    && is_u64_exact_type(mir_ctx, temp.ty.semantic_id())))
        {
            eligible.insert(SlotKey::Temp(temp.id));
        }
    }
    if eligible.is_empty() {
        return HashSet::new();
    }

    let mut promoted = HashSet::new();
    let mut copies: Vec<(SlotKey, SlotKey)> = Vec::new();
    for block in &func.blocks {
        for stmt in &block.statements {
            match &stmt.kind {
                MirStatementKind::Assign { place, value } if place.projections.is_empty() => {
                    let dst = SlotKey::from_base(&place.base);
                    if !eligible.contains(&dst) {
                        continue;
                    }
                    if is_u64_exact_type(mir_ctx, value.ty.semantic_id()) {
                        promoted.insert(dst);
                    } else {
                        let mut consider = |op: &MirOperand| {
                            if operand_type_id(op, &local_tys, &temp_tys)
                                .is_some_and(|ty| is_u64_exact_type(mir_ctx, ty))
                                || matches!(
                                    op,
                                    MirOperand::Constant(MirConstant::UInt(n))
                                        if *n > i64::MAX as u64
                                )
                            {
                                promoted.insert(dst);
                            } else if let Some(src) = operand_slot_key(op) {
                                copies.push((dst, src));
                            }
                        };
                        match &value.kind {
                            MirValueKind::Operand(op) => consider(op),
                            MirValueKind::Binary { op, lhs, rhs }
                                if op.without_word_route() == MirBinOp::Shl
                                    && is_wide_constant_shl(lhs, rhs) =>
                            {
                                promoted.insert(dst);
                            }
                            MirValueKind::Binary { op, lhs, rhs }
                                if is_wide_propagating_binop(*op) =>
                            {
                                consider(lhs);
                                consider(rhs);
                            }
                            MirValueKind::Unary {
                                op: MirUnOp::Neg | MirUnOp::BitNot,
                                operand,
                            } => consider(operand),
                            _ => {}
                        }
                    }
                }
                MirStatementKind::RuntimeCall {
                    destination: Some(place),
                    call,
                } if place.projections.is_empty() => {
                    let dst = SlotKey::from_base(&place.base);
                    if !eligible.contains(&dst) {
                        continue;
                    }
                    if matches!(
                        call.intrinsic,
                        MirIntrinsic::Collection(MirCollectionOp::Sum)
                    ) && let Some(first) = call.args.first()
                        && operand_type_id(first, &local_tys, &temp_tys)
                            .is_some_and(|ty| is_list_of_u64_exact(mir_ctx, ty))
                    {
                        promoted.insert(dst);
                    }
                }
                _ => {}
            }
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for &(dst, src) in &copies {
            if promoted.contains(&src) && promoted.insert(dst) {
                changed = true;
            }
        }
    }
    promoted
}

/// Canonical `ScalarInfo` for promoted wide exact `Primitive::Int` slots.
pub(crate) const fn wide_exact_slot_info() -> ScalarInfo {
    ScalarInfo {
        ty: Ty::I128,
        policy: ScalarPolicy::TrappingSigned,
        bit_width: 128,
    }
}

impl FnLowerer<'_> {
    /// Emit unary math (`Sqrt`, `Exp`, `Log`, `Tanh`, `Gelu`) over `math_f64` with
    /// domain and non-finite traps matching `radix-mir-clif`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_unary_math(
        &mut self,
        op: MirUnOp,
        src: ValId,
        src_info: ScalarInfo,
        dst_info: ScalarInfo,
        dst_ty_id: TypeId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(ValId, ScalarInfo), LowerError> {
        let x64 = self.scalar_to_f64(&mut cursor.insts, src, src_info);
        let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
        let opcode = match op {
            MirUnOp::Sqrt => {
                let zero = self.emit_const(&mut cursor.insts, Constant::F64(0.0));
                let valid = self.emit_cmp(&mut cursor.insts, CmpOp::FGe, x64, zero);
                let invalid = self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, valid, one);
                self.emit_message_trap_branch(
                    cursor,
                    completed,
                    invalid,
                    SQRT_OF_NEGATIVE_FLOAT,
                    TRAP_KIND_PROGRAM_LOGIC,
                    TrapKind::ProgramLogic,
                );
                20
            }
            MirUnOp::Exp => 0,
            MirUnOp::Log => {
                let zero = self.emit_const(&mut cursor.insts, Constant::F64(0.0));
                let pos = self.emit_cmp(&mut cursor.insts, CmpOp::FGt, x64, zero);
                let invalid = self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, pos, one);
                self.emit_message_trap_branch(
                    cursor,
                    completed,
                    invalid,
                    LOG_REQUIRES_POSITIVE_INPUT,
                    TRAP_KIND_PROGRAM_LOGIC,
                    TrapKind::ProgramLogic,
                );
                1
            }
            MirUnOp::Tanh => 12,
            MirUnOp::Gelu => 27,
            other => {
                return Err(LowerError::Unsupported {
                    feature: "unary_math",
                    context: format!("non-math unary op: {other:?}"),
                });
            }
        };
        let op_val = self.emit_const(&mut cursor.insts, Constant::I32(opcode));
        let imp = self.imports.math_f64();
        let res = self.call_rt_import_val(&mut cursor.insts, imp, &[op_val, x64], Ty::F64);
        if matches!(op, MirUnOp::Exp | MirUnOp::Log) {
            let mag = self.emit_fabs(&mut cursor.insts, res);
            let inf = self.emit_const(&mut cursor.insts, Constant::F64(f64::INFINITY));
            let finite = self.emit_cmp(&mut cursor.insts, CmpOp::FLt, mag, inf);
            let one_after = self.emit_const(&mut cursor.insts, Constant::I8(1));
            let non_finite =
                self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, finite, one_after);
            let msg = if op == MirUnOp::Log {
                LOG_NON_FINITE_RESULT
            } else {
                EXP_OVERFLOW
            };
            self.emit_message_trap_branch(
                cursor,
                completed,
                non_finite,
                msg,
                TRAP_KIND_PROGRAM_LOGIC,
                TrapKind::ProgramLogic,
            );
        }
        let (out, _) = self.round_f64_to_target(res, dst_ty_id, &mut cursor.insts);
        Ok((out, dst_info))
    }

    /// Lower floating-point `MirBinOp::Mod` as divisor-sign floored remainder,
    /// mirroring `radix-mir-clif`'s `float_floor_rem`: call `__faber_rt_v1_float_rem`
    /// (`fmod`), add `b` when the remainder and divisor have opposite signs, and give
    /// an exact zero remainder the sign of the divisor (`copysign(0.0, b)`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_float_rem(
        &mut self,
        lhs: ValId,
        lhs_info: ScalarInfo,
        rhs: ValId,
        rhs_info: ScalarInfo,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> (ValId, ScalarInfo) {
        let lhs64 = self.widen_scalar(&mut cursor.insts, lhs, lhs_info, Ty::F64);
        let rhs64 = self.widen_scalar(&mut cursor.insts, rhs, rhs_info, Ty::F64);
        let imp = self.imports.float_rem();
        let rest = self.call_rt_import_val(&mut cursor.insts, imp, &[lhs64, rhs64], Ty::F64);
        let zero = self.emit_const(&mut cursor.insts, Constant::F64(0.0));
        let exact = self.emit_cmp(&mut cursor.insts, CmpOp::FEq, rest, zero);
        // Exact IEEE 754 `copysign(0.0, rhs64)` so `-0.0` divisors preserve their sign.
        let rhs_bits = self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, rhs64, Ty::I64);
        let sign_mask = self.emit_const(&mut cursor.insts, Constant::I64(i64::MIN));
        let sign_bits = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I64, rhs_bits, sign_mask);
        let signed_zero =
            self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, sign_bits, Ty::F64);
        let rest_neg = self.emit_cmp(&mut cursor.insts, CmpOp::FLt, rest, zero);
        let rhs_neg = self.emit_cmp(&mut cursor.insts, CmpOp::FLt, rhs64, zero);
        let differ = self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, rest_neg, rhs_neg);
        let shifted = self.emit_tagged(
            &mut cursor.insts,
            Ty::F64,
            Op::FloatBin {
                op: FloatBinOp::Add,
                lhs: rest,
                rhs: rhs64,
            },
        );
        let adjusted = self.emit_select(&mut cursor.insts, Ty::F64, differ, shifted, rest);
        let res = self.emit_select(&mut cursor.insts, Ty::F64, exact, signed_zero, adjusted);
        let f64_i = scalar(Ty::F64, ScalarPolicy::Float, 64);
        let out = self.finish_scalar_to_dst(cursor, completed, res, f64_i, dst_info);
        (out, dst_info)
    }

    fn bounded_product_operand(&self, operand: &MirOperand) -> bool {
        if matches!(
            operand,
            MirOperand::Constant(MirConstant::Int(_) | MirConstant::UInt(_))
        ) {
            return true;
        }
        let Some(ty_id) = operand_type_id(operand, &self.local_tys, &self.temp_tys) else {
            return false;
        };
        let Some(peeled) = peel_aliases(self.mir_ctx, ty_id) else {
            return false;
        };
        let width = match self.types.get(peeled) {
            Type::Primitive(Primitive::Int | Primitive::Signed) => {
                let temp = match operand {
                    MirOperand::Temp(temp) => Some(*temp),
                    MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Temp(temp),
                        projections,
                    }) if projections.is_empty() => Some(*temp),
                    _ => None,
                };
                return temp.is_some_and(|temp| self.wrapping_temps.contains_key(&temp));
            }
            Type::SizedNumeric(Primitive::Int, width)
            | Type::ModularWord(width)
            | Type::SaturatingWord(width)
            | Type::RangedInt { width, .. }
            | Type::WitnessRangedInt { width, .. } => *width,
            _ => return false,
        };
        width.int_bit_width().is_some_and(|bits| bits <= 64)
    }

    /// Preserve exact overflow trapping when an inferred wide integer product
    /// (`SignedBits(65..=128)` / `UnsignedBits(65..=128)`) feeds a `<= 64`-bit
    /// wrapping store.
    pub(crate) fn try_lower_checked_wrapping_product(
        &mut self,
        place: &MirPlace,
        value: &MirValue,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Option<LoweredValue>, LowerError> {
        if !place.projections.is_empty() {
            return Ok(None);
        }
        let MirPlaceBase::Temp(temp) = place.base else {
            return Ok(None);
        };
        if !self
            .wrapping_temps
            .get(&temp)
            .is_some_and(|w| w.int_bit_width().is_some_and(|bits| bits <= 64))
        {
            return Ok(None);
        }
        let Some(peeled) = peel_aliases(self.mir_ctx, value.ty.semantic_id()) else {
            return Ok(None);
        };
        let is_wide_exact = matches!(
            self.types.get(peeled),
            Type::SizedNumeric(
                Primitive::Int,
                NumericWidth::SignedBits(65..=128) | NumericWidth::UnsignedBits(65..=128)
            )
        );
        if !is_wide_exact {
            return Ok(None);
        }
        let MirValueKind::Binary {
            op: MirBinOp::Mul,
            lhs,
            rhs,
        } = &value.kind
        else {
            return Ok(None);
        };
        if !self.bounded_product_operand(lhs) || !self.bounded_product_operand(rhs) {
            return Ok(None);
        }

        let (lhs_v, lhs_info) = self.lower_scalar_operand(lhs, cursor, completed, None)?;
        let (rhs_v, rhs_info) = self.lower_scalar_operand(rhs, cursor, completed, None)?;
        let lhs_128 = self.widen_scalar(&mut cursor.insts, lhs_v, lhs_info, Ty::I128);
        let rhs_128 = self.widen_scalar(&mut cursor.insts, rhs_v, rhs_info, Ty::I128);
        let unsigned = lhs_info.is_unsigned() && rhs_info.is_unsigned();
        let prod = self.alloc_val();
        let ovf = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(prod, Ty::I128), (ovf, Ty::I8)],
            op: Op::IntBinOvf {
                op: if unsigned {
                    IntOvfOp::UMulOvf
                } else {
                    IntOvfOp::SMulOvf
                },
                lhs: lhs_128,
                rhs: rhs_128,
            },
        });
        let u64_max = self.emit_const(&mut cursor.insts, Constant::I128(i128::from(u64::MAX)));
        let out_of_range = if unsigned {
            self.emit_cmp(&mut cursor.insts, CmpOp::UGt, prod, u64_max)
        } else {
            let i64_min = self.emit_const(&mut cursor.insts, Constant::I128(i128::from(i64::MIN)));
            let below = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, prod, i64_min);
            let above = self.emit_cmp(&mut cursor.insts, CmpOp::SGt, prod, u64_max);
            self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, below, above)
        };
        let trap_cond = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, ovf, out_of_range);
        self.emit_message_trap_branch(
            cursor,
            completed,
            trap_cond,
            NUMERUS_OVERFLOW,
            TRAP_KIND_PROGRAM_LOGIC,
            TrapKind::StoreOverflow,
        );
        let out_info = if unsigned {
            scalar(Ty::I128, ScalarPolicy::TrappingUnsigned, 128)
        } else {
            scalar(Ty::I128, ScalarPolicy::TrappingSigned, 128)
        };
        Ok(Some(LoweredValue::Scalar(prod, out_info)))
    }

    /// When assigning a bare operand or integer arithmetic/bitwise value into a
    /// promoted wide exact `Primitive::Int` slot (`Ty::I128`), lower the value at
    /// `Ty::I128` signed instead of clamping it through `Primitive::Int`'s
    /// unpromoted `Ty::I64` range inside `lower_value`.
    pub(crate) fn try_lower_wide_exact_assign(
        &mut self,
        place: &MirPlace,
        value: &MirValue,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Option<LoweredValue>, LowerError> {
        if !place.projections.is_empty() {
            return Ok(None);
        }
        let is_promoted_i128 = matches!(
            self.base_storage(&place.base).ok(),
            Some(crate::aggregate::LocalStorage::Scalar { info, .. })
                if info.ty == Ty::I128
        );
        if !is_promoted_i128
            || !is_primitive_int_type(self.mir_ctx, value.ty.semantic_id())
            || !is_wide_propagating_value(&value.kind)
        {
            return Ok(None);
        }
        self.lower_value_with_dst_info(value, Some(wide_exact_slot_info()), cursor, completed)
            .map(Some)
    }

    /// Lower `list<u64>.sum()` via `array_sum_wide` + `wide_hi` when the destination
    /// is a `Ty::I128` scalar (including promoted `Primitive::Int` slots), or via
    /// `array_sum_u64` otherwise.
    pub(crate) fn lower_u64_array_sum(
        &mut self,
        destination: &Option<MirPlace>,
        handle: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let dest_is_i128 = destination.as_ref().is_some_and(|place| {
            place.projections.is_empty()
                && matches!(
                    self.base_storage(&place.base).ok(),
                    Some(crate::aggregate::LocalStorage::Scalar { info, .. })
                        if info.ty == Ty::I128
                )
        });
        if dest_is_i128 {
            let mode = self.emit_const(&mut cursor.insts, Constant::I32(1));
            let sum_imp = self.imports.array_sum_wide();
            let low = self.call_rt_import_val(&mut cursor.insts, sum_imp, &[handle, mode], Ty::I64);
            let hi_imp = self.imports.wide_hi();
            let high = self.call_rt_import_val(&mut cursor.insts, hi_imp, &[], Ty::I64);
            let low_128 = self.emit_convert(&mut cursor.insts, ConvertOp::ZExt, low, Ty::I128);
            let high_128 = self.emit_convert(&mut cursor.insts, ConvertOp::ZExt, high, Ty::I128);
            let shift = self.emit_const(&mut cursor.insts, Constant::I128(64));
            let high_shifted =
                self.emit_bit(&mut cursor.insts, BitOp::Shl, Ty::I128, high_128, shift);
            let sum_128 = self.emit_bit(
                &mut cursor.insts,
                BitOp::Or,
                Ty::I128,
                high_shifted,
                low_128,
            );
            self.write_opt_dest(
                destination,
                LoweredValue::Scalar(sum_128, wide_exact_slot_info()),
                cursor,
                completed,
            )
        } else {
            let imp = self.imports.array_sum_u64();
            let sum = self.call_rt_import_val(&mut cursor.insts, imp, &[handle], Ty::I64);
            let u64_info = scalar(Ty::I64, ScalarPolicy::TrappingUnsigned, 64);
            self.write_opt_dest(
                destination,
                LoweredValue::Scalar(sum, u64_info),
                cursor,
                completed,
            )
        }
    }
}

#[cfg(test)]
#[path = "wide_int_ops_test.rs"]
mod tests;
