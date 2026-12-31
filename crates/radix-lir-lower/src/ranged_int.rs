//! Lowering for ranged integer `[lo, hi]` stores and conversions (`Type::RangedInt`).

use super::{
    Block, BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarOverflowTrap, ScalarPolicy,
    emit::rounding_from_params, refuse,
};
use crate::aggregate::LoweredValue;
use crate::closures::{SlotKey, SpecialSlots};
use crate::layout::{ImportTable, ValueRepr, peel_aliases};
use radix_abi::{SYMBOL_FLOAT_STORE_MESSAGE, TRAP_KIND_PROGRAM_LOGIC};
use radix_lir::{
    BitOp, BlockHint, CmpOp, Constant, ConvertOp, ImportId, Inst, IntBinOp, IntOvfOp, Op, Term,
    TrapKind, Ty, ValId,
};
use radix_mir_core::{
    MirBinOp, MirConstant, MirFunction, MirIntrinsic, MirOperand, MirStatementKind, MirTempId,
    MirUnOp, MirValidationContext, MirValueKind,
};
use radix_runtime_contract::trap::text::NUMERUS_OVERFLOW;
use radix_types::{FloatPolicy, IntPolicy, NumericWidth, Primitive, Type, TypeId};
use std::collections::{HashMap, HashSet};

impl ImportTable {
    /// `__faber_rt_v1_float_store_message(arena, value: f64, suffix: ptr, length: i64, narrow: i8) -> ptr`.
    pub(crate) fn float_store_message(&mut self) -> ImportId {
        self.intern(
            SYMBOL_FLOAT_STORE_MESSAGE,
            vec![Ty::F64, Ty::Ptr, Ty::I64, Ty::I8],
            vec![Ty::Ptr],
        )
    }
}

/// Extend `wide_exact_slots` with `Primitive::Int` accumulator slots (e.g. from integer
/// range reductions) whose values flow into a `ModularWord`, `SaturatingWord`, or `RangedInt`
/// conversion so intermediates within `[i64::MIN, u64::MAX]` reach the destination store policy.
pub(crate) fn extend_wide_exact_slots(
    func: &MirFunction,
    mir_ctx: &MirValidationContext<'_>,
    special_slots: &SpecialSlots,
    fused_temps: &HashSet<MirTempId>,
    wide_exact_slots: &mut HashSet<SlotKey>,
) {
    let is_exact_int = |ty_id: TypeId| {
        let resolved = peel_aliases(mir_ctx, ty_id).unwrap_or(ty_id);
        matches!(
            mir_ctx.types.get(resolved),
            Type::Primitive(Primitive::Int | Primitive::Signed)
        )
    };
    let is_policy_int = |ty_id: TypeId| {
        let resolved = peel_aliases(mir_ctx, ty_id).unwrap_or(ty_id);
        matches!(
            mir_ctx.types.get(resolved),
            Type::ModularWord(_) | Type::SaturatingWord(_) | Type::RangedInt { .. }
        )
    };
    let slot_of_op = |op: &MirOperand| match op {
        MirOperand::Temp(id) => Some(SlotKey::Temp(*id)),
        MirOperand::Place(place) if place.projections.is_empty() => {
            Some(SlotKey::from_base(&place.base))
        }
        _ => None,
    };
    let param_locals: HashSet<_> = func.params.iter().map(|p| p.local).collect();
    let mut eligible = HashSet::new();
    for local in &func.locals {
        if !param_locals.contains(&local.id)
            && special_slots.get_local(local.id).is_none()
            && is_exact_int(local.ty.semantic_id())
        {
            eligible.insert(SlotKey::Local(local.id));
        }
    }
    for temp in &func.temps {
        if !fused_temps.contains(&temp.id)
            && special_slots.get_temp(temp.id).is_none()
            && is_exact_int(temp.ty.semantic_id())
        {
            eligible.insert(SlotKey::Temp(temp.id));
        }
    }
    if eligible.is_empty() {
        return;
    }

    // Track backward dataflow from `Convert(_, policy_int)` through wide-propagating values,
    // disqualifying any slot read in comparisons, calls, aggregates, or
    // terminators so promoted `i128` slots never meet non-promoted `i64` operands.
    let mut edges: HashMap<SlotKey, Vec<SlotKey>> = HashMap::new();
    let mut seeded = HashSet::new();
    let mut disqualified = HashSet::new();
    let disqualify_op = |op: &MirOperand, disq: &mut HashSet<SlotKey>| {
        if let Some(slot) = slot_of_op(op) {
            disq.insert(slot);
        } else if let MirOperand::Place(place) = op {
            for proj in &place.projections {
                if let Some(idx) = proj.index_operand()
                    && let Some(slot) = slot_of_op(idx)
                {
                    disq.insert(slot);
                }
            }
        }
    };
    let disqualify_place_indices =
        |place: &radix_mir_core::MirPlace, disq: &mut HashSet<SlotKey>| {
            for proj in &place.projections {
                if let Some(idx) = proj.index_operand()
                    && let Some(slot) = slot_of_op(idx)
                {
                    disq.insert(slot);
                }
            }
        };
    let disqualify_value =
        |value: &radix_mir_core::MirValue, disq: &mut HashSet<SlotKey>| match &value.kind {
            MirValueKind::Operand(op) => disqualify_op(op, disq),
            MirValueKind::Unary { operand, .. } => disqualify_op(operand, disq),
            MirValueKind::Binary { lhs, rhs, .. } => {
                disqualify_op(lhs, disq);
                disqualify_op(rhs, disq);
            }
            MirValueKind::TensorExtent { tensor, .. } => disqualify_op(tensor, disq),
            MirValueKind::Closure(_) => {}
            MirValueKind::Option(opt) => match opt {
                radix_mir_core::MirOptionOp::None => {}
                radix_mir_core::MirOptionOp::Some(op)
                | radix_mir_core::MirOptionOp::IsNil(op)
                | radix_mir_core::MirOptionOp::IsNotNil(op)
                | radix_mir_core::MirOptionOp::Unwrap { value: op, .. } => disqualify_op(op, disq),
                radix_mir_core::MirOptionOp::Coalesce { value, fallback } => {
                    disqualify_op(value, disq);
                    disqualify_op(fallback, disq);
                }
                radix_mir_core::MirOptionOp::Chain { base, .. } => disqualify_op(base, disq),
            },
        };
    for block in &func.blocks {
        for stmt in &block.statements {
            match &stmt.kind {
                MirStatementKind::Assign { place, value } => {
                    if !place.projections.is_empty() {
                        disqualify_place_indices(place, &mut disqualified);
                        disqualify_value(value, &mut disqualified);
                        continue;
                    }
                    let dst = SlotKey::from_base(&place.base);
                    if !eligible.contains(&dst) {
                        disqualify_value(value, &mut disqualified);
                        continue;
                    }
                    let ok = match &value.kind {
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(_))) => true,
                        MirValueKind::Operand(op) => {
                            if let Some(src) = slot_of_op(op) {
                                edges.entry(dst).or_default().push(src);
                                true
                            } else {
                                disqualify_op(op, &mut disqualified);
                                false
                            }
                        }
                        MirValueKind::Binary { op, lhs, rhs }
                            if crate::wide_int_ops::is_wide_propagating_binop(*op) =>
                        {
                            for side in [lhs, rhs] {
                                if let Some(src) = slot_of_op(side) {
                                    edges.entry(dst).or_default().push(src);
                                } else {
                                    disqualify_op(side, &mut disqualified);
                                }
                            }
                            true
                        }
                        MirValueKind::Unary {
                            op: MirUnOp::Neg | MirUnOp::BitNot,
                            operand,
                        } => {
                            if let Some(src) = slot_of_op(operand) {
                                edges.entry(dst).or_default().push(src);
                            } else {
                                disqualify_op(operand, &mut disqualified);
                            }
                            true
                        }
                        _ => {
                            disqualify_value(value, &mut disqualified);
                            false
                        }
                    };
                    if !ok {
                        disqualified.insert(dst);
                    }
                }
                MirStatementKind::RuntimeCall { destination, call } => {
                    if let Some(dest) = destination {
                        if dest.projections.is_empty() {
                            disqualified.insert(SlotKey::from_base(&dest.base));
                        } else {
                            disqualify_place_indices(dest, &mut disqualified);
                        }
                    }
                    if let MirIntrinsic::Convert(conv) = &call.intrinsic
                        && is_policy_int(conv.target_ty.semantic_id())
                    {
                        if let Some(arg) = call.args.first() {
                            if let Some(src) = slot_of_op(arg)
                                && eligible.contains(&src)
                            {
                                seeded.insert(src);
                            } else {
                                disqualify_op(arg, &mut disqualified);
                            }
                        }
                        for extra in call.args.iter().skip(1) {
                            disqualify_op(extra, &mut disqualified);
                        }
                        if let Some(rec) = &conv.recovery {
                            disqualify_op(rec, &mut disqualified);
                        }
                    } else {
                        for arg in &call.args {
                            disqualify_op(arg, &mut disqualified);
                        }
                    }
                }
                MirStatementKind::Call {
                    destination, args, ..
                } => {
                    if let Some(dest) = destination {
                        if dest.projections.is_empty() {
                            disqualified.insert(SlotKey::from_base(&dest.base));
                        } else {
                            disqualify_place_indices(dest, &mut disqualified);
                        }
                    }
                    for arg in args {
                        disqualify_op(arg, &mut disqualified);
                    }
                }
                MirStatementKind::Construct {
                    destination,
                    aggregate,
                } => {
                    if destination.projections.is_empty() {
                        disqualified.insert(SlotKey::from_base(&destination.base));
                    } else {
                        disqualify_place_indices(destination, &mut disqualified);
                    }
                    for op in aggregate.fields.operands() {
                        disqualify_op(op, &mut disqualified);
                    }
                }
            }
        }
        match &block.terminator.kind {
            radix_mir_core::MirTerminatorKind::Return(Some(op))
            | radix_mir_core::MirTerminatorKind::ReturnError(op)
            | radix_mir_core::MirTerminatorKind::Branch { condition: op, .. }
            | radix_mir_core::MirTerminatorKind::Switch { value: op, .. } => {
                disqualify_op(op, &mut disqualified);
            }
            radix_mir_core::MirTerminatorKind::TryCall {
                destination,
                args,
                error_place,
                ..
            } => {
                if let Some(dest) = destination {
                    if dest.projections.is_empty() {
                        disqualified.insert(SlotKey::from_base(&dest.base));
                    } else {
                        disqualify_place_indices(dest, &mut disqualified);
                    }
                }
                if error_place.projections.is_empty() {
                    disqualified.insert(SlotKey::from_base(&error_place.base));
                } else {
                    disqualify_place_indices(error_place, &mut disqualified);
                }
                for arg in args {
                    disqualify_op(arg, &mut disqualified);
                }
            }
            radix_mir_core::MirTerminatorKind::Return(None)
            | radix_mir_core::MirTerminatorKind::Goto(_)
            | radix_mir_core::MirTerminatorKind::Unreachable => {}
        }
    }

    // Only promote slots that participate in an arithmetic cycle/self-update (like a reduction
    // accumulator) or feed from one, so ordinary straight-line `int` slots stay 64-bit.
    let mut reach = HashSet::new();
    let mut stack: Vec<_> = seeded.into_iter().collect();
    while let Some(node) = stack.pop() {
        if disqualified.contains(&node) || !reach.insert(node) {
            continue;
        }
        if let Some(srcs) = edges.get(&node) {
            for &src in srcs {
                if eligible.contains(&src) && !disqualified.contains(&src) {
                    stack.push(src);
                }
            }
        }
    }
    let mut has_self_or_cycle = HashSet::new();
    for &node in &reach {
        let mut seen = HashSet::new();
        let mut work: Vec<_> = edges.get(&node).into_iter().flatten().copied().collect();
        while let Some(cur) = work.pop() {
            if cur == node {
                has_self_or_cycle.insert(node);
                break;
            }
            if seen.insert(cur)
                && let Some(srcs) = edges.get(&cur)
            {
                work.extend(srcs.iter().copied());
            }
        }
    }
    if has_self_or_cycle.is_empty() {
        return;
    }
    // Forward closure: promote cyclic accumulators and anything in `reach` fed by them.
    let mut promote = has_self_or_cycle;
    let mut changed = true;
    while changed {
        changed = false;
        for &node in &reach {
            if !promote.contains(&node)
                && edges
                    .get(&node)
                    .is_some_and(|srcs| srcs.iter().any(|s| promote.contains(s)))
            {
                promote.insert(node);
                changed = true;
            }
        }
    }
    wide_exact_slots.extend(promote);
}

const MIN_I128_F: f64 = -170_141_183_460_469_231_731_687_303_715_884_105_728.0;
const MAX_I128_EXCL_F: f64 = 170_141_183_460_469_231_731_687_303_715_884_105_728.0;

fn i128_rem_euclid_u128(value: i128, uspan: u128) -> u128 {
    if value >= 0 {
        value.cast_unsigned() % uspan
    } else {
        let r = value.unsigned_abs() % uspan;
        if r == 0 { 0 } else { uspan - r }
    }
}

impl FnLowerer<'_> {
    fn emit_i128_bin(
        &mut self,
        insts: &mut Vec<Inst>,
        op: IntBinOp,
        lhs: ValId,
        rhs: ValId,
    ) -> ValId {
        self.emit_tagged(insts, Ty::I128, Op::IntBin { op, lhs, rhs })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_float_to_ranged_int(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        src: ValId,
        src_info: ScalarInfo,
        dst_info: ScalarInfo,
        policy: IntPolicy,
        lo: i128,
        hi: i128,
        resolved_target: TypeId,
        conv: &radix_mir_core::MirConversion,
        overflow_trap: ScalarOverflowTrap<'_>,
    ) -> Result<ValId, LowerError> {
        let names = self.param_names(&conv.params)?;
        let mode = rounding_from_params(&names)
            .map_err(|()| refuse("runtime-call-convert", &self.name))?;
        let f = if src_info.ty == Ty::F32 {
            self.emit_convert(&mut cursor.insts, ConvertOp::FloatPromote, src, Ty::F64)
        } else {
            src
        };
        let min_f = self.emit_const(&mut cursor.insts, Constant::F64(MIN_I128_F));
        let max_f = self.emit_const(&mut cursor.insts, Constant::F64(MAX_I128_EXCL_F));
        let zero_f = self.emit_const(&mut cursor.insts, Constant::F64(0.0));
        let ge_min = self.emit_cmp(&mut cursor.insts, CmpOp::FGe, f, min_f);
        let lt_max = self.emit_cmp(&mut cursor.insts, CmpOp::FLt, f, max_f);
        let in_i128 = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I8, ge_min, lt_max);
        let safe_f = self.emit_select(&mut cursor.insts, Ty::F64, in_i128, f, zero_f);

        if policy == IntPolicy::Wrapping {
            let result_128 = self.lower_float_wrapping_ranged_i128(
                cursor, completed, f, safe_f, in_i128, mode, lo, hi,
            );
            let narrowed = if dst_info.ty == Ty::I128 {
                result_128
            } else {
                self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, result_128, dst_info.ty)
            };
            return Ok(self.canonicalize(&mut cursor.insts, narrowed, dst_info));
        }

        if policy == IntPolicy::Trapping {
            // Guard NaN, ±Inf, and |f| outside [-2^127, 2^127) before `FloatToSInt` so ranged
            // stores report `StoreOverflow` (never a hardware `ConversionFailed` trap).
            let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
            let oob = self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, in_i128, one);
            if let Some(site) = conv.store.as_ref() {
                let suffix = self.store_trap_suffix(site, resolved_target, dst_info, false);
                self.emit_float_store_trap_branch(cursor, completed, oob, src, src_info, &suffix);
            } else {
                let mut trap_insts = Vec::new();
                let status = self.emit_const(&mut trap_insts, Constant::I32(6));
                let import = self.imports.trap_conversion_status();
                self.call_rt_import_void(&mut trap_insts, import, &[status]);
                self.emit_cold_trap_branch(
                    cursor,
                    completed,
                    oob,
                    trap_insts,
                    TrapKind::ConversionFailed,
                );
            }
        }
        let mut v128 = self.emit_convert(
            &mut cursor.insts,
            ConvertOp::FloatToSInt(mode),
            safe_f,
            Ty::I128,
        );
        if policy == IntPolicy::Saturating {
            let below = self.emit_cmp(&mut cursor.insts, CmpOp::FLt, f, min_f);
            let above = self.emit_cmp(&mut cursor.insts, CmpOp::FGe, f, max_f);
            let min_c = self.emit_const(&mut cursor.insts, Constant::I128(i128::MIN));
            let max_c = self.emit_const(&mut cursor.insts, Constant::I128(i128::MAX));
            v128 = self.emit_select(&mut cursor.insts, Ty::I128, below, min_c, v128);
            v128 = self.emit_select(&mut cursor.insts, Ty::I128, above, max_c, v128);
        }
        let i128_info = super::scalar(Ty::I128, ScalarPolicy::TrappingSigned, 128);
        self.finish_ranged_int_store(
            cursor,
            completed,
            v128,
            i128_info,
            dst_info,
            policy,
            lo,
            hi,
            overflow_trap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_float_wrapping_ranged_i128(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        f: ValId,
        safe_f: ValId,
        in_i128: ValId,
        mode: radix_lir::RoundingMode,
        lo: i128,
        hi: i128,
    ) -> ValId {
        if hi < lo {
            return self.emit_convert(
                &mut cursor.insts,
                ConvertOp::FloatToSInt(mode),
                safe_f,
                Ty::I128,
            );
        }
        let uspan_opt = hi.abs_diff(lo).checked_add(1);
        if uspan_opt == Some(1) {
            return self.emit_const(&mut cursor.insts, Constant::I128(lo));
        }

        let fast_bb = self.alloc_block();
        let cold_bb = self.alloc_block();
        let join_bb = self.alloc_block();
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: std::mem::take(&mut cursor.cur_bb_params),
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Branch {
                cond: in_i128,
                then_bb: fast_bb,
                then_args: vec![],
                else_bb: cold_bb,
                else_args: vec![],
            },
        });

        // Fast path: `f ∈ [-2^127, 2^127)` converts losslessly to `Ty::I128`.
        let mut fast_cursor = BlockCursor {
            cur_bb_id: fast_bb,
            cur_bb_params: vec![],
            insts: vec![],
            block_vals: cursor.block_vals.clone(),
        };
        let v128 = self.emit_convert(
            &mut fast_cursor.insts,
            ConvertOp::FloatToSInt(mode),
            safe_f,
            Ty::I128,
        );
        let fast_res = if uspan_opt.is_some() {
            self.wrap_ranged_int_i128(&mut fast_cursor.insts, v128, false, lo, hi)
        } else {
            v128
        };
        completed.push(Block {
            id: fast_cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: fast_cursor.cur_bb_params,
            insts: fast_cursor.insts,
            term: Term::Jump {
                target: join_bb,
                args: vec![fast_res],
            },
        });

        // Cold path: `NaN`, `±Inf`, or finite `|f| >= 2^127` (always an exact integer).
        let mut cold_cursor = BlockCursor {
            cur_bb_id: cold_bb,
            cur_bb_params: vec![],
            insts: vec![],
            block_vals: cursor.block_vals.clone(),
        };
        let bits = self.emit_convert(&mut cold_cursor.insts, ConvertOp::Bitcast, f, Ty::I64);
        let fifty_two = self.emit_const(&mut cold_cursor.insts, Constant::I64(52));
        let exp_raw = self.emit_bit(
            &mut cold_cursor.insts,
            BitOp::LShr,
            Ty::I64,
            bits,
            fifty_two,
        );
        let exp_mask = self.emit_const(&mut cold_cursor.insts, Constant::I64(0x7ff));
        let exp_biased = self.emit_bit(
            &mut cold_cursor.insts,
            BitOp::And,
            Ty::I64,
            exp_raw,
            exp_mask,
        );
        let is_finite = self.emit_cmp(&mut cold_cursor.insts, CmpOp::ULt, exp_biased, exp_mask);

        let finite_bb = self.alloc_block();
        let nonfinite_bb = self.alloc_block();
        completed.push(Block {
            id: cold_cursor.cur_bb_id,
            hint: BlockHint::Cold,
            params: cold_cursor.cur_bb_params,
            insts: cold_cursor.insts,
            term: Term::Branch {
                cond: is_finite,
                then_bb: finite_bb,
                then_args: vec![],
                else_bb: nonfinite_bb,
                else_args: vec![],
            },
        });

        // Finite `|f| >= 2^127`: exact IEEE-754 mantissa * 2^shift mod `uspan` (zero heap/ABI).
        let mut fin_cursor = BlockCursor {
            cur_bb_id: finite_bb,
            cur_bb_params: vec![],
            insts: vec![],
            block_vals: cursor.block_vals.clone(),
        };
        let fin_res = if let Some(uspan) = uspan_opt {
            self.emit_large_finite_float_wrap_ranged(
                &mut fin_cursor,
                completed,
                bits,
                exp_biased,
                lo,
                uspan,
            )
        } else {
            self.emit_large_finite_float_wrap_full_i128(&mut fin_cursor.insts, bits, exp_biased)
        };
        completed.push(Block {
            id: fin_cursor.cur_bb_id,
            hint: BlockHint::Cold,
            params: fin_cursor.cur_bb_params,
            insts: fin_cursor.insts,
            term: Term::Jump {
                target: join_bb,
                args: vec![fin_res],
            },
        });

        // Non-finite: match CLIF's `fcvt_to_sint_sat` convention (NaN -> 0, ±Inf -> ±i128 bound).
        let mut nf_cursor = BlockCursor {
            cur_bb_id: nonfinite_bb,
            cur_bb_params: vec![],
            insts: vec![],
            block_vals: cursor.block_vals.clone(),
        };
        let pos_inf = self.emit_const(&mut nf_cursor.insts, Constant::F64(f64::INFINITY));
        let neg_inf = self.emit_const(&mut nf_cursor.insts, Constant::F64(f64::NEG_INFINITY));
        let is_pos = self.emit_cmp(&mut nf_cursor.insts, CmpOp::FEq, f, pos_inf);
        let is_neg = self.emit_cmp(&mut nf_cursor.insts, CmpOp::FEq, f, neg_inf);
        let zero_c = self.emit_const(&mut nf_cursor.insts, Constant::I128(0));
        let max_c = self.emit_const(&mut nf_cursor.insts, Constant::I128(i128::MAX));
        let min_c = self.emit_const(&mut nf_cursor.insts, Constant::I128(i128::MIN));
        let fb = self.emit_select(&mut nf_cursor.insts, Ty::I128, is_pos, max_c, zero_c);
        let fb = self.emit_select(&mut nf_cursor.insts, Ty::I128, is_neg, min_c, fb);
        let nf_res = if uspan_opt.is_some() {
            self.wrap_ranged_int_i128(&mut nf_cursor.insts, fb, false, lo, hi)
        } else {
            fb
        };
        completed.push(Block {
            id: nf_cursor.cur_bb_id,
            hint: BlockHint::Cold,
            params: nf_cursor.cur_bb_params,
            insts: nf_cursor.insts,
            term: Term::Jump {
                target: join_bb,
                args: vec![nf_res],
            },
        });

        let joined = self.alloc_val();
        cursor.cur_bb_id = join_bb;
        cursor.cur_bb_params = vec![(joined, Ty::I128)];
        cursor.insts = vec![];
        joined
    }

    /// Exact two's-complement `mod 2^128` for finite `f64` with `|f| >= 2^127` (`shift >= 75`)
    /// when wrapping into the full 128-bit range `[i128::MIN, i128::MAX]`.
    fn emit_large_finite_float_wrap_full_i128(
        &mut self,
        insts: &mut Vec<Inst>,
        bits: ValId,
        exp_biased: ValId,
    ) -> ValId {
        let zero_64 = self.emit_const(insts, Constant::I64(0));
        let is_neg = self.emit_cmp(insts, CmpOp::SLt, bits, zero_64);
        let bias = self.emit_const(insts, Constant::I64(1075));
        let shift = self.emit_tagged(
            insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Sub,
                lhs: exp_biased,
                rhs: bias,
            },
        );
        // Guard `shift < 128` because LIR `Shl` on `Ty::I128` masks the count mod 128.
        let one_twenty_eight = self.emit_const(insts, Constant::I64(128));
        let lt_128 = self.emit_cmp(insts, CmpOp::ULt, shift, one_twenty_eight);
        let safe_shift = self.emit_select(insts, Ty::I64, lt_128, shift, zero_64);
        let safe_shift_128 = self.emit_convert(insts, ConvertOp::ZExt, safe_shift, Ty::I128);
        let mant_mask = self.emit_const(insts, Constant::I64(0x000f_ffff_ffff_ffff));
        let implicit = self.emit_const(insts, Constant::I64(0x0010_0000_0000_0000));
        let frac = self.emit_bit(insts, BitOp::And, Ty::I64, bits, mant_mask);
        let mant_64 = self.emit_bit(insts, BitOp::Or, Ty::I64, frac, implicit);
        let mant_128 = self.emit_convert(insts, ConvertOp::ZExt, mant_64, Ty::I128);
        let shifted = self.emit_bit(insts, BitOp::Shl, Ty::I128, mant_128, safe_shift_128);
        let zero_128 = self.emit_const(insts, Constant::I128(0));
        let mag = self.emit_select(insts, Ty::I128, lt_128, shifted, zero_128);
        let neg_mag = self.emit_i128_bin(insts, IntBinOp::Sub, zero_128, mag);
        self.emit_select(insts, Ty::I128, is_neg, neg_mag, mag)
    }

    /// Exact `(±mantissa * 2^shift) mod uspan` for finite `f64` with `|f| >= 2^127`
    /// (`shift ∈ [75, 971]`), shifted into `[lo, lo + uspan - 1]`.
    fn emit_large_finite_float_wrap_ranged(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        bits: ValId,
        exp_biased: ValId,
        lo: i128,
        uspan: u128,
    ) -> ValId {
        let zero_128 = self.emit_const(&mut cursor.insts, Constant::I128(0));
        let span_c = self.emit_const(&mut cursor.insts, Constant::I128(uspan.cast_signed()));
        let lo_c = self.emit_const(&mut cursor.insts, Constant::I128(lo));
        let lo_mod = i128_rem_euclid_u128(lo, uspan);

        // Every finite `|f| >= 2^127` is an exact multiple of 2^75.
        let v_mod = if uspan.is_power_of_two() && uspan <= (1u128 << 75) {
            zero_128
        } else {
            let zero_64 = self.emit_const(&mut cursor.insts, Constant::I64(0));
            let is_neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, bits, zero_64);
            let bias = self.emit_const(&mut cursor.insts, Constant::I64(1075));
            let shift = self.emit_tagged(
                &mut cursor.insts,
                Ty::I64,
                Op::IntBin {
                    op: IntBinOp::Sub,
                    lhs: exp_biased,
                    rhs: bias,
                },
            );
            let mant_mask =
                self.emit_const(&mut cursor.insts, Constant::I64(0x000f_ffff_ffff_ffff));
            let implicit = self.emit_const(&mut cursor.insts, Constant::I64(0x0010_0000_0000_0000));
            let frac = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I64, bits, mant_mask);
            let mant_64 = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I64, frac, implicit);
            let mant_128 = self.emit_convert(&mut cursor.insts, ConvertOp::ZExt, mant_64, Ty::I128);

            let loop_bb = self.alloc_block();
            let done_bb = self.alloc_block();
            let mag = if uspan <= u128::from(u64::MAX) {
                // Binary exponentiation: `res < uspan <= u64::MAX` so `res * base` fits in `u128`.
                let init_res =
                    self.emit_i128_bin(&mut cursor.insts, IntBinOp::URem, mant_128, span_c);
                let two = self.emit_const(&mut cursor.insts, Constant::I128(2));
                let init_base = self.emit_i128_bin(&mut cursor.insts, IntBinOp::URem, two, span_c);
                completed.push(Block {
                    id: cursor.cur_bb_id,
                    hint: BlockHint::Cold,
                    params: std::mem::take(&mut cursor.cur_bb_params),
                    insts: std::mem::take(&mut cursor.insts),
                    term: Term::Jump {
                        target: loop_bb,
                        args: vec![init_res, init_base, shift],
                    },
                });
                let res_p = self.alloc_val();
                let base_p = self.alloc_val();
                let exp_p = self.alloc_val();
                let mut l_insts = Vec::new();
                let one_64 = self.emit_const(&mut l_insts, Constant::I64(1));
                let odd = self.emit_bit(&mut l_insts, BitOp::And, Ty::I64, exp_p, one_64);
                let is_odd = self.emit_cmp(&mut l_insts, CmpOp::Ne, odd, zero_64);
                let res_prod = self.emit_i128_bin(&mut l_insts, IntBinOp::Mul, res_p, base_p);
                let res_mod = self.emit_i128_bin(&mut l_insts, IntBinOp::URem, res_prod, span_c);
                let next_res = self.emit_select(&mut l_insts, Ty::I128, is_odd, res_mod, res_p);
                let base_sq = self.emit_i128_bin(&mut l_insts, IntBinOp::Mul, base_p, base_p);
                let next_base = self.emit_i128_bin(&mut l_insts, IntBinOp::URem, base_sq, span_c);
                let next_exp = self.emit_bit(&mut l_insts, BitOp::LShr, Ty::I64, exp_p, one_64);
                let more = self.emit_cmp(&mut l_insts, CmpOp::Ne, next_exp, zero_64);
                completed.push(Block {
                    id: loop_bb,
                    hint: BlockHint::Cold,
                    params: vec![(res_p, Ty::I128), (base_p, Ty::I128), (exp_p, Ty::I64)],
                    insts: l_insts,
                    term: Term::Branch {
                        cond: more,
                        then_bb: loop_bb,
                        then_args: vec![next_res, next_base, next_exp],
                        else_bb: done_bb,
                        else_args: vec![next_res],
                    },
                });
                let out = self.alloc_val();
                cursor.cur_bb_id = done_bb;
                cursor.cur_bb_params = vec![(out, Ty::I128)];
                out
            } else {
                // Wide `uspan > u64::MAX`: exact doubling loop (`mant_128 < 2^53 < uspan`).
                completed.push(Block {
                    id: cursor.cur_bb_id,
                    hint: BlockHint::Cold,
                    params: std::mem::take(&mut cursor.cur_bb_params),
                    insts: std::mem::take(&mut cursor.insts),
                    term: Term::Jump {
                        target: loop_bb,
                        args: vec![mant_128, shift],
                    },
                });
                let acc_p = self.alloc_val();
                let rem_p = self.alloc_val();
                let mut l_insts = Vec::new();
                let sum = self.alloc_val();
                let carry = self.alloc_val();
                l_insts.push(Inst {
                    results: vec![(sum, Ty::I128), (carry, Ty::I8)],
                    op: Op::IntBinOvf {
                        op: IntOvfOp::UAddOvf,
                        lhs: acc_p,
                        rhs: acc_p,
                    },
                });
                let ge_span = self.emit_cmp(&mut l_insts, CmpOp::UGe, sum, span_c);
                let wrap = self.emit_bit(&mut l_insts, BitOp::Or, Ty::I8, carry, ge_span);
                let sub = self.emit_i128_bin(&mut l_insts, IntBinOp::Sub, sum, span_c);
                let next_acc = self.emit_select(&mut l_insts, Ty::I128, wrap, sub, sum);
                let one_64 = self.emit_const(&mut l_insts, Constant::I64(1));
                let next_rem = self.emit_tagged(
                    &mut l_insts,
                    Ty::I64,
                    Op::IntBin {
                        op: IntBinOp::Sub,
                        lhs: rem_p,
                        rhs: one_64,
                    },
                );
                let more = self.emit_cmp(&mut l_insts, CmpOp::Ne, next_rem, zero_64);
                completed.push(Block {
                    id: loop_bb,
                    hint: BlockHint::Cold,
                    params: vec![(acc_p, Ty::I128), (rem_p, Ty::I64)],
                    insts: l_insts,
                    term: Term::Branch {
                        cond: more,
                        then_bb: loop_bb,
                        then_args: vec![next_acc, next_rem],
                        else_bb: done_bb,
                        else_args: vec![next_acc],
                    },
                });
                let out = self.alloc_val();
                cursor.cur_bb_id = done_bb;
                cursor.cur_bb_params = vec![(out, Ty::I128)];
                out
            };
            let mag_zero = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, mag, zero_128);
            let neg_diff = self.emit_i128_bin(&mut cursor.insts, IntBinOp::Sub, span_c, mag);
            let neg_mod =
                self.emit_select(&mut cursor.insts, Ty::I128, mag_zero, zero_128, neg_diff);
            self.emit_select(&mut cursor.insts, Ty::I128, is_neg, neg_mod, mag)
        };

        let lo_mod_c = self.emit_const(&mut cursor.insts, Constant::I128(lo_mod.cast_signed()));
        let needs_wrap = self.emit_cmp(&mut cursor.insts, CmpOp::ULt, v_mod, lo_mod_c);
        let wrap_adj = self.emit_select(&mut cursor.insts, Ty::I128, needs_wrap, span_c, zero_128);
        let rem_a = self.emit_i128_bin(&mut cursor.insts, IntBinOp::Sub, v_mod, lo_mod_c);
        let rem = self.emit_i128_bin(&mut cursor.insts, IntBinOp::Add, rem_a, wrap_adj);
        self.emit_i128_bin(&mut cursor.insts, IntBinOp::Add, rem, lo_c)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_ranged_int_store(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        src: ValId,
        src_info: ScalarInfo,
        dst_info: ScalarInfo,
        policy: IntPolicy,
        lo: i128,
        hi: i128,
        store_trap: ScalarOverflowTrap<'_>,
    ) -> Result<ValId, LowerError> {
        let v128 = self.widen_scalar(&mut cursor.insts, src, src_info, Ty::I128);
        let src_u128 = src_info.ty == Ty::I128 && src_info.is_unsigned();
        let val_info = super::scalar(
            Ty::I128,
            if src_u128 {
                ScalarPolicy::TrappingUnsigned
            } else {
                ScalarPolicy::TrappingSigned
            },
            128,
        );
        let lo_c = self.emit_const(&mut cursor.insts, Constant::I128(lo));
        let hi_c = self.emit_const(&mut cursor.insts, Constant::I128(hi));
        let result_128 = if policy == IntPolicy::Wrapping {
            self.wrap_ranged_int_i128(&mut cursor.insts, v128, src_u128, lo, hi)
        } else {
            let (below, above) = if src_u128 {
                let b = if lo <= 0 {
                    self.emit_const(&mut cursor.insts, Constant::I8(0))
                } else {
                    self.emit_cmp(&mut cursor.insts, CmpOp::ULt, v128, lo_c)
                };
                let a = if hi < 0 {
                    self.emit_const(&mut cursor.insts, Constant::I8(1))
                } else {
                    self.emit_cmp(&mut cursor.insts, CmpOp::UGt, v128, hi_c)
                };
                (b, a)
            } else {
                (
                    self.emit_cmp(&mut cursor.insts, CmpOp::SLt, v128, lo_c),
                    self.emit_cmp(&mut cursor.insts, CmpOp::SGt, v128, hi_c),
                )
            };
            if policy == IntPolicy::Trapping {
                let oob = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, below, above);
                self.emit_store_trap_branch(cursor, completed, oob, v128, val_info, store_trap);
                v128
            } else {
                let raised = self.emit_select(&mut cursor.insts, Ty::I128, below, lo_c, v128);
                self.emit_select(&mut cursor.insts, Ty::I128, above, hi_c, raised)
            }
        };
        let narrowed = if dst_info.ty == Ty::I128 {
            result_128
        } else {
            self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, result_128, dst_info.ty)
        };
        Ok(self.canonicalize(&mut cursor.insts, narrowed, dst_info))
    }

    pub(super) fn wrap_ranged_int_i128(
        &mut self,
        insts: &mut Vec<Inst>,
        v128: ValId,
        src_u128: bool,
        lo: i128,
        hi: i128,
    ) -> ValId {
        if hi < lo {
            return v128;
        }
        let Some(uspan) = hi.abs_diff(lo).checked_add(1) else {
            // Full 128-bit span `[i128::MIN, i128::MAX]`: every `i128` value is already in range.
            return v128;
        };
        let lo_c = self.emit_const(insts, Constant::I128(lo));
        if uspan == 1 {
            return lo_c;
        }
        let span_c = self.emit_const(insts, Constant::I128(uspan.cast_signed()));
        let zero_c = self.emit_const(insts, Constant::I128(0));
        if let Ok(span) = i128::try_from(uspan)
            && !src_u128
        {
            // Both `val_mod` and `lo_mod` lie in `[0, span - 1]`, so their difference
            // cannot overflow `i128` for any `span ∈ [2, i128::MAX]`.
            let val_mod = self.emit_i128_bin(insts, IntBinOp::SRemFloor, v128, span_c);
            let lo_mod_c = self.emit_const(insts, Constant::I128(lo.rem_euclid(span)));
            let diff = self.emit_i128_bin(insts, IntBinOp::Sub, val_mod, lo_mod_c);
            let neg = self.emit_cmp(insts, CmpOp::SLt, diff, zero_c);
            let adj = self.emit_select(insts, Ty::I128, neg, span_c, zero_c);
            let rem = self.emit_i128_bin(insts, IntBinOp::Add, diff, adj);
            return self.emit_i128_bin(insts, IntBinOp::Add, rem, lo_c);
        }
        // Full-width / wide-span or unsigned-128 input: reduce in order-preserving `u128`.
        let (v_ord, lo_mod) = if src_u128 {
            (v128, i128_rem_euclid_u128(lo, uspan))
        } else {
            let sign_bit = self.emit_const(insts, Constant::I128(i128::MIN));
            let shifted = self.emit_bit(insts, BitOp::Xor, Ty::I128, v128, sign_bit);
            (shifted, (lo ^ i128::MIN).cast_unsigned() % uspan)
        };
        let val_mod = self.emit_i128_bin(insts, IntBinOp::URem, v_ord, span_c);
        let lo_mod_c = self.emit_const(insts, Constant::I128(lo_mod.cast_signed()));
        let needs_wrap = self.emit_cmp(insts, CmpOp::ULt, val_mod, lo_mod_c);
        let wrap_adj = self.emit_select(insts, Ty::I128, needs_wrap, span_c, zero_c);
        let rem_a = self.emit_i128_bin(insts, IntBinOp::Sub, val_mod, lo_mod_c);
        let rem = self.emit_i128_bin(insts, IntBinOp::Add, rem_a, wrap_adj);
        self.emit_i128_bin(insts, IntBinOp::Add, rem, lo_c)
    }

    /// Intercept two special integer binop cases without bloating `lib.rs`:
    /// 1. `wrapping<W, lo..hi>` `Add`/`Sub`/`Mul`: compute in signed/wide `Ty::I128`
    ///    and reduce via [`Self::wrap_ranged_int_i128`] BEFORE truncating to `dst_info.ty`,
    ///    so `0 - 1` on `wrapping<u32, 0‥3>` yields `2` rather than `u32::MAX % 3 == 0`.
    /// 2. Promoted `Primitive::Int` (`dst_info.ty == Ty::I128`) `Add`/`Sub`/`Mul`: enforce
    ///    the exact-integer interval `[i64::MIN, u64::MAX]` with `NUMERUS_OVERFLOW`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_lower_ranged_or_exact_binop(
        &mut self,
        op: MirBinOp,
        lhs_op: &MirOperand,
        rhs_op: &MirOperand,
        value_ty: radix_mir_core::MirType,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Option<(ValId, ScalarInfo)>, LowerError> {
        let base_op = op.without_word_route();
        if !matches!(base_op, MirBinOp::Add | MirBinOp::Sub | MirBinOp::Mul) {
            return Ok(None);
        }
        let resolved_ty =
            peel_aliases(self.mir_ctx, value_ty.semantic_id()).unwrap_or(value_ty.semantic_id());
        if let Type::RangedInt {
            policy: IntPolicy::Wrapping,
            lo,
            hi,
            ..
        } = *self.types.get(resolved_ty)
        {
            if dst_info.bit_width > 64 {
                return Ok(None);
            }
            let (lhs, lhs_info) =
                self.lower_scalar_operand(lhs_op, cursor, completed, Some(dst_info))?;
            let (rhs, rhs_info) =
                self.lower_scalar_operand(rhs_op, cursor, completed, Some(dst_info))?;
            if lhs_info.ty.is_float()
                || rhs_info.ty.is_float()
                || lhs_info.bit_width > 64
                || rhs_info.bit_width > 64
                || (base_op == MirBinOp::Mul
                    && u32::from(lhs_info.bit_width) + u32::from(rhs_info.bit_width) > 126)
            {
                return Ok(None);
            }
            let lhs_128 = self.widen_scalar(&mut cursor.insts, lhs, lhs_info, Ty::I128);
            let rhs_128 = self.widen_scalar(&mut cursor.insts, rhs, rhs_info, Ty::I128);
            let iop = match base_op {
                MirBinOp::Add => IntBinOp::Add,
                MirBinOp::Sub => IntBinOp::Sub,
                _ => IntBinOp::Mul,
            };
            let raw_128 = self.emit_i128_bin(&mut cursor.insts, iop, lhs_128, rhs_128);
            let wrapped_128 = self.wrap_ranged_int_i128(&mut cursor.insts, raw_128, false, lo, hi);
            let narrowed = if dst_info.ty == Ty::I128 {
                wrapped_128
            } else {
                self.emit_convert(
                    &mut cursor.insts,
                    ConvertOp::Trunc,
                    wrapped_128,
                    dst_info.ty,
                )
            };
            let out = self.canonicalize(&mut cursor.insts, narrowed, dst_info);
            return Ok(Some((out, dst_info)));
        }
        if dst_info.ty == Ty::I128
            && dst_info.policy == ScalarPolicy::TrappingSigned
            && matches!(
                self.types.get(resolved_ty),
                Type::Primitive(Primitive::Int | Primitive::Signed)
            )
        {
            let (lhs, lhs_info) =
                self.lower_scalar_operand(lhs_op, cursor, completed, Some(dst_info))?;
            let (rhs, rhs_info) =
                self.lower_scalar_operand(rhs_op, cursor, completed, Some(dst_info))?;
            if lhs_info.ty.is_float() || rhs_info.ty.is_float() {
                return Ok(None);
            }
            let lhs_128 = self.widen_scalar(&mut cursor.insts, lhs, lhs_info, Ty::I128);
            let rhs_128 = self.widen_scalar(&mut cursor.insts, rhs, rhs_info, Ty::I128);
            let ovf_op = match base_op {
                MirBinOp::Add => IntOvfOp::SAddOvf,
                MirBinOp::Sub => IntOvfOp::SSubOvf,
                _ => IntOvfOp::SMulOvf,
            };
            let res = self.alloc_val();
            let ovf = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(res, Ty::I128), (ovf, Ty::I8)],
                op: Op::IntBinOvf {
                    op: ovf_op,
                    lhs: lhs_128,
                    rhs: rhs_128,
                },
            });
            let i64_min = self.emit_const(&mut cursor.insts, Constant::I128(i128::from(i64::MIN)));
            let u64_max = self.emit_const(&mut cursor.insts, Constant::I128(i128::from(u64::MAX)));
            let below = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, res, i64_min);
            let above = self.emit_cmp(&mut cursor.insts, CmpOp::SGt, res, u64_max);
            let oob = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, below, above);
            let trap_cond = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, ovf, oob);
            self.emit_message_trap_branch(
                cursor,
                completed,
                trap_cond,
                NUMERUS_OVERFLOW,
                TRAP_KIND_PROGRAM_LOGIC,
                TrapKind::StoreOverflow,
            );
            return Ok(Some((res, dst_info)));
        }
        Ok(None)
    }

    /// Handle `float -> RangedFloat | PolicyFloat` conversions carrying `⊥` recovery
    /// (`conv.recovery` / `conv.recovery_block`) OR an error channel (`⇥ string` for
    /// ranged trapping float, matching `radix-mir-clif`'s `FLOAT_STORE_MESSAGE` format).
    pub(super) fn try_lower_ranged_or_policy_float_convert(
        &mut self,
        destination: &Option<radix_mir_core::MirPlace>,
        conv: &radix_mir_core::MirConversion,
        args: &[radix_mir_core::MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let has_recovery = conv.recovery.is_some() || conv.recovery_block.is_some();
        let has_error_channel = conv.store.is_none() && self.is_conversion_error_channel();
        if !has_recovery && !has_error_channel {
            return Ok(false);
        }
        let target_ty = peel_aliases(self.mir_ctx, conv.target_ty.semantic_id())
            .unwrap_or(conv.target_ty.semantic_id());
        if has_recovery
            && let Type::RangedInt {
                policy: IntPolicy::Trapping,
                lo,
                hi,
                ..
            } = *self.types.get(target_ty)
            && self.try_lower_trapping_ranged_int_recovery(
                destination,
                conv,
                args,
                lo,
                hi,
                target_ty,
                cursor,
                completed,
            )?
        {
            return Ok(true);
        }
        if has_recovery
            && self.try_lower_signed_to_u128_recovery(
                destination,
                conv,
                args,
                target_ty,
                cursor,
                completed,
            )?
        {
            return Ok(true);
        }
        let ranged_parts = self.types.ranged_float_parts(target_ty);
        let is_policy_or_ranged =
            ranged_parts.is_some() || matches!(self.types.get(target_ty), Type::PolicyFloat(..));
        if !is_policy_or_ranged {
            return Ok(false);
        }
        if !has_recovery && ranged_parts.is_none() {
            return Ok(false);
        }
        let source_ty = peel_aliases(self.mir_ctx, conv.source_ty.semantic_id())
            .unwrap_or(conv.source_ty.semantic_id());
        let Some(src_info) = super::classify_type(
            self.types,
            radix_mir_core::MirType::semantic(source_ty),
            &self.name,
        )
        .ok()
        .flatten() else {
            return Ok(false);
        };
        let Some(dst_info) = super::classify_type(
            self.types,
            radix_mir_core::MirType::semantic(target_ty),
            &self.name,
        )
        .ok()
        .flatten() else {
            return Ok(false);
        };
        if !src_info.ty.is_float() || !dst_info.ty.is_float() {
            return Ok(false);
        }
        let Some(arg) = args.first() else {
            return Err(refuse("runtime-call-convert", &self.name));
        };
        let (src, _) = self.lower_scalar_operand(arg, cursor, completed, Some(src_info))?;
        let val = self.emit_scalar_convert(&mut cursor.insts, src, src_info, dst_info, conv)?;
        let val_f64 = if dst_info.ty == Ty::F32 {
            self.emit_convert(&mut cursor.insts, ConvertOp::FloatPromote, val, Ty::F64)
        } else {
            val
        };
        let Some(failed) =
            self.float_policy_or_range_failure(&mut cursor.insts, val_f64, target_ty)
        else {
            return Ok(false);
        };
        if !has_recovery {
            let Some((policy, width, lo, hi, hi_inclusive)) = ranged_parts else {
                return Ok(false);
            };
            if policy != FloatPolicy::Trapping {
                return Ok(false);
            }
            let display = radix_types::ranged_float_display(policy, width, lo, hi, hi_inclusive);
            let suffix = format!(" does not fit in `{display}`");
            let fail_bb = self.alloc_block();
            let cont_bb = self.alloc_block();
            let saved_vals = cursor.block_vals.clone();
            let cur = std::mem::replace(
                cursor,
                BlockCursor {
                    cur_bb_id: fail_bb,
                    cur_bb_params: vec![],
                    insts: Vec::new(),
                    block_vals: Default::default(),
                },
            );
            completed.push(Block {
                id: cur.cur_bb_id,
                hint: BlockHint::Normal,
                params: cur.cur_bb_params,
                insts: cur.insts,
                term: Term::Branch {
                    cond: failed,
                    then_bb: fail_bb,
                    then_args: vec![],
                    else_bb: cont_bb,
                    else_args: vec![],
                },
            });
            let suffix_id = self.data.intern_raw_utf8(&suffix);
            let suffix_ptr = self.emit_data_addr(&mut cursor.insts, suffix_id);
            let suffix_len = self.emit_const(
                &mut cursor.insts,
                Constant::I64(i64::try_from(suffix.len()).unwrap_or(0)),
            );
            let narrow = self.emit_const(
                &mut cursor.insts,
                Constant::I8(i8::from(width == NumericWidth::F32)),
            );
            let msg_imp = self.imports.float_store_message();
            let msg_ptr = self.call_rt_import_val(
                &mut cursor.insts,
                msg_imp,
                &[val_f64, suffix_ptr, suffix_len, narrow],
                Ty::Ptr,
            );
            let fail_term = self.emit_conversion_failure_term(
                crate::conversion_errors::ConversionFailureSource::Fault {
                    variant: "OutOfRange",
                    from: "fractus",
                    to: "fractus",
                    err_msg: Some(msg_ptr),
                },
                cursor,
                completed,
            )?;
            let fail_done = std::mem::replace(
                cursor,
                BlockCursor {
                    cur_bb_id: cont_bb,
                    cur_bb_params: vec![],
                    insts: Vec::new(),
                    block_vals: saved_vals,
                },
            );
            completed.push(Block {
                id: fail_done.cur_bb_id,
                hint: BlockHint::Cold,
                params: fail_done.cur_bb_params,
                insts: fail_done.insts,
                term: fail_term,
            });
            self.write_opt_dest(
                destination,
                LoweredValue::Scalar(val, dst_info),
                cursor,
                completed,
            )?;
            return Ok(true);
        }
        let dst_repr = ValueRepr::Scalar(dst_info);
        self.emit_branch_with_recovery(
            failed,
            destination,
            conv,
            &dst_repr,
            cursor,
            completed,
            |this, cur, _| {
                let clamped_f64 = this.emit_float_policy_clamp(&mut cur.insts, val_f64, target_ty);
                let out = if dst_info.ty == Ty::F32 {
                    this.emit_convert(&mut cur.insts, ConvertOp::FloatDemote, clamped_f64, Ty::F32)
                } else {
                    clamped_f64
                };
                Ok((LoweredValue::Scalar(out, dst_info), None))
            },
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_lower_trapping_ranged_int_recovery(
        &mut self,
        destination: &Option<radix_mir_core::MirPlace>,
        conv: &radix_mir_core::MirConversion,
        args: &[radix_mir_core::MirOperand],
        lo: i128,
        hi: i128,
        target_ty: TypeId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let source_ty = peel_aliases(self.mir_ctx, conv.source_ty.semantic_id())
            .unwrap_or(conv.source_ty.semantic_id());
        let Some(src_info) = super::classify_type(
            self.types,
            radix_mir_core::MirType::semantic(source_ty),
            &self.name,
        )
        .ok()
        .flatten() else {
            return Ok(false);
        };
        let Some(dst_info) = super::classify_type(
            self.types,
            radix_mir_core::MirType::semantic(target_ty),
            &self.name,
        )
        .ok()
        .flatten() else {
            return Ok(false);
        };
        if src_info.ty.is_float() || dst_info.ty.is_float() {
            return Ok(false);
        }
        let Some(arg) = args.first() else {
            return Ok(false);
        };
        let (src, actual_info) =
            self.lower_scalar_operand(arg, cursor, completed, Some(src_info))?;
        let (lo_ok, hi_ok) = if actual_info.ty == Ty::I128 && actual_info.is_unsigned() {
            let lo_ok = if lo < 0 {
                self.emit_const(&mut cursor.insts, Constant::I8(1))
            } else {
                let lo_c = self.emit_const(&mut cursor.insts, Constant::I128(lo));
                self.emit_cmp(&mut cursor.insts, CmpOp::UGe, src, lo_c)
            };
            let hi_ok = if hi < 0 {
                self.emit_const(&mut cursor.insts, Constant::I8(0))
            } else {
                let hi_c = self.emit_const(&mut cursor.insts, Constant::I128(hi));
                self.emit_cmp(&mut cursor.insts, CmpOp::ULe, src, hi_c)
            };
            (lo_ok, hi_ok)
        } else {
            let wval = self.widen_scalar(&mut cursor.insts, src, actual_info, Ty::I128);
            let lo_c = self.emit_const(&mut cursor.insts, Constant::I128(lo));
            let hi_c = self.emit_const(&mut cursor.insts, Constant::I128(hi));
            let lo_ok = self.emit_cmp(&mut cursor.insts, CmpOp::SGe, wval, lo_c);
            let hi_ok = self.emit_cmp(&mut cursor.insts, CmpOp::SLe, wval, hi_c);
            (lo_ok, hi_ok)
        };
        let in_range = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I8, lo_ok, hi_ok);
        let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
        let oob = self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, in_range, one);
        let dst_repr = ValueRepr::Scalar(dst_info);
        self.emit_branch_with_recovery(
            oob,
            destination,
            conv,
            &dst_repr,
            cursor,
            completed,
            |this, cur, _| {
                let narrowed = if actual_info.ty == dst_info.ty {
                    src
                } else {
                    let from_bits = actual_info.ty.int_bits().unwrap_or(64);
                    let to_bits = dst_info.ty.int_bits().unwrap_or(64);
                    let op = if from_bits > to_bits {
                        ConvertOp::Trunc
                    } else if actual_info.is_signed_int() {
                        ConvertOp::SExt
                    } else {
                        ConvertOp::ZExt
                    };
                    this.emit_convert(&mut cur.insts, op, src, dst_info.ty)
                };
                let out = this.canonicalize(&mut cur.insts, narrowed, dst_info);
                Ok((LoweredValue::Scalar(out, dst_info), None))
            },
        )?;
        Ok(true)
    }

    /// Handle trapping `signed int -> u128` conversions carrying `⊥` recovery,
    /// since `ScalarInfo::int_range()` returns `None` for `u128` and the fallback
    /// scalar recovery path in `collections.rs` skips emitting the negative check.
    #[allow(clippy::too_many_arguments)]
    fn try_lower_signed_to_u128_recovery(
        &mut self,
        destination: &Option<radix_mir_core::MirPlace>,
        conv: &radix_mir_core::MirConversion,
        args: &[radix_mir_core::MirOperand],
        target_ty: TypeId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let Some(dst_info) = super::classify_type(
            self.types,
            radix_mir_core::MirType::semantic(target_ty),
            &self.name,
        )
        .ok()
        .flatten() else {
            return Ok(false);
        };
        if dst_info.ty != Ty::I128
            || !dst_info.is_unsigned()
            || dst_info.policy != ScalarPolicy::TrappingUnsigned
        {
            return Ok(false);
        }
        let source_ty = peel_aliases(self.mir_ctx, conv.source_ty.semantic_id())
            .unwrap_or(conv.source_ty.semantic_id());
        let Some(src_info) = super::classify_type(
            self.types,
            radix_mir_core::MirType::semantic(source_ty),
            &self.name,
        )
        .ok()
        .flatten() else {
            return Ok(false);
        };
        if !src_info.ty.is_int() || !src_info.is_signed_int() {
            return Ok(false);
        }
        let Some(arg) = args.first() else {
            return Ok(false);
        };
        let (src, actual_info) =
            self.lower_scalar_operand(arg, cursor, completed, Some(src_info))?;
        let zero = self.emit_const(&mut cursor.insts, crate::zero_constant(actual_info.ty));
        let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, src, zero);
        let dst_repr = ValueRepr::Scalar(dst_info);
        self.emit_branch_with_recovery(
            neg,
            destination,
            conv,
            &dst_repr,
            cursor,
            completed,
            |this, cur, _| {
                let wide = this.widen_scalar(&mut cur.insts, src, actual_info, Ty::I128);
                Ok((LoweredValue::Scalar(wide, dst_info), None))
            },
        )?;
        Ok(true)
    }
}

#[cfg(test)]
#[path = "ranged_int_test.rs"]
mod ranged_int_test;
