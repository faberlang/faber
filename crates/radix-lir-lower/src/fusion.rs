//! Single-use widened exact-arithmetic fusion into native 64-bit overflow ops.
//!
//! Faber's exact-arithmetic typechecker widens 64-bit `Add`/`Sub`/`Mul`/`Neg` results
//! into `SignedBits(65..=128)` / `UnsignedBits(65..=128)` temporaries and immediately
//! narrows them back at the store/argument/return `Convert` site. When such a temporary
//! has exactly one definition and one adjacent `Convert` use, and both operands fit the
//! target 64-bit signedness, fusing the pair into native 64-bit `IntBinOvf` +
//! `TrapKind::StoreOverflow` is mathematically exact and avoids `Ty::I128` completely.

use crate::aggregate::LoweredValue;
use crate::layout::{AggregateLayoutKind, PhysicalLayout, ValueRepr, classify_repr, peel_aliases};
use crate::{
    BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarOverflowTrap, ScalarPolicy,
    StoreTrapInfo, classify_scalar_type, scalar, widest_int_op_info, zero_constant,
};
use radix_lir::{BitOp, Block, ConvertOp, Inst, IntBinOp, IntOvfOp, IntSatOp, Op, Ty, ValId};
use radix_mir_core::visit::{MirVisitor, walk_function, walk_operand, walk_place};
use radix_mir_core::{
    MirBinOp, MirBlockId, MirCollectionOp, MirConstant, MirConversionFlavor, MirFunction,
    MirIntrinsic, MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirProjection, MirStatement,
    MirStatementKind, MirTempId, MirType, MirUnOp, MirValidationContext, MirValueId, MirValueKind,
};
use radix_types::{NumericWidth, Primitive, Type, TypeTable};
use std::collections::{HashMap, HashSet};

/// Plan of fused `(Assign, Convert)` statement pairs inside one MIR function.
#[derive(Debug, Default)]
pub(crate) struct FusionPlan {
    /// Temporaries completely eliminated by fusion (skip stack-slot allocation).
    pub(crate) fused_temps: HashSet<MirTempId>,
    /// `(block_id, assign_stmt_index)` -> fused operation metadata (consumes `stmt[i]` and `stmt[i+1]`).
    pub(crate) pairs: HashMap<(MirBlockId, usize), FusedPair>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum FusedKind {
    WideOp,
    ListSum { elem_is_unsigned_u64: bool },
}

#[derive(Debug, Clone)]
pub(crate) struct FusedPair {
    pub(crate) dst_info: ScalarInfo,
    pub(crate) kind: FusedKind,
}

#[derive(Default)]
struct TempUseCounter {
    counts: HashMap<MirTempId, usize>,
}

impl MirVisitor for TempUseCounter {
    fn visit_place(&mut self, place: &MirPlace) {
        if let MirPlaceBase::Temp(id) = place.base {
            *self.counts.entry(id).or_insert(0) += 1;
        }
        walk_place(self, place);
    }

    fn visit_operand(&mut self, operand: &MirOperand) {
        if let MirOperand::Temp(id) = operand {
            *self.counts.entry(*id).or_insert(0) += 1;
        }
        walk_operand(self, operand);
    }
}

/// Analyze `func` to identify single-use widened exact arithmetic temporaries that can
/// fuse directly with an adjacent narrowing `Convert` into native 64-bit `IntBinOvf`.
pub(crate) fn analyze_fusions(
    func: &MirFunction,
    mir_ctx: &MirValidationContext<'_>,
    referenced_per_block: &HashMap<MirBlockId, HashSet<MirValueId>>,
) -> FusionPlan {
    let mut counter = TempUseCounter::default();
    walk_function(&mut counter, func);

    let local_types: HashMap<MirLocalId, MirType> =
        func.locals.iter().map(|l| (l.id, l.ty)).collect();
    let temp_types: HashMap<MirTempId, MirType> = func.temps.iter().map(|t| (t.id, t.ty)).collect();

    let mut plan = FusionPlan::default();

    for block in &func.blocks {
        let referenced = referenced_per_block.get(&block.id);
        let mut idx = 0;
        while idx + 1 < block.statements.len() {
            if let Some((temp_id, pair)) = try_match_pair(
                &block.statements[idx],
                &block.statements[idx + 1],
                &counter.counts,
                referenced,
                &local_types,
                &temp_types,
                mir_ctx,
            ) {
                plan.fused_temps.insert(temp_id);
                plan.pairs.insert((block.id, idx), pair);
                idx += 2;
            } else {
                idx += 1;
            }
        }
    }

    plan
}

fn is_wide_exact_int(types: &TypeTable, ty: MirType) -> bool {
    matches!(
        types.get(ty.semantic_id()),
        Type::SizedNumeric(
            Primitive::Int,
            NumericWidth::SignedBits(w) | NumericWidth::UnsignedBits(w)
        ) if *w > 64 && *w <= 128
    )
}

fn operand_is_temp(op: &MirOperand, expected: MirTempId) -> bool {
    match op {
        MirOperand::Temp(id) => *id == expected,
        MirOperand::Place(place) => {
            place.base == MirPlaceBase::Temp(expected) && place.projections.is_empty()
        }
        _ => false,
    }
}

fn resolve_place_scalar_info(
    place: &MirPlace,
    local_types: &HashMap<MirLocalId, MirType>,
    temp_types: &HashMap<MirTempId, MirType>,
    mir_ctx: &MirValidationContext<'_>,
) -> Option<ScalarInfo> {
    let base_ty = match place.base {
        MirPlaceBase::Local(id) => *local_types.get(&id)?,
        MirPlaceBase::Temp(id) => *temp_types.get(&id)?,
    };
    let mut repr = classify_repr(mir_ctx, base_ty, "fusion").ok()?;
    let mut sem_ty = Some(base_ty.semantic_id());
    for proj in &place.projections {
        if let ValueRepr::Handle(
            kind @ (crate::layout::HandleKind::BoxedStruct(_)
            | crate::layout::HandleKind::BoxedEnum(_)),
        ) = repr
        {
            let layout = crate::deep_copy::unbox_nominal_for_ty(
                mir_ctx,
                kind,
                sem_ty,
                "fusion",
                &std::collections::HashSet::new(),
            )
            .ok()?;
            repr = ValueRepr::Physical(layout);
        }
        sem_ty = sem_ty
            .and_then(|t| crate::layout::peel_aliases(mir_ctx, t))
            .and_then(|p| match (proj, mir_ctx.types.as_table().get(p)) {
                (MirProjection::Field(sym), radix_types::Type::Record(fields)) => {
                    fields.get(sym).copied()
                }
                (
                    MirProjection::Field(sym),
                    radix_types::Type::Struct(_)
                    | radix_types::Type::Enum(_)
                    | radix_types::Type::Applied(_, _),
                ) => crate::layout::resolve_nominal_field_ty(mir_ctx, p, *sym, "fusion")
                    .ok()
                    .flatten(),
                (
                    MirProjection::Index(_) | MirProjection::ProvenIndex(_),
                    radix_types::Type::Array(e)
                    | radix_types::Type::BoundedArray { element: e, .. }
                    | radix_types::Type::RangedArray { element: e, .. },
                ) => Some(*e),
                _ => None,
            });
        repr = match (proj, repr) {
            (
                MirProjection::Field(sym),
                ValueRepr::Physical(PhysicalLayout {
                    kind:
                        AggregateLayoutKind::Record(fields) | AggregateLayoutKind::Struct { fields, .. },
                    ..
                }),
            ) => fields.into_iter().find(|f| f.name == *sym)?.repr,
            (
                MirProjection::Field(sym),
                ValueRepr::Physical(PhysicalLayout {
                    kind: AggregateLayoutKind::Enum { variants, .. },
                    ..
                }),
            ) => variants
                .first()?
                .fields
                .iter()
                .find(|f| f.name == *sym)?
                .repr
                .clone(),
            (
                MirProjection::VariantField { variant, field },
                ValueRepr::Physical(PhysicalLayout {
                    kind: AggregateLayoutKind::Enum { variants, .. },
                    ..
                }),
            ) => {
                variants
                    .into_iter()
                    .find(|v| v.def == *variant)?
                    .fields
                    .into_iter()
                    .find(|f| f.name == *field)?
                    .repr
            }
            (
                MirProjection::Index(MirOperand::Constant(MirConstant::Int(i)))
                | MirProjection::ProvenIndex(MirOperand::Constant(MirConstant::Int(i))),
                ValueRepr::Physical(PhysicalLayout {
                    kind: AggregateLayoutKind::Tuple(members),
                    ..
                }),
            ) => {
                usize::try_from(*i)
                    .ok()
                    .and_then(|idx| members.into_iter().nth(idx))?
                    .repr
            }
            (
                MirProjection::Index(_) | MirProjection::ProvenIndex(_),
                ValueRepr::Physical(PhysicalLayout {
                    kind: AggregateLayoutKind::BoundedArray { elem, .. },
                    ..
                }),
            ) => *elem,
            (
                MirProjection::Index(_) | MirProjection::ProvenIndex(_),
                ValueRepr::RuntimeArray(a),
            ) => *a.elem,
            _ => return None,
        };
    }
    match repr {
        ValueRepr::Scalar(info) => Some(info),
        _ => None,
    }
}

fn operand_fits_i64_signed(
    op: &MirOperand,
    local_types: &HashMap<MirLocalId, MirType>,
    temp_types: &HashMap<MirTempId, MirType>,
    mir_ctx: &MirValidationContext<'_>,
) -> bool {
    match op {
        MirOperand::Constant(MirConstant::Int(_)) => true,
        MirOperand::Constant(MirConstant::UInt(n)) => *n <= i64::MAX.cast_unsigned(),
        MirOperand::Temp(id) => temp_types
            .get(id)
            .and_then(|ty| classify_repr(mir_ctx, *ty, "fusion").ok())
            .and_then(|r| match r {
                ValueRepr::Scalar(info) => Some(info),
                _ => None,
            })
            .is_some_and(scalar_fits_signed_64),
        MirOperand::Place(place) => {
            resolve_place_scalar_info(place, local_types, temp_types, mir_ctx)
                .is_some_and(scalar_fits_signed_64)
        }
        _ => false,
    }
}

fn operand_fits_u64_unsigned(
    op: &MirOperand,
    local_types: &HashMap<MirLocalId, MirType>,
    temp_types: &HashMap<MirTempId, MirType>,
    mir_ctx: &MirValidationContext<'_>,
) -> bool {
    match op {
        MirOperand::Constant(MirConstant::UInt(_)) => true,
        MirOperand::Constant(MirConstant::Int(n)) => *n >= 0,
        MirOperand::Temp(id) => temp_types
            .get(id)
            .and_then(|ty| classify_repr(mir_ctx, *ty, "fusion").ok())
            .and_then(|r| match r {
                ValueRepr::Scalar(info) => Some(info),
                _ => None,
            })
            .is_some_and(scalar_fits_unsigned_64),
        MirOperand::Place(place) => {
            resolve_place_scalar_info(place, local_types, temp_types, mir_ctx)
                .is_some_and(scalar_fits_unsigned_64)
        }
        _ => false,
    }
}

const fn scalar_fits_signed_64(info: ScalarInfo) -> bool {
    (info.is_signed_int() && info.bit_width <= 64) || (info.is_unsigned() && info.bit_width <= 63)
}

const fn scalar_fits_unsigned_64(info: ScalarInfo) -> bool {
    info.is_unsigned() && info.bit_width <= 64
}

fn operand_type_id(
    op: &MirOperand,
    local_types: &HashMap<MirLocalId, MirType>,
    temp_types: &HashMap<MirTempId, MirType>,
) -> Option<MirType> {
    match op {
        MirOperand::Temp(id) => temp_types.get(id).copied(),
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Local(id) => local_types.get(&id).copied(),
            MirPlaceBase::Temp(id) => temp_types.get(&id).copied(),
        },
        _ => None,
    }
}

fn try_match_list_sum_pair(
    first: &MirStatement,
    conv: &radix_mir_core::MirConversion,
    arg: &MirOperand,
    temp_counts: &HashMap<MirTempId, usize>,
    local_types: &HashMap<MirLocalId, MirType>,
    temp_types: &HashMap<MirTempId, MirType>,
    mir_ctx: &MirValidationContext<'_>,
) -> Option<(MirTempId, FusedPair)> {
    if conv.store.is_none() {
        return None;
    }
    let MirStatementKind::RuntimeCall {
        destination: Some(place),
        call,
    } = &first.kind
    else {
        return None;
    };
    let MirIntrinsic::Collection(MirCollectionOp::Sum) = &call.intrinsic else {
        return None;
    };
    let MirPlaceBase::Temp(temp_id) = place.base else {
        return None;
    };
    if !place.projections.is_empty() || temp_counts.get(&temp_id).copied() != Some(2) {
        return None;
    }
    if !operand_is_temp(arg, temp_id) {
        return None;
    }
    let [list_arg] = call.args.as_slice() else {
        return None;
    };
    let list_ty = operand_type_id(list_arg, local_types, temp_types)?;
    let ValueRepr::RuntimeArray(arr) = classify_repr(mir_ctx, list_ty, "fusion").ok()? else {
        return None;
    };
    let ValueRepr::Scalar(elem_info) = arr.elem.as_ref() else {
        return None;
    };
    if elem_info.ty.is_float() || elem_info.ty.int_bits().is_none_or(|b| b > 64) {
        return None;
    }
    let types = mir_ctx.types.as_table();
    let dst_info = classify_scalar_type(types, conv.target_ty.semantic_id(), "fusion").ok()?;
    if !matches!(
        dst_info.policy,
        ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned
    ) || dst_info.ty.int_bits().is_none()
    {
        return None;
    }
    let elem_is_unsigned_u64 = elem_info.is_unsigned() && elem_info.bit_width == 64;
    Some((
        temp_id,
        FusedPair {
            dst_info,
            kind: FusedKind::ListSum {
                elem_is_unsigned_u64,
            },
        },
    ))
}

fn try_match_pair(
    first: &MirStatement,
    second: &MirStatement,
    temp_counts: &HashMap<MirTempId, usize>,
    referenced: Option<&HashSet<MirValueId>>,
    local_types: &HashMap<MirLocalId, MirType>,
    temp_types: &HashMap<MirTempId, MirType>,
    mir_ctx: &MirValidationContext<'_>,
) -> Option<(MirTempId, FusedPair)> {
    let MirStatementKind::RuntimeCall { call, .. } = &second.kind else {
        return None;
    };
    let MirIntrinsic::Convert(conv) = &call.intrinsic else {
        return None;
    };
    if conv.recovery.is_some()
        || conv.recovery_block.is_some()
        || !conv.struct_defaults.is_empty()
        || matches!(conv.flavor, MirConversionFlavor::Shaped)
    {
        return None;
    }
    let [arg] = call.args.as_slice() else {
        return None;
    };

    let types = mir_ctx.types.as_table();
    let target_resolved =
        peel_aliases(mir_ctx, conv.target_ty.semantic_id()).unwrap_or(conv.target_ty.semantic_id());
    if matches!(types.get(target_resolved), Type::RangedInt { .. }) {
        return None;
    }

    if let Some(pair) = try_match_list_sum_pair(
        first,
        conv,
        arg,
        temp_counts,
        local_types,
        temp_types,
        mir_ctx,
    ) {
        return Some(pair);
    }

    let MirStatementKind::Assign { place, value } = &first.kind else {
        return None;
    };
    let MirPlaceBase::Temp(temp_id) = place.base else {
        return None;
    };
    if !place.projections.is_empty() {
        return None;
    }
    if temp_counts.get(&temp_id).copied() != Some(2) {
        return None;
    }
    if referenced.is_some_and(|set| set.contains(&value.id)) {
        return None;
    }
    if !operand_is_temp(arg, temp_id) {
        return None;
    }

    let dst_info = classify_scalar_type(types, conv.target_ty.semantic_id(), "fusion").ok()?;
    if dst_info.ty.int_bits().is_none_or(|b| b > 64) {
        return None;
    }
    if conv.store.is_none()
        && matches!(
            dst_info.policy,
            ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned
        )
    {
        return None;
    }

    let is_wide = is_wide_exact_int(types, value.ty);
    let is_same_width_trapping = conv.store.is_some()
        && value.ty.semantic_id() == conv.source_ty.semantic_id()
        && matches!(
            dst_info.policy,
            ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned
        )
        && classify_scalar_type(types, value.ty.semantic_id(), "fusion")
            .ok()
            .is_some_and(|src| {
                src.ty.int_bits().is_some_and(|b| b <= 64)
                    && matches!(
                        src.policy,
                        ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned
                    )
            });
    if !is_wide && !is_same_width_trapping {
        return None;
    }

    let policy_supported = match &value.kind {
        MirValueKind::Binary {
            op: MirBinOp::Add | MirBinOp::Sub,
            ..
        } => matches!(
            dst_info.policy,
            ScalarPolicy::TrappingSigned
                | ScalarPolicy::TrappingUnsigned
                | ScalarPolicy::WrappingSigned
                | ScalarPolicy::WrappingUnsigned
                | ScalarPolicy::SaturatingSigned
                | ScalarPolicy::SaturatingUnsigned
        ),
        MirValueKind::Binary {
            op: MirBinOp::Mul, ..
        }
        | MirValueKind::Unary {
            op: MirUnOp::Neg, ..
        } => matches!(
            dst_info.policy,
            ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned
        ),
        _ => false,
    };
    if !policy_supported {
        return None;
    }

    let check_op = |op: &MirOperand| -> bool {
        if dst_info.is_signed_int() {
            operand_fits_i64_signed(op, local_types, temp_types, mir_ctx)
        } else {
            operand_fits_u64_unsigned(op, local_types, temp_types, mir_ctx)
        }
    };

    let operands_ok = match &value.kind {
        MirValueKind::Binary { lhs, rhs, .. } => check_op(lhs) && check_op(rhs),
        MirValueKind::Unary { operand, .. } => check_op(operand),
        _ => false,
    };
    if !operands_ok {
        return None;
    }

    Some((
        temp_id,
        FusedPair {
            dst_info,
            kind: FusedKind::WideOp,
        },
    ))
}

impl FnLowerer<'_> {
    /// Emit a fused 64-bit `Add`/`Sub`/`Mul`/`Neg` (or checked wide `Sum`) directly into
    /// `convert_stmt`'s destination while preserving `conv.store` cold-path diagnostics.
    pub(crate) fn lower_fused_wide_op(
        &mut self,
        first_stmt: &MirStatement,
        convert_stmt: &MirStatement,
        pair: &FusedPair,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let MirStatementKind::RuntimeCall {
            destination,
            call: conv_call,
        } = &convert_stmt.kind
        else {
            return Err(crate::refuse("fused-wide-op", &self.name));
        };
        let MirIntrinsic::Convert(conv) = &conv_call.intrinsic else {
            return Err(crate::refuse("fused-wide-op", &self.name));
        };

        let dst_info = pair.dst_info;
        let target_ty = conv.target_ty.semantic_id();
        let store_trap_info = conv.store.as_ref().map(|site| StoreTrapInfo {
            suffix: self.store_trap_suffix(site, target_ty, dst_info, true),
            unsigned_slot: dst_info.is_unsigned(),
        });

        let (val, info) = match pair.kind {
            FusedKind::WideOp => {
                let MirStatementKind::Assign { value, .. } = &first_stmt.kind else {
                    return Err(crate::refuse("fused-wide-op", &self.name));
                };
                match &value.kind {
                    MirValueKind::Binary { op, lhs, rhs } => self.lower_binary_with_store_trap(
                        *op,
                        lhs,
                        rhs,
                        dst_info,
                        store_trap_info.as_ref(),
                        cursor,
                        completed,
                    )?,
                    MirValueKind::Unary {
                        op: MirUnOp::Neg,
                        operand,
                    } => self.lower_fused_neg(
                        operand,
                        dst_info,
                        store_trap_info.as_ref(),
                        cursor,
                        completed,
                    )?,
                    _ => return Err(crate::refuse("fused-wide-op", &self.name)),
                }
            }
            FusedKind::ListSum {
                elem_is_unsigned_u64,
            } => {
                let MirStatementKind::RuntimeCall { call: sum_call, .. } = &first_stmt.kind else {
                    return Err(crate::refuse("fused-wide-op", &self.name));
                };
                let [list_arg] = sum_call.args.as_slice() else {
                    return Err(crate::refuse("fused-wide-op", &self.name));
                };
                let LoweredValue::RuntimeArray { handle, .. } =
                    self.lower_typed_operand(list_arg, cursor, completed, None)?
                else {
                    return Err(crate::refuse("fused-wide-op", &self.name));
                };
                let mode = self.emit_const(
                    &mut cursor.insts,
                    radix_lir::Constant::I32(i32::from(elem_is_unsigned_u64)),
                );
                let sum_imp = self.imports.array_sum_wide();
                let low =
                    self.call_rt_import_val(&mut cursor.insts, sum_imp, &[handle, mode], Ty::I64);
                let hi_imp = self.imports.wide_hi();
                let high = self.call_rt_import_val(&mut cursor.insts, hi_imp, &[], Ty::I64);
                let low_128 = self.emit_convert(&mut cursor.insts, ConvertOp::ZExt, low, Ty::I128);
                let high_128 =
                    self.emit_convert(&mut cursor.insts, ConvertOp::ZExt, high, Ty::I128);
                let shift = self.emit_const(&mut cursor.insts, radix_lir::Constant::I128(64));
                let high_shifted =
                    self.emit_bit(&mut cursor.insts, BitOp::Shl, Ty::I128, high_128, shift);
                let sum_128 = self.emit_bit(
                    &mut cursor.insts,
                    BitOp::Or,
                    Ty::I128,
                    high_shifted,
                    low_128,
                );
                let sum_info = scalar(Ty::I128, ScalarPolicy::TrappingSigned, 128);
                let overflow_trap = store_trap_info
                    .as_ref()
                    .map_or(ScalarOverflowTrap::Bare, ScalarOverflowTrap::Store);
                let narrowed = self.finish_scalar_to_dst_with_store(
                    cursor,
                    completed,
                    sum_128,
                    sum_info,
                    dst_info,
                    overflow_trap,
                );
                (narrowed, dst_info)
            }
        };

        if let Some(dest) = destination {
            let resolved = self.resolve_place_typed(dest, cursor, completed)?;
            self.write_resolved_place(
                resolved,
                LoweredValue::Scalar(val, info),
                cursor,
                completed,
            )?;
        }
        Ok(())
    }

    fn lower_fused_neg(
        &mut self,
        operand: &MirOperand,
        dst_info: ScalarInfo,
        store_trap: Option<&StoreTrapInfo>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(ValId, ScalarInfo), LowerError> {
        let (src, src_info) =
            self.lower_scalar_operand(operand, cursor, completed, Some(dst_info))?;
        let op_info = if src_info.ty.is_float() || dst_info.ty.is_float() {
            let op_ty = if src_info.ty == Ty::F64 || dst_info.ty == Ty::F64 {
                Ty::F64
            } else {
                Ty::F32
            };
            scalar(
                op_ty,
                ScalarPolicy::Float,
                if op_ty == Ty::F64 { 64 } else { 32 },
            )
        } else {
            widest_int_op_info(src_info, src_info, dst_info)
        };
        let src = self.widen_scalar(&mut cursor.insts, src, src_info, op_info.ty);
        let op_ty = op_info.ty;
        let out = if op_info.policy == ScalarPolicy::Float {
            self.emit_float_neg(&mut cursor.insts, src, op_ty)
        } else {
            let zero = self.emit_const(&mut cursor.insts, zero_constant(op_ty));
            match op_info.policy {
                ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned => {
                    let ovf_op = if op_info.is_unsigned() {
                        IntOvfOp::USubOvf
                    } else {
                        IntOvfOp::SSubOvf
                    };
                    let out = self.alloc_val();
                    let ovf = self.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(out, op_ty), (ovf, Ty::I8)],
                        op: Op::IntBinOvf {
                            op: ovf_op,
                            lhs: zero,
                            rhs: src,
                        },
                    });
                    self.emit_fused_arith_store_trap_branch(
                        cursor,
                        completed,
                        ovf,
                        MirBinOp::Sub,
                        zero,
                        src,
                        op_info,
                        store_trap,
                    );
                    out
                }
                ScalarPolicy::SaturatingSigned | ScalarPolicy::SaturatingUnsigned => {
                    let sat_op = if op_info.is_unsigned() {
                        IntSatOp::USubSat
                    } else {
                        IntSatOp::SSubSat
                    };
                    let out = self.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(out, op_ty)],
                        op: Op::IntBinSat {
                            op: sat_op,
                            lhs: zero,
                            rhs: src,
                        },
                    });
                    out
                }
                _ => {
                    let out = self.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(out, op_ty)],
                        op: Op::IntBin {
                            op: IntBinOp::Sub,
                            lhs: zero,
                            rhs: src,
                        },
                    });
                    out
                }
            }
        };
        let out = self.finish_scalar_to_dst_with_store(
            cursor,
            completed,
            out,
            op_info,
            dst_info,
            store_trap.map_or(ScalarOverflowTrap::Bare, ScalarOverflowTrap::Store),
        );
        Ok((out, dst_info))
    }
}

#[cfg(test)]
#[path = "fusion_test.rs"]
mod tests;
