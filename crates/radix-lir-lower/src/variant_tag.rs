//! Flow-sensitive enum variant tag proof tracking for `MirProjection::VariantField`.
//!
//! Computes a per-block seed map of `(PlaceKey, static_offset) -> variant DefId`
//! from single-predecessor `MirTerminatorKind::Branch` edges guarded by a unique
//! `MirIntrinsic::TypeCheck` on a direct `LocalStorage::Physical` enum local or temp.

use crate::FnLowerer;
use crate::aggregate::LocalStorage;
use crate::layout::{AggregateLayoutKind, PhysicalLayout, peel_aliases};
use radix_hir::DefId;
use radix_mir_core::{
    MirBlockId, MirCallee, MirFunction, MirIntrinsic, MirLocalId, MirOperand, MirPlaceBase,
    MirStatementKind, MirTempId, MirTerminatorKind, MirUnOp, MirValueKind,
};
use radix_types::{Type, TypeId};
use std::collections::{HashMap, HashSet};

/// Hashable key for a direct MIR storage root (`Local` or `Temp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum PlaceKey {
    Local(MirLocalId),
    Temp(MirTempId),
}

impl PlaceKey {
    pub(crate) fn from_base(base: &MirPlaceBase) -> Self {
        match base {
            MirPlaceBase::Local(id) => Self::Local(*id),
            MirPlaceBase::Temp(id) => Self::Temp(*id),
        }
    }
}

/// Map from `(direct physical enum place, static byte offset)` to its proven variant `DefId`.
pub(crate) type KnownVariants = HashMap<(PlaceKey, u32), DefId>;

#[derive(Debug, Clone, Copy)]
struct VariantCond {
    enum_key: PlaceKey,
    variant: DefId,
    positive: bool,
}

/// Pre-pass over reachable MIR blocks computing variant proofs guaranteed on entry
/// to single-predecessor blocks entered from a `TypeCheck` branch edge.
pub(crate) fn analyze_seeded_variants(
    func: &MirFunction,
    lowerer: &FnLowerer<'_>,
    reachable_blocks: &HashSet<MirBlockId>,
) -> HashMap<MirBlockId, KnownVariants> {
    let mut pred_counts: HashMap<MirBlockId, usize> = HashMap::new();
    for block in &func.blocks {
        if !reachable_blocks.contains(&block.id) {
            continue;
        }
        match &block.terminator.kind {
            MirTerminatorKind::Goto(target) => {
                *pred_counts.entry(*target).or_default() += 1;
            }
            MirTerminatorKind::Branch {
                then_block,
                else_block,
                ..
            } => {
                // Count each outgoing edge individually so `then_block == else_block` gets 2.
                *pred_counts.entry(*then_block).or_default() += 1;
                *pred_counts.entry(*else_block).or_default() += 1;
            }
            MirTerminatorKind::Switch { cases, default, .. } => {
                for case in cases {
                    *pred_counts.entry(case.target).or_default() += 1;
                }
                *pred_counts.entry(*default).or_default() += 1;
            }
            MirTerminatorKind::TryCall {
                ok_block,
                error_block,
                ..
            } => {
                *pred_counts.entry(*ok_block).or_default() += 1;
                *pred_counts.entry(*error_block).or_default() += 1;
            }
            MirTerminatorKind::Return(_)
            | MirTerminatorKind::ReturnError(_)
            | MirTerminatorKind::Unreachable => {}
        }
        for stmt in &block.statements {
            if let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind
                && let MirIntrinsic::Convert(conv) = &call.intrinsic
                && let Some(target) = conv.recovery_block
            {
                *pred_counts.entry(target).or_default() += 1;
            }
        }
    }

    let entry_block = func.blocks.first().map(|b| b.id);
    let mut seeded: HashMap<MirBlockId, KnownVariants> = HashMap::new();

    for block in &func.blocks {
        if !reachable_blocks.contains(&block.id) {
            continue;
        }
        let mut conds: HashMap<PlaceKey, VariantCond> = HashMap::new();
        for stmt in &block.statements {
            match &stmt.kind {
                MirStatementKind::Assign { place, value } => {
                    let copied = match &value.kind {
                        MirValueKind::Operand(op) => {
                            operand_cond_key(op).and_then(|k| conds.get(&k).copied())
                        }
                        MirValueKind::Unary {
                            op: MirUnOp::Not,
                            operand,
                        } => operand_cond_key(operand)
                            .and_then(|k| conds.get(&k).copied())
                            .map(|mut c| {
                                c.positive = !c.positive;
                                c
                            }),
                        _ => None,
                    };
                    let dst_key = PlaceKey::from_base(&place.base);
                    invalidate_cond_key(&mut conds, dst_key);
                    if place.projections.is_empty()
                        && let Some(c) = copied
                        && c.enum_key != dst_key
                    {
                        conds.insert(dst_key, c);
                    }
                }
                MirStatementKind::Construct { destination, .. } => {
                    invalidate_cond_key(&mut conds, PlaceKey::from_base(&destination.base));
                }
                MirStatementKind::Call {
                    destination,
                    callee,
                    args,
                } => {
                    let param_by_ref = match callee {
                        MirCallee::Closure(_) | MirCallee::Value(_) => {
                            conds.clear();
                            continue;
                        }
                        MirCallee::Function(id) => lowerer
                            .fn_map
                            .get(id)
                            .map(|sig| sig.param_by_ref.as_slice()),
                        MirCallee::Definition { source, type_args } => {
                            crate::closures::resolve_definition_callee(
                                *source,
                                type_args,
                                args,
                                lowerer.def_index,
                                lowerer.fn_map,
                                lowerer,
                            )
                            .ok()
                            .and_then(|id| lowerer.fn_map.get(&id))
                            .map(|sig| sig.param_by_ref.as_slice())
                        }
                    };
                    match param_by_ref {
                        Some(by_ref) => {
                            for (arg, is_ref) in args.iter().zip(by_ref) {
                                if *is_ref && let Some(k) = operand_base_key(arg) {
                                    invalidate_cond_key(&mut conds, k);
                                }
                            }
                        }
                        None => conds.clear(),
                    }
                    if let Some(dst) = destination {
                        invalidate_cond_key(&mut conds, PlaceKey::from_base(&dst.base));
                    }
                }
                MirStatementKind::RuntimeCall { destination, call } => {
                    let new_cond = if let MirIntrinsic::TypeCheck(op) = &call.intrinsic
                        && call.args.len() == 1
                        && let Some(dst) = destination
                        && dst.projections.is_empty()
                        && let Some(enum_key) = direct_physical_enum_operand(&call.args[0], lowerer)
                        && let Some(enum_ty) = place_key_ty(enum_key, lowerer)
                        && let Some(variant) = single_enum_variant_for_type_check(
                            lowerer,
                            enum_ty,
                            op.ty.semantic_id(),
                        ) {
                        let dst_key = PlaceKey::from_base(&dst.base);
                        (dst_key != enum_key).then_some((
                            dst_key,
                            VariantCond {
                                enum_key,
                                variant,
                                positive: op.positive,
                            },
                        ))
                    } else {
                        None
                    };
                    if let Some(dst) = destination {
                        invalidate_cond_key(&mut conds, PlaceKey::from_base(&dst.base));
                    }
                    if let Some((dst_key, cond)) = new_cond {
                        conds.insert(dst_key, cond);
                    }
                }
            }
        }

        if let MirTerminatorKind::Branch {
            condition,
            then_block,
            else_block,
        } = &block.terminator.kind
            && let Some(cond_key) = operand_cond_key(condition)
            && let Some(vc) = conds.get(&cond_key)
        {
            let proven_block = if vc.positive {
                *then_block
            } else {
                *else_block
            };
            if Some(proven_block) != entry_block
                && pred_counts.get(&proven_block).copied() == Some(1)
            {
                seeded
                    .entry(proven_block)
                    .or_default()
                    .insert((vc.enum_key, 0), vc.variant);
            }
        }
    }

    seeded
}

fn invalidate_cond_key(conds: &mut HashMap<PlaceKey, VariantCond>, key: PlaceKey) {
    conds.remove(&key);
    conds.retain(|_, v| v.enum_key != key);
}

fn operand_cond_key(op: &MirOperand) -> Option<PlaceKey> {
    match op {
        MirOperand::Place(place) if place.projections.is_empty() => {
            Some(PlaceKey::from_base(&place.base))
        }
        MirOperand::Temp(id) => Some(PlaceKey::Temp(*id)),
        _ => None,
    }
}

fn operand_base_key(op: &MirOperand) -> Option<PlaceKey> {
    match op {
        MirOperand::Place(place) => Some(PlaceKey::from_base(&place.base)),
        MirOperand::Temp(id) => Some(PlaceKey::Temp(*id)),
        _ => None,
    }
}

fn direct_physical_enum_operand(op: &MirOperand, lowerer: &FnLowerer<'_>) -> Option<PlaceKey> {
    let key = operand_cond_key(op)?;
    let storage = match key {
        PlaceKey::Local(id) => lowerer.local_storage.get(&id)?,
        PlaceKey::Temp(id) => lowerer.temp_storage.get(&id)?,
    };
    matches!(
        storage,
        LocalStorage::Physical {
            layout: PhysicalLayout {
                kind: AggregateLayoutKind::Enum { .. },
                ..
            },
            ..
        }
    )
    .then_some(key)
}

fn place_key_ty(key: PlaceKey, lowerer: &FnLowerer<'_>) -> Option<TypeId> {
    match key {
        PlaceKey::Local(id) => lowerer.local_tys.get(&id).copied(),
        PlaceKey::Temp(id) => lowerer.temp_tys.get(&id).copied(),
    }
}

/// Return `Some(variant_def)` only when `target_ty` matches a single variant constructor
/// of `enum_ty` (never a full enum match or multi-variant union).
fn single_enum_variant_for_type_check(
    lowerer: &FnLowerer<'_>,
    raw_enum_ty: TypeId,
    raw_target_ty: TypeId,
) -> Option<DefId> {
    let enum_ty = peel_aliases(lowerer.mir_ctx, raw_enum_ty)?;
    let (enum_def, s_args) = match lowerer.types.get(enum_ty) {
        Type::Enum(def) => (*def, None),
        Type::Applied(base, args) => {
            let peeled_base = peel_aliases(lowerer.mir_ctx, *base).unwrap_or(*base);
            match lowerer.types.get(peeled_base) {
                Type::Enum(def) => (*def, Some(args.as_slice())),
                _ => return None,
            }
        }
        _ => return None,
    };
    let variant_defs = lowerer.mir_ctx.enum_variants.get(&enum_def)?;

    let target_ty = peel_aliases(lowerer.mir_ctx, raw_target_ty)?;
    let (t_base, t_args) = match lowerer.types.get(target_ty) {
        Type::Applied(base, args) => (
            peel_aliases(lowerer.mir_ctx, *base).unwrap_or(*base),
            Some(args.as_slice()),
        ),
        _ => (target_ty, None),
    };
    let Type::Struct(variant_def) = lowerer.types.get(t_base) else {
        return None;
    };
    if !variant_defs.contains(variant_def) {
        return None;
    }
    match (s_args, t_args) {
        (Some(sa), Some(ta)) if lowerer.applied_args_match(sa, ta) => Some(*variant_def),
        (_, None) => Some(*variant_def),
        _ => None,
    }
}

impl FnLowerer<'_> {
    /// Remove all proven variant entries rooted at `base`.
    pub(crate) fn invalidate_variant_base(&mut self, base: &MirPlaceBase) {
        let key = PlaceKey::from_base(base);
        self.known_variants.retain(|(k, _), _| *k != key);
    }

    /// Remove proven variant entries for any `MutRef` argument passed to a call.
    pub(crate) fn invalidate_variant_mut_ref_args(
        &mut self,
        args: &[MirOperand],
        param_by_ref: &[bool],
    ) {
        for (arg, is_ref) in args.iter().zip(param_by_ref) {
            if *is_ref && let Some(key) = operand_base_key(arg) {
                self.known_variants.retain(|(k, _), _| *k != key);
            }
        }
    }

    /// Helper used by `resolve_place_typed` to avoid growing `aggregate.rs`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project_place_variant_field(
        &mut self,
        addr: radix_lir::ValId,
        static_offset: u32,
        variants: &[crate::layout::VariantLayout],
        variant_def: DefId,
        field_sym: radix_lexer::Symbol,
        direct: Option<(&MirPlaceBase, usize)>,
        cursor: &mut crate::BlockCursor,
        completed: &mut Vec<radix_lir::Block>,
    ) -> Result<(u32, crate::layout::ValueRepr), crate::LowerError> {
        let direct_key = direct
            .and_then(|(base, idx)| (idx == 0).then(|| (PlaceKey::from_base(base), static_offset)));
        self.project_enum_variant_field(
            addr,
            static_offset,
            variants,
            variant_def,
            field_sym,
            direct_key,
            cursor,
            completed,
        )
    }
}
