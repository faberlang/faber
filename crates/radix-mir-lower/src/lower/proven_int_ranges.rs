//! Proven integer interval collection and fail-closed soundness filtering for MIR lowering.
//!
//! Converts in-memory `ExactRange` facts retained by semantic typechecking on
//! `ShapeObligationTable.{exact_host_exprs, exact_host_locals}` into `MirIntRange`
//! entries attached to `MirValidationContext::proven_int_ranges`.
//!
//! Soundness invariants (all fail-closed):
//! - Only immutable locals (`!local.mutable`) written at most once, never projected-written,
//!   and never passed as a `MutRef` (or to an unknown/indirect callee) are retained.
//! - Only single-definition `MirTempId`s (exactly one write across all blocks, no conflicting
//!   interval observations, never projected-written or passed as `MutRef`/unknown callee) are
//!   retained.
//! - Branch-refined `Path` reads whose interval is strictly tighter than the local's
//!   whole-function interval (or that read a mutable/unrecorded local tighter than its carrier
//!   width) materialize a fresh temp copy so branch-local bounds never leak outside their branch.

use super::{
    DefId, FunctionBuilder, FxHashMap, FxHashSet, HirExpression, MirCallee, MirFunction, MirFunctionId, MirLocalId,
    MirOperand, MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirStatementKind, MirTempId, MirTerminatorKind,
    MirValueKind, NumericWidth, Primitive, RuntimeSizeBinding, ShapeRelation, Type, TypeId, TypeTable,
};
use radix_mir::{MirFunctionIntRanges, MirIntRange};
use radix_types::numeric_range::ExactRange;

/// Pre-analyzed shape obligations, proven-index facts, and exact host integer intervals
/// shared across all bodies in a module.
#[derive(Clone, Default)]
pub(in crate::lower) struct ShapeLoweringFacts {
    pub(in crate::lower) calls: FxHashMap<radix_hir::HirId, Vec<ShapeRelation>>,
    pub(in crate::lower) functions: FxHashMap<DefId, Vec<ShapeRelation>>,
    pub(in crate::lower) call_size_bindings: FxHashMap<radix_hir::HirId, Vec<RuntimeSizeBinding>>,
    pub(in crate::lower) stores: FxHashMap<radix_hir::HirId, Vec<ShapeRelation>>,
    /// Index accesses the checker proved in range: lowered as [`MirProjection::ProvenIndex`].
    /// Absent means checked.
    pub(in crate::lower) proven_indexes: FxHashSet<radix_hir::HirId>,
    /// `sectio`/`slice` calls the checker proved in range: lowered directly without a checked helper.
    pub(in crate::lower) proven_slices: FxHashSet<radix_hir::HirId>,
    /// `apud`/`at` calls the checker proved in range: lowered directly without a checked helper.
    pub(in crate::lower) proven_ats: FxHashSet<radix_hir::HirId>,
    /// Text `sectio`/`slice` calls whose end argument is `s.length()` on the same unmodified binding.
    pub(in crate::lower) suffix_slices: FxHashSet<radix_hir::HirId>,
    pub(in crate::lower) function_size_bindings: FxHashMap<DefId, Vec<RuntimeSizeBinding>>,
    /// In-memory exact host expression intervals retained by semantic typechecking.
    pub(in crate::lower) exact_host_exprs: FxHashMap<radix_hir::HirId, ExactRange>,
    /// In-memory exact host immutable-local intervals retained by semantic typechecking.
    pub(in crate::lower) exact_host_locals: FxHashMap<DefId, ExactRange>,
}

impl ShapeLoweringFacts {
    pub(in crate::lower) fn from_obligations(obligations: &radix_semantic::ShapeObligationTable) -> Self {
        Self {
            calls: obligations.calls.clone(),
            functions: obligations.functions.clone(),
            call_size_bindings: obligations.call_size_bindings.clone(),
            stores: obligations.stores.clone(),
            proven_indexes: obligations.proven_indexes.clone(),
            proven_slices: obligations.proven_slices.clone(),
            proven_ats: obligations.proven_ats.clone(),
            suffix_slices: obligations.suffix_slices.clone(),
            function_size_bindings: obligations.function_size_bindings.clone(),
            exact_host_exprs: obligations.exact_host_exprs.clone(),
            exact_host_locals: obligations.exact_host_locals.clone(),
        }
    }
}

/// Convert a finite `ExactRange` fitting within `i128` to a `MirIntRange`.
#[must_use]
pub(in crate::lower) fn exact_range_to_mir(range: &ExactRange) -> Option<MirIntRange> {
    let min = range.lo.to_i128()?;
    let max = range.hi.to_i128()?;
    (min <= max).then_some(MirIntRange { min, max })
}

/// Per-function candidate proven integer ranges collected during HIR-to-MIR lowering.
#[derive(Clone, Default)]
pub(in crate::lower) struct ProvenIntRangeCandidates {
    temps: FxHashMap<MirTempId, MirIntRange>,
    locals: FxHashMap<MirLocalId, MirIntRange>,
    poisoned_temps: FxHashSet<MirTempId>,
}

impl ProvenIntRangeCandidates {
    pub(in crate::lower) fn record_temp(&mut self, temp: MirTempId, range: MirIntRange) {
        if self.poisoned_temps.contains(&temp) {
            return;
        }
        if let Some(existing) = self.temps.get(&temp) {
            if *existing != range {
                self.temps.remove(&temp);
                self.poisoned_temps.insert(temp);
            }
            return;
        }
        self.temps.insert(temp, range);
    }

    pub(in crate::lower) fn record_local(&mut self, local: MirLocalId, range: MirIntRange) {
        self.locals.insert(local, range);
    }

    pub(in crate::lower) fn local_range(&self, local: MirLocalId) -> Option<MirIntRange> {
        self.locals.get(&local).copied()
    }

    pub(in crate::lower) fn take(&mut self) -> MirFunctionIntRanges {
        MirFunctionIntRanges { temps: std::mem::take(&mut self.temps), locals: std::mem::take(&mut self.locals) }
    }
}

fn width_int_range(width: NumericWidth) -> Option<MirIntRange> {
    match width {
        NumericWidth::I8 => Some(MirIntRange { min: i128::from(i8::MIN), max: i128::from(i8::MAX) }),
        NumericWidth::I16 => Some(MirIntRange { min: i128::from(i16::MIN), max: i128::from(i16::MAX) }),
        NumericWidth::I32 => Some(MirIntRange { min: i128::from(i32::MIN), max: i128::from(i32::MAX) }),
        NumericWidth::I64 => Some(MirIntRange { min: i128::from(i64::MIN), max: i128::from(i64::MAX) }),
        NumericWidth::U8 => Some(MirIntRange { min: 0, max: i128::from(u8::MAX) }),
        NumericWidth::U16 => Some(MirIntRange { min: 0, max: i128::from(u16::MAX) }),
        NumericWidth::U32 => Some(MirIntRange { min: 0, max: i128::from(u32::MAX) }),
        NumericWidth::U64 => Some(MirIntRange { min: 0, max: i128::from(u64::MAX) }),
        NumericWidth::SignedBits(128) => Some(MirIntRange { min: i128::MIN, max: i128::MAX }),
        NumericWidth::SignedBits(w) if (2..128).contains(&w) => {
            let shift = u32::from(w) - 1;
            Some(MirIntRange { min: -1i128 << shift, max: (1i128 << shift) - 1 })
        }
        NumericWidth::UnsignedBits(w) if (1..128).contains(&w) => {
            Some(MirIntRange { min: 0, max: (1i128 << u32::from(w)) - 1 })
        }
        _ => None,
    }
}

fn carrier_int_range(types: &TypeTable, ty: TypeId) -> Option<MirIntRange> {
    match types.get(ty) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            Some(MirIntRange { min: i128::from(i64::MIN), max: i128::from(i64::MAX) })
        }
        Type::Primitive(Primitive::Unsigned) => Some(MirIntRange { min: 0, max: i128::from(u64::MAX) }),
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => width_int_range(*width),
        _ => None,
    }
}

impl FunctionBuilder<'_> {
    /// Record an expression's proven finite `i128` interval on the single-def temp it returned.
    pub(in crate::lower) fn record_proven_expr_temp(&mut self, expr: &HirExpression, operand: &Option<MirOperand>) {
        if let Some(MirOperand::Temp(temp)) = operand
            && let Some(range) = self.context.shapes.exact_host_exprs.get(&expr.id)
            && let Some(mir_range) = exact_range_to_mir(range)
        {
            self.aux.proven_int_ranges.record_temp(*temp, mir_range);
        }
    }

    /// Record an immutable local's proven finite `i128` interval candidate.
    pub(in crate::lower) fn record_proven_local(&mut self, def_id: DefId, local: MirLocalId, mutable: bool) {
        if !mutable
            && let Some(range) = self.context.shapes.exact_host_locals.get(&def_id)
            && let Some(mir_range) = exact_range_to_mir(range)
        {
            self.aux.proven_int_ranges.record_local(local, mir_range);
        }
    }

    /// When a `Path` read carries a branch-refined interval strictly tighter than the local's
    /// whole-function interval (or reads a mutable/unrecorded local tighter than its carrier
    /// width), materialize a fresh temp copy so branch-local facts never leak outside the branch.
    pub(in crate::lower) fn maybe_materialize_refined_path(
        &mut self,
        place: MirPlace,
        expr: &HirExpression,
    ) -> MirOperand {
        if place.projections.is_empty()
            && let MirPlaceBase::Local(local_id) = place.base
            && let Some(raw_range) = self.context.shapes.exact_host_exprs.get(&expr.id)
            && let Some(expr_range) = exact_range_to_mir(raw_range)
            && self.current_is_open()
        {
            let is_mutable = self
                .storage
                .locals
                .iter()
                .find(|l| l.id == local_id)
                .is_some_and(|l| l.mutable);
            let local_range = if is_mutable {
                None
            } else {
                self.aux.proven_int_ranges.local_range(local_id)
            };
            let tighter = match local_range {
                Some(loc) => expr_range.min > loc.min || expr_range.max < loc.max,
                None => expr
                    .ty
                    .and_then(|ty| carrier_int_range(self.types, ty))
                    .is_some_and(|carrier| expr_range.min > carrier.min || expr_range.max < carrier.max),
            };
            if tighter && let Some(ty) = self.expr_ty(expr) {
                let temp = self.assign_new_temp(MirValueKind::Operand(MirOperand::Place(place)), ty, expr.span);
                self.aux.proven_int_ranges.record_temp(temp, expr_range);
                return MirOperand::Temp(temp);
            }
        }
        MirOperand::Place(place)
    }
}

#[derive(Default)]
struct WriteScan {
    local_writes: FxHashMap<MirLocalId, usize>,
    temp_writes: FxHashMap<MirTempId, usize>,
    poisoned_locals: FxHashSet<MirLocalId>,
    poisoned_temps: FxHashSet<MirTempId>,
}

impl WriteScan {
    fn record_write(&mut self, place: &MirPlace) {
        if !place.projections.is_empty() {
            self.poison_base(&place.base);
            return;
        }
        match place.base {
            MirPlaceBase::Local(id) => {
                *self.local_writes.entry(id).or_insert(0) += 1;
            }
            MirPlaceBase::Temp(id) => {
                *self.temp_writes.entry(id).or_insert(0) += 1;
            }
        }
    }

    fn poison_base(&mut self, base: &MirPlaceBase) {
        match base {
            MirPlaceBase::Local(id) => {
                self.poisoned_locals.insert(*id);
            }
            MirPlaceBase::Temp(id) => {
                self.poisoned_temps.insert(*id);
            }
        }
    }

    fn poison_operand(&mut self, operand: &MirOperand) {
        match operand {
            MirOperand::Place(place) => self.poison_base(&place.base),
            MirOperand::Temp(id) => {
                self.poisoned_temps.insert(*id);
            }
            MirOperand::Value(_) | MirOperand::Constant(_) => {}
        }
    }

    fn scan_call_args(
        &mut self,
        callee: &MirCallee,
        args: &[MirOperand],
        fn_modes: &FxHashMap<MirFunctionId, Vec<MirParamMode>>,
        def_modes: &FxHashMap<DefId, Option<Vec<MirParamMode>>>,
    ) {
        let modes = match callee {
            MirCallee::Function(id) => fn_modes.get(id).map(Vec::as_slice),
            MirCallee::Definition { source, .. } => def_modes.get(source).and_then(Option::as_deref),
            MirCallee::Closure(_) | MirCallee::Value(_) => None,
        };
        let Some(modes) = modes else {
            for arg in args {
                self.poison_operand(arg);
            }
            return;
        };
        for (idx, arg) in args.iter().enumerate() {
            if matches!(modes.get(idx), None | Some(MirParamMode::MutRef)) {
                self.poison_operand(arg);
            }
        }
    }
}

fn filter_function_ranges(
    func: &MirFunction,
    mut ranges: MirFunctionIntRanges,
    fn_modes: &FxHashMap<MirFunctionId, Vec<MirParamMode>>,
    def_modes: &FxHashMap<DefId, Option<Vec<MirParamMode>>>,
) -> Option<MirFunctionIntRanges> {
    if ranges.temps.is_empty() && ranges.locals.is_empty() {
        return None;
    }
    let mut scan = WriteScan::default();
    for block in &func.blocks {
        for stmt in &block.statements {
            match &stmt.kind {
                MirStatementKind::Assign { place, .. } => scan.record_write(place),
                MirStatementKind::Construct { destination, .. } => scan.record_write(destination),
                MirStatementKind::Call { destination, callee, args } => {
                    if let Some(dest) = destination {
                        scan.record_write(dest);
                    }
                    scan.scan_call_args(callee, args, fn_modes, def_modes);
                }
                MirStatementKind::RuntimeCall { destination, .. } => {
                    if let Some(dest) = destination {
                        scan.record_write(dest);
                    }
                }
            }
        }
        if let MirTerminatorKind::TryCall { destination, callee, args, error_place, .. } = &block.terminator.kind {
            if let Some(dest) = destination {
                scan.record_write(dest);
            }
            scan.record_write(error_place);
            scan.scan_call_args(callee, args, fn_modes, def_modes);
        }
    }

    let immutable_locals: FxHashSet<MirLocalId> = func
        .locals
        .iter()
        .filter(|local| !local.mutable)
        .map(|local| local.id)
        .collect();

    ranges.locals.retain(|local, range| {
        range.min <= range.max
            && immutable_locals.contains(local)
            && !scan.poisoned_locals.contains(local)
            && scan.local_writes.get(local).copied().unwrap_or(0) == 1
    });
    ranges.temps.retain(|temp, range| {
        range.min <= range.max
            && !scan.poisoned_temps.contains(temp)
            && scan.temp_writes.get(temp).copied().unwrap_or(0) == 1
    });

    (!ranges.temps.is_empty() || !ranges.locals.is_empty()).then_some(ranges)
}

/// Filter collected candidate intervals against the final MIR bodies to enforce the
/// immutable-local, single-definition-temp, and no-`MutRef`-aliasing invariants.
pub(in crate::lower) fn finalize_proven_int_ranges(
    program: &MirProgram,
    raw: FxHashMap<MirFunctionId, MirFunctionIntRanges>,
) -> FxHashMap<MirFunctionId, MirFunctionIntRanges> {
    if raw.is_empty() {
        return FxHashMap::default();
    }
    let mut fn_modes: FxHashMap<MirFunctionId, Vec<MirParamMode>> = FxHashMap::default();
    let mut def_modes: FxHashMap<DefId, Option<Vec<MirParamMode>>> = FxHashMap::default();
    let mut fn_by_id: FxHashMap<MirFunctionId, &MirFunction> = FxHashMap::default();
    for func in &program.functions {
        let modes: Vec<MirParamMode> = func.params.iter().map(|p| p.mode).collect();
        if let Some(source) = func.source {
            def_modes
                .entry(source)
                .and_modify(|slot| {
                    if slot.as_ref() != Some(&modes) {
                        *slot = None;
                    }
                })
                .or_insert_with(|| Some(modes.clone()));
        }
        fn_modes.insert(func.id, modes);
        fn_by_id.insert(func.id, func);
    }

    let mut out = FxHashMap::default();
    for (id, ranges) in raw {
        let Some(func) = fn_by_id.get(&id) else {
            continue;
        };
        if let Some(filtered) = filter_function_ranges(func, ranges, &fn_modes, &def_modes) {
            out.insert(id, filtered);
        }
    }
    out
}

#[cfg(test)]
#[path = "proven_int_ranges_test.rs"]
mod proven_int_ranges_test;
