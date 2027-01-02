//! Producer handoff for validated device whole-space integer extremum factor plans.
//!
//! Derives a pure-data [`MirDeviceSpaceFactorPlan`] from an eligible virtual-space grid extremum
//! reduction before virtual-domain coordinates are erased, declining cleanly (`None`) with zero
//! builder mutations or diagnostics whenever any safety, normalization, range-proof, or scratch
//! check rejects optimization.

use super::candidate::{
    NanOrderingPolicy, NumericArithmeticPolicy, SpaceArithmeticPolicy, SpaceAxisBinding, SpaceComparisonPolicy,
    SpaceExecutionDomain, SpaceExtremumAxis, SpaceExtremumBinders, SpaceExtremumCandidate, SpaceExtremumOp,
    SpaceMembershipPredicate, SpaceMembershipRef, TieBreakPolicy, body_has_effects,
};
use super::deps::{DependencyBudget, analyze_reduction_dependencies};
use super::layout::{FactorBufferSlice, FactorLayoutConfig, FactorLayoutRequest, FactorTableLayout};
use super::normalize::{NormalizeBudget, normalize_exact_quadratic};
use super::range_proof::{ExactIntRange, ExecutionTargetContract, ProvenIntWidth, prove_normalized_quadratic_ranges};
use super::safety::{SafetyInputFacts, analyze_reduction_safety};
use crate::lower::FunctionBuilder;
use crate::lower::space::SpaceLoweringDescriptor;
use crate::lower::virtual_space_lane::VirtualSpacePlan;
use handroll::FxHashSet;
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirStatement, HirStatementKind};
use radix_lexer::Symbol;
use radix_mir::{
    MirClosureCapture, MirConstant, MirDeviceAxisDomain, MirDeviceConstantFactor, MirDeviceFactorCapture,
    MirDeviceFactorCaptureKind, MirDeviceFactorSlice, MirDeviceFactorTerm, MirDeviceIntRange, MirDeviceIntWidth,
    MirDeviceMembership, MirDeviceOutputBinding, MirDevicePairFactor, MirDeviceScratchLimits, MirDeviceSpaceExtremumOp,
    MirDeviceSpaceFactorPlan, MirDeviceTieBreak, MirDeviceUnaryFactor, MirFactorCaptureId, MirFilumCoordinate,
    MirFilumForm, MirFilumGroupOp, MirLocalId, MirOperand, MirParam, MirReduceOp, MirType,
};
use radix_types::{
    AccessMarker, IntPolicy, NumericWidth, Primitive, SpaceAxisDomain, SpaceAxisValue, SpaceDomainSpec, Type, TypeId,
    TypeTable, i64s_from_literal_index,
};

const DEVICE_MAX_ACCUMULATOR_BITS: u16 = 64;

/// Borrowed lowering facts from `lower_filum_term_function` used to build a device factor plan.
pub(in crate::lower) struct DeviceFactorPlanRequest<'a> {
    pub virtual_domain: &'a VirtualSpacePlan,
    pub virtual_filter: Option<&'a HirExpression>,
    pub op: MirReduceOp,
    pub form: MirFilumForm,
    pub coordinates: &'a [(DefId, Symbol)],
    pub coordinate_facts: &'a [MirFilumCoordinate],
    pub binding: Option<&'a (DefId, Symbol)>,
    pub conversion: Option<(&'a [HirStatement], Option<&'a (DefId, Symbol)>)>,
    pub named_axes: &'a [(DefId, Symbol, usize, TypeId)],
    pub body: &'a HirBlock,
    pub has_fallback: bool,
    pub fallback_operand: Option<&'a MirOperand>,
    pub predicate_captures: u32,
    pub captures: &'a [MirClosureCapture],
    pub term_params: &'a [MirParam],
    pub binder_local: MirLocalId,
    pub group: Option<&'a MirFilumGroupOp>,
    pub result_mir_ty: MirType,
    pub expr: &'a HirExpression,
}

fn map_extremum_op(op: MirReduceOp) -> Option<(SpaceExtremumOp, MirDeviceSpaceExtremumOp)> {
    match op {
        MirReduceOp::Min => Some((SpaceExtremumOp::Min, MirDeviceSpaceExtremumOp::Min)),
        MirReduceOp::Max => Some((SpaceExtremumOp::Max, MirDeviceSpaceExtremumOp::Max)),
        MirReduceOp::ArgMin => Some((SpaceExtremumOp::ArgMin, MirDeviceSpaceExtremumOp::ArgMin)),
        MirReduceOp::ArgMax => Some((SpaceExtremumOp::ArgMax, MirDeviceSpaceExtremumOp::ArgMax)),
        _ => None,
    }
}

fn map_device_int_width(width: ProvenIntWidth) -> Option<MirDeviceIntWidth> {
    match width {
        ProvenIntWidth::I32 => Some(MirDeviceIntWidth::I32),
        ProvenIntWidth::I64 => Some(MirDeviceIntWidth::I64),
        ProvenIntWidth::I128 => None,
    }
}

fn to_device_range(range: ExactIntRange) -> Option<MirDeviceIntRange> {
    let lo = i64::try_from(range.lo).ok()?;
    let hi = i64::try_from(range.hi).ok()?;
    MirDeviceIntRange::new(lo, hi)
}

const fn to_device_slice(slice: FactorBufferSlice) -> MirDeviceFactorSlice {
    MirDeviceFactorSlice {
        offset_cells: slice.offset_cells,
        len_cells: slice.len_cells,
        offset_bytes: slice.offset_bytes,
        len_bytes: slice.len_bytes,
    }
}

fn peel_aliases_and_access_checked(types: &TypeTable, mut ty: TypeId) -> Option<(bool, TypeId)> {
    let mut seen = FxHashSet::default();
    let mut saw_mut = false;
    loop {
        if !seen.insert(ty) {
            return None;
        }
        let (marker, unaccess) = types.peel_access_marker(ty);
        if matches!(marker, Some(AccessMarker::Mut)) {
            saw_mut = true;
        }
        if let Type::Alias(_, inner) = types.get(unaccess) {
            ty = *inner;
        } else {
            return Some((saw_mut, unaccess));
        }
    }
}

fn exact_signed_device_width_and_bounds(types: &TypeTable, ty: TypeId) -> Option<(MirDeviceIntWidth, (i128, i128))> {
    let (saw_mut, peeled) = peel_aliases_and_access_checked(types, ty)?;
    if saw_mut {
        return None;
    }
    match types.get(peeled) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            Some((MirDeviceIntWidth::I64, (i128::from(i64::MIN), i128::from(i64::MAX))))
        }
        Type::SizedNumeric(Primitive::Int, width) if width.is_signed_int() => {
            let bounds = width.integer_range()?;
            match width.int_bit_width()? {
                32 => Some((MirDeviceIntWidth::I32, bounds)),
                64 => Some((MirDeviceIntWidth::I64, bounds)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn exact_signed_device_width(types: &TypeTable, ty: TypeId) -> Option<MirDeviceIntWidth> {
    exact_signed_device_width_and_bounds(types, ty).map(|(width, _)| width)
}

fn body_or_prelude_references_any(
    body: &HirBlock,
    conversion: Option<(&[HirStatement], Option<&(DefId, Symbol)>)>,
    defs: &FxHashSet<DefId>,
) -> bool {
    if defs.is_empty() {
        return false;
    }
    struct Finder<'a> {
        defs: &'a FxHashSet<DefId>,
        found: bool,
    }
    impl HirVisitor for Finder<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if let HirExpressionKind::Path(id) = expr.kind
                && self.defs.contains(&id)
            {
                self.found = true;
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder { defs, found: false };
    if let Some((prelude, _)) = conversion {
        for stmt in prelude {
            finder.visit_stmt(stmt);
            if finder.found {
                return true;
            }
        }
    }
    finder.visit_block(body);
    finder.found
}

fn valid_fallback_for_width(operand: Option<&MirOperand>, width: MirDeviceIntWidth) -> bool {
    match operand {
        Some(MirOperand::Constant(MirConstant::Int(v))) => width.fits_i128(i128::from(*v), i128::from(*v)),
        Some(MirOperand::Constant(MirConstant::UInt(v))) => width.fits_i128(i128::from(*v), i128::from(*v)),
        _ => false,
    }
}

fn classify_int_policy(
    width: NumericWidth,
    policy: Option<IntPolicy>,
    ranged: bool,
    fallback: TypeId,
) -> NumericArithmeticPolicy {
    if width.is_signed_int() {
        NumericArithmeticPolicy::ExactSignedInt { width_bits: width.int_bit_width(), policy, ranged }
    } else if width.is_unsigned_int() {
        NumericArithmeticPolicy::ExactUnsignedInt { width_bits: width.int_bit_width(), policy, ranged }
    } else if width == NumericWidth::Inf {
        NumericArithmeticPolicy::UnboundedInt
    } else {
        NumericArithmeticPolicy::Other(fallback)
    }
}

fn classify_numeric_policy(types: &TypeTable, ty: TypeId) -> NumericArithmeticPolicy {
    let (_, peeled) = types.peel_access_marker(ty);
    match types.get(peeled) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            NumericArithmeticPolicy::ExactSignedInt { width_bits: Some(64), policy: None, ranged: false }
        }
        Type::Primitive(Primitive::Unsigned) => {
            NumericArithmeticPolicy::ExactUnsignedInt { width_bits: Some(64), policy: None, ranged: false }
        }
        Type::Primitive(Primitive::Float) => {
            NumericArithmeticPolicy::Float { width: Some(NumericWidth::F64), policy: None, ranged: false }
        }
        Type::SizedNumeric(_, width) if width.is_float() => {
            NumericArithmeticPolicy::Float { width: Some(*width), policy: None, ranged: false }
        }
        Type::SizedNumeric(_, width) => classify_int_policy(*width, None, false, peeled),
        Type::ModularWord(width) => classify_int_policy(*width, Some(IntPolicy::Wrapping), false, peeled),
        Type::SaturatingWord(width) => classify_int_policy(*width, Some(IntPolicy::Saturating), false, peeled),
        Type::RangedInt { policy, width, .. } | Type::WitnessRangedInt { policy, width, .. } => {
            classify_int_policy(*width, Some(*policy), true, peeled)
        }
        Type::SymbolicSigned { .. } => {
            NumericArithmeticPolicy::ExactSignedInt { width_bits: None, policy: None, ranged: false }
        }
        Type::SymbolicUnsigned { .. } => {
            NumericArithmeticPolicy::ExactUnsignedInt { width_bits: None, policy: None, ranged: false }
        }
        Type::Rational => NumericArithmeticPolicy::ExactRational,
        Type::PolicyFloat(policy, width) => {
            NumericArithmeticPolicy::Float { width: Some(*width), policy: Some(*policy), ranged: false }
        }
        Type::RangedFloat { policy, width, .. } => {
            NumericArithmeticPolicy::Float { width: Some(*width), policy: Some(*policy), ranged: true }
        }
        Type::SymbolicFloat { .. } => NumericArithmeticPolicy::Float { width: None, policy: None, ranged: false },
        _ => NumericArithmeticPolicy::Other(peeled),
    }
}

fn extract_term_type(body: &HirBlock) -> Option<TypeId> {
    struct TermType(Option<TypeId>);
    impl HirVisitor for TermType {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::Return(Some(value)) = &stmt.kind {
                self.0 = value.ty;
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if !matches!(
                expr.kind,
                HirExpressionKind::Closure(..)
                    | HirExpressionKind::Reduction { .. }
                    | HirExpressionKind::CarriedReduction { .. }
                    | HirExpressionKind::CarriedReduce { .. }
                    | HirExpressionKind::Scan { .. }
                    | HirExpressionKind::Sort { .. }
            ) {
                walk_expr(self, expr);
            }
        }
    }
    let mut term = TermType(None);
    term.visit_block(body);
    term.0
        .or_else(|| body.expr.as_ref().and_then(|tail| tail.ty))
}

fn extract_destructured_axes(
    conversion: Option<(&[HirStatement], Option<&(DefId, Symbol)>)>,
    named_axes: &[(DefId, Symbol, usize, TypeId)],
    point_binding: DefId,
    spec: &SpaceDomainSpec,
) -> Option<Vec<SpaceAxisBinding>> {
    let mut bindings = Vec::new();
    if let Some((prelude, raw_binding)) = conversion {
        if raw_binding.is_some() {
            return None;
        }
        for stmt in prelude {
            match &stmt.kind {
                HirStatementKind::Local(local) => {
                    let HirExpression { kind: HirExpressionKind::Field(object, axis_name), .. } =
                        local.init.as_ref()?
                    else {
                        return None;
                    };
                    if !matches!(object.kind, HirExpressionKind::Path(id) if id == point_binding) {
                        return None;
                    }
                    let (axis_index, axis) = spec
                        .axes
                        .iter()
                        .enumerate()
                        .find(|(_, axis)| axis.name == *axis_name)?;
                    bindings.push(SpaceAxisBinding {
                        local_def_id: local.def_id,
                        axis_index,
                        axis_def_id: axis.def_id,
                    });
                }
                HirStatementKind::Expr(expr) if matches!(expr.kind, HirExpressionKind::Path(id) if id == point_binding) =>
                    {}
                _ => return None,
            }
        }
    }
    for &(local_def_id, _, axis_index, _) in named_axes {
        let axis = spec.axes.get(axis_index)?;
        if !bindings
            .iter()
            .any(|existing| existing.local_def_id == local_def_id)
        {
            bindings.push(SpaceAxisBinding { local_def_id, axis_index, axis_def_id: axis.def_id });
        }
    }
    Some(bindings)
}

fn build_device_axis_domains(spec: &SpaceDomainSpec, ordered_extents: &[u64]) -> Option<Vec<MirDeviceAxisDomain>> {
    if spec.axes.len() != ordered_extents.len() {
        return None;
    }
    let mut out = Vec::with_capacity(ordered_extents.len());
    for (axis, &extent) in spec.axes.iter().zip(ordered_extents) {
        if extent == 0 {
            return None;
        }
        let domain = match &axis.domain {
            SpaceAxisDomain::Values(values) => {
                let mut ints = Vec::with_capacity(values.len());
                for val in values {
                    let SpaceAxisValue::Int(v) = val else {
                        return None;
                    };
                    ints.push(i64::try_from(*v).ok()?);
                }
                if u64::try_from(ints.len()).ok() != Some(extent) {
                    return None;
                }
                MirDeviceAxisDomain::ExplicitValues(ints)
            }
            SpaceAxisDomain::IntRange { start: SpaceAxisValue::Int(start), step, .. } => {
                let start_i64 = i64::try_from(*start).ok()?;
                let step_i64 = i64::try_from(*step).ok()?;
                let offset = i128::from(step_i64).checked_mul(i128::from(extent - 1))?;
                let last = i128::from(start_i64).checked_add(offset)?;
                if i64::try_from(last).is_err() {
                    return None;
                }
                MirDeviceAxisDomain::Range { start: start_i64, step: step_i64, len: extent }
            }
            _ => return None,
        };
        out.push(domain);
    }
    Some(out)
}

fn build_device_captures(
    types: &TypeTable,
    captures: &[MirClosureCapture],
    term_params: &[MirParam],
) -> Option<Vec<MirDeviceFactorCapture>> {
    let mut out = Vec::with_capacity(captures.len());
    for (idx, capture) in captures.iter().enumerate() {
        let param = term_params.get(idx)?;
        let ty = capture.ty.semantic_id();
        let (saw_mut, peeled) = peel_aliases_and_access_checked(types, ty)?;
        if saw_mut {
            return None;
        }
        let kind = match types.get(peeled) {
            Type::Tensor(elem_ty, shape_id) => {
                let dims = i64s_from_literal_index(*shape_id, types)?;
                let rank = u8::try_from(dims.len()).ok()?;
                if rank == 0 {
                    return None;
                }
                let shape = dims
                    .into_iter()
                    .map(|dim| u64::try_from(dim).ok().filter(|&d| d > 0))
                    .collect::<Option<Vec<_>>>()?;
                let elem_width = exact_signed_device_width(types, *elem_ty)?;
                MirDeviceFactorCaptureKind::ReadOnlyTensor { rank, elem_width, shape }
            }
            _ => {
                let width = exact_signed_device_width(types, ty)?;
                MirDeviceFactorCaptureKind::Scalar { width }
            }
        };
        out.push(MirDeviceFactorCapture {
            id: MirFactorCaptureId(u32::try_from(idx).ok()?),
            term_capture_index: u32::try_from(idx).ok()?,
            param_local: param.local,
            kind,
        });
    }
    Some(out)
}

fn is_valid_arg_return_type(types: &TypeTable, ty: TypeId, rank: usize) -> bool {
    let Some((saw_mut, peeled)) = peel_aliases_and_access_checked(types, ty) else {
        return false;
    };
    if saw_mut {
        return false;
    }
    match types.get(peeled) {
        Type::Point(_) => true,
        Type::Tuple(elems) => elems.len() == rank,
        _ => false,
    }
}

fn is_mutable_reduction_expr(mut expr: &HirExpression) -> bool {
    loop {
        match &expr.kind {
            HirExpressionKind::Reduction { mutable, .. } => return *mutable,
            HirExpressionKind::Conversion { source, .. } => expr = source,
            HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, _) => expr = lhs,
            _ => return false,
        }
    }
}

impl FunctionBuilder<'_> {
    /// Attempt to derive a validated [`MirDeviceSpaceFactorPlan`] for an eligible virtual-space
    /// grid extremum reduction.
    ///
    /// Strictly read-only: never emits MIR or diagnostics and returns `None` cleanly whenever any
    /// eligibility, safety, normalization, range-proof, or scratch-layout check declines.
    #[must_use]
    pub(in crate::lower) fn build_device_space_factor_plan(
        &self,
        request: &DeviceFactorPlanRequest<'_>,
    ) -> Option<MirDeviceSpaceFactorPlan> {
        if request.form != MirFilumForm::Grid
            || request.group.is_some()
            || request.virtual_filter.is_some()
            || is_mutable_reduction_expr(request.expr)
        {
            return None;
        }
        let (extremum_op, device_op) = map_extremum_op(request.op)?;
        let point_binding = request.binding?.0;

        if self
            .types
            .space_mapping(request.virtual_domain.spec.space_def_id)
            .is_some()
        {
            return None;
        }
        let descriptor = SpaceLoweringDescriptor::from_spec(&request.virtual_domain.spec, self.types).ok()?;
        if descriptor.is_empty()
            || descriptor.is_constantly_false
            || descriptor
                .spec
                .axes
                .iter()
                .any(|axis| axis.requires_runtime_uniqueness_check)
            || i64::try_from(descriptor.capacity()).is_err()
        {
            return None;
        }
        let coord_defs: FxHashSet<DefId> = request.coordinates.iter().map(|(id, _)| *id).collect();
        if body_or_prelude_references_any(request.body, request.conversion, &coord_defs) {
            return None;
        }
        let ordered_extents = request.virtual_domain.extents_u64()?;
        let rank = descriptor.rank();
        if rank == 0
            || ordered_extents != descriptor.extents()
            || ordered_extents.contains(&0)
            || request.coordinate_facts.len() != rank
        {
            return None;
        }

        let (output_binding, scalar_output_bounds) = match extremum_op {
            SpaceExtremumOp::Min | SpaceExtremumOp::Max => {
                let (output_width, bounds) =
                    exact_signed_device_width_and_bounds(self.types, request.result_mir_ty.semantic_id())?;
                if request.has_fallback && !valid_fallback_for_width(request.fallback_operand, output_width) {
                    return None;
                }
                (
                    MirDeviceOutputBinding::ScalarScore { output_width, has_fallback: request.has_fallback },
                    Some((output_width, bounds)),
                )
            }
            SpaceExtremumOp::ArgMin | SpaceExtremumOp::ArgMax => {
                if request.has_fallback
                    || !is_valid_arg_return_type(self.types, request.result_mir_ty.semantic_id(), rank)
                {
                    return None;
                }
                let rank_u8 = u8::try_from(rank).ok()?;
                (MirDeviceOutputBinding::ArgPointCoordinates { rank: rank_u8 }, None)
            }
        };

        let axis_domains = build_device_axis_domains(&descriptor.spec, &ordered_extents)?;
        let destructured_axes =
            extract_destructured_axes(request.conversion, request.named_axes, point_binding, &descriptor.spec)?;
        if body_has_effects(request.body, request.virtual_filter) {
            return None;
        }
        let term_ty = extract_term_type(request.body)?;
        exact_signed_device_width(self.types, term_ty)?;

        let axes = descriptor
            .spec
            .axes
            .iter()
            .enumerate()
            .map(|(axis_index, axis)| SpaceExtremumAxis {
                axis_index,
                def_id: axis.def_id,
                order: axis.order,
                ty: axis.ty,
                extent: descriptor.extents()[axis_index],
                stride: descriptor.dense_strides()[axis_index],
                requires_runtime_uniqueness_check: axis.requires_runtime_uniqueness_check,
            })
            .collect();
        let coordinate_bindings = vec![None; rank];
        let predicate = if descriptor.is_unconstrained {
            SpaceMembershipPredicate::Unconstrained
        } else if descriptor.is_constantly_false {
            SpaceMembershipPredicate::ConstantlyFalse
        } else {
            SpaceMembershipPredicate::Guarded(descriptor.spec.predicate.clone())
        };

        let candidate = SpaceExtremumCandidate {
            span: request.expr.span,
            expr_id: request.expr.id,
            op: extremum_op,
            space_def_id: descriptor.space_def_id,
            axes,
            capacity: descriptor.capacity(),
            binders: SpaceExtremumBinders { point_binding, coordinate_bindings, destructured_axes },
            membership: SpaceMembershipRef { predicate, reduction_filter: None },
            term_ty,
            result_ty: request.result_mir_ty.semantic_id(),
            has_identity: request.has_fallback,
            comparison_policy: SpaceComparisonPolicy {
                direction: extremum_op.direction(),
                tie_break: TieBreakPolicy::FirstByDeclarationOrdinal,
                nan_ordering: NanOrderingPolicy::ReplaceNanWithNumeric,
            },
            arithmetic_policy: SpaceArithmeticPolicy {
                execution_domain: SpaceExecutionDomain::Device,
                term_policy: classify_numeric_policy(self.types, term_ty),
                result_policy: classify_numeric_policy(
                    self.types,
                    peel_aliases_and_access_checked(self.types, request.result_mir_ty.semantic_id())?.1,
                ),
            },
        };

        let deps = analyze_reduction_dependencies(
            &candidate,
            &descriptor.spec,
            request.body,
            request.virtual_filter,
            self.context.frozen.as_ref(),
            DependencyBudget::default(),
        )
        .ok()?;

        let mut facts = SafetyInputFacts::default();
        for (&def_id, binding) in &self.bindings {
            if self
                .storage
                .locals
                .iter()
                .any(|decl| decl.id == binding.local && decl.mutable)
            {
                facts.mutable_defs.insert(def_id);
            }
        }
        let safety = analyze_reduction_safety(
            &candidate,
            &descriptor,
            &deps,
            request.body,
            request.virtual_filter,
            self.types,
            self.context.frozen.as_ref(),
            &facts,
        );
        if safety.domain_empty || safety.admitted_member_count == Some(0) || !safety.can_speculate_unconditionally() {
            return None;
        }

        let normalized = normalize_exact_quadratic(
            &candidate,
            &descriptor.spec,
            &safety,
            request.body,
            self.types,
            self.context.frozen.as_ref(),
            NormalizeBudget::default(),
        )
        .ok()?;

        let proof = prove_normalized_quadratic_ranges(
            &candidate,
            &descriptor,
            &safety,
            &normalized,
            ExecutionTargetContract::DeviceFinite { max_accumulator_bits: DEVICE_MAX_ACCUMULATOR_BITS },
        )
        .ok()?;

        let table_cell_width = map_device_int_width(proof.table_cell_width)?;
        let mut accumulator_width = map_device_int_width(proof.accumulator_width)?;
        if table_cell_width > accumulator_width {
            return None;
        }

        let initial_score_range = to_device_range(proof.ranges.final_score_range)?;

        let term_captures = request.captures.len();
        if request.term_params.len() != term_captures + rank + 1 {
            return None;
        }
        let coordinate_locals: Vec<MirLocalId> = request.coordinate_facts.iter().map(|c| c.local).collect();
        if !request.term_params[term_captures..term_captures + rank]
            .iter()
            .zip(&coordinate_locals)
            .all(|(param, local)| param.local == *local)
            || request.term_params[term_captures + rank].local != request.binder_local
        {
            return None;
        }
        let captures = build_device_captures(self.types, request.captures, request.term_params)?;

        let max_scratch_bytes = self.space_opt_plan_config.max_scratch_bytes;
        let layout_config = match table_cell_width {
            MirDeviceIntWidth::I32 => FactorLayoutConfig {
                cell_size_bytes: 4,
                alignment_bytes: 4,
                max_scratch_bytes,
                max_address_bytes: u64::from(u32::MAX),
            },
            MirDeviceIntWidth::I64 => FactorLayoutConfig::device_i64(max_scratch_bytes),
        };
        let layout = FactorTableLayout::plan(&FactorLayoutRequest {
            extents: ordered_extents.clone(),
            present_unary_axes: normalized.present_unary_axes(),
            present_pairs: normalized.present_pairs(),
            config: layout_config,
        })
        .ok()?;

        let const_value = i64::try_from(normalized.constant).ok()?;
        let const_range = to_device_range(proof.ranges.constant_range)?;
        let constant = MirDeviceConstantFactor {
            slice: to_device_slice(layout.constant),
            terms: vec![MirDeviceFactorTerm::Constant { value: const_value }],
            proven_range: const_range,
        };

        let mut unary = Vec::with_capacity(normalized.unary.len());
        for (&axis_index, term) in &normalized.unary {
            let axis = u32::try_from(axis_index).ok()?;
            let slice_entry = layout.unary.get(&axis_index)?;
            let proven_range = to_device_range(*proof.ranges.unary_ranges.get(&axis_index)?)?;
            let mut terms = Vec::new();
            if term.square_coeff != 0 {
                terms.push(MirDeviceFactorTerm::AxisSquare { axis, coeff: i64::try_from(term.square_coeff).ok()? });
            }
            if term.linear_coeff != 0 {
                terms.push(MirDeviceFactorTerm::AxisLinear { axis, coeff: i64::try_from(term.linear_coeff).ok()? });
            }
            unary.push(MirDeviceUnaryFactor {
                axis,
                extent: slice_entry.extent,
                slice: to_device_slice(slice_entry.slice),
                terms,
                proven_range,
            });
        }

        let mut pairs = Vec::with_capacity(normalized.pairs.len());
        for (&(left, right), term) in &normalized.pairs {
            let left_axis = u32::try_from(left).ok()?;
            let right_axis = u32::try_from(right).ok()?;
            let slice_entry = layout.pairs.get(&(left, right))?;
            let proven_range = to_device_range(*proof.ranges.pair_ranges.get(&(left, right))?)?;
            let coeff = i64::try_from(term.coeff).ok()?;
            pairs.push(MirDevicePairFactor {
                left_axis,
                right_axis,
                left_extent: slice_entry.left_extent,
                right_extent: slice_entry.right_extent,
                slice: to_device_slice(slice_entry.slice),
                terms: vec![MirDeviceFactorTerm::AxisPairProduct { left_axis, right_axis, coeff }],
                proven_range,
            });
        }

        let mut hull_lo = proof
            .ranges
            .overall_intermediate_hull
            .lo
            .min(i128::from(initial_score_range.lo));
        let mut hull_hi = proof
            .ranges
            .overall_intermediate_hull
            .hi
            .max(i128::from(initial_score_range.hi));
        let mut acc_lo = i128::from(constant.proven_range.lo);
        let mut acc_hi = i128::from(constant.proven_range.hi);
        hull_lo = hull_lo.min(acc_lo);
        hull_hi = hull_hi.max(acc_hi);
        for u in &unary {
            acc_lo = acc_lo.checked_add(i128::from(u.proven_range.lo))?;
            acc_hi = acc_hi.checked_add(i128::from(u.proven_range.hi))?;
            hull_lo = hull_lo.min(acc_lo);
            hull_hi = hull_hi.max(acc_hi);
        }
        for p in &pairs {
            acc_lo = acc_lo.checked_add(i128::from(p.proven_range.lo))?;
            acc_hi = acc_hi.checked_add(i128::from(p.proven_range.hi))?;
            hull_lo = hull_lo.min(acc_lo);
            hull_hi = hull_hi.max(acc_hi);
        }
        let score_lo = i128::from(initial_score_range.lo).min(acc_lo);
        let score_hi = i128::from(initial_score_range.hi).max(acc_hi);
        hull_lo = hull_lo.min(score_lo);
        hull_hi = hull_hi.max(score_hi);
        if !accumulator_width.fits_i128(hull_lo, hull_hi) {
            if accumulator_width == MirDeviceIntWidth::I32 && MirDeviceIntWidth::I64.fits_i128(hull_lo, hull_hi) {
                accumulator_width = MirDeviceIntWidth::I64;
            } else {
                return None;
            }
        }
        let proven_score_range = MirDeviceIntRange::new(i64::try_from(score_lo).ok()?, i64::try_from(score_hi).ok()?)?;
        if let Some((out_width, (out_lo, out_hi))) = scalar_output_bounds
            && (!out_width.fits_range(proven_score_range)
                || i128::from(proven_score_range.lo) < out_lo
                || i128::from(proven_score_range.hi) > out_hi)
        {
            return None;
        }
        let proven_intermediate_hull =
            MirDeviceIntRange::new(i64::try_from(hull_lo).ok()?, i64::try_from(hull_hi).ok()?)?;

        let membership = if descriptor.is_unconstrained
            && !request.virtual_domain.requires_membership_guard
            && request.predicate_captures == 0
        {
            MirDeviceMembership::Unconstrained
        } else {
            MirDeviceMembership::PredicateHelper { predicate_captures: request.predicate_captures }
        };

        Some(MirDeviceSpaceFactorPlan {
            op: device_op,
            tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
            output_binding,
            ordered_extents,
            coordinate_locals,
            term_binder: request.binder_local,
            axis_domains,
            membership,
            captures,
            table_cell_width,
            accumulator_width,
            device_max_bits: DEVICE_MAX_ACCUMULATOR_BITS,
            proven_score_range,
            proven_intermediate_hull,
            constant,
            unary,
            pairs,
            scratch: MirDeviceScratchLimits {
                cell_size_bytes: layout.config.cell_size_bytes,
                alignment_bytes: layout.config.alignment_bytes,
                max_scratch_bytes: layout.config.max_scratch_bytes,
                max_address_bytes: layout.config.max_address_bytes,
                logical_cell_count: layout.logical_cell_count,
                padded_total_bytes: layout.padded_total_bytes,
            },
        })
    }
}
