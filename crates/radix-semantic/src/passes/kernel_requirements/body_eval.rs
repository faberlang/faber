//! Expression evaluation for [`BodyFacts`] in `kernel_requirements`.
//!
//! Routes each [`HirExpressionKind`] in [`BodyFacts::evaluate`] to a named
//! helper so control flow stays flat and every expression family (indexing,
//! unary/binary ops, assignments, conversions, reductions, scans, branches,
//! loops, method calls, and imported constants) is easy to review in isolation.

use super::body::BodyFacts;
use super::call_graph::imported_int_const;
use super::range::{
    AbstractRange, DEVICE_INTEGER_MAX, add, binary_range, constant, excludes_zero,
    fold_quotient_endpoints, maximum, merge_abstract_ranges, merge_loop_ranges, merge_ranges,
    minimum, multiply, mutated_bindings_in_loop, proven_fits, proves_nonnegative, subtract,
    unary_range,
};
use super::report::{
    KernelExtentCondition, KernelRangeExpr, KernelRequirementFailure, KernelValueRange,
};
use super::types::{
    integer_slot, is_d64_type, is_integer_value_operator, is_integer_value_type, is_modular_binary,
    is_modular_type, is_modular_unary, is_non_homomorphic_observer, is_range_narrowable_type,
    is_tensor_type, modular_carrier_bounds, shape_dimensions, tensor_element,
};
use crate::passes::normal_exit::{ExitAnalysis, Exits};
use crate::{ResolvedTensorEdgePolicy, Type, TypeId};
use radix_hir::visit::walk_expr;
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirBlock, HirCatch, HirExpression, HirExpressionKind, HirId,
    HirReductionLockstep, HirUnOp,
};
use radix_lexer::{Span, Symbol};
use radix_types::{IndexExpr, IndexId, evaluate_index_dimension};

/// A missing range on either normal edge is not evidence for the other edge.
fn join_conditional_ranges(
    mut left: handroll::FxHashMap<DefId, AbstractRange>,
    mut right: handroll::FxHashMap<DefId, AbstractRange>,
) -> handroll::FxHashMap<DefId, AbstractRange> {
    left.retain(|id, _| right.contains_key(id));
    right.retain(|id, _| left.contains_key(id));
    merge_ranges(&left, right)
}

/// Borrowed payload of an `HirExpressionKind::Reduction` passed to
/// [`BodyFacts::evaluate_reduction`].
struct ReductionSpec<'a> {
    op: radix_hir::HirReductionOp,
    source: &'a HirExpression,
    lockstep: &'a [HirReductionLockstep],
    coordinates: &'a [(DefId, Symbol)],
    walk_coordinates: &'a [(DefId, Symbol)],
    group: Option<&'a HirExpression>,
    binding: Option<&'a (DefId, Symbol)>,
    body: Option<&'a HirBlock>,
    identity: Option<&'a HirExpression>,
}

/// Borrowed payload of an `HirExpressionKind::Scan` passed to
/// [`BodyFacts::evaluate_scan`].
struct ScanSpec<'a> {
    op: radix_hir::HirReductionOp,
    source: &'a HirExpression,
    coordinates: &'a [(DefId, Symbol)],
    group: Option<&'a HirExpression>,
    binding: (DefId, Symbol),
    body: &'a HirBlock,
}

/// Divisor refinement derived while checking a binary integer division or
/// remainder.
enum DivisorRefinement {
    None,
    LaneExtent(IndexId),
    AssumedParameterMax(i128),
}

impl BodyFacts<'_> {
    /// Evaluate one expression: recurse over its operands, compute its
    /// abstract range, and record every requirement it creates — widths,
    /// intermediate checks, store checks, extent conditions, refusals.
    ///
    /// Families such as wrapping/saturating words reduce to their slot
    /// interval here without claiming anything about exact intermediate
    /// values. An observer triggers separate operand-tree checks before
    /// ordinary evaluation; that ordering prevents a store-range abstraction
    /// from hiding a wider intermediate used in a comparison or division.
    ///
    /// The returned range is the value as it exists *after* any store policy
    /// applied at this position (a checked narrowing returns the sub-range it
    /// keeps). The expression's own type becomes a width requirement unless
    /// an exemption holds: a range-only expression (a launch extent,
    /// coordinate, or range-proven reduction or scan), or an untyped float
    /// constant, which joins the width of the float it meets.
    pub(super) fn evaluate(&mut self, expr: &HirExpression) -> AbstractRange {
        if let Some(ty) = expr.ty
            && !(self.range_only_expression(expr) && is_range_narrowable_type(ty, self.env.types))
            && !self.float_constant_only(expr, ty)
            && !self.range_proven_reduction(expr)
        {
            self.record_type(ty, expr.span);
        }
        match &expr.kind {
            HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) => {
                let range = AbstractRange::exact(i128::from(*value));
                self.check_value_intermediate(expr.span, range.clone(), expr.ty, expr.id);
                range
            }
            HirExpressionKind::Literal(radix_hir::HirLiteral::BigInt(_)) => {
                let range = crate::passes::const_int_value(expr)
                    .map_or_else(AbstractRange::unknown, AbstractRange::exact);
                self.check_value_intermediate(expr.span, range.clone(), expr.ty, expr.id);
                range
            }
            HirExpressionKind::Path(def_id) => self.path_range(*def_id, expr.ty),
            HirExpressionKind::Index(base, index) => self.evaluate_index(expr, base, index),
            HirExpressionKind::Unary(op, operand) => self.evaluate_unary(expr, *op, operand),
            HirExpressionKind::Binary(op, lhs, rhs) => self.evaluate_binary(expr, *op, lhs, rhs),
            HirExpressionKind::Assign(lhs, rhs) => self.evaluate_assign(expr.span, lhs, rhs),
            HirExpressionKind::Conversion {
                source,
                target,
                implicit,
                ..
            } => self.evaluate_conversio(expr, source, target, implicit.is_some()),
            HirExpressionKind::Widen { operand, .. } => self.evaluate(operand),
            HirExpressionKind::Ascribe { source, target, .. } => {
                let value = self.evaluate(source);
                self.check_store(expr.span, *target, value)
            }
            HirExpressionKind::ConversionAssign { target, source, .. } => {
                self.evaluate_conversio_assign(expr.span, target, source)
            }
            HirExpressionKind::Reduction {
                op,
                source,
                lockstep,
                coordinates,
                walk_coordinates,
                group,
                binding,
                body,
                identity,
                ..
            } => self.evaluate_reduction(
                expr,
                ReductionSpec {
                    op: *op,
                    source,
                    lockstep,
                    coordinates,
                    walk_coordinates,
                    group: group.as_deref(),
                    binding: binding.as_ref(),
                    body: body.as_ref(),
                    identity: identity.as_deref(),
                },
            ),
            HirExpressionKind::Scan {
                op,
                source,
                coordinates,
                group,
                binding,
                body,
                ..
            } => self.evaluate_scan(
                expr,
                ScanSpec {
                    op: *op,
                    source,
                    coordinates,
                    group: group.as_deref(),
                    binding: *binding,
                    body,
                },
            ),
            HirExpressionKind::Array(elements) => self.evaluate_array_elements(expr.id, elements),
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => self.evaluate_si(
                expr.ty,
                cond,
                then_block,
                then_catch.as_deref(),
                else_block.as_ref(),
            ),
            HirExpressionKind::Assert(cond, message) => {
                self.evaluate(cond);
                if let Some(message) = message {
                    self.evaluate(message);
                }
                self.refine_condition(cond, true);
                self.declared_range(expr.ty)
            }
            HirExpressionKind::For {
                iter,
                coordinates,
                binding,
                filum,
                body,
                ..
            } => {
                self.evaluate(iter);
                self.visit_tensor_loop(iter, coordinates, *binding, body, None, filum.is_some());
                self.declared_range(expr.ty)
            }
            HirExpressionKind::ForLockstep {
                sources,
                coordinates,
                bindings,
                body,
                thread,
                ..
            } => {
                for source in sources {
                    self.evaluate(source);
                }
                let Some(first) = sources.first() else {
                    return AbstractRange::unknown();
                };
                let lane_sources = thread
                    .filter(|thread| thread.mode == radix_hir::HirFilumMode::Lane)
                    .map_or(&[][..], |_| sources.as_slice());
                self.visit_tensor_loop_many(first, coordinates, bindings, body, lane_sources);
                self.declared_range(expr.ty)
            }
            HirExpressionKind::ForRange {
                ranges,
                bindings,
                body,
                ..
            } => self.evaluate_itera_range(expr.ty, ranges, bindings, body),
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                self.evaluate_method_call(expr, receiver, *method, args)
            }
            HirExpressionKind::Field(object, member) => self.evaluate_field(expr, object, *member),
            _ => {
                walk_expr(self, expr);
                self.declared_range(expr.ty)
            }
        }
    }

    fn declared_range(&self, ty: Option<TypeId>) -> AbstractRange {
        ty.map_or_else(AbstractRange::unknown, |ty| {
            AbstractRange::from_type(ty, self.env.types)
        })
    }

    fn evaluate_index(
        &mut self,
        expr: &HirExpression,
        base: &HirExpression,
        index: &HirExpression,
    ) -> AbstractRange {
        let sliced = self.index_contains_slice_range(index);
        let index_range = self.evaluate_index_coordinates(index);
        if !sliced {
            let index_range = self
                .linear_tensor_index_range(base, index)
                .unwrap_or(index_range);
            // Generated device address arithmetic is part of the kernel
            // requirement even when the source never stores the lane id.
            // In particular, an `apud` binder keeps its `int` source type
            // but contributes a symbolic [0, E) requirement for the u32
            // device index path.
            self.check_intermediate(index.span, index_range);
        }
        if let Some(range) = self.evaluate_coordinate_projection(expr, base, index) {
            return range;
        }
        self.evaluate(base);
        self.declared_range(expr.ty)
    }

    fn evaluate_coordinate_projection(
        &mut self,
        expr: &HirExpression,
        base: &HirExpression,
        index: &HirExpression,
    ) -> Option<AbstractRange> {
        let HirExpressionKind::Path(def_id) = base.kind else {
            return None;
        };
        if !is_integer_value_type(expr.ty, self.env.types) {
            return None;
        }
        let axes = self.coords.coordinate_ranges.get(&def_id)?;
        let range = if let Some(axis) =
            crate::passes::const_int_value(index).and_then(|axis| usize::try_from(axis).ok())
        {
            axes.get(axis)
                .cloned()
                .unwrap_or_else(AbstractRange::unknown)
        } else {
            merge_abstract_ranges(axes)
        };
        self.check_intermediate(expr.span, range.clone());
        Some(range)
    }

    fn evaluate_unary(
        &mut self,
        expr: &HirExpression,
        op: HirUnOp,
        operand: &HirExpression,
    ) -> AbstractRange {
        let input = self.evaluate(operand);
        // A wrapping word's unary op reduces at the word's own width, so its
        // result range is the word's range; the exact value is checked only
        // when an observer reads it.
        let modular_ty = expr
            .ty
            .filter(|ty| is_modular_unary(Some(*ty), op, self.env.types));
        let output = if let Some(ty) = modular_ty {
            AbstractRange::from_type(ty, self.env.types)
        } else {
            unary_range(op, input)
        };
        if is_integer_value_type(expr.ty, self.env.types) && modular_ty.is_none() {
            self.check_value_intermediate(expr.span, output.clone(), expr.ty, expr.id);
        }
        if op == HirUnOp::Neg && is_d64_type(expr.ty, self.env.types) {
            self.check_d64_intermediate(expr);
        }
        output
    }

    fn evaluate_binary(
        &mut self,
        expr: &HirExpression,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
    ) -> AbstractRange {
        if is_non_homomorphic_observer(op) {
            self.check_observed_modular_intermediates(lhs);
            self.check_observed_modular_intermediates(rhs);
            if op == HirBinOp::Div
                && let Some(carrier) = modular_carrier_bounds(expr.ty, self.env.types)
            {
                let exact = binary_range(op, self.peek_range(lhs), self.peek_range(rhs));
                self.check_value_intermediate_in(expr.span, exact, carrier, None, expr.id);
            }
        }
        let left = self.evaluate(lhs);
        let right = self.evaluate(rhs);
        let divisor_refinement = self.check_integer_binary_guards(expr, op, rhs, &right);
        let modular_ty = expr
            .ty
            .filter(|ty| is_modular_binary(Some(*ty), op, self.env.types));
        let output = self.compute_binary_output(op, left, right, modular_ty, divisor_refinement);
        if is_integer_value_operator(op)
            && is_integer_value_type(expr.ty, self.env.types)
            && modular_ty.is_none()
        {
            self.check_value_intermediate(expr.span, output.clone(), expr.ty, expr.id);
        }
        if matches!(
            op,
            HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod
        ) && is_d64_type(expr.ty, self.env.types)
        {
            self.check_d64_intermediate(expr);
        }
        output
    }

    fn check_integer_binary_guards(
        &mut self,
        expr: &HirExpression,
        op: HirBinOp,
        rhs: &HirExpression,
        right: &AbstractRange,
    ) -> DivisorRefinement {
        if !is_integer_value_type(expr.ty, self.env.types) {
            return DivisorRefinement::None;
        }
        match op {
            HirBinOp::Div | HirBinOp::Mod if !excludes_zero(right) => {
                if let Some(extent) = self.positive_lane_extent(right) {
                    return DivisorRefinement::LaneExtent(extent);
                }
                if let Some((parameter, divisor_max)) = self.positive_parameter_divisor(rhs) {
                    // The launch contract binds a positive size-class parameter
                    // to [1, DEVICE_INTEGER_MAX], so neither the quotient site
                    // nor the remainder site needs a zero proof of its own.
                    self.output.conditions.push(KernelExtentCondition {
                        span: expr.span,
                        range: KernelValueRange {
                            minimum: KernelRangeExpr::Parameter(parameter),
                            maximum: KernelRangeExpr::Parameter(parameter),
                        },
                        minimum: 1,
                        maximum: DEVICE_INTEGER_MAX,
                    });
                    return DivisorRefinement::AssumedParameterMax(divisor_max);
                }
                self.output
                    .failures
                    .push(KernelRequirementFailure::DivideByZeroPossible { span: expr.span });
            }
            HirBinOp::Shl | HirBinOp::Shr if !proves_nonnegative(right) => {
                self.output
                    .failures
                    .push(KernelRequirementFailure::NegativeShiftCountPossible { span: expr.span });
            }
            _ => {}
        }
        DivisorRefinement::None
    }

    fn compute_binary_output(
        &self,
        op: HirBinOp,
        left: AbstractRange,
        right: AbstractRange,
        modular_ty: Option<TypeId>,
        refinement: DivisorRefinement,
    ) -> AbstractRange {
        if op == HirBinOp::Coalesce {
            // The payload of the left side, or the right side.
            return merge_abstract_ranges(&[left, right]);
        }
        if let Some(ty) = modular_ty {
            return AbstractRange::from_type(ty, self.env.types);
        }
        match refinement {
            DivisorRefinement::AssumedParameterMax(divisor_max) => {
                assumed_divisor_binary_range(op, left, divisor_max)
            }
            DivisorRefinement::LaneExtent(extent) => {
                lane_extent_divisor_binary_range(op, left, right, extent)
            }
            DivisorRefinement::None => binary_range(op, left, right),
        }
    }

    fn evaluate_assign(
        &mut self,
        span: Span,
        lhs: &HirExpression,
        rhs: &HirExpression,
    ) -> AbstractRange {
        let annotated_slot = match lhs.kind {
            HirExpressionKind::Path(def_id)
                if self.flow.annotated_local_slots.contains(&def_id) =>
            {
                lhs.ty
            }
            _ => None,
        };
        let value = match annotated_slot {
            Some(slot) => self.evaluate_annotated_store(rhs, slot),
            None => self.evaluate(rhs),
        };
        // The store address of a bounded N-D tensor place is device address
        // arithmetic too (a lane-loop write `dst[[i, j]]`).
        if let HirExpressionKind::Index(base, index) = &lhs.kind
            && matches!(index.kind, HirExpressionKind::Array(_))
        {
            self.evaluate(index);
            if !self.index_contains_slice_range(index)
                && let Some(address) = self.linear_tensor_index_range(base, index)
            {
                self.check_intermediate(index.span, address);
            }
        }
        let Some(slot) = lhs.ty else {
            return value;
        };
        let (stored, bounded) = self.check_store_status(span, slot, value);
        if let HirExpressionKind::Path(def_id) = lhs.kind {
            self.update_assigned_local_binding(def_id, slot, rhs, &stored, bounded);
        }
        stored
    }

    fn evaluate_conversio(
        &mut self,
        expr: &HirExpression,
        source: &HirExpression,
        target: &radix_hir::HirConversionTarget,
        is_implicit: bool,
    ) -> AbstractRange {
        let guard_slot = self.scope.narrowing_guard_slot.take();
        let value = self.evaluate(source);
        // An implicit conversion is a store into the target slot: it applies
        // the slot's policy and keeps the proven sub-range.
        if is_implicit {
            let radix_hir::HirConversionTarget::Type(slot) = target;
            let trapping_before = self.output.trapping_stores.len();
            let stored = self.check_store(expr.span, *slot, value.clone());
            if guard_slot == Some(*slot) {
                self.record_narrowing_guard(expr.span, source.ty, *slot, &value, trapping_before);
            }
            return stored;
        }
        // Explicit integer conversions retain the interval only when every
        // source value is representable by the actual target type.
        if is_integer_value_type(source.ty, self.env.types)
            && is_integer_value_type(expr.ty, self.env.types)
            && let Some(ty) = expr.ty
            && let Some(target_range) = AbstractRange::from_type(ty, self.env.types).0
            && value
                .0
                .as_ref()
                .is_some_and(|range| proven_fits(range, &target_range))
        {
            return value;
        }
        expr.ty
            .map_or(value, |ty| AbstractRange::from_type(ty, self.env.types))
    }

    fn evaluate_conversio_assign(
        &mut self,
        span: Span,
        target: &HirExpression,
        source: &HirExpression,
    ) -> AbstractRange {
        let value = self.evaluate(source);
        let Some(slot) = target.ty else {
            return value;
        };
        let (stored, bounded) = self.check_store_status(span, slot, value);
        if let HirExpressionKind::Path(def_id) = target.kind {
            self.update_assigned_local_binding(def_id, slot, source, &stored, bounded);
        }
        stored
    }

    fn update_assigned_local_binding(
        &mut self,
        def_id: DefId,
        slot: TypeId,
        source_expr: &HirExpression,
        stored: &AbstractRange,
        bounded: bool,
    ) {
        self.note_local_store(def_id, bounded);
        self.flow.ranges.insert(def_id, stored.clone());
        if self.range_only_expression(source_expr) && is_range_narrowable_type(slot, self.env.types)
        {
            self.coords.range_only_bindings.insert(def_id);
        } else {
            self.coords.range_only_bindings.remove(&def_id);
        }
        if let Some(vector_ranges) = self.vector_ranges_for_expr(source_expr) {
            self.coords.coordinate_ranges.insert(def_id, vector_ranges);
        } else {
            self.coords.coordinate_ranges.remove(&def_id);
        }
    }

    /// A reduction. The term body runs with the coordinate binders in
    /// `[0, E)` exactly as a tensor loop does; the result range follows the
    /// operation, so a narrowing store of an index or a count is proven (the
    /// store's own narrowing is the proof) instead of read as a full 64-bit
    /// integer:
    ///
    /// - rank-1 `argmax` / `argmin`: `[0, E0 - 1]` (a symbolic `E0` becomes an
    ///   extent condition at the store, like a lane binder bound);
    /// - `count`: `[0, E0 * ... * Ek]`;
    /// - `all` / `any`: no integer interval, because the result is boolean;
    /// - every other operation (including higher-rank arg-extrema, tuples,
    ///   and grouped results): the declared type's range. A grouped `count`
    ///   also checks its result element stores against the source's total
    ///   extent, without changing that declared result range.
    fn evaluate_reduction(
        &mut self,
        expr: &HirExpression,
        spec: ReductionSpec<'_>,
    ) -> AbstractRange {
        use radix_hir::HirReductionOp as Op;
        // Authored `apud` axes and typecheck's synthetic walk axes bind alike;
        // the canonical HIR walk chains them, so every coordinate use below
        // sees both.
        let coordinates: Vec<(DefId, Symbol)> = spec
            .coordinates
            .iter()
            .chain(spec.walk_coordinates)
            .copied()
            .collect();
        if let Some(identity) = spec.identity {
            self.evaluate(identity);
        }
        for extra in spec.lockstep {
            self.evaluate(&extra.source);
        }
        if let (Some(binding), Some(body)) = (spec.binding, spec.body) {
            // The term's `redde` returns the term, not the kernel result.
            let return_type = self.scope.return_type.take();
            if spec.lockstep.is_empty() {
                self.visit_tensor_loop(
                    spec.source,
                    &coordinates,
                    binding.0,
                    body,
                    spec.group,
                    false,
                );
            } else {
                // `group` is intentionally not evaluated: typecheck refuses
                // lockstep with grouping (`reducta_lockstep_unsupported`), so a
                // lockstep reduction can never carry one.
                let mut bindings = vec![*binding];
                bindings.extend(spec.lockstep.iter().map(|extra| extra.binding));
                self.visit_tensor_loop_many(spec.source, &coordinates, &bindings, body, &[]);
            }
            self.scope.return_type = return_type;
        } else {
            self.evaluate(spec.source);
            if let Some(group) = spec.group {
                let before = self.flow.ranges.clone();
                self.bind_tensor_coordinates(spec.source, &coordinates, expr.span);
                self.evaluate(group);
                self.flow.ranges = before;
            }
        }
        let declared = self.declared_range(expr.ty);
        if spec.group.is_some() {
            if spec.op == Op::Count {
                self.check_count_element_store(expr.span, spec.source, expr.ty);
            }
            return declared;
        }
        let dims = spec
            .source
            .ty
            .map_or_else(Vec::new, |ty| shape_dimensions(ty, self.env.types));
        match spec.op {
            Op::ArgMax | Op::ArgMin if dims.len() == 1 => {
                super::types::coordinate_range(dims[0], self.env.types)
            }
            Op::Count if !dims.is_empty() => {
                self.total_shape_extent(&dims).map_or(declared, |total| {
                    AbstractRange(Some(KernelValueRange {
                        minimum: KernelRangeExpr::Constant(0),
                        maximum: total,
                    }))
                })
            }
            _ => declared,
        }
    }

    /// A scan: the term body walks as a tensor loop (its binder is an element
    /// of the scanned source), and a `count` scan's stored tally is bounded
    /// by the source extent exactly as the matching reduction's is. Every
    /// other scan keeps its declared result range.
    fn evaluate_scan(&mut self, expr: &HirExpression, spec: ScanSpec<'_>) -> AbstractRange {
        self.visit_tensor_loop(
            spec.source,
            spec.coordinates,
            spec.binding.0,
            spec.body,
            spec.group,
            false,
        );
        let declared = self.declared_range(expr.ty);
        if spec.op == radix_hir::HirReductionOp::Count {
            self.check_count_element_store(expr.span, spec.source, expr.ty);
        }
        declared
    }

    fn total_shape_extent(&self, dims: &[IndexId]) -> Option<KernelRangeExpr> {
        dims.iter()
            .try_fold(KernelRangeExpr::Constant(1), |total, &dim| {
                let extent = match evaluate_index_dimension(dim, self.env.types) {
                    Ok(Some(extent)) => KernelRangeExpr::Constant(i128::from(extent)),
                    Ok(None) => KernelRangeExpr::Shape(dim),
                    Err(_) => return None,
                };
                Some(multiply(total, extent))
            })
    }

    fn check_count_element_store(
        &mut self,
        span: Span,
        source: &HirExpression,
        result_ty: Option<TypeId>,
    ) {
        let dims = source
            .ty
            .map_or_else(Vec::new, |ty| shape_dimensions(ty, self.env.types));
        let total = self.total_shape_extent(&dims);
        if let Some(element) = result_ty.and_then(|ty| tensor_element(ty, self.env.types)) {
            self.check_store(
                span,
                element,
                AbstractRange(total.map(|total| KernelValueRange {
                    minimum: KernelRangeExpr::Constant(0),
                    maximum: total,
                })),
            );
        }
    }

    fn evaluate_si(
        &mut self,
        ty: Option<TypeId>,
        cond: &HirExpression,
        then_block: &HirBlock,
        then_catch: Option<&HirCatch>,
        else_block: Option<&HirBlock>,
    ) -> AbstractRange {
        // Each branch is walked with the condition refined to its own truth
        // value; diverging arms drop out of the continuation join.
        self.evaluate(cond);
        let before = self.flow.ranges.clone();
        self.flow.ranges.clone_from(&before);
        self.refine_condition(cond, true);
        self.visit_block_stateful(then_block);
        let exits = ExitAnalysis::new(self.env.types);
        let mut then_exits = exits.block(then_block);
        let mut then_ranges = self.flow.ranges.clone();
        if let Some(catch) = then_catch {
            let caught = exits.block(&catch.body);
            // The protected prefix may have changed locals before failing.
            // A normal-tail snapshot cannot establish facts on that edge.
            self.flow.ranges.clear();
            self.visit_block_stateful(&catch.body);
            if then_exits.has(Exits::ERROR) && caught.has(Exits::NORMAL) {
                let catch_ranges = self.flow.ranges.clone();
                then_ranges = if then_exits.has(Exits::NORMAL) {
                    join_conditional_ranges(then_ranges, catch_ranges)
                } else {
                    catch_ranges
                };
            }
            then_exits = then_exits.handled_by(caught);
        }
        let then_diverges = !then_exits.has(Exits::NORMAL);
        self.flow.ranges.clone_from(&before);
        self.refine_condition(cond, false);
        if let Some(else_block) = else_block {
            self.visit_block_stateful(else_block);
        }
        let else_ranges = self.flow.ranges.clone();
        let else_diverges = else_block.is_some_and(|block| {
            !ExitAnalysis::new(self.env.types)
                .block(block)
                .has(Exits::NORMAL)
        });
        self.flow.ranges = match (then_diverges, else_diverges) {
            (true, false) => else_ranges,
            (false, true) => then_ranges,
            _ => join_conditional_ranges(then_ranges, else_ranges),
        };
        self.declared_range(ty)
    }

    fn evaluate_itera_range(
        &mut self,
        ty: Option<TypeId>,
        ranges: &[HirExpression],
        bindings: &[(DefId, Symbol)],
        body: &HirBlock,
    ) -> AbstractRange {
        for range in ranges {
            self.evaluate(range);
        }
        let mutated = mutated_bindings_in_loop(None, body);
        let before = self.flow.ranges.clone();
        self.widen_mutated_loop_ranges(&mutated);
        for (index, (def_id, _)) in bindings.iter().enumerate() {
            let range = ranges
                .get(index)
                .map_or_else(AbstractRange::unknown, |range| self.range_binding(range));
            // A shaped-loop binder's range names no single expression: record it
            // under the synthesized-node sentinel band so it stays diagnostic-only
            // (block-level rows never match a lowered value, as before).
            self.check_value_intermediate(body.span, range.clone(), None, HirId(u32::MAX - 2));
            self.flow.ranges.insert(*def_id, range);
            self.coords.range_only_bindings.insert(*def_id);
        }
        self.visit_block_stateful(body);
        let after = self.flow.ranges.clone();
        self.flow.ranges = merge_loop_ranges(before, &after, &mutated);
        self.declared_range(ty)
    }

    fn evaluate_method_call(
        &mut self,
        expr: &HirExpression,
        receiver: &HirExpression,
        method: Symbol,
        args: &[radix_hir::HirCallArg],
    ) -> AbstractRange {
        let receiver_range = self.evaluate(receiver);
        let argument_ranges: Vec<_> = args
            .iter()
            .map(|argument| self.evaluate(&argument.expr))
            .collect();
        let method_name = self.env.interner.resolve(method);
        if let Some(range) = self.evaluate_integer_minmax_call(
            receiver,
            method_name,
            &receiver_range,
            &argument_ranges,
        ) {
            return range;
        }
        if matches!(
            self.env.tensor_edge_policies.calls.get(&expr.id),
            Some(ResolvedTensorEdgePolicy::Deferred { .. })
        ) {
            self.output
                .failures
                .push(KernelRequirementFailure::TensorEdgePolicyDeferred { span: expr.span });
        }
        if let Some(range) = self.evaluate_tensor_elementwise_method(
            expr,
            receiver,
            method_name,
            receiver_range,
            &argument_ranges,
        ) {
            return range;
        }
        self.declared_range(expr.ty)
    }

    /// `minimus` / `maximus` are monotone in both operands, so their endpoints
    /// join directly; other methods fall through to their declared result type.
    fn evaluate_integer_minmax_call(
        &self,
        receiver: &HirExpression,
        method_name: &str,
        receiver_range: &AbstractRange,
        argument_ranges: &[AbstractRange],
    ) -> Option<AbstractRange> {
        if !is_integer_value_type(receiver.ty, self.env.types) {
            return None;
        }
        let AbstractRange(Some(left)) = receiver_range else {
            return None;
        };
        let AbstractRange(Some(right)) = argument_ranges.first()? else {
            return None;
        };
        let range = match radix_intrinsics::IntrinsicId::from_canonical_key(method_name) {
            Some(radix_intrinsics::IntrinsicId::Minimum) => KernelValueRange {
                minimum: minimum(left.minimum.clone(), right.minimum.clone()),
                maximum: minimum(left.maximum.clone(), right.maximum.clone()),
            },
            Some(radix_intrinsics::IntrinsicId::Maximum) => KernelValueRange {
                minimum: maximum(left.minimum.clone(), right.minimum.clone()),
                maximum: maximum(left.maximum.clone(), right.maximum.clone()),
            },
            _ => return None,
        };
        Some(AbstractRange(Some(range)))
    }

    /// The elementwise tensor arithmetic methods run lane-wise: the lane's
    /// range follows the matching scalar operator, and the tensor's own type
    /// places no separate width here.
    fn evaluate_tensor_elementwise_method(
        &mut self,
        expr: &HirExpression,
        receiver: &HirExpression,
        method_name: &str,
        receiver_range: AbstractRange,
        argument_ranges: &[AbstractRange],
    ) -> Option<AbstractRange> {
        let is_integer_tensor = receiver
            .ty
            .is_some_and(|ty| is_tensor_type(ty, self.env.types))
            && receiver
                .ty
                .and_then(|ty| tensor_element(ty, self.env.types))
                .is_some_and(|element| integer_slot(element, self.env.types).is_some());
        if !is_integer_tensor {
            return None;
        }
        let result = match radix_intrinsics::IntrinsicId::from_canonical_key(method_name) {
            Some(radix_intrinsics::IntrinsicId::Divided) => {
                if !argument_ranges.first().is_some_and(excludes_zero) {
                    self.output
                        .failures
                        .push(KernelRequirementFailure::DivideByZeroPossible { span: expr.span });
                }
                argument_ranges
                    .first()
                    .cloned()
                    .map(|right| binary_range(HirBinOp::Div, receiver_range, right))
            }
            Some(radix_intrinsics::IntrinsicId::Added) => argument_ranges
                .first()
                .cloned()
                .map(|right| binary_range(HirBinOp::Add, receiver_range, right)),
            Some(radix_intrinsics::IntrinsicId::Subtracted) => argument_ranges
                .first()
                .cloned()
                .map(|right| binary_range(HirBinOp::Sub, receiver_range, right)),
            Some(radix_intrinsics::IntrinsicId::Multiplied) => argument_ranges
                .first()
                .cloned()
                .map(|right| binary_range(HirBinOp::Mul, receiver_range, right)),
            Some(radix_intrinsics::IntrinsicId::Negate) => {
                Some(unary_range(HirUnOp::Neg, receiver_range))
            }
            _ => return None,
        }
        .unwrap_or_else(AbstractRange::unknown);
        let modular_ty = expr
            .ty
            .filter(|ty| is_modular_type(Some(*ty), self.env.types));
        if modular_ty.is_none()
            || radix_intrinsics::IntrinsicId::from_canonical_key(method_name)
                == Some(radix_intrinsics::IntrinsicId::Divided)
        {
            self.check_value_intermediate(expr.span, result.clone(), expr.ty, expr.id);
        }
        Some(if let Some(ty) = modular_ty {
            AbstractRange::from_type(ty, self.env.types)
        } else {
            result
        })
    }

    fn evaluate_field(
        &mut self,
        expr: &HirExpression,
        object: &HirExpression,
        member: Symbol,
    ) -> AbstractRange {
        if let Some(value) = imported_int_const(self.env.resolver, object, member) {
            self.evaluate(object);
            return AbstractRange::exact(value);
        }
        // A point's field is a coordinate value, whose finite axis domain is
        // distinct from the zero-based position used to index the output.
        if let Some(ty) = object.ty
            && let Type::Point(space) = self.env.types.get(self.env.types.peel_access_marker(ty).1)
            && let Ok(Some(domain)) = self.env.types.resolve_space_ref_domain_readonly(space)
            && let Some(axis) = domain.axis(member)
        {
            let bounds = match &axis.domain {
                radix_types::SpaceAxisDomain::Values(values) => {
                    let values = values
                        .iter()
                        .map(|v| v.as_i128(self.env.types))
                        .collect::<Option<Vec<_>>>();
                    values.and_then(|values| Some((*values.iter().min()?, *values.iter().max()?)))
                }
                radix_types::SpaceAxisDomain::IntRange {
                    start,
                    end,
                    inclusive,
                    ..
                } => start
                    .as_i128(self.env.types)
                    .zip(end.as_i128(self.env.types))
                    .and_then(|(lo, hi)| {
                        Some((lo, if *inclusive { hi } else { hi.checked_sub(1)? }))
                    }),
            };
            if let Some((lo, hi)) = bounds
                && lo <= hi
            {
                self.evaluate(object);
                return AbstractRange(Some(KernelValueRange {
                    minimum: KernelRangeExpr::Constant(lo),
                    maximum: KernelRangeExpr::Constant(hi),
                }));
            }
        }
        walk_expr(self, expr);
        self.declared_range(expr.ty)
    }

    /// Evaluate an array literal's elements and record their per-axis ranges.
    /// Spreads are visited but prevent vector recording; inference elements
    /// also make the vector unrepresentable. The scalar result is always
    /// unknown, including for an empty or fully representable vector.
    fn evaluate_array_elements(
        &mut self,
        id: HirId,
        elements: &[HirArrayElement],
    ) -> AbstractRange {
        let mut axes = Vec::with_capacity(elements.len());
        let mut representable = true;
        for element in elements {
            match element {
                HirArrayElement::Expr(value) => axes.push(self.evaluate(value)),
                HirArrayElement::Spread(value) => {
                    self.evaluate(value);
                    representable = false;
                }
                HirArrayElement::Infer(_) => {
                    axes.push(AbstractRange::unknown());
                    representable = false;
                }
            }
        }
        if representable {
            self.coords.expression_vectors.insert(id, axes);
        }
        AbstractRange::unknown()
    }

    /// Evaluate a tensor index. A coordinate vector (`t[[a, b, …]]`) is
    /// generated address arithmetic, not a stored kernel value, so its own
    /// element type places no value-width requirement on the kernel; the
    /// per-axis coordinates are still evaluated. The caller checks the
    /// generated address range against its carrier; that representation check
    /// is distinct from a runtime guard against out-of-bounds tensor access.
    fn evaluate_index_coordinates(&mut self, index: &HirExpression) -> AbstractRange {
        match &index.kind {
            HirExpressionKind::Array(elements) => self.evaluate_array_elements(index.id, elements),
            _ => self.evaluate(index),
        }
    }

    /// Whether a bracket index contains a range slot or is itself a range.
    fn index_contains_slice_range(&self, index: &HirExpression) -> bool {
        match &index.kind {
            HirExpressionKind::Range { .. } => true,
            HirExpressionKind::Array(elements) => elements.iter().any(|element| {
                matches!(
                    element,
                    HirArrayElement::Expr(expr)
                        if matches!(expr.kind, HirExpressionKind::Range { .. })
                )
            }),
            _ => false,
        }
    }

    /// Bound the exact row-major address arithmetic before its runtime guard.
    /// Signed coordinates may fault at runtime, but both ends of their linear
    /// address range must still fit the portable representation envelope.
    fn linear_tensor_index_range(
        &self,
        base: &HirExpression,
        index: &HirExpression,
    ) -> Option<AbstractRange> {
        if !matches!(index.kind, HirExpressionKind::Array(_)) {
            return None;
        }
        let axes = self.coords.expression_vectors.get(&index.id)?;
        let mut base_ty = base.ty?;
        while let Type::Ref(_, target) = self.env.types.get(base_ty) {
            base_ty = *target;
        }
        let dims = shape_dimensions(base_ty, self.env.types);
        if axes.is_empty()
            || axes.len() != dims.len()
            || dims.iter().any(|dim| {
                matches!(
                    self.env.types.get_index(*dim),
                    IndexExpr::Unspecified | IndexExpr::Infer(_)
                )
            })
        {
            return None;
        }
        let mut minimum_index = KernelRangeExpr::Constant(0);
        let mut maximum_index = KernelRangeExpr::Constant(0);
        for (axis, range) in axes.iter().enumerate() {
            let range = range.0.as_ref()?;
            // A full unsigned scalar is not a signed device coordinate.
            // Keep its admission closed unless a binder/guard narrows it.
            if constant(&range.maximum).is_some_and(|maximum| maximum > i128::from(i32::MAX))
                || constant(&range.minimum).is_some_and(|minimum| minimum < i128::from(i32::MIN))
            {
                return None;
            }
            let stride = dims[axis + 1..]
                .iter()
                .fold(KernelRangeExpr::Constant(1), |acc, dim| {
                    let extent = match evaluate_index_dimension(*dim, self.env.types) {
                        Ok(Some(extent)) => KernelRangeExpr::Constant(i128::from(extent)),
                        _ => KernelRangeExpr::Shape(*dim),
                    };
                    multiply(acc, extent)
                });
            minimum_index = add(
                minimum_index,
                multiply(range.minimum.clone(), stride.clone()),
            );
            maximum_index = add(maximum_index, multiply(range.maximum.clone(), stride));
        }
        Some(AbstractRange(Some(KernelValueRange {
            minimum: minimum_index,
            maximum: maximum_index,
        })))
    }
}

/// Binary output when the divisor is bounded to `[1, divisor_max]` by a
/// launch-contract parameter obligation.
fn assumed_divisor_binary_range(
    op: HirBinOp,
    left: AbstractRange,
    divisor_max: i128,
) -> AbstractRange {
    // Floor division by a positive divisor is monotone in both arguments, so
    // the endpointwise fold over `[1, divisor_max]` is exact for the quotient;
    // a floored remainder lies in `[0, divisor_max - 1]` for either numerator
    // sign.
    match (op, left.0) {
        (HirBinOp::Div, Some(lhs)) => AbstractRange(fold_quotient_endpoints(
            lhs,
            KernelRangeExpr::Constant(1),
            KernelRangeExpr::Constant(divisor_max),
        )),
        (HirBinOp::Div, None) => AbstractRange::unknown(),
        _ => AbstractRange(Some(KernelValueRange {
            minimum: KernelRangeExpr::Constant(0),
            maximum: KernelRangeExpr::Constant(divisor_max.saturating_sub(1)),
        })),
    }
}

/// Binary output when the divisor is a known-positive extent of an active
/// tensor lane domain.
fn lane_extent_divisor_binary_range(
    op: HirBinOp,
    left: AbstractRange,
    right: AbstractRange,
    extent: IndexId,
) -> AbstractRange {
    match (op, left.0.clone()) {
        (HirBinOp::Mod, _) => AbstractRange(Some(KernelValueRange {
            minimum: KernelRangeExpr::Constant(0),
            maximum: subtract(KernelRangeExpr::Shape(extent), KernelRangeExpr::Constant(1)),
        })),
        (HirBinOp::Div, Some(lhs)) => AbstractRange(Some(KernelValueRange {
            minimum: minimum(lhs.minimum, KernelRangeExpr::Constant(0)),
            maximum: maximum(lhs.maximum, KernelRangeExpr::Constant(0)),
        })),
        (HirBinOp::Div, None) => AbstractRange::unknown(),
        _ => binary_range(op, left, right),
    }
}
