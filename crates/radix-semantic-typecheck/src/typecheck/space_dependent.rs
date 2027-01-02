//! Typechecking and normalization for finite dependent space bounds (`#4421`).
//!
//! Validates spaces whose later axis domains or membership filters reference immutable
//! family value witnesses, compile-time `size` parameters, strictly earlier axes,
//! typed coordinate projections, bounded arithmetic, or zero-argument point methods
//! proved pure and deterministic by `check_space_methods`.
//!
//! Dependencies are tracked strictly by resolved binder identity ([`DefId`]).
//! Forward references and cycles are caught earlier in resolution (`E1999`) and
//! guarded here; mutable captures, nonfinite bounds, and unsupported calls are
//! rejected at their exact source spans while preserving existing scalar range diagnostics.

use super::space::{
    MembershipCarrierKind, classify_membership_binop, is_unbounded_or_nonfinite_expr,
    peel_implicit_store_wrappers, static_const_int_expr_with,
};
use super::store::StoreSite;
use super::*;
use radix_diagnostics::DiagnosticId;
use radix_hir::{
    HirArrayElement, HirExpression, HirExpressionKind, HirLiteral, HirRangeKind, HirRangeStepFact,
    HirSpaceAxis, HirSpaceConstraint, HirSpaceDecl, HirStoreKind, HirUnOp,
    visit::{HirVisitor, walk_expr},
};
use radix_lexer::{Span, Symbol};
use radix_syntax::SpaceConstraintPolarity;
use radix_types::{
    DependentAxisDomain, DependentAxisSpec, DependentSpaceSpec, IndexArithmeticError, IndexExpr,
    SpaceAxisValue, SpaceBoundBinder, SpaceBoundExpr, SpacePredicateBinOp,
    SpacePredicateProjectionStep, SpacePredicateUnOp,
};

struct EarlierAxisFinder<'a> {
    targets: &'a FxHashSet<DefId>,
    found: bool,
}

impl HirVisitor for EarlierAxisFinder<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.found {
            return;
        }
        if let HirExpressionKind::Path(def_id) = expr.kind
            && self.targets.contains(&def_id)
        {
            self.found = true;
            return;
        }
        walk_expr(self, expr);
    }
}

/// Return `true` if any axis domain in `axes` references a strictly earlier axis `DefId`.
pub(super) fn axes_have_domain_dependencies(axes: &[HirSpaceAxis]) -> bool {
    let mut earlier = FxHashSet::default();
    for axis in axes {
        if !earlier.is_empty() {
            let mut finder = EarlierAxisFinder {
                targets: &earlier,
                found: false,
            };
            finder.visit_expr(&axis.domain);
            if finder.found {
                return true;
            }
        }
        earlier.insert(axis.def_id);
    }
    false
}

enum BoundNormFail {
    NonFinite,
    RuntimeInput,
    CallForbidden,
    MethodCall(radix_hir::HirId, Symbol),
    MutationForbidden,
    UnsupportedExpr,
    Cycle(Symbol),
}

struct BoundNormEnv<'a> {
    binders: &'a FxHashMap<DefId, SpaceBoundBinder>,
    binder_types: &'a FxHashMap<DefId, TypeId>,
    later_axes: &'a FxHashMap<DefId, Symbol>,
    size_param_for_def: &'a dyn Fn(DefId) -> Option<Symbol>,
    const_int_values: &'a FxHashMap<DefId, i128>,
    is_static_const_int: &'a dyn Fn(DefId) -> bool,
    const_float_values: &'a FxHashMap<DefId, f64>,
    const_bool_values: &'a FxHashMap<DefId, bool>,
    const_text_values: &'a FxHashMap<DefId, Symbol>,
    is_variant: &'a dyn Fn(DefId) -> bool,
    is_numeric: &'a dyn Fn(&TypeTable, TypeId) -> bool,
    is_missing_symbol: &'a dyn Fn(DefId) -> bool,
    error_type: TypeId,
}

impl TypeChecker<'_> {
    /// Check and normalize a space declaration (family or non-family) whose axis domains
    /// or predicates may depend on immutable value witnesses or strictly earlier axes.
    pub(super) fn check_dependent_space_decl_spec(
        &mut self,
        space_def_id: DefId,
        _space_span: Span,
        space: &mut HirSpaceDecl,
    ) -> Option<DependentSpaceSpec> {
        if space.derived.is_some() {
            return None;
        }
        let type_params = space.type_params.clone();
        let space_name = space.name;

        self.with_space_member_scope(&type_params, |tc| {
            tc.validate_numeric_type_param_defaults(&type_params);

            tc.push_scope();
            let mut binders: FxHashMap<DefId, SpaceBoundBinder> = FxHashMap::default();
            let mut binder_types: FxHashMap<DefId, TypeId> = FxHashMap::default();
            let mut value_param_defs: FxHashSet<DefId> = FxHashSet::default();
            let mut all_valid = true;

            for (idx, param) in space.value_params.iter().enumerate() {
                tc.record_binding_name(param.def_id, param.name);
                let is_mut = matches!(param.mode, radix_hir::HirParamMode::Mut);
                tc.insert_binding_with_scalar(param.def_id, param.ty, false, is_mut);
                if is_mut {
                    tc.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::SpaceFamilyWitnessMismatch,
                        param.span,
                    );
                    all_valid = false;
                }
                binders.insert(
                    param.def_id,
                    SpaceBoundBinder::ValueParam {
                        def_id: param.def_id,
                        index: u32::try_from(idx).unwrap_or(u32::MAX),
                    },
                );
                binder_types.insert(param.def_id, param.ty);
                value_param_defs.insert(param.def_id);
            }

            let all_axis_names: Vec<(DefId, Symbol)> =
                space.axes.iter().map(|a| (a.def_id, a.name)).collect();
            let mut axis_specs = Vec::with_capacity(space.axes.len());
            let mut value_param_deps: Vec<DefId> = Vec::new();

            for (axis_idx, axis) in space.axes.iter_mut().enumerate() {
                tc.reject_tensor_edge_policy_value_type(axis.ty, axis.span);
                tc.validate_applied_policy_args(axis.ty, axis.span);
                tc.validate_point_types_in_type(axis.ty, axis.span);

                let later_axes: FxHashMap<DefId, Symbol> =
                    all_axis_names[axis_idx..].iter().copied().collect();

                if let Some(domain) = tc.check_dependent_space_axis(
                    space_name,
                    axis,
                    &binders,
                    &binder_types,
                    &later_axes,
                ) {
                    let mut deps = Vec::new();
                    domain.collect_deps(&mut deps);
                    for &dep_id in &deps {
                        if value_param_defs.contains(&dep_id) && !value_param_deps.contains(&dep_id)
                        {
                            value_param_deps.push(dep_id);
                        }
                    }
                    axis_specs.push(DependentAxisSpec {
                        def_id: axis.def_id,
                        name: axis.name,
                        order: axis.order,
                        ty: axis.ty,
                        domain,
                        deps,
                    });
                } else {
                    all_valid = false;
                }

                // Make this axis visible to strictly later axis domains and predicates.
                tc.record_binding_name(axis.def_id, axis.name);
                tc.insert_binding(axis.def_id, axis.ty);
                binders.insert(
                    axis.def_id,
                    SpaceBoundBinder::Axis {
                        def_id: axis.def_id,
                        order: axis.order,
                    },
                );
                binder_types.insert(axis.def_id, axis.ty);
            }

            if space.value_params.is_empty() && !space.methods.is_empty() {
                let _ = tc.check_space_methods(
                    space_def_id,
                    &type_params,
                    &space.axes,
                    &mut space.methods,
                );
            }

            let predicate = tc.check_and_normalize_dependent_constraints(
                &mut space.constraints,
                &binders,
                &binder_types,
            );
            tc.pop_scope();

            let predicate = predicate?;
            if !all_valid {
                return None;
            }
            let mut pred_deps = Vec::new();
            predicate.collect_deps(&mut pred_deps);
            for dep_id in pred_deps {
                if value_param_defs.contains(&dep_id) && !value_param_deps.contains(&dep_id) {
                    value_param_deps.push(dep_id);
                }
            }

            let size_param_names: Vec<Symbol> = type_params
                .iter()
                .filter(|p| p.kind == radix_syntax::GenericParamKind::Size)
                .map(|p| p.name)
                .collect();

            Some(DependentSpaceSpec {
                space_def_id,
                type_param_names: size_param_names,
                axes: axis_specs,
                predicate,
                value_param_deps,
            })
        })
    }

    fn check_dependent_space_axis(
        &mut self,
        space_name: Symbol,
        axis: &mut HirSpaceAxis,
        binders: &FxHashMap<DefId, SpaceBoundBinder>,
        binder_types: &FxHashMap<DefId, TypeId>,
        later_axes: &FxHashMap<DefId, Symbol>,
    ) -> Option<DependentAxisDomain> {
        let axis_ty = axis.ty;
        let axis_name = axis.name;
        let domain_span = axis.domain.span;
        if let Some(source_def) = self.named_space_axis_source(&axis.domain) {
            let spec = self.check_space_axis_named_domain(space_name, axis, source_def)?;
            let radix_types::SpaceAxisDomain::Space(source_ref) = spec.domain else {
                return None;
            };
            return Some(DependentAxisDomain::Space(source_ref));
        }

        let site = StoreSite::new(HirStoreKind::Element)
            .named(axis_name)
            .compile_time()
            .with_mismatch_issue(DiagnosticId::SpaceAxisElementTypeMismatch);

        match &mut axis.domain.kind {
            HirExpressionKind::Array(elements) => {
                let mut exprs = Vec::with_capacity(elements.len());
                let mut valid = axis_ty != self.error_type;
                for element in elements.iter_mut() {
                    match element {
                        HirArrayElement::Infer(span) => {
                            self.emit_axis_error(
                                DiagnosticId::SpaceAxisDomainRuntimeDependent,
                                SemanticErrorKind::TypeMismatch,
                                axis_name,
                                *span,
                            );
                            valid = false;
                        }
                        HirArrayElement::Spread(spread_expr) => {
                            self.check_expr(spread_expr);
                            self.emit_axis_error(
                                DiagnosticId::SpaceAxisDomainRuntimeDependent,
                                SemanticErrorKind::TypeMismatch,
                                axis_name,
                                spread_expr.span,
                            );
                            valid = false;
                        }
                        HirArrayElement::Expr(elem_expr) => {
                            if is_unbounded_or_nonfinite_expr(elem_expr) {
                                self.emit_axis_error(
                                    DiagnosticId::SpaceAxisDomainUnbounded,
                                    SemanticErrorKind::TypeMismatch,
                                    axis_name,
                                    elem_expr.span,
                                );
                                elem_expr.ty = Some(self.error_type);
                                valid = false;
                                continue;
                            }
                            let errors_before = self.errors.len();
                            let elem_ty = if axis_ty == self.error_type {
                                self.check_expr(elem_expr)
                            } else {
                                self.check_store_expr(elem_expr, axis_ty, site)
                            };
                            if elem_ty == self.error_type || self.errors.len() > errors_before {
                                valid = false;
                                continue;
                            }
                            if let Some(norm) = self.normalize_dependent_bound_expr(
                                elem_expr,
                                binders,
                                binder_types,
                                later_axes,
                                Some(axis_name),
                            ) {
                                exprs.push(norm);
                            } else {
                                valid = false;
                            }
                        }
                    }
                }
                let count_idx = self
                    .types
                    .intern_index(IndexExpr::Literal(elements.len() as u64));
                axis.domain.ty = Some(self.types.bounded_array(axis_ty, count_idx));
                if !valid {
                    return None;
                }
                Some(DependentAxisDomain::Values(exprs))
            }
            HirExpressionKind::Range {
                start,
                end,
                step,
                step_fact,
                kind,
                ..
            } => {
                if radix_hir::unbounded_range_direction(end).is_some() {
                    self.emit_axis_error(
                        DiagnosticId::SpaceAxisDomainUnbounded,
                        SemanticErrorKind::TypeMismatch,
                        axis_name,
                        domain_span,
                    );
                    axis.domain.ty = Some(self.error_type);
                    return None;
                }
                if axis_ty != self.error_type && !self.is_integer_step_carrier(axis_ty) {
                    self.emit_axis_error(
                        DiagnosticId::SpaceAxisRangeRequiresInteger,
                        SemanticErrorKind::TypeMismatch,
                        axis_name,
                        domain_span,
                    );
                    axis.domain.ty = Some(self.error_type);
                    return None;
                }

                let mut valid = axis_ty != self.error_type;
                let start_val = self.check_dependent_axis_range_bound(
                    start,
                    axis_ty,
                    axis_name,
                    site,
                    binders,
                    binder_types,
                    later_axes,
                );
                let end_val = self.check_dependent_axis_range_bound(
                    end,
                    axis_ty,
                    axis_name,
                    site,
                    binders,
                    binder_types,
                    later_axes,
                );
                if start_val.is_none() || end_val.is_none() {
                    valid = false;
                }

                let mut step_val: u64 = 1;
                if let Some(step_expr) = step.as_deref_mut() {
                    let step_ty = self.check_expr(step_expr);
                    let resolved_step = self.resolve_inferred_type(step_ty);
                    if resolved_step == self.error_type {
                        *step_fact = HirRangeStepFact::Unknown;
                        valid = false;
                    } else if !self.is_integer_step_carrier(resolved_step)
                        && !self.is_integer_param_type(resolved_step)
                    {
                        self.invalid_operand_types(
                            DiagnosticId::SemanticRangeStepMustBeNumeric011,
                            step_expr.span,
                        );
                        *step_fact = HirRangeStepFact::Unknown;
                        valid = false;
                    } else if let Some(v) =
                        crate::passes::typecheck::integer_range::const_int_value_resolved(
                            step_expr,
                            &self.const_values.const_int_values,
                        )
                    {
                        if v > 0 {
                            *step_fact = HirRangeStepFact::KnownPositive;
                            if let Ok(parsed) = u64::try_from(v) {
                                step_val = parsed;
                            } else {
                                self.emit_axis_arithmetic_error(
                                    axis_name,
                                    IndexArithmeticError::Overflow,
                                    step_expr.span,
                                );
                                valid = false;
                            }
                        } else {
                            *step_fact = HirRangeStepFact::KnownNonpositive;
                            self.error_id(
                                SemanticErrorKind::OperandTypesInvalid,
                                DiagnosticId::RangeStepNotPositive,
                                step_expr.span,
                            );
                            valid = false;
                        }
                    } else {
                        *step_fact = HirRangeStepFact::Unknown;
                        self.emit_axis_error(
                            DiagnosticId::SpaceAxisDomainRuntimeDependent,
                            SemanticErrorKind::TypeMismatch,
                            axis_name,
                            step_expr.span,
                        );
                        valid = false;
                    }
                } else {
                    *step_fact = HirRangeStepFact::Absent;
                }

                let range_ty = if axis_ty == self.error_type {
                    self.error_type
                } else if step_val != 1 {
                    let step_idx = self.types.intern_index(IndexExpr::Literal(step_val));
                    self.types.intervallum_with_step(axis_ty, step_idx)
                } else {
                    self.types.intervallum(axis_ty)
                };
                axis.domain.ty = Some(range_ty);

                if !valid {
                    return None;
                }
                let (Some(start_expr), Some(end_expr)) = (start_val, end_val) else {
                    return None;
                };
                Some(DependentAxisDomain::IntRange {
                    start: start_expr,
                    end: end_expr,
                    inclusive: matches!(kind, HirRangeKind::Inclusive),
                    step: step_val,
                })
            }
            _ => {
                if is_unbounded_or_nonfinite_expr(&axis.domain) {
                    self.emit_axis_error(
                        DiagnosticId::SpaceAxisDomainUnbounded,
                        SemanticErrorKind::TypeMismatch,
                        axis_name,
                        domain_span,
                    );
                    axis.domain.ty = Some(self.error_type);
                    return None;
                }
                let looks_runtime = matches!(
                    axis.domain.kind,
                    HirExpressionKind::Path(def_id) if !self.const_values.consts.contains_key(&def_id)
                ) || matches!(
                    axis.domain.kind,
                    HirExpressionKind::Call(..)
                        | HirExpressionKind::MethodCall(..)
                        | HirExpressionKind::Field(..)
                        | HirExpressionKind::Index(..)
                );
                self.check_expr(&mut axis.domain);
                let issue = if looks_runtime {
                    DiagnosticId::SpaceAxisDomainRuntimeDependent
                } else {
                    DiagnosticId::SpaceAxisDomainShapeUnsupported
                };
                self.emit_axis_error(
                    issue,
                    SemanticErrorKind::TypeMismatch,
                    axis_name,
                    domain_span,
                );
                None
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_dependent_axis_range_bound(
        &mut self,
        bound: &mut HirExpression,
        axis_ty: TypeId,
        axis_name: Symbol,
        site: StoreSite,
        binders: &FxHashMap<DefId, SpaceBoundBinder>,
        binder_types: &FxHashMap<DefId, TypeId>,
        later_axes: &FxHashMap<DefId, Symbol>,
    ) -> Option<SpaceBoundExpr> {
        if is_unbounded_or_nonfinite_expr(bound) {
            self.emit_axis_error(
                DiagnosticId::SpaceAxisDomainUnbounded,
                SemanticErrorKind::TypeMismatch,
                axis_name,
                bound.span,
            );
            bound.ty = Some(self.error_type);
            return None;
        }
        let errors_before = self.errors.len();
        let ty = if axis_ty == self.error_type {
            self.check_expr(bound)
        } else {
            self.check_store_expr(bound, axis_ty, site)
        };
        if ty == self.error_type || self.errors.len() > errors_before {
            return None;
        }
        if let Ok(val) = self.extract_static_int_axis_value(bound) {
            return Some(SpaceBoundExpr::Value(val));
        }
        match self.normalize_dependent_bound_expr(
            bound,
            binders,
            binder_types,
            later_axes,
            Some(axis_name),
        ) {
            Some(expr) => Some(expr),
            None => None,
        }
    }

    fn check_and_normalize_dependent_constraints(
        &mut self,
        constraints: &mut [HirSpaceConstraint],
        binders: &FxHashMap<DefId, SpaceBoundBinder>,
        binder_types: &FxHashMap<DefId, TypeId>,
    ) -> Option<SpaceBoundExpr> {
        let empty_later = FxHashMap::default();
        let mut clauses = Vec::with_capacity(constraints.len());
        let mut all_ok = true;
        for constraint in constraints.iter_mut() {
            let errors_before = self.errors.len();
            let pred_ty = self.check_expr(&mut constraint.predicate);
            let typecheck_ok = self.errors.len() == errors_before && pred_ty != self.error_type;
            match self.normalize_dependent_bound_expr(
                &constraint.predicate,
                binders,
                binder_types,
                &empty_later,
                None,
            ) {
                Some(normalized) => {
                    if !typecheck_ok {
                        all_ok = false;
                        continue;
                    }
                    let resolved_ty = self.resolve_inferred_type(pred_ty);
                    if !self.is_bool(resolved_ty) {
                        self.error_id(
                            SemanticErrorKind::TypeMismatch,
                            DiagnosticId::SpacePredicateNotBoolean,
                            constraint.predicate.span,
                        );
                        all_ok = false;
                        continue;
                    }
                    let clause = match constraint.polarity {
                        SpaceConstraintPolarity::With => normalized,
                        SpaceConstraintPolarity::Without => SpaceBoundExpr::not(normalized),
                    };
                    clauses.push(clause);
                }
                None => {
                    all_ok = false;
                }
            }
        }
        all_ok.then(|| SpaceBoundExpr::conjunction(clauses))
    }

    fn normalize_dependent_bound_expr(
        &mut self,
        expr: &HirExpression,
        binders: &FxHashMap<DefId, SpaceBoundBinder>,
        binder_types: &FxHashMap<DefId, TypeId>,
        later_axes: &FxHashMap<DefId, Symbol>,
        axis_diag_name: Option<Symbol>,
    ) -> Option<SpaceBoundExpr> {
        let mut numeric_tys = FxHashSet::default();
        self.collect_predicate_cmp_numeric_tys_expr(expr, &mut numeric_tys);
        let mut failures: Vec<(BoundNormFail, Span)> = Vec::new();
        let error_type = self.error_type;
        let result = normalize_bound_expr_with(
            expr,
            self.types,
            &BoundNormEnv {
                binders,
                binder_types,
                later_axes,
                size_param_for_def: &|def_id| self.fn_scope.size_params.name_for_def(def_id),
                const_int_values: &self.const_values.const_int_values,
                is_static_const_int: &|def_id| {
                    (self.const_values.module_const_ints.contains(&def_id)
                        || self.const_values.compile_time_locals.contains(&def_id))
                        && self.const_values.const_int_values.contains_key(&def_id)
                },
                const_float_values: &self.const_values.const_float_values,
                const_bool_values: &self.const_values.const_bool_values,
                const_text_values: &self.const_values.const_text_values,
                is_variant: &|def_id| self.variants.variant_parent.contains_key(&def_id),
                is_numeric: &|_, ty| numeric_tys.contains(&ty),
                is_missing_symbol: &|def_id| self.resolver.get_symbol(def_id).is_none(),
                error_type,
            },
            &mut |fail, span| failures.push((fail, span)),
        );
        for (fail, span) in failures {
            match (fail, axis_diag_name) {
                (BoundNormFail::Cycle(name), _) => {
                    let display = self.member_display_name(name);
                    self.error_id_with_args(
                        SemanticErrorKind::CircularDependency,
                        DiagnosticId::SpaceDerivedCycle,
                        span,
                        &[("name", display)],
                    );
                }
                (BoundNormFail::NonFinite, Some(axis_name)) => {
                    self.emit_axis_error(
                        DiagnosticId::SpaceAxisDomainUnbounded,
                        SemanticErrorKind::TypeMismatch,
                        axis_name,
                        span,
                    );
                }
                (BoundNormFail::NonFinite, None) => {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::SpacePredicateUnsupportedExpr,
                        span,
                    );
                }
                (_, Some(axis_name)) => {
                    self.emit_axis_error(
                        DiagnosticId::SpaceAxisDomainRuntimeDependent,
                        SemanticErrorKind::TypeMismatch,
                        axis_name,
                        span,
                    );
                }
                (BoundNormFail::RuntimeInput, None) => {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::SpacePredicateRuntimeInput,
                        span,
                    );
                }
                (BoundNormFail::CallForbidden, None) => {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::SpacePredicateCallForbidden,
                        span,
                    );
                }
                (BoundNormFail::MethodCall(hir_id, name), None) => {
                    let is_inclusion_glyph = self.glyph_ids.contains(&hir_id)
                        && self
                            .interner
                            .and_then(|i| super::ops::InclusionOp::from_marker(i.resolve(name)))
                            .is_some();
                    let id = if is_inclusion_glyph {
                        DiagnosticId::SpacePredicateUnsupportedExpr
                    } else {
                        DiagnosticId::SpacePredicateCallForbidden
                    };
                    self.error_id(SemanticErrorKind::TypeMismatch, id, span);
                }
                (BoundNormFail::MutationForbidden, None) => {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::SpacePredicateMutationForbidden,
                        span,
                    );
                }
                (BoundNormFail::UnsupportedExpr, None) => {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::SpacePredicateUnsupportedExpr,
                        span,
                    );
                }
            }
        }
        result.ok()
    }
}

enum NormalizedBoundCarrier {
    Range {
        start: SpaceBoundExpr,
        end: SpaceBoundExpr,
        inclusive: bool,
        step: u64,
    },
    List(Vec<SpaceBoundExpr>),
}

fn normalize_bound_membership_carrier(
    carrier: &HirExpression,
    carrier_kind: MembershipCarrierKind,
    types: &mut TypeTable,
    env: &BoundNormEnv<'_>,
    report: &mut dyn FnMut(BoundNormFail, Span),
) -> Result<NormalizedBoundCarrier, ()> {
    let carrier_inner = peel_implicit_store_wrappers(carrier);
    match &carrier_inner.kind {
        HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } if !matches!(carrier_kind, MembershipCarrierKind::ArrayOnly) => {
            if radix_hir::unbounded_range_direction(end).is_some() {
                report(BoundNormFail::NonFinite, end.span);
                return Err(());
            }
            let start_res = normalize_bound_expr_with(start, types, env, report);
            let end_res = normalize_bound_expr_with(end, types, env, report);
            let step_val = if let Some(step_expr) = step.as_deref() {
                if let Some(v) = static_const_int_expr_with(
                    step_expr,
                    env.const_int_values,
                    env.is_static_const_int,
                ) && let Ok(parsed) = u64::try_from(v)
                    && parsed > 0
                {
                    Ok(parsed)
                } else {
                    report(BoundNormFail::RuntimeInput, step_expr.span);
                    Err(())
                }
            } else {
                Ok(1)
            };
            match (start_res, end_res, step_val) {
                (Ok(start), Ok(end), Ok(step)) => Ok(NormalizedBoundCarrier::Range {
                    start,
                    end,
                    inclusive: matches!(kind, HirRangeKind::Inclusive),
                    step,
                }),
                _ => Err(()),
            }
        }
        HirExpressionKind::Array(elements)
            if !matches!(carrier_kind, MembershipCarrierKind::RangeOnly) =>
        {
            let mut out = Vec::with_capacity(elements.len());
            let mut ok = true;
            for element in elements {
                match element {
                    HirArrayElement::Expr(elem_expr) => {
                        match normalize_bound_expr_with(elem_expr, types, env, report) {
                            Ok(norm) => out.push(norm),
                            Err(()) => ok = false,
                        }
                    }
                    HirArrayElement::Spread(spread_expr) => {
                        report(BoundNormFail::RuntimeInput, spread_expr.span);
                        ok = false;
                    }
                    HirArrayElement::Infer(span) => {
                        report(BoundNormFail::UnsupportedExpr, *span);
                        ok = false;
                    }
                }
            }
            if ok {
                Ok(NormalizedBoundCarrier::List(out))
            } else {
                Err(())
            }
        }
        HirExpressionKind::Path(_) => {
            report(BoundNormFail::RuntimeInput, carrier_inner.span);
            Err(())
        }
        _ => {
            report(BoundNormFail::UnsupportedExpr, carrier_inner.span);
            Err(())
        }
    }
}

fn normalize_bound_expr_with(
    expr: &HirExpression,
    types: &mut TypeTable,
    env: &BoundNormEnv<'_>,
    report: &mut dyn FnMut(BoundNormFail, Span),
) -> Result<SpaceBoundExpr, ()> {
    let inner = peel_implicit_store_wrappers(expr);
    if is_unbounded_or_nonfinite_expr(inner) {
        report(BoundNormFail::NonFinite, inner.span);
        return Err(());
    }
    match &inner.kind {
        HirExpressionKind::Literal(lit) => match lit {
            HirLiteral::Int(v) | HirLiteral::IntText { value: v, .. } => {
                Ok(SpaceBoundExpr::Value(SpaceAxisValue::Int(i128::from(*v))))
            }
            HirLiteral::BigInt(digits) => {
                let Some(val) =
                    radix_types::big_literal::parse_big_literal(digits).and_then(|m| m.to_i128())
                else {
                    report(BoundNormFail::UnsupportedExpr, inner.span);
                    return Err(());
                };
                Ok(SpaceBoundExpr::Value(SpaceAxisValue::Int(val)))
            }
            HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. } => {
                if v.is_finite() {
                    Ok(SpaceBoundExpr::Value(SpaceAxisValue::FloatBits(
                        SpaceAxisValue::canonical_f64_bits(*v),
                    )))
                } else {
                    report(BoundNormFail::NonFinite, inner.span);
                    Err(())
                }
            }
            HirLiteral::Bool(b) => Ok(SpaceBoundExpr::Value(SpaceAxisValue::Bool(*b))),
            HirLiteral::String(sym) | HirLiteral::Ascii(sym) => {
                Ok(SpaceBoundExpr::Value(SpaceAxisValue::Text(*sym)))
            }
            HirLiteral::Nil => Ok(SpaceBoundExpr::Value(SpaceAxisValue::Nil)),
            HirLiteral::Infinity | HirLiteral::NaN => {
                report(BoundNormFail::NonFinite, inner.span);
                Err(())
            }
            HirLiteral::Bytes(_) | HirLiteral::JsonValue(_) | HirLiteral::Regex(..) => {
                report(BoundNormFail::UnsupportedExpr, inner.span);
                Err(())
            }
        },
        HirExpressionKind::Path(def_id) => {
            if let Some(&binder) = env.binders.get(def_id) {
                Ok(SpaceBoundExpr::Binder(binder))
            } else if let Some(&name) = env.later_axes.get(def_id) {
                report(BoundNormFail::Cycle(name), inner.span);
                Err(())
            } else if let Some(param_name) = (env.size_param_for_def)(*def_id) {
                let idx = types.intern_index(IndexExpr::Param(param_name));
                Ok(SpaceBoundExpr::Value(SpaceAxisValue::SizeExpr(idx)))
            } else if (env.is_static_const_int)(*def_id)
                && let Some(&val) = env.const_int_values.get(def_id)
            {
                Ok(SpaceBoundExpr::Value(SpaceAxisValue::Int(val)))
            } else if let Some(&f) = env.const_float_values.get(def_id) {
                if f.is_finite() {
                    Ok(SpaceBoundExpr::Value(SpaceAxisValue::FloatBits(
                        SpaceAxisValue::canonical_f64_bits(f),
                    )))
                } else {
                    report(BoundNormFail::NonFinite, inner.span);
                    Err(())
                }
            } else if let Some(&b) = env.const_bool_values.get(def_id) {
                Ok(SpaceBoundExpr::Value(SpaceAxisValue::Bool(b)))
            } else if let Some(&sym) = env.const_text_values.get(def_id) {
                Ok(SpaceBoundExpr::Value(SpaceAxisValue::Text(sym)))
            } else if (env.is_variant)(*def_id) {
                Ok(SpaceBoundExpr::Value(SpaceAxisValue::EnumVariant(*def_id)))
            } else {
                if !(inner.ty == Some(env.error_type) && (env.is_missing_symbol)(*def_id)) {
                    report(BoundNormFail::RuntimeInput, inner.span);
                }
                Err(())
            }
        }
        HirExpressionKind::Unary(op, operand) => {
            if *op == HirUnOp::Neg
                && let Some(val) =
                    static_const_int_expr_with(inner, env.const_int_values, env.is_static_const_int)
            {
                return Ok(SpaceBoundExpr::Value(SpaceAxisValue::Int(val)));
            }
            let pred_op = match op {
                HirUnOp::Not => SpacePredicateUnOp::Not,
                HirUnOp::Neg => SpacePredicateUnOp::Neg,
                HirUnOp::BitNot => SpacePredicateUnOp::BitNot,
            };
            let op_expr = normalize_bound_expr_with(operand, types, env, report)?;
            Ok(SpaceBoundExpr::Unary {
                op: pred_op,
                operand: Box::new(op_expr),
            })
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            if let Some((probe, carrier, negated, carrier_kind, is_reverse)) =
                classify_membership_binop(*op, lhs, rhs)
            {
                let (value_res, carrier_res) = if is_reverse {
                    let c = normalize_bound_membership_carrier(
                        carrier,
                        carrier_kind,
                        types,
                        env,
                        report,
                    );
                    let v = normalize_bound_expr_with(probe, types, env, report);
                    (v, c)
                } else {
                    let v = normalize_bound_expr_with(probe, types, env, report);
                    let c = normalize_bound_membership_carrier(
                        carrier,
                        carrier_kind,
                        types,
                        env,
                        report,
                    );
                    (v, c)
                };
                return match (value_res, carrier_res) {
                    (
                        Ok(value),
                        Ok(NormalizedBoundCarrier::Range {
                            start,
                            end,
                            inclusive,
                            step,
                        }),
                    ) => Ok(SpaceBoundExpr::InRange {
                        value: Box::new(value),
                        start: Box::new(start),
                        end: Box::new(end),
                        inclusive,
                        step,
                        negated,
                    }),
                    (Ok(value), Ok(NormalizedBoundCarrier::List(elements))) => {
                        Ok(SpaceBoundExpr::InList {
                            value: Box::new(value),
                            elements,
                            negated,
                        })
                    }
                    _ => Err(()),
                };
            }

            let lhs_res = normalize_bound_expr_with(lhs, types, env, report);
            let rhs_res = normalize_bound_expr_with(rhs, types, env, report);
            let (l, r) = match (lhs_res, rhs_res) {
                (Ok(l), Ok(r)) => (l, r),
                _ => return Err(()),
            };
            let pred_op = match op {
                HirBinOp::And => SpacePredicateBinOp::And,
                HirBinOp::Or => SpacePredicateBinOp::Or,
                HirBinOp::Add => SpacePredicateBinOp::Add,
                HirBinOp::Sub => SpacePredicateBinOp::Sub,
                HirBinOp::Mul => SpacePredicateBinOp::Mul,
                HirBinOp::Div => SpacePredicateBinOp::Div,
                HirBinOp::TrueDiv => SpacePredicateBinOp::TrueDiv,
                HirBinOp::Mod => SpacePredicateBinOp::Mod,
                HirBinOp::BitAnd => SpacePredicateBinOp::BitAnd,
                HirBinOp::BitOr => SpacePredicateBinOp::BitOr,
                HirBinOp::BitXor => SpacePredicateBinOp::BitXor,
                HirBinOp::Shl => SpacePredicateBinOp::Shl,
                HirBinOp::Shr => SpacePredicateBinOp::Shr,
                HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq | HirBinOp::Is => {
                    SpacePredicateBinOp::Eq
                }
                HirBinOp::NotEq
                | HirBinOp::StrictNotEq
                | HirBinOp::ApproxNotEq
                | HirBinOp::IsNot => SpacePredicateBinOp::NotEq,
                HirBinOp::Lt | HirBinOp::LtEq | HirBinOp::Gt | HirBinOp::GtEq => {
                    let lhs_numeric = lhs.ty.is_some_and(|ty| (env.is_numeric)(types, ty));
                    let rhs_numeric = rhs.ty.is_some_and(|ty| (env.is_numeric)(types, ty));
                    if !lhs_numeric || !rhs_numeric {
                        report(BoundNormFail::UnsupportedExpr, inner.span);
                        return Err(());
                    }
                    match op {
                        HirBinOp::Lt => SpacePredicateBinOp::Lt,
                        HirBinOp::LtEq => SpacePredicateBinOp::LtEq,
                        HirBinOp::Gt => SpacePredicateBinOp::Gt,
                        HirBinOp::GtEq => SpacePredicateBinOp::GtEq,
                        _ => {
                            report(BoundNormFail::UnsupportedExpr, inner.span);
                            return Err(());
                        }
                    }
                }
                _ => {
                    report(BoundNormFail::UnsupportedExpr, inner.span);
                    return Err(());
                }
            };
            Ok(SpaceBoundExpr::Binary {
                op: pred_op,
                lhs: Box::new(l),
                rhs: Box::new(r),
            })
        }
        HirExpressionKind::Call(..) => {
            report(BoundNormFail::CallForbidden, inner.span);
            Err(())
        }
        HirExpressionKind::Field(..) | HirExpressionKind::MethodCall(..) => {
            normalize_bound_projection_with(inner, types, env, report)
        }
        HirExpressionKind::Assign(..)
        | HirExpressionKind::ConversionAssign { .. }
        | HirExpressionKind::ShapedConversionAssign(_)
        | HirExpressionKind::CopyInto { .. }
        | HirExpressionKind::SinkInto { .. } => {
            report(BoundNormFail::MutationForbidden, inner.span);
            Err(())
        }
        HirExpressionKind::ReadLine
        | HirExpressionKind::Index(..)
        | HirExpressionKind::OptionalChain(..)
        | HirExpressionKind::NonNull(..)
        | HirExpressionKind::Ref(..)
        | HirExpressionKind::Deref(..) => {
            report(BoundNormFail::RuntimeInput, inner.span);
            Err(())
        }
        HirExpressionKind::Error => Err(()),
        _ => {
            report(BoundNormFail::UnsupportedExpr, inner.span);
            Err(())
        }
    }
}

fn normalize_bound_projection_with(
    outer: &HirExpression,
    types: &TypeTable,
    env: &BoundNormEnv<'_>,
    report: &mut dyn FnMut(BoundNormFail, Span),
) -> Result<SpaceBoundExpr, ()> {
    enum RawStep {
        Field {
            name: Symbol,
            span: Span,
            ty: Option<TypeId>,
        },
        Method {
            name: Symbol,
            hir_id: radix_hir::HirId,
            span: Span,
            ty: Option<TypeId>,
            has_args_or_type_args: bool,
        },
    }

    let report_outer = |report: &mut dyn FnMut(BoundNormFail, Span)| match &outer.kind {
        HirExpressionKind::MethodCall(_, name, _, _, _) => {
            report(BoundNormFail::MethodCall(outer.id, *name), outer.span);
        }
        _ => {
            report(BoundNormFail::RuntimeInput, outer.span);
        }
    };

    let mut raw_steps = Vec::new();
    let mut cursor = outer;
    loop {
        match &cursor.kind {
            HirExpressionKind::Field(object, name) => {
                raw_steps.push(RawStep::Field {
                    name: *name,
                    span: cursor.span,
                    ty: cursor.ty,
                });
                cursor = peel_implicit_store_wrappers(object);
            }
            HirExpressionKind::MethodCall(receiver, name, type_args, args, _) => {
                raw_steps.push(RawStep::Method {
                    name: *name,
                    hir_id: cursor.id,
                    span: cursor.span,
                    ty: cursor.ty,
                    has_args_or_type_args: !args.is_empty() || !type_args.is_empty(),
                });
                cursor = peel_implicit_store_wrappers(receiver);
            }
            _ => break,
        }
    }

    let HirExpressionKind::Path(root_def) = &cursor.kind else {
        report_outer(report);
        return Err(());
    };
    if let Some(&name) = env.later_axes.get(root_def) {
        report(BoundNormFail::Cycle(name), cursor.span);
        return Err(());
    }
    let Some(&binder) = env.binders.get(root_def) else {
        report_outer(report);
        return Err(());
    };

    raw_steps.reverse();
    let mut current_ty = env.binder_types.get(root_def).copied().or(cursor.ty);
    let mut steps = Vec::with_capacity(raw_steps.len());
    for raw_step in raw_steps {
        let Some(ty) = current_ty else {
            report_outer(report);
            return Err(());
        };
        if ty == env.error_type {
            return Err(());
        }
        let (_, payload) = types.peel_access_marker(ty);
        let Type::Point(space_ref) = types.get(payload).clone() else {
            match raw_step {
                RawStep::Method {
                    name,
                    hir_id,
                    span,
                    ty: step_ty,
                    ..
                } => {
                    if step_ty != Some(env.error_type) {
                        report(BoundNormFail::MethodCall(hir_id, name), span);
                    }
                }
                RawStep::Field {
                    span, ty: step_ty, ..
                } => {
                    if step_ty != Some(env.error_type) {
                        report(BoundNormFail::RuntimeInput, span);
                    }
                }
            }
            return Err(());
        };
        let Some(domain) = types
            .resolve_space_ref_domain_readonly(&space_ref)
            .ok()
            .flatten()
            .or_else(|| types.space_ref_base_domain(&space_ref).cloned())
        else {
            match raw_step {
                RawStep::Method {
                    name,
                    hir_id,
                    span,
                    ty: step_ty,
                    ..
                } => {
                    if step_ty != Some(env.error_type) {
                        report(BoundNormFail::MethodCall(hir_id, name), span);
                    }
                }
                RawStep::Field {
                    span, ty: step_ty, ..
                } => {
                    if step_ty != Some(env.error_type) {
                        report(BoundNormFail::RuntimeInput, span);
                    }
                }
            }
            return Err(());
        };
        match raw_step {
            RawStep::Field {
                name,
                span,
                ty: step_ty,
            } => {
                let Some(inner_axis) = domain.axis(name) else {
                    if step_ty != Some(env.error_type) {
                        let fail = if domain.method(name).is_some() {
                            BoundNormFail::UnsupportedExpr
                        } else {
                            BoundNormFail::RuntimeInput
                        };
                        report(fail, span);
                    }
                    return Err(());
                };
                steps.push(SpacePredicateProjectionStep::Axis {
                    order: inner_axis.order,
                    name,
                });
                current_ty = Some(inner_axis.ty);
            }
            RawStep::Method {
                name,
                hir_id,
                span,
                ty: step_ty,
                has_args_or_type_args,
            } => {
                if has_args_or_type_args {
                    report(BoundNormFail::MethodCall(hir_id, name), span);
                    return Err(());
                }
                let Some(method) = domain.method(name) else {
                    if step_ty != Some(env.error_type) {
                        report(BoundNormFail::MethodCall(hir_id, name), span);
                    }
                    return Err(());
                };
                steps.push(SpacePredicateProjectionStep::Method {
                    order: method.order,
                    name,
                });
                current_ty = Some(method.return_ty);
            }
        }
    }

    let Some(final_ty) = current_ty else {
        report_outer(report);
        return Err(());
    };
    Ok(SpaceBoundExpr::Projection {
        binder,
        steps,
        ty: final_ty,
    })
}
