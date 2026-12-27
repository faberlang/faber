//! Typechecking and specialization for computational space (`spatium`) axis domains.
//!
//! Validates finite literal lists (`[2, 4, 8]`) and bounded integer ranges
//! (`0 ‥ Side`, `1 … N`), checks coordinate values against each axis's declared
//! type using ordinary store/numeric rules, rejects duplicate coordinates as soon
//! as statically known (at declaration or specialization time), rejects unbounded
//! (`∞`) and runtime-dependent definitions, and populates [`TypeTable::space_domains`]
//! in axis declaration order for downstream passes.

use super::store::StoreSite;
#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_diagnostics::DiagnosticId;
use radix_hir::{
    HirArrayElement, HirExpression, HirExpressionKind, HirLiteral, HirRangeKind, HirRangeStepFact,
    HirSpaceAxis, HirSpaceDecl, HirSpaceExpr, HirSpaceExprKind, HirSpaceMethod, HirStoreKind,
    HirUnOp,
};
use radix_lexer::{Span, Symbol};
use radix_types::{
    IndexArithmeticError, IndexExpr, IndexId, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue,
    SpaceDomainSpec, SpaceMethodSpec, SpaceRef, SpaceSpecializeError, add_index_terms,
    divide_index_exact, scale_index, subtract_index_terms,
};

enum StaticValueError {
    Unbounded,
    RuntimeDependent,
    Arithmetic(IndexArithmeticError),
}

impl TypeChecker<'_> {
    /// Execute `body` inside a `spatium` declaration's generic parameter scope,
    /// restoring the enclosing function/member generic scope on exit.
    pub(crate) fn with_space_member_scope<T>(
        &mut self,
        space_type_params: &[radix_hir::HirTypeParam],
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let numeric_params = super::item::numeric_type_param_families(space_type_params);
        let width_params = super::item::width_params(space_type_params, &[]);
        let prev_numeric = self.fn_scope.enter_numeric_params(numeric_params);
        let prev_width = self.fn_scope.enter_width_params(width_params);
        let prev_size_params = std::mem::take(&mut self.fn_scope.size_params);
        self.fn_scope.size_params = SizeParamContext::from_type_params(space_type_params);
        let result = body(self);
        self.fn_scope.size_params = prev_size_params;
        self.fn_scope.enter_width_params(prev_width);
        self.fn_scope.restore_numeric_params(prev_numeric);
        result
    }

    /// Check a non-derived `spatium` declaration's finite axes and expression-only
    /// methods, then record its [`SpaceDomainSpec`] on [`TypeTable::space_domains`].
    pub(crate) fn check_base_space_decl(&mut self, space_def_id: DefId, space: &mut HirSpaceDecl) {
        if space.derived.is_some() {
            return;
        }
        let type_params = space.type_params.clone();
        let space_name = space.name;
        self.with_space_member_scope(&type_params, |tc| {
            tc.validate_numeric_type_param_defaults(&type_params);
            let mut axis_specs = Vec::with_capacity(space.axes.len());
            let mut all_valid = true;
            for axis in &mut space.axes {
                tc.reject_tensor_edge_policy_value_type(axis.ty, axis.span);
                tc.validate_applied_policy_args(axis.ty, axis.span);
                tc.validate_point_types_in_type(axis.ty, axis.span);
                if let Some(spec) = tc.check_space_axis(space_name, axis) {
                    axis_specs.push(spec);
                } else {
                    all_valid = false;
                }
            }
            let method_specs =
                tc.check_space_methods(&type_params, &space.axes, &mut space.methods);
            if all_valid {
                let spec = SpaceDomainSpec {
                    space_def_id,
                    type_param_names: type_params.iter().map(|p| p.name).collect(),
                    axes: axis_specs,
                    methods: method_specs,
                };
                tc.types.register_space_domain(space_def_id, spec);
            }
        });
    }

    /// Try to specialize and register a derived `spatium` declaration (`spatium S = expr`).
    ///
    /// Returns `true` if the derived base is ready (either specialized successfully or errored),
    /// or `false` if its base space has not been checked/registered yet in this pass.
    pub(crate) fn try_check_derived_space_decl(
        &mut self,
        space_def_id: DefId,
        space: &mut HirSpaceDecl,
        final_pass: bool,
    ) -> bool {
        let Some(derived) = &space.derived else {
            return true;
        };
        if !final_pass && !self.space_expr_bases_ready(derived) {
            return false;
        }
        let type_params = space.type_params.clone();
        let space_name = space.name;
        self.with_space_member_scope(&type_params, |tc| {
            tc.validate_numeric_type_param_defaults(&type_params);
            if let Some(space_ref) = hir_space_expr_to_space_ref(derived) {
                match tc.types.resolve_space_ref_domain(&space_ref) {
                    Ok(Some(mut spec)) => {
                        spec.space_def_id = space_def_id;
                        spec.type_param_names = type_params.iter().map(|p| p.name).collect();
                        tc.types.register_space_domain(space_def_id, spec);
                    }
                    Ok(None) => {}
                    Err(err) => {
                        tc.emit_space_specialize_error(Some(space_name), &err, derived.span);
                    }
                }
            }
        });
        true
    }

    fn space_expr_bases_ready(&self, expr: &HirSpaceExpr) -> bool {
        match &expr.kind {
            HirSpaceExprKind::Named {
                def_id: Some(def_id),
                ..
            } => {
                // Only wait on local spaces that are not yet registered; imported spaces
                // without domain metadata are immediately ready.
                !self.resolver.space_metadata(*def_id).is_some_and(|meta| {
                    meta.is_derived && !self.types.space_domains.contains_key(def_id)
                })
            }
            HirSpaceExprKind::Named { def_id: None, .. } => true,
            HirSpaceExprKind::Paren(inner)
            | HirSpaceExprKind::Specialize { base: inner, .. }
            | HirSpaceExprKind::Refine { base: inner, .. } => self.space_expr_bases_ready(inner),
            HirSpaceExprKind::Binary { left, right, .. } => {
                self.space_expr_bases_ready(left) && self.space_expr_bases_ready(right)
            }
        }
    }

    /// Validate any [`Type::Point`] references nested inside `ty`, including specialized
    /// parameterized domains (`Patch<size 8>`, `Patch<size 16>`, etc.).
    pub(crate) fn validate_point_types_in_type(&mut self, ty: TypeId, span: Span) {
        let mut seen = FxHashSet::default();
        self.validate_point_types_inner(ty, span, &mut seen);
    }

    fn validate_point_types_inner(&mut self, ty: TypeId, span: Span, seen: &mut FxHashSet<TypeId>) {
        let resolved = self.resolve_inferred_type(ty);
        if !seen.insert(resolved) {
            return;
        }
        let cloned = self.types.get(resolved).clone();
        match cloned {
            Type::Point(space_ref) => {
                self.validate_space_ref(&space_ref, span);
            }
            Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::Queue(inner)
            | Type::BoundedQueue { element: inner, .. }
            | Type::Stack(inner)
            | Type::BoundedStack { element: inner, .. }
            | Type::Heap { element: inner, .. }
            | Type::Atomic(inner)
            | Type::Complex(inner)
            | Type::Range(inner, _)
            | Type::Set(inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Option(inner)
            | Type::Alias(_, inner)
            | Type::Ref(_, inner)
            | Type::Tensor(inner, _)
            | Type::Vector(inner, _)
            | Type::Matrix(inner, _)
            | Type::Sparse(inner, _) => {
                self.validate_point_types_inner(inner, span, seen);
            }
            Type::Map(k, v)
            | Type::Ledger(k, v)
            | Type::PromiseFailable(k, v)
            | Type::AsyncCursor(k, v) => {
                self.validate_point_types_inner(k, span, seen);
                self.validate_point_types_inner(v, span, seen);
            }
            Type::Tuple(items) | Type::Union(items) | Type::Intersection(items) => {
                for item in items {
                    self.validate_point_types_inner(item, span, seen);
                }
            }
            Type::Record(fields) => {
                for (_, field_ty) in fields {
                    self.validate_point_types_inner(field_ty, span, seen);
                }
            }
            Type::Func(sig) => {
                for param in sig.params {
                    self.validate_point_types_inner(param.ty, span, seen);
                }
                self.validate_point_types_inner(sig.ret, span, seen);
                if let Some(err) = sig.err {
                    self.validate_point_types_inner(err, span, seen);
                }
            }
            Type::Applied(base, args) => {
                self.validate_point_types_inner(base, span, seen);
                for arg in args {
                    if let radix_types::AppliedArg::Type(arg_ty) = arg {
                        self.validate_point_types_inner(arg_ty, span, seen);
                    }
                }
            }
            _ => {}
        }
    }

    /// Validate specialization of a [`SpaceRef`] inside `Type::Point` or `PointConstruct`.
    pub(crate) fn validate_space_ref(&mut self, space_ref: &SpaceRef, span: Span) {
        if let Err(err) = self.types.resolve_space_ref_domain(space_ref) {
            self.emit_space_specialize_error(None, &err, span);
        }
    }

    /// Validate specialization of a [`HirSpaceExpr`] (used in `PointConstruct`).
    #[allow(dead_code)]
    pub(crate) fn validate_hir_space_expr(&mut self, space: &HirSpaceExpr) {
        if let Some(space_ref) = hir_space_expr_to_space_ref(space) {
            self.validate_space_ref(&space_ref, space.span);
        }
    }

    /// Check one statically declared [`HirSpaceAxis`] domain against its declared type.
    fn check_space_axis(
        &mut self,
        _space_name: Symbol,
        axis: &mut HirSpaceAxis,
    ) -> Option<SpaceAxisSpec> {
        let axis_ty = axis.ty;
        let axis_name = axis.name;
        let domain_span = axis.domain.span;
        let site = StoreSite::new(HirStoreKind::Element)
            .named(axis_name)
            .compile_time()
            .with_mismatch_issue(DiagnosticId::SpaceAxisElementTypeMismatch);

        match &mut axis.domain.kind {
            HirExpressionKind::Array(elements) => {
                let mut values = Vec::with_capacity(elements.len());
                let mut value_spans = Vec::with_capacity(elements.len());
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
                            match self.extract_static_axis_value(elem_expr, axis_ty) {
                                Ok(val) => {
                                    values.push(val);
                                    value_spans.push(elem_expr.span);
                                }
                                Err(StaticValueError::Unbounded) => {
                                    self.emit_axis_error(
                                        DiagnosticId::SpaceAxisDomainUnbounded,
                                        SemanticErrorKind::TypeMismatch,
                                        axis_name,
                                        elem_expr.span,
                                    );
                                    valid = false;
                                }
                                Err(StaticValueError::RuntimeDependent) => {
                                    self.emit_axis_error(
                                        DiagnosticId::SpaceAxisDomainRuntimeDependent,
                                        SemanticErrorKind::TypeMismatch,
                                        axis_name,
                                        elem_expr.span,
                                    );
                                    valid = false;
                                }
                                Err(StaticValueError::Arithmetic(arith)) => {
                                    self.emit_axis_arithmetic_error(
                                        axis_name,
                                        arith,
                                        elem_expr.span,
                                    );
                                    valid = false;
                                }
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

                let domain = SpaceAxisDomain::Values(values);
                if let Some((dup_idx, dup_val)) = domain.find_static_duplicate(self.types) {
                    let dup_span = value_spans.get(dup_idx).copied().unwrap_or(domain_span);
                    self.emit_duplicate_axis_coordinate(axis_name, &dup_val, dup_span);
                    return None;
                }

                let extent = match domain.compute_extent(self.types) {
                    Ok(extent) => extent,
                    Err(arith) => {
                        self.emit_axis_arithmetic_error(axis_name, arith, domain_span);
                        return None;
                    }
                };
                let requires_runtime_uniqueness_check = domain.has_symbolic_list_values();
                Some(SpaceAxisSpec {
                    def_id: axis.def_id,
                    name: axis_name,
                    order: axis.order,
                    ty: axis_ty,
                    domain,
                    extent,
                    requires_runtime_uniqueness_check,
                })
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
                let start_val = self.check_axis_range_bound(start, axis_ty, axis_name, site);
                let end_val = self.check_axis_range_bound(end, axis_ty, axis_name, site);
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
                let (Some(start_val), Some(end_val)) = (start_val, end_val) else {
                    return None;
                };
                let domain = SpaceAxisDomain::IntRange {
                    start: start_val,
                    end: end_val,
                    inclusive: matches!(kind, HirRangeKind::Inclusive),
                    step: step_val,
                };
                let extent = match domain.compute_extent(self.types) {
                    Ok(extent) => extent,
                    Err(arith) => {
                        self.emit_axis_arithmetic_error(axis_name, arith, domain_span);
                        return None;
                    }
                };
                Some(SpaceAxisSpec {
                    def_id: axis.def_id,
                    name: axis_name,
                    order: axis.order,
                    ty: axis_ty,
                    domain,
                    extent,
                    requires_runtime_uniqueness_check: false,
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
                    HirExpressionKind::Path(_)
                        | HirExpressionKind::Call(..)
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

    fn check_axis_range_bound(
        &mut self,
        bound: &mut HirExpression,
        axis_ty: TypeId,
        axis_name: Symbol,
        site: StoreSite,
    ) -> Option<SpaceAxisValue> {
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
        match self.extract_static_int_axis_value(bound) {
            Ok(val) => Some(val),
            Err(StaticValueError::Unbounded) => {
                self.emit_axis_error(
                    DiagnosticId::SpaceAxisDomainUnbounded,
                    SemanticErrorKind::TypeMismatch,
                    axis_name,
                    bound.span,
                );
                None
            }
            Err(StaticValueError::RuntimeDependent) => {
                self.emit_axis_error(
                    DiagnosticId::SpaceAxisDomainRuntimeDependent,
                    SemanticErrorKind::TypeMismatch,
                    axis_name,
                    bound.span,
                );
                None
            }
            Err(StaticValueError::Arithmetic(arith)) => {
                self.emit_axis_arithmetic_error(axis_name, arith, bound.span);
                None
            }
        }
    }

    fn extract_static_axis_value(
        &mut self,
        expr: &HirExpression,
        axis_ty: TypeId,
    ) -> Result<SpaceAxisValue, StaticValueError> {
        let inner = peel_implicit_store_wrappers(expr);
        if self.is_integer_step_carrier(axis_ty) {
            return self.extract_static_int_axis_value(inner);
        }
        match &inner.kind {
            HirExpressionKind::Literal(HirLiteral::Infinity | HirLiteral::NaN) => {
                Err(StaticValueError::Unbounded)
            }
            HirExpressionKind::Unary(HirUnOp::Neg, operand)
                if matches!(
                    operand.kind,
                    HirExpressionKind::Literal(HirLiteral::Infinity)
                ) =>
            {
                Err(StaticValueError::Unbounded)
            }
            HirExpressionKind::Literal(
                HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. },
            ) => {
                if v.is_finite() {
                    Ok(SpaceAxisValue::FloatBits(
                        SpaceAxisValue::canonical_f64_bits(*v),
                    ))
                } else {
                    Err(StaticValueError::Unbounded)
                }
            }
            HirExpressionKind::Unary(HirUnOp::Neg, operand) => match &operand.kind {
                HirExpressionKind::Literal(
                    HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. },
                ) => {
                    let negated = -*v;
                    if negated.is_finite() {
                        Ok(SpaceAxisValue::FloatBits(
                            SpaceAxisValue::canonical_f64_bits(negated),
                        ))
                    } else {
                        Err(StaticValueError::Unbounded)
                    }
                }
                _ => Err(StaticValueError::RuntimeDependent),
            },
            HirExpressionKind::Literal(HirLiteral::Bool(b)) => Ok(SpaceAxisValue::Bool(*b)),
            HirExpressionKind::Literal(HirLiteral::String(sym) | HirLiteral::Ascii(sym)) => {
                Ok(SpaceAxisValue::Text(*sym))
            }
            HirExpressionKind::Literal(HirLiteral::Nil) => Ok(SpaceAxisValue::Nil),
            HirExpressionKind::Path(def_id) => {
                if let Some(&f) = self.const_values.const_float_values.get(def_id) {
                    if f.is_finite() {
                        Ok(SpaceAxisValue::FloatBits(
                            SpaceAxisValue::canonical_f64_bits(f),
                        ))
                    } else {
                        Err(StaticValueError::Unbounded)
                    }
                } else if self.variants.variant_parent.contains_key(def_id) {
                    Ok(SpaceAxisValue::EnumVariant(*def_id))
                } else {
                    Err(StaticValueError::RuntimeDependent)
                }
            }
            _ => Err(StaticValueError::RuntimeDependent),
        }
    }

    fn extract_static_int_axis_value(
        &mut self,
        expr: &HirExpression,
    ) -> Result<SpaceAxisValue, StaticValueError> {
        let inner = peel_implicit_store_wrappers(expr);
        if is_unbounded_or_nonfinite_expr(inner) {
            return Err(StaticValueError::Unbounded);
        }
        if let Some(val) = super::integer_range::const_int_value_resolved(
            inner,
            &self.const_values.const_int_values,
        ) {
            return Ok(SpaceAxisValue::Int(val));
        }
        let idx = self.expr_to_size_index(inner)?;
        Ok(SpaceAxisValue::SizeExpr(idx))
    }

    fn expr_to_size_index(&mut self, expr: &HirExpression) -> Result<IndexId, StaticValueError> {
        let inner = peel_implicit_store_wrappers(expr);
        if is_unbounded_or_nonfinite_expr(inner) {
            return Err(StaticValueError::Unbounded);
        }
        if let Some(val) = super::integer_range::const_int_value_resolved(
            inner,
            &self.const_values.const_int_values,
        ) {
            let natural = u64::try_from(val).map_err(|_| {
                if val < 0 {
                    StaticValueError::Arithmetic(IndexArithmeticError::Negative)
                } else {
                    StaticValueError::Arithmetic(IndexArithmeticError::Overflow)
                }
            })?;
            return Ok(self.types.intern_index(IndexExpr::Literal(natural)));
        }
        match &inner.kind {
            HirExpressionKind::Literal(
                HirLiteral::Int(v) | HirLiteral::IntText { value: v, .. },
            ) => Ok(self.types.intern_index(IndexExpr::Literal(*v))),
            HirExpressionKind::Path(def_id) => {
                if let Some(name) = self.fn_scope.size_params.name_for_def(*def_id) {
                    Ok(self.types.intern_index(IndexExpr::Param(name)))
                } else if let Some(&val) = self.const_values.const_int_values.get(def_id) {
                    let natural = u64::try_from(val).map_err(|_| {
                        if val < 0 {
                            StaticValueError::Arithmetic(IndexArithmeticError::Negative)
                        } else {
                            StaticValueError::Arithmetic(IndexArithmeticError::Overflow)
                        }
                    })?;
                    Ok(self.types.intern_index(IndexExpr::Literal(natural)))
                } else {
                    Err(StaticValueError::RuntimeDependent)
                }
            }
            HirExpressionKind::Binary(op, lhs, rhs) => match op {
                HirBinOp::Add => {
                    let l = self.expr_to_size_index(lhs)?;
                    let r = self.expr_to_size_index(rhs)?;
                    add_index_terms(self.types, l, r).map_err(StaticValueError::Arithmetic)
                }
                HirBinOp::Sub => {
                    let l = self.expr_to_size_index(lhs)?;
                    let r = self.expr_to_size_index(rhs)?;
                    subtract_index_terms(self.types, l, r).map_err(StaticValueError::Arithmetic)
                }
                HirBinOp::Mul => {
                    if let Some(factor) = super::integer_range::const_int_value_resolved(
                        peel_implicit_store_wrappers(rhs),
                        &self.const_values.const_int_values,
                    ) {
                        let factor = u64::try_from(factor).map_err(|_| {
                            if factor < 0 {
                                StaticValueError::Arithmetic(IndexArithmeticError::Negative)
                            } else {
                                StaticValueError::Arithmetic(IndexArithmeticError::Overflow)
                            }
                        })?;
                        let base = self.expr_to_size_index(lhs)?;
                        scale_index(self.types, base, factor).map_err(StaticValueError::Arithmetic)
                    } else if let Some(factor) = super::integer_range::const_int_value_resolved(
                        peel_implicit_store_wrappers(lhs),
                        &self.const_values.const_int_values,
                    ) {
                        let factor = u64::try_from(factor).map_err(|_| {
                            if factor < 0 {
                                StaticValueError::Arithmetic(IndexArithmeticError::Negative)
                            } else {
                                StaticValueError::Arithmetic(IndexArithmeticError::Overflow)
                            }
                        })?;
                        let base = self.expr_to_size_index(rhs)?;
                        scale_index(self.types, base, factor).map_err(StaticValueError::Arithmetic)
                    } else {
                        Err(StaticValueError::RuntimeDependent)
                    }
                }
                HirBinOp::Div => {
                    let Some(divisor) = super::integer_range::const_int_value_resolved(
                        peel_implicit_store_wrappers(rhs),
                        &self.const_values.const_int_values,
                    ) else {
                        return Err(StaticValueError::RuntimeDependent);
                    };
                    let divisor = u64::try_from(divisor).map_err(|_| {
                        if divisor < 0 {
                            StaticValueError::Arithmetic(IndexArithmeticError::Negative)
                        } else {
                            StaticValueError::Arithmetic(IndexArithmeticError::Overflow)
                        }
                    })?;
                    let numerator = self.expr_to_size_index(lhs)?;
                    divide_index_exact(self.types, numerator, divisor)
                        .map_err(StaticValueError::Arithmetic)
                }
                _ => Err(StaticValueError::RuntimeDependent),
            },
            _ => Err(StaticValueError::RuntimeDependent),
        }
    }

    fn emit_axis_error(
        &mut self,
        id: DiagnosticId,
        kind: SemanticErrorKind,
        axis_name: Symbol,
        span: Span,
    ) {
        let axis = self
            .interner
            .map_or_else(String::new, |i| i.resolve(axis_name).to_owned());
        self.errors
            .push(SemanticError::from_id(id, kind, span).with_arg("axis", axis));
    }

    fn emit_duplicate_axis_coordinate(
        &mut self,
        axis_name: Symbol,
        value: &SpaceAxisValue,
        span: Span,
    ) {
        let axis = self
            .interner
            .map_or_else(String::new, |i| i.resolve(axis_name).to_owned());
        let rendered = self.interner.map_or_else(
            || format!("{value:?}"),
            |i| value.display_key(i, self.types),
        );
        self.errors.push(
            SemanticError::from_id(
                DiagnosticId::SpaceAxisDuplicateCoordinate,
                SemanticErrorKind::TypeMismatch,
                span,
            )
            .with_arg("axis", axis)
            .with_arg("value", rendered),
        );
    }

    fn emit_axis_arithmetic_error(
        &mut self,
        axis_name: Symbol,
        error: IndexArithmeticError,
        span: Span,
    ) {
        let axis = self
            .interner
            .map_or_else(String::new, |i| i.resolve(axis_name).to_owned());
        let reason = index_arithmetic_reason(error);
        self.errors.push(
            SemanticError::from_id(
                DiagnosticId::SpaceSpecializationInvalid,
                SemanticErrorKind::TypeMismatch,
                span,
            )
            .with_arg("axis", axis)
            .with_arg("reason", reason),
        );
    }

    fn emit_space_specialize_error(
        &mut self,
        _space_name: Option<Symbol>,
        error: &SpaceSpecializeError,
        span: Span,
    ) {
        match error {
            SpaceSpecializeError::ArityMismatch => {
                self.error_id(
                    SemanticErrorKind::LoweringError,
                    DiagnosticId::GenericArgumentArityMismatch,
                    span,
                );
            }
            SpaceSpecializeError::SortMismatch => {
                self.error_id(
                    SemanticErrorKind::LoweringError,
                    DiagnosticId::GenericArgumentKindMismatch,
                    span,
                );
            }
            SpaceSpecializeError::Arithmetic {
                axis_name, error, ..
            } => {
                self.emit_axis_arithmetic_error(*axis_name, *error, span);
            }
            SpaceSpecializeError::ValueOutOfTypeRange {
                axis_name,
                value,
                ty,
                ..
            } => {
                let axis = self
                    .interner
                    .map_or_else(String::new, |i| i.resolve(*axis_name).to_owned());
                let ty_str = self.format_type_for_diagnostic(*ty);
                self.errors.push(
                    SemanticError::from_id(
                        DiagnosticId::SpaceSpecializationInvalid,
                        SemanticErrorKind::TypeMismatch,
                        span,
                    )
                    .with_arg("axis", axis)
                    .with_arg(
                        "reason",
                        format!("value {value} out of range for `{ty_str}`"),
                    ),
                );
            }
            SpaceSpecializeError::DuplicateCoordinate {
                axis_name, value, ..
            } => {
                self.emit_duplicate_axis_coordinate(*axis_name, value, span);
            }
        }
    }

    fn check_space_methods(
        &mut self,
        type_params: &[radix_hir::HirTypeParam],
        axes: &[HirSpaceAxis],
        methods: &mut Vec<HirSpaceMethod>,
    ) -> Vec<SpaceMethodSpec> {
        if methods.is_empty() {
            return Vec::new();
        }

        let axis_order_by_def: FxHashMap<DefId, u32> =
            axes.iter().map(|axis| (axis.def_id, axis.order)).collect();
        let size_param_defs: FxHashSet<DefId> = type_params
            .iter()
            .filter(|param| param.kind == radix_syntax::GenericParamKind::Size)
            .map(|param| param.def_id)
            .collect();
        let mut method_index_by_def = FxHashMap::default();
        let mut method_defs = FxHashSet::default();
        for (idx, method) in methods.iter().enumerate() {
            method_index_by_def.entry(method.def_id).or_insert(idx);
            method_defs.insert(method.def_id);
        }

        self.push_scope();
        let size_ty = self.types.primitive(Primitive::Unsigned);
        for param in type_params {
            if param.kind == radix_syntax::GenericParamKind::Size {
                self.insert_binding(param.def_id, size_ty);
            }
        }
        for axis in axes {
            self.insert_binding(axis.def_id, axis.ty);
        }

        let mut temp_sigs = Vec::with_capacity(methods.len());
        for method in methods.iter() {
            let sig = FuncSig {
                type_params: Vec::new(),
                params: Vec::new(),
                ret: method.ret_ty,
                err: None,
                is_async: false,
                is_generator: false,
                is_capturing: false,
                is_pure: true,
                is_readonly: true,
                is_static: false,
            };
            let prev = self.callables.functions.insert(method.def_id, sig);
            temp_sigs.push((method.def_id, prev));
        }

        let mut slots: Vec<Option<HirSpaceMethod>> =
            std::mem::take(methods).into_iter().map(Some).collect();
        let count = slots.len();
        let mut ctx = SpaceMethodCheckCtx {
            axis_order_by_def: &axis_order_by_def,
            size_param_defs: &size_param_defs,
            method_index_by_def: &method_index_by_def,
            method_defs: &method_defs,
            states: vec![SpaceMethodVisitState::Unvisited; count],
            deps_by_idx: vec![Vec::new(); count],
            specs: vec![None; count],
            slots: &mut slots,
        };

        for idx in 0..count {
            self.check_space_method_at(idx, &mut ctx);
        }

        let specs: Vec<SpaceMethodSpec> = ctx.specs.into_iter().flatten().collect();
        *methods = slots
            .into_iter()
            .map(|slot| slot.expect("checked method slot must be restored"))
            .collect();

        for (def_id, prev) in temp_sigs {
            if let Some(prev_sig) = prev {
                self.callables.functions.insert(def_id, prev_sig);
            } else {
                self.callables.functions.remove(&def_id);
            }
        }
        self.pop_scope();

        specs
    }

    fn check_space_method_at(&mut self, idx: usize, ctx: &mut SpaceMethodCheckCtx<'_>) {
        if ctx.states[idx] != SpaceMethodVisitState::Unvisited {
            return;
        }
        ctx.states[idx] = SpaceMethodVisitState::Visiting;
        let mut method = ctx.slots[idx]
            .take()
            .expect("space method slot must be present on first visit");

        self.reject_tensor_edge_policy_value_type(method.ret_ty, method.span);
        self.validate_applied_policy_args(method.ret_ty, method.span);
        self.validate_point_types_in_type(method.ret_ty, method.span);
        let valid_ret =
            self.validate_space_method_return_type(method.name, method.ret_ty, method.span);

        let mut raw_deps = FxHashSet::default();
        let restricted_ok =
            self.validate_space_method_expr(method.name, &method.body, ctx, &mut raw_deps);

        let mut ordered_deps: Vec<DefId> = raw_deps.into_iter().collect();
        ordered_deps.sort_by_key(|def_id| {
            ctx.axis_order_by_def
                .get(def_id)
                .copied()
                .unwrap_or(u32::MAX)
        });
        method.axis_deps = ordered_deps.clone();
        ctx.deps_by_idx[idx] = ordered_deps.clone();

        if restricted_ok && valid_ret {
            let site = StoreSite::new(HirStoreKind::Return)
                .named(method.name)
                .with_mismatch_issue(DiagnosticId::SpaceMethodReturnTypeMismatch);
            let _ = self.check_store_expr(&mut method.body, method.ret_ty, site);
        }

        let resolved_ret = self.resolve_inferred_type(method.ret_ty);
        ctx.specs[idx] = Some(SpaceMethodSpec {
            def_id: method.def_id,
            name: method.name,
            order: u32::try_from(idx).unwrap_or(u32::MAX),
            return_ty: resolved_ret,
            axis_deps: ordered_deps,
        });
        ctx.slots[idx] = Some(method);
        ctx.states[idx] = SpaceMethodVisitState::Done;
    }

    fn validate_space_method_return_type(
        &mut self,
        method_name: Symbol,
        ret_ty: TypeId,
        span: Span,
    ) -> bool {
        let mut current = self.resolve_inferred_type(ret_ty);
        let mut depth = 0;
        while let Type::Alias(_, inner) = self.types.get(current) {
            if depth > 64 {
                break;
            }
            depth += 1;
            current = self.resolve_inferred_type(*inner);
        }
        match self.types.get(current) {
            Type::Error => false,
            Type::Primitive(Primitive::Void | Primitive::Never | Primitive::Unknown)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::Ref(..)
            | Type::Func(..)
            | Type::Promise(..)
            | Type::PromiseFailable(..)
            | Type::Cursor(..)
            | Type::AsyncCursor(..)
            | Type::Atomic(..) => {
                let method = self.member_display_name(method_name);
                let ty = self.format_type_for_diagnostic(ret_ty);
                self.errors.push(
                    SemanticError::from_id(
                        DiagnosticId::SpaceMethodInvalidReturnType,
                        SemanticErrorKind::TypeMismatch,
                        span,
                    )
                    .with_arg("method", method)
                    .with_arg("ty", ty),
                );
                false
            }
            _ => true,
        }
    }

    fn validate_space_method_expr(
        &mut self,
        method_name: Symbol,
        expr: &HirExpression,
        ctx: &mut SpaceMethodCheckCtx<'_>,
        deps: &mut FxHashSet<DefId>,
    ) -> bool {
        match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::Regex(..)) => {
                self.emit_space_method_error(
                    DiagnosticId::SpaceMethodAllocationDisallowed,
                    SemanticErrorKind::TypeMismatch,
                    method_name,
                    expr.span,
                );
                false
            }
            HirExpressionKind::Literal(_) => true,
            HirExpressionKind::Path(def_id) => {
                if ctx.axis_order_by_def.contains_key(def_id) {
                    deps.insert(*def_id);
                    true
                } else if ctx.size_param_defs.contains(def_id)
                    || self.variants.variant_parent.contains_key(def_id)
                {
                    true
                } else if ctx.method_defs.contains(def_id) {
                    self.emit_space_method_error(
                        DiagnosticId::SpaceMethodCallDisallowed,
                        SemanticErrorKind::TypeMismatch,
                        method_name,
                        expr.span,
                    );
                    false
                } else if self.resolver.get_symbol(*def_id).is_some()
                    || self.const_values.consts.contains_key(def_id)
                    || self.callables.functions.contains_key(def_id)
                    || self.imports.import_receivers.contains(def_id)
                {
                    let name = self.resolver.get_symbol(*def_id).map_or_else(
                        || String::from("<unknown>"),
                        |sym| self.member_display_name(sym.name),
                    );
                    let method = self.member_display_name(method_name);
                    self.errors.push(
                        SemanticError::from_id(
                            DiagnosticId::SpaceMethodExternalCapture,
                            SemanticErrorKind::TypeMismatch,
                            expr.span,
                        )
                        .with_arg("method", method)
                        .with_arg("name", name),
                    );
                    false
                } else {
                    true
                }
            }
            HirExpressionKind::Unary(_, operand) => {
                self.validate_space_method_expr(method_name, operand, ctx, deps)
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                let lhs_ok = self.validate_space_method_expr(method_name, lhs, ctx, deps);
                let rhs_ok = if matches!(
                    op,
                    HirBinOp::Between
                        | HirBinOp::NotBetween
                        | HirBinOp::InRange
                        | HirBinOp::NotInRange
                ) && let HirExpressionKind::Range {
                    start, end, step, ..
                } = &rhs.kind
                {
                    let start_ok = self.validate_space_method_expr(method_name, start, ctx, deps);
                    let end_ok = self.validate_space_method_expr(method_name, end, ctx, deps);
                    let step_ok = step
                        .as_deref()
                        .is_none_or(|s| self.validate_space_method_expr(method_name, s, ctx, deps));
                    start_ok && end_ok && step_ok
                } else {
                    self.validate_space_method_expr(method_name, rhs, ctx, deps)
                };
                lhs_ok && rhs_ok
            }
            HirExpressionKind::Call(callee, type_args, args, _) => {
                if let HirExpressionKind::Path(callee_def) = callee.kind
                    && let Some(&callee_idx) = ctx.method_index_by_def.get(&callee_def)
                {
                    let mut ok = true;
                    match ctx.states[callee_idx] {
                        SpaceMethodVisitState::Visiting => {
                            self.emit_space_method_error(
                                DiagnosticId::SpaceMethodCycle,
                                SemanticErrorKind::TypeMismatch,
                                method_name,
                                expr.span,
                            );
                            ok = false;
                        }
                        SpaceMethodVisitState::Unvisited => {
                            self.check_space_method_at(callee_idx, ctx);
                            deps.extend(ctx.deps_by_idx[callee_idx].iter().copied());
                        }
                        SpaceMethodVisitState::Done => {
                            deps.extend(ctx.deps_by_idx[callee_idx].iter().copied());
                        }
                    }
                    if !args.is_empty() || !type_args.is_empty() {
                        self.emit_space_method_error(
                            DiagnosticId::SpaceMethodCallDisallowed,
                            SemanticErrorKind::TypeMismatch,
                            method_name,
                            expr.span,
                        );
                        ok = false;
                    }
                    for arg in args {
                        if !self.validate_space_method_expr(method_name, &arg.expr, ctx, deps) {
                            ok = false;
                        }
                    }
                    return ok;
                }
                self.emit_space_method_error(
                    DiagnosticId::SpaceMethodCallDisallowed,
                    SemanticErrorKind::TypeMismatch,
                    method_name,
                    expr.span,
                );
                if !matches!(callee.kind, HirExpressionKind::Path(_)) {
                    self.validate_space_method_expr(method_name, callee, ctx, deps);
                }
                for arg in args {
                    self.validate_space_method_expr(method_name, &arg.expr, ctx, deps);
                }
                false
            }
            HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
                self.emit_space_method_error(
                    DiagnosticId::SpaceMethodCallDisallowed,
                    SemanticErrorKind::TypeMismatch,
                    method_name,
                    expr.span,
                );
                self.validate_space_method_expr(method_name, receiver, ctx, deps);
                for arg in args {
                    self.validate_space_method_expr(method_name, &arg.expr, ctx, deps);
                }
                false
            }
            HirExpressionKind::Field(object, _) => {
                if let HirExpressionKind::Path(def) = object.kind
                    && self.resolver.width_marker(def).is_some()
                {
                    return true;
                }
                self.validate_space_method_expr(method_name, object, ctx, deps)
            }
            HirExpressionKind::Index(object, index) => {
                let obj_ok = self.validate_space_method_expr(method_name, object, ctx, deps);
                let idx_ok = self.validate_space_method_expr(method_name, index, ctx, deps);
                obj_ok && idx_ok
            }
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                let mut ok = self.validate_space_method_expr(method_name, cond, ctx, deps);
                if then_catch.is_some()
                    || !then_block.statements.is_empty()
                    || then_block.expr.is_none()
                {
                    self.emit_space_method_error(
                        DiagnosticId::SpaceMethodControlFlowDisallowed,
                        SemanticErrorKind::TypeMismatch,
                        method_name,
                        then_block.span,
                    );
                    ok = false;
                }
                if let Some(then_expr) = then_block.expr.as_deref()
                    && !self.validate_space_method_expr(method_name, then_expr, ctx, deps)
                {
                    ok = false;
                }
                match else_block {
                    Some(else_blk) => {
                        if !else_blk.statements.is_empty() || else_blk.expr.is_none() {
                            self.emit_space_method_error(
                                DiagnosticId::SpaceMethodControlFlowDisallowed,
                                SemanticErrorKind::TypeMismatch,
                                method_name,
                                else_blk.span,
                            );
                            ok = false;
                        }
                        if let Some(else_expr) = else_blk.expr.as_deref()
                            && !self.validate_space_method_expr(method_name, else_expr, ctx, deps)
                        {
                            ok = false;
                        }
                    }
                    None => {
                        self.emit_space_method_error(
                            DiagnosticId::SpaceMethodControlFlowDisallowed,
                            SemanticErrorKind::TypeMismatch,
                            method_name,
                            expr.span,
                        );
                        ok = false;
                    }
                }
                ok
            }
            HirExpressionKind::Block(block) => {
                if block.breakable.is_some() || !block.statements.is_empty() || block.expr.is_none()
                {
                    self.emit_space_method_error(
                        DiagnosticId::SpaceMethodControlFlowDisallowed,
                        SemanticErrorKind::TypeMismatch,
                        method_name,
                        block.span,
                    );
                    return false;
                }
                block.expr.as_deref().is_none_or(|tail| {
                    self.validate_space_method_expr(method_name, tail, ctx, deps)
                })
            }
            HirExpressionKind::Conversion {
                source, recovery, ..
            } => {
                let src_ok = self.validate_space_method_expr(method_name, source, ctx, deps);
                let rec_ok = recovery
                    .as_deref()
                    .is_none_or(|r| self.validate_space_method_expr(method_name, r, ctx, deps));
                src_ok && rec_ok
            }
            HirExpressionKind::Ascribe {
                source,
                entries: None,
                ..
            } => self.validate_space_method_expr(method_name, source, ctx, deps),
            HirExpressionKind::Widen { operand, .. }
            | HirExpressionKind::TypeCheck { expr: operand, .. }
            | HirExpressionKind::OptionalChain(operand, _)
            | HirExpressionKind::NonNull(operand, _)
            | HirExpressionKind::Deref(operand) => {
                self.validate_space_method_expr(method_name, operand, ctx, deps)
            }
            HirExpressionKind::Ref(kind, inner) => {
                if matches!(kind, radix_hir::HirRefKind::Mutable) {
                    self.emit_space_method_error(
                        DiagnosticId::SpaceMethodMutationDisallowed,
                        SemanticErrorKind::TypeMismatch,
                        method_name,
                        expr.span,
                    );
                    let _ = self.validate_space_method_expr(method_name, inner, ctx, deps);
                    return false;
                }
                self.validate_space_method_expr(method_name, inner, ctx, deps)
            }
            HirExpressionKind::Assign(target, value)
            | HirExpressionKind::CopyInto { target, value } => {
                self.emit_space_method_error(
                    DiagnosticId::SpaceMethodMutationDisallowed,
                    SemanticErrorKind::TypeMismatch,
                    method_name,
                    expr.span,
                );
                let _ = self.validate_space_method_expr(method_name, target, ctx, deps);
                let _ = self.validate_space_method_expr(method_name, value, ctx, deps);
                false
            }
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                ..
            } => {
                self.emit_space_method_error(
                    DiagnosticId::SpaceMethodMutationDisallowed,
                    SemanticErrorKind::TypeMismatch,
                    method_name,
                    expr.span,
                );
                let _ = self.validate_space_method_expr(method_name, target, ctx, deps);
                let _ = self.validate_space_method_expr(method_name, source, ctx, deps);
                if let Some(rec) = recovery.as_deref() {
                    let _ = self.validate_space_method_expr(method_name, rec, ctx, deps);
                }
                false
            }
            HirExpressionKind::SinkInto { sink, item } => {
                self.emit_space_method_error(
                    DiagnosticId::SpaceMethodMutationDisallowed,
                    SemanticErrorKind::TypeMismatch,
                    method_name,
                    expr.span,
                );
                let _ = self.validate_space_method_expr(method_name, sink, ctx, deps);
                let _ = self.validate_space_method_expr(method_name, item, ctx, deps);
                false
            }
            HirExpressionKind::Array(_)
            | HirExpressionKind::Struct(..)
            | HirExpressionKind::Tuple(..)
            | HirExpressionKind::Ascribe {
                entries: Some(_), ..
            }
            | HirExpressionKind::PointConstruct { .. }
            | HirExpressionKind::FormatCall(..)
            | HirExpressionKind::Format { .. }
            | HirExpressionKind::Closure(..) => {
                self.emit_space_method_error(
                    DiagnosticId::SpaceMethodAllocationDisallowed,
                    SemanticErrorKind::TypeMismatch,
                    method_name,
                    expr.span,
                );
                false
            }
            HirExpressionKind::Route { .. }
            | HirExpressionKind::CallDefault { .. }
            | HirExpressionKind::Gradient { .. }
            | HirExpressionKind::ReadLine => {
                self.emit_space_method_error(
                    DiagnosticId::SpaceMethodCallDisallowed,
                    SemanticErrorKind::TypeMismatch,
                    method_name,
                    expr.span,
                );
                false
            }
            HirExpressionKind::Error => false,
            _ => {
                self.emit_space_method_error(
                    DiagnosticId::SpaceMethodControlFlowDisallowed,
                    SemanticErrorKind::TypeMismatch,
                    method_name,
                    expr.span,
                );
                false
            }
        }
    }

    fn emit_space_method_error(
        &mut self,
        id: DiagnosticId,
        kind: SemanticErrorKind,
        method_name: Symbol,
        span: Span,
    ) {
        let method = self.member_display_name(method_name);
        self.errors
            .push(SemanticError::from_id(id, kind, span).with_arg("method", method));
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SpaceMethodVisitState {
    Unvisited,
    Visiting,
    Done,
}

struct SpaceMethodCheckCtx<'a> {
    axis_order_by_def: &'a FxHashMap<DefId, u32>,
    size_param_defs: &'a FxHashSet<DefId>,
    method_index_by_def: &'a FxHashMap<DefId, usize>,
    method_defs: &'a FxHashSet<DefId>,
    states: Vec<SpaceMethodVisitState>,
    deps_by_idx: Vec<Vec<DefId>>,
    specs: Vec<Option<SpaceMethodSpec>>,
    slots: &'a mut Vec<Option<HirSpaceMethod>>,
}

/// Convert a lowered [`HirSpaceExpr`] into a [`SpaceRef`] for domain specialization.
fn hir_space_expr_to_space_ref(expr: &HirSpaceExpr) -> Option<SpaceRef> {
    match &expr.kind {
        HirSpaceExprKind::Named { def_id, .. } => (*def_id).map(SpaceRef::Named),
        HirSpaceExprKind::Paren(inner) => hir_space_expr_to_space_ref(inner),
        HirSpaceExprKind::Specialize { base, args } => Some(SpaceRef::Specialize {
            base: Box::new(hir_space_expr_to_space_ref(base)?),
            args: args.clone(),
        }),
        HirSpaceExprKind::Refine { base, .. } => Some(SpaceRef::Refine {
            base: Box::new(hir_space_expr_to_space_ref(base)?),
            span: (expr.span.start, expr.span.end),
        }),
        HirSpaceExprKind::Binary { left, op, right } => Some(SpaceRef::Binary {
            left: Box::new(hir_space_expr_to_space_ref(left)?),
            op: *op,
            right: Box::new(hir_space_expr_to_space_ref(right)?),
        }),
    }
}

fn peel_implicit_store_wrappers(mut expr: &HirExpression) -> &HirExpression {
    loop {
        match &expr.kind {
            HirExpressionKind::Conversion {
                implicit: Some(_),
                source,
                ..
            } => expr = source,
            HirExpressionKind::Widen { operand, .. } => expr = operand,
            _ => return expr,
        }
    }
}

fn is_unbounded_or_nonfinite_expr(expr: &HirExpression) -> bool {
    let expr = peel_implicit_store_wrappers(expr);
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Infinity | HirLiteral::NaN) => true,
        HirExpressionKind::Literal(
            HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. },
        ) => !v.is_finite(),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => is_unbounded_or_nonfinite_expr(inner),
        _ => false,
    }
}

const fn index_arithmetic_reason(error: IndexArithmeticError) -> &'static str {
    match error {
        IndexArithmeticError::DivideByZero => "division by zero",
        IndexArithmeticError::Negative => "negative extent",
        IndexArithmeticError::NonIntegral => "non-integral quotient",
        IndexArithmeticError::Overflow => "integer overflow",
        IndexArithmeticError::NotScalar => "non-scalar extent",
    }
}
