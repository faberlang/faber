//! Typechecking and specialization for computational space (`spatium`) axis domains.
//!
//! Validates finite literal lists (`[2, 4, 8]`) and bounded integer ranges
//! (`0 ‥ Side`, `1 … N`), checks coordinate values against each axis's declared
//! type using ordinary store/numeric rules, rejects duplicate coordinates as soon
//! as statically known (at declaration or specialization time), rejects unbounded
//! (`∞`) and runtime-dependent definitions, and populates [`TypeTable::space_domain`]
//! in axis declaration order for downstream passes.

use super::store::StoreSite;
#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_diagnostics::DiagnosticId;
use radix_hir::{
    HirArrayElement, HirBlock, HirExpression, HirExpressionKind, HirLiteral, HirRangeKind,
    HirRangeStepFact, HirSpaceAxis, HirSpaceConstraint, HirSpaceDecl, HirSpaceExpr,
    HirSpaceExprKind, HirSpaceMethod, HirStatementKind, HirStoreKind, HirUnOp,
};
use radix_lexer::{Span, Symbol};
use radix_syntax::SpaceConstraintPolarity;
use radix_types::{
    IndexArithmeticError, IndexExpr, IndexId, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue,
    SpaceCapacityError, SpaceDomainSpec, SpaceMethodSpec, SpacePredicateBinOp, SpacePredicateExpr,
    SpacePredicateProjectionStep, SpacePredicateUnOp, SpaceRef, SpaceSpecializeError,
    add_index_terms, divide_index_exact, scale_index, subtract_index_terms,
};

pub(super) enum StaticValueError {
    Unbounded,
    RuntimeDependent,
    Arithmetic(IndexArithmeticError),
}

impl TypeChecker<'_> {
    /// Return whether `id` denotes a local or imported unapplied space family or partial alias.
    pub(in crate::typecheck) fn is_family_space(&self, id: DefId) -> bool {
        let resolved = self.resolver.bare_space_def_id(id).unwrap_or(id);
        self.family_spaces.contains(&id)
            || self.family_spaces.contains(&resolved)
            || self.types.space_family(resolved).is_some()
    }

    /// Record families and partial aliases without manufacturing a concrete domain.
    pub(super) fn collect_family_spaces(&mut self, hir: &radix_hir::HirModule) {
        fn partial(
            expr: &HirSpaceExpr,
            families: &FxHashSet<DefId>,
            resolver: &Resolver,
            types: &TypeTable,
        ) -> bool {
            match &expr.kind {
                HirSpaceExprKind::Named {
                    def_id: Some(id), ..
                } => {
                    let resolved = resolver.bare_space_def_id(*id).unwrap_or(*id);
                    families.contains(id)
                        || families.contains(&resolved)
                        || types.space_family(resolved).is_some()
                }
                HirSpaceExprKind::Paren(inner)
                | HirSpaceExprKind::Specialize { base: inner, .. }
                | HirSpaceExprKind::Refine { base: inner, .. } => {
                    partial(inner, families, resolver, types)
                }
                HirSpaceExprKind::Binary { left, right, .. }
                | HirSpaceExprKind::Relation { left, right }
                | HirSpaceExprKind::Mapping {
                    domain: left,
                    codomain: right,
                } => {
                    partial(left, families, resolver, types)
                        || partial(right, families, resolver, types)
                }
                HirSpaceExprKind::Binder { .. } => false,
                _ => false,
            }
        }
        self.family_spaces.clear();
        for item in &hir.items {
            if let radix_hir::HirItemKind::Space(space) = &item.kind
                && !space.value_params.is_empty()
            {
                self.family_spaces.insert(item.def_id);
            }
        }
        loop {
            let mut changed = false;
            for item in &hir.items {
                if let radix_hir::HirItemKind::Space(space) = &item.kind
                    && let Some(derived) = &space.derived
                    && partial(derived, &self.family_spaces, self.resolver, self.types)
                {
                    changed |= self.family_spaces.insert(item.def_id);
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// Refuse mapping operations when their specialized predicates cannot yet
    /// be carried by a point identity and its lowering.
    pub(in crate::typecheck) fn require_mapping_operation(
        &mut self,
        id: DefId,
        span: Span,
    ) -> bool {
        self.require_mapping_operation_ref(&SpaceRef::Named(id), span)
    }

    /// Refuse mapping operations on a [`SpaceRef`] when its specialized
    /// predicates cannot yet be carried by a point identity and its lowering.
    pub(in crate::typecheck) fn require_mapping_operation_ref(
        &mut self,
        space: &SpaceRef,
        span: Span,
    ) -> bool {
        match radix_types::space_mapping::mapping_operands(space, self.types) {
            Ok(Some(operands)) if operands.refinements.is_empty() => true,
            _ => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceMappingNotImplemented,
                    span,
                );
                false
            }
        }
    }

    /// Refuse relation operations when their ordered endpoints are unresolved,
    /// carry unsupported scoped refinements, or nest another relation.
    pub(in crate::typecheck) fn require_relation_operation(
        &mut self,
        id: DefId,
        span: Span,
    ) -> bool {
        self.require_relation_operation_ref(&SpaceRef::Named(id), span)
    }

    /// Refuse relation operations on a [`SpaceRef`] when its endpoints cannot
    /// yet be lowered by compact host relation carriers.
    pub(in crate::typecheck) fn require_relation_operation_ref(
        &mut self,
        space: &SpaceRef,
        span: Span,
    ) -> bool {
        match radix_types::space_mapping::relation_operands(space, self.types) {
            Ok(Some(operands))
                if operands.refinements.is_empty()
                    && !self.types.is_relation_ref(&operands.left)
                    && !self.types.is_relation_ref(&operands.right) =>
            {
                self.types
                    .sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf);
                true
            }
            _ => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceRelationNotImplemented,
                    span,
                );
                false
            }
        }
    }

    /// Type relation-only `point` intrinsics (`conversa`, `unio`, `intersectio`, `differentia`).
    ///
    /// Converse swaps ordered endpoints (`A ↔ B` → `B ↔ A`). Pointwise Boolean
    /// operations require provably equivalent ordered endpoints under domain
    /// identity, never numeric cardinality alone.
    pub(in crate::typecheck) fn check_relation_point_intrinsic(
        &mut self,
        canonical: &str,
        payload_ty: TypeId,
        space_ref: &SpaceRef,
        args: &mut [radix_hir::HirCallArg],
        span: Span,
    ) -> TypeId {
        let Ok(Some(operands)) =
            radix_types::space_mapping::relation_operands(space_ref, self.types)
        else {
            self.typecheck_call_arg_exprs(args);
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceRelationNotImplemented,
                span,
            );
            return self.error_type;
        };
        if canonical == "conversa" {
            return self.types.point(SpaceRef::Relation {
                left: Box::new(operands.right),
                right: Box::new(operands.left),
            });
        }
        let [arg] = args else {
            self.typecheck_call_arg_exprs(args);
            return self.error_type;
        };
        let arg_ty = self.check_expr_with_expected(&mut arg.expr, None);
        let arg_carrier = self.value_carrier_type(arg_ty);
        let arg_payload = self.types.peel_access_marker(arg_carrier).1;
        let arg_resolved = self.resolve_inferred_type(arg_payload);
        if matches!(self.types.get(arg_resolved), Type::Error) {
            return self.error_type;
        }
        let Type::Point(other_space) = self.types.get(arg_resolved).clone() else {
            self.invalid_operand_types(DiagnosticId::TypeMismatch, arg.span);
            return self.error_type;
        };
        if !self.types.is_relation_ref(&other_space) {
            self.invalid_operand_types(DiagnosticId::TypeMismatch, arg.span);
            return self.error_type;
        }
        if !radix_types::space_mapping::is_direct_relation_ref(&other_space, self.types)
            || !self.require_relation_operation_ref(&other_space, arg.span)
        {
            return self.error_type;
        }
        let Ok(Some(other_operands)) =
            radix_types::space_mapping::relation_operands(&other_space, self.types)
        else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceRelationNotImplemented,
                arg.span,
            );
            return self.error_type;
        };
        let left_eq = self.types.space_ref_relation(
            &operands.left,
            &other_operands.left,
            radix_types::space::SpaceRelation::Equal,
        );
        let right_eq = self.types.space_ref_relation(
            &operands.right,
            &other_operands.right,
            radix_types::space::SpaceRelation::Equal,
        );
        if left_eq != Some(true) || right_eq != Some(true) {
            self.invalid_operand_types(DiagnosticId::TypeMismatch, arg.span);
            return self.error_type;
        }
        payload_ty
    }

    /// Typecheck left-to-right Boolean relation composition `r.compose(s)` (`r.compone(s)`).
    ///
    /// Requires both operands to be direct binary relation points whose shared
    /// middle domain (`r.right` and `s.left`) is provably equivalent under
    /// domain identity rules (Revised Ruling 8), never equal cardinality alone.
    pub(in crate::typecheck) fn check_relation_compose(
        &mut self,
        receiver_payload_ty: TypeId,
        explicit_type_args: &[TypeId],
        args: &mut [radix_hir::HirCallArg],
        span: Span,
    ) -> TypeId {
        let Type::Point(left_space) = self.types.get(receiver_payload_ty).clone() else {
            self.typecheck_call_arg_exprs(args);
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceRelationNotImplemented,
                span,
            );
            return self.error_type;
        };
        if !radix_types::space_mapping::is_direct_relation_ref(&left_space, self.types) {
            self.typecheck_call_arg_exprs(args);
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceRelationNotImplemented,
                span,
            );
            return self.error_type;
        }
        if !self.require_relation_operation_ref(&left_space, span) {
            self.typecheck_call_arg_exprs(args);
            return self.error_type;
        }
        if self.reject_explicit_type_args_on_dynamic_callee(
            explicit_type_args,
            args,
            span,
            DiagnosticId::CalleeTypeArgsUnsupported,
        ) {
            return self.error_type;
        }
        let [arg] = args else {
            self.typecheck_call_arg_exprs(args);
            self.wrong_arity(DiagnosticId::WrongNumberOfArguments, span);
            return self.error_type;
        };
        let arg_ty = self.check_expr(&mut arg.expr);
        let arg_ty = self.value_carrier_type(arg_ty);
        let arg_ty = self.types.peel_access_marker(arg_ty).1;
        let arg_ty = self.resolve_inferred_type(arg_ty);
        if arg_ty == self.error_type {
            return self.error_type;
        }
        let Type::Point(right_space) = self.types.get(arg_ty).clone() else {
            self.invalid_operand_types(DiagnosticId::SemanticArgumentTypeMismatch011, arg.span);
            return self.error_type;
        };
        if !radix_types::space_mapping::is_direct_relation_ref(&right_space, self.types) {
            self.invalid_operand_types(DiagnosticId::SemanticArgumentTypeMismatch011, arg.span);
            return self.error_type;
        }
        if !self.require_relation_operation_ref(&right_space, arg.span) {
            return self.error_type;
        }
        let Ok(Some(left_ops)) =
            radix_types::space_mapping::relation_operands(&left_space, self.types)
        else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceRelationNotImplemented,
                span,
            );
            return self.error_type;
        };
        let Ok(Some(right_ops)) =
            radix_types::space_mapping::relation_operands(&right_space, self.types)
        else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceRelationNotImplemented,
                arg.span,
            );
            return self.error_type;
        };
        if self.types.space_ref_relation(
            &left_ops.right,
            &right_ops.left,
            radix_types::space::SpaceRelation::Equal,
        ) != Some(true)
        {
            self.error_id_with_args(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceRelationNotProvable,
                arg.span,
                &[("op", "≡".to_owned())],
            );
            return self.error_type;
        }
        self.types
            .sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf);
        self.types.point(SpaceRef::Relation {
            left: Box::new(left_ops.left),
            right: Box::new(right_ops.right),
        })
    }

    /// Typecheck fixed-endpoint fibers `r.left_fiber(a)` / `r.right_fiber(b)` on
    /// binary relations and inverse images `f.right_fiber(b)` on bounded finite mappings.
    ///
    /// Accepts any key whose domain is a provable subset (`⊆`) of the fixed endpoint,
    /// preserving the opposite endpoint's typed point projection and rejecting
    /// equal-size distinct domains or superdomains before lowering/traversal.
    pub(in crate::typecheck) fn check_relation_or_mapping_fiber(
        &mut self,
        receiver_payload_ty: TypeId,
        explicit_type_args: &[TypeId],
        args: &mut [radix_hir::HirCallArg],
        span: Span,
        is_right_fiber: bool,
    ) -> TypeId {
        let Type::Point(space_ref) = self.types.get(receiver_payload_ty).clone() else {
            self.typecheck_call_arg_exprs(args);
            self.undefined_member(DiagnosticId::UnknownMethod, span);
            return self.error_type;
        };
        let (fixed_domain, opposite_domain) =
            if radix_types::space_mapping::is_direct_relation_ref(&space_ref, self.types) {
                if !self.require_relation_operation_ref(&space_ref, span) {
                    self.typecheck_call_arg_exprs(args);
                    return self.error_type;
                }
                let Ok(Some(ops)) =
                    radix_types::space_mapping::relation_operands(&space_ref, self.types)
                else {
                    self.typecheck_call_arg_exprs(args);
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::SpaceRelationNotImplemented,
                        span,
                    );
                    return self.error_type;
                };
                if is_right_fiber {
                    (ops.right, ops.left)
                } else {
                    (ops.left, ops.right)
                }
            } else if radix_types::space_mapping::is_mapping_ref(&space_ref, self.types) {
                if !is_right_fiber {
                    self.typecheck_call_arg_exprs(args);
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::SpaceMappingNotImplemented,
                        span,
                    );
                    return self.error_type;
                }
                if !self.require_mapping_operation_ref(&space_ref, span) {
                    self.typecheck_call_arg_exprs(args);
                    return self.error_type;
                }
                let Ok(Some(ops)) =
                    radix_types::space_mapping::mapping_operands(&space_ref, self.types)
                else {
                    self.typecheck_call_arg_exprs(args);
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::SpaceMappingNotImplemented,
                        span,
                    );
                    return self.error_type;
                };
                (ops.codomain, ops.domain)
            } else {
                self.typecheck_call_arg_exprs(args);
                self.undefined_member(DiagnosticId::UnknownMethod, span);
                return self.error_type;
            };
        if self.reject_explicit_type_args_on_dynamic_callee(
            explicit_type_args,
            args,
            span,
            DiagnosticId::CalleeTypeArgsUnsupported,
        ) {
            return self.error_type;
        }
        let [arg] = args else {
            self.typecheck_call_arg_exprs(args);
            self.wrong_arity(DiagnosticId::WrongNumberOfArguments, span);
            return self.error_type;
        };
        let arg_ty = self.check_expr(&mut arg.expr);
        let arg_ty = self.value_carrier_type(arg_ty);
        let arg_ty = self.types.peel_access_marker(arg_ty).1;
        let arg_ty = self.resolve_inferred_type(arg_ty);
        if arg_ty == self.error_type {
            return self.error_type;
        }
        let Type::Point(key_space) = self.types.get(arg_ty).clone() else {
            self.invalid_operand_types(DiagnosticId::SemanticArgumentTypeMismatch011, arg.span);
            return self.error_type;
        };
        if self.types.space_ref_subset(&key_space, &fixed_domain) != Some(true) {
            self.error_id_with_args(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceRelationNotProvable,
                arg.span,
                &[("op", "⊆".to_owned())],
            );
            return self.error_type;
        }
        self.types
            .sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf);
        let elem_ty = self.types.point(opposite_domain);
        self.types.array(elem_ty)
    }

    /// Typecheck nonnegative integer powers `f.power(n)` on a selected finite endomap `point<M>`.
    ///
    /// Requires `M` to be a direct mapping whose domain and codomain are provably equivalent
    /// (`SpaceRelation::Equal`), returning `point<M>` (the original mapping space).
    /// Mirrors numeric checked-power rules: foldable negative exponents fail with
    /// `PowerExponentNegative`, while unresolved-sign integer exponents are admitted for
    /// runtime nonnegativity checking during lowering (P4).
    pub(in crate::typecheck) fn check_mapping_power(
        &mut self,
        receiver_payload_ty: TypeId,
        explicit_type_args: &[TypeId],
        args: &mut [radix_hir::HirCallArg],
        span: Span,
    ) -> TypeId {
        let Type::Point(space_ref) = self.types.get(receiver_payload_ty).clone() else {
            self.typecheck_call_arg_exprs(args);
            self.undefined_member(DiagnosticId::UnknownMethod, span);
            return self.error_type;
        };
        if !radix_types::space_mapping::is_mapping_ref(&space_ref, self.types) {
            self.typecheck_call_arg_exprs(args);
            self.undefined_member(DiagnosticId::UnknownMethod, span);
            return self.error_type;
        }
        if !self.require_mapping_operation_ref(&space_ref, span) {
            self.typecheck_call_arg_exprs(args);
            return self.error_type;
        }
        let Ok(Some(ops)) = radix_types::space_mapping::mapping_operands(&space_ref, self.types)
        else {
            self.typecheck_call_arg_exprs(args);
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceMappingNotImplemented,
                span,
            );
            return self.error_type;
        };
        if self.reject_explicit_type_args_on_dynamic_callee(
            explicit_type_args,
            args,
            span,
            DiagnosticId::CalleeTypeArgsUnsupported,
        ) {
            return self.error_type;
        }
        let [arg] = args else {
            self.typecheck_call_arg_exprs(args);
            self.wrong_arity(DiagnosticId::WrongNumberOfArguments, span);
            return self.error_type;
        };
        let arg_ty = self.check_expr(&mut arg.expr);
        let arg_ty = self.resolve_inferred_type(arg_ty);
        if self.types.equals(arg_ty, self.error_type) {
            return self.error_type;
        }
        if self.types.space_ref_relation(
            &ops.domain,
            &ops.codomain,
            radix_types::space::SpaceRelation::Equal,
        ) != Some(true)
        {
            self.error_id_with_args(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceRelationNotProvable,
                span,
                &[("op", "≡".to_owned())],
            );
            return self.error_type;
        }
        if !self.is_integer_step_carrier(arg_ty) {
            self.invalid_operand_types(DiagnosticId::SemanticArgumentTypeMismatch011, arg.span);
            return self.error_type;
        }
        if super::integer_range::const_int_exact(&arg.expr).is_some_and(|n| n.is_negative()) {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::PowerExponentNegative,
                arg.expr.span,
            );
            return self.error_type;
        }
        receiver_payload_ty
    }

    /// Type two named space operands without treating a space as an ordinary value.
    pub(in crate::typecheck) fn check_space_relation_operands(
        &mut self,
        left: &mut HirExpression,
        right: &mut HirExpression,
        relation: radix_types::space::SpaceRelation,
    ) -> bool {
        let (Some(left_ty), Some(right_ty)) = (
            self.space_iteration_source_type(left),
            self.space_iteration_source_type(right),
        ) else {
            return false;
        };
        left.ty = Some(left_ty);
        right.ty = Some(right_ty);
        let (Type::Space(left_def), Type::Space(right_def)) =
            (self.types.get(left_ty), self.types.get(right_ty))
        else {
            return false;
        };
        let compatible = self
            .types
            .space_domain(*left_def)
            .zip(self.types.space_domain(*right_def))
            .is_some_and(|(a, b)| {
                a.set_operation(b, radix_syntax::SpaceBinOp::Intersection, self.types)
                    .is_ok()
            });
        if !compatible {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceSetIncompatible,
                left.span,
            );
        } else if self
            .types
            .space_ref_relation(
                &SpaceRef::Named(*left_def),
                &SpaceRef::Named(*right_def),
                relation,
            )
            .is_none()
        {
            self.error_id_with_args(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceRelationNotProvable,
                left.span,
                &[("op", relation.glyph().to_owned())],
            );
        }
        true
    }

    /// Execute `body` inside a `spatium` declaration's generic parameter scope,
    /// restoring the enclosing function/member generic scope on exit.
    pub fn with_space_member_scope<T>(
        &mut self,
        space_type_params: &[radix_hir::HirTypeParam],
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let numeric_params = super::item::numeric_type_param_families(space_type_params);
        let width_params = super::item::width_params(space_type_params, &[]);
        let space_params = super::item::collect_space_param_defs(self.resolver, space_type_params);
        let point_params =
            super::item::collect_point_param_symbols(self.resolver, space_type_params);
        let prev_numeric = self.fn_scope.enter_numeric_params(numeric_params);
        let prev_width = self.fn_scope.enter_width_params(width_params);
        let prev_space = self.fn_scope.enter_space_params(space_params);
        let prev_point = self.fn_scope.enter_point_params(point_params);
        let prev_size_params = std::mem::take(&mut self.fn_scope.size_params);
        self.fn_scope.size_params = SizeParamContext::from_type_params(space_type_params);
        let result = body(self);
        self.fn_scope.size_params = prev_size_params;
        self.fn_scope.enter_point_params(prev_point);
        self.fn_scope.enter_space_params(prev_space);
        self.fn_scope.enter_width_params(prev_width);
        self.fn_scope.restore_numeric_params(prev_numeric);
        result
    }

    /// Check a non-derived `spatium` declaration's finite axes, expression-only
    /// methods, and static membership constraints, then record its
    /// [`SpaceDomainSpec`] on [`TypeTable::space_domain`].
    pub fn check_base_space_decl(
        &mut self,
        space_def_id: DefId,
        space_span: Span,
        space: &mut HirSpaceDecl,
    ) {
        if let Some(spec) = self.check_base_space_decl_spec(space_def_id, space_span, space) {
            self.types.register_space_domain(space_def_id, spec);
        }
    }

    pub(super) fn check_base_space_decl_spec(
        &mut self,
        space_def_id: DefId,
        space_span: Span,
        space: &mut HirSpaceDecl,
    ) -> Option<SpaceDomainSpec> {
        if space.derived.is_some() {
            return None;
        }
        if super::space_dependent::axes_have_domain_dependencies(&space.axes) {
            if let Some(dep_spec) =
                self.check_dependent_space_decl_spec(space_def_id, space_span, space)
            {
                self.types
                    .register_space_dependent_domain(space_def_id, dep_spec);
            }
            return None;
        }
        let type_params = space.type_params.clone();
        let space_name = space.name;
        self.with_space_member_scope(&type_params, |tc| {
            tc.validate_numeric_type_param_defaults(&type_params);
            let mut axis_specs = Vec::with_capacity(space.axes.len());
            let mut axis_map = FxHashMap::default();
            let mut axis_types = FxHashMap::default();
            let mut all_valid = true;
            for axis in &mut space.axes {
                tc.reject_tensor_edge_policy_value_type(axis.ty, axis.span);
                tc.validate_applied_policy_args(axis.ty, axis.span);
                tc.validate_point_types_in_type(axis.ty, axis.span);
                axis_map.insert(axis.def_id, axis.order);
                axis_types.insert(axis.def_id, axis.ty);
                if let Some(spec) = tc.check_space_axis(space_name, axis) {
                    axis_specs.push(spec);
                } else {
                    all_valid = false;
                }
            }
            let method_specs =
                tc.check_space_methods(space_def_id, &type_params, &space.axes, &mut space.methods);

            tc.push_scope();
            for axis in &space.axes {
                tc.record_binding_name(axis.def_id, axis.name);
                tc.insert_binding(axis.def_id, axis.ty);
            }
            let normalized_predicate = tc.check_and_normalize_space_constraints(
                &mut space.constraints,
                Some(&axis_map),
                Some(&axis_types),
            );
            tc.pop_scope();

            let predicate = normalized_predicate?;
            if all_valid {
                let spec = SpaceDomainSpec {
                    space_def_id,
                    type_param_names: type_params.iter().map(|p| p.name).collect(),
                    axes: axis_specs,
                    methods: method_specs,
                    predicate,
                };
                if tc.validate_space_domain_metrics(&spec, space_span) {
                    return Some(spec);
                }
            }
            None
        })
    }

    /// Check any `spatium` declaration (base or derived) once its local space dependencies
    /// are registered (or on `final_pass`, regardless, so diagnostics are always emitted).
    pub fn try_check_space_decl(
        &mut self,
        space_def_id: DefId,
        space_span: Span,
        space: &mut HirSpaceDecl,
        local_spaces: &FxHashSet<DefId>,
        final_pass: bool,
    ) -> bool {
        if self.family_spaces.contains(&space_def_id) {
            return self.try_register_family_space_decl(
                space_def_id,
                space_span,
                space,
                local_spaces,
                final_pass,
            );
        }
        if let Some(derived) = &space.derived {
            if !final_pass && !self.space_expr_bases_ready_in(derived, local_spaces) {
                return false;
            }
            return self.try_check_derived_space_decl(space_def_id, space, true);
        }
        if !final_pass && !self.space_axis_deps_ready(space, local_spaces) {
            return false;
        }
        self.check_base_space_decl(space_def_id, space_span, space);
        true
    }

    pub(super) fn space_axis_deps_ready(
        &self,
        space: &HirSpaceDecl,
        local_spaces: &FxHashSet<DefId>,
    ) -> bool {
        for axis in &space.axes {
            if let Some(source_def) = self.named_space_axis_source(&axis.domain)
                && self.local_space_pending(source_def, local_spaces)
            {
                return false;
            }
            if let Type::Point(dest_ref) = self.types.get(axis.ty)
                && !self.space_ref_bases_ready_in(dest_ref, local_spaces)
            {
                return false;
            }
        }
        true
    }

    fn local_space_pending(&self, def_id: DefId, local_spaces: &FxHashSet<DefId>) -> bool {
        local_spaces.contains(&def_id)
            && self.types.space_domain(def_id).is_none()
            && self.types.space_dependent_domain(def_id).is_none()
            && self.types.space_mapping(def_id).is_none()
            && self.types.space_relation(def_id).is_none()
            && self.types.space_binder(def_id).is_none()
            && self.types.space_family(def_id).is_none()
    }

    pub(super) fn space_ref_bases_ready_in(
        &self,
        space: &SpaceRef,
        local_spaces: &FxHashSet<DefId>,
    ) -> bool {
        match space {
            SpaceRef::Named(def_id) => !self.local_space_pending(*def_id, local_spaces),
            SpaceRef::Specialize { base, .. }
            | SpaceRef::Refine { base, .. }
            | SpaceRef::Apply { base, .. } => self.space_ref_bases_ready_in(base, local_spaces),
            SpaceRef::Mapping {
                domain: left,
                codomain: right,
            }
            | SpaceRef::Binder {
                domain: left,
                body: right,
                ..
            }
            | SpaceRef::Binary { left, right, .. }
            | SpaceRef::Relation { left, right } => {
                self.space_ref_bases_ready_in(left, local_spaces)
                    && self.space_ref_bases_ready_in(right, local_spaces)
            }
        }
    }

    pub(super) fn space_expr_bases_ready_in(
        &self,
        expr: &HirSpaceExpr,
        local_spaces: &FxHashSet<DefId>,
    ) -> bool {
        match &expr.kind {
            HirSpaceExprKind::Named {
                def_id: Some(def_id),
                ..
            } => !self.local_space_pending(*def_id, local_spaces),
            HirSpaceExprKind::Named { def_id: None, .. } => true,
            HirSpaceExprKind::Paren(inner)
            | HirSpaceExprKind::Apply { base: inner, .. }
            | HirSpaceExprKind::Specialize { base: inner, .. }
            | HirSpaceExprKind::Refine { base: inner, .. } => {
                self.space_expr_bases_ready_in(inner, local_spaces)
            }
            HirSpaceExprKind::Mapping {
                domain: left,
                codomain: right,
            }
            | HirSpaceExprKind::Binder {
                domain: left,
                body: right,
                ..
            }
            | HirSpaceExprKind::Binary { left, right, .. }
            | HirSpaceExprKind::Relation { left, right } => {
                self.space_expr_bases_ready_in(left, local_spaces)
                    && self.space_expr_bases_ready_in(right, local_spaces)
            }
        }
    }

    /// Resolve a bare or module-qualified named space used as an axis domain.
    pub(super) fn named_space_axis_source(&self, expr: &HirExpression) -> Option<DefId> {
        named_space_axis_source_with(expr, self.resolver)
    }

    /// Check a named finite space or mapping domain supplying coordinates for a
    /// point-valued axis (Rulings 2, 3, and 5).
    pub(super) fn check_space_axis_named_domain(
        &mut self,
        space_name: Symbol,
        axis: &mut HirSpaceAxis,
        source_def: DefId,
    ) -> Option<SpaceAxisSpec> {
        let axis_ty = axis.ty;
        let axis_name = axis.name;
        let domain_span = axis.domain.span;
        axis.domain.ty = Some(self.types.space(source_def));

        let dest_ref = match self.types.get(axis_ty).clone() {
            Type::Point(space_ref) => space_ref,
            Type::Error => return None,
            _ => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceAxisElementTypeMismatch,
                    domain_span,
                );
                return None;
            }
        };
        let source_ref = SpaceRef::Named(source_def);
        if let Some(mapping_spec) = self.types.space_mapping(source_def) {
            if !mapping_spec.type_param_names.is_empty() {
                self.emit_axis_error(
                    DiagnosticId::SpaceAxisDomainShapeUnsupported,
                    SemanticErrorKind::TypeMismatch,
                    axis_name,
                    domain_span,
                );
                return None;
            }
            match radix_types::space_mapping::mapping_operands(&source_ref, self.types) {
                Ok(Some(operands)) if operands.refinements.is_empty() => {}
                Ok(Some(_)) => {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::SpaceMappingNotImplemented,
                        domain_span,
                    );
                    return None;
                }
                Ok(None) => return None,
                Err(radix_types::space_mapping::MappingCountError::Recursion) => {
                    self.error_id_with_args(
                        SemanticErrorKind::CircularDependency,
                        DiagnosticId::SpaceDerivedCycle,
                        domain_span,
                        &[("name", self.member_display_name(space_name))],
                    );
                    return None;
                }
                Err(_) => {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::SpaceMappingNotImplemented,
                        domain_span,
                    );
                    return None;
                }
            }
        } else {
            let Some(source_spec) = self.types.space_domain(source_def) else {
                if self.types.space_dependent_domain(source_def).is_some() {
                    self.emit_axis_error(
                        DiagnosticId::SpaceAxisDomainShapeUnsupported,
                        SemanticErrorKind::TypeMismatch,
                        axis_name,
                        domain_span,
                    );
                }
                return None;
            };
            if !source_spec.type_param_names.is_empty() {
                self.emit_axis_error(
                    DiagnosticId::SpaceAxisDomainShapeUnsupported,
                    SemanticErrorKind::TypeMismatch,
                    axis_name,
                    domain_span,
                );
                return None;
            }
        }
        // Ruling 5: every admitted member of the source domain must satisfy the axis's
        // declared coordinate type. Later outer constraints cannot repair an invalid axis.
        if self.types.space_ref_subset(&source_ref, &dest_ref) != Some(true) {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceAxisElementTypeMismatch,
                domain_span,
            );
            return None;
        }
        let domain = SpaceAxisDomain::Space(source_ref);
        let extent = match domain.compute_extent(self.types) {
            Ok(extent) => extent,
            Err(arith) => {
                self.emit_axis_arithmetic_error(axis_name, arith, domain_span);
                return None;
            }
        };
        Some(SpaceAxisSpec {
            def_id: axis.def_id,
            origin: None,
            name: axis_name,
            order: axis.order,
            ty: axis_ty,
            domain,
            extent,
            requires_runtime_uniqueness_check: false,
        })
    }

    /// Try to specialize and register a derived `spatium` declaration (`spatium S = expr`).
    ///
    /// Returns `true` if the derived base is ready (either specialized successfully or errored),
    /// or `false` if its base space has not been checked/registered yet in this pass.
    pub fn try_check_derived_space_decl(
        &mut self,
        space_def_id: DefId,
        space: &mut HirSpaceDecl,
        final_pass: bool,
    ) -> bool {
        let Some(derived) = &mut space.derived else {
            return true;
        };
        if !final_pass && !self.space_expr_bases_ready(derived) {
            return false;
        }
        let type_params = space.type_params.clone();
        let space_name = space.name;
        if hir_contains_binder(derived) {
            self.with_space_member_scope(&type_params, |tc| {
                tc.validate_numeric_type_param_defaults(&type_params);
                if let Some(spec) = tc.check_binder_expr(derived) {
                    tc.types.register_space_binder(space_def_id, spec);
                }
            });
            return true;
        }
        self.with_space_member_scope(&type_params, |tc| {
            tc.validate_numeric_type_param_defaults(&type_params);
            if hir_contains_relation(derived, tc.types) {
                if tc.check_relation_operands(derived)
                    && let Some(reference) = hir_space_reference(derived)
                {
                    tc.types.register_space_relation(space_def_id, reference);
                }
                return;
            }
            if tc.hir_space_is_mapping(derived) {
                if let Some(reference) = tc.check_mapping_expr(derived)
                    && let Some(mut spec) = mapping_spec_from_ref(&reference, tc.types)
                {
                    spec.type_param_names = type_params.iter().map(|p| p.name).collect();
                    tc.types.register_space_mapping(space_def_id, spec);
                }
                return;
            }
            if let Some(mut spec) = tc.resolve_and_check_hir_space_expr(derived, Some(space_name)) {
                spec.space_def_id = space_def_id;
                spec.type_param_names = type_params.iter().map(|p| p.name).collect();
                tc.types.register_space_domain(space_def_id, spec);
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
                    meta.is_derived
                        && self.types.space_domain(*def_id).is_none()
                        && self.types.space_mapping(*def_id).is_none()
                        && self.types.space_relation(*def_id).is_none()
                        && self.types.space_binder(*def_id).is_none()
                        && self.types.space_family(*def_id).is_none()
                })
            }
            HirSpaceExprKind::Named { def_id: None, .. } => true,
            HirSpaceExprKind::Paren(inner)
            | HirSpaceExprKind::Apply { base: inner, .. }
            | HirSpaceExprKind::Specialize { base: inner, .. }
            | HirSpaceExprKind::Refine { base: inner, .. } => self.space_expr_bases_ready(inner),
            HirSpaceExprKind::Mapping {
                domain: left,
                codomain: right,
            }
            | HirSpaceExprKind::Binder {
                domain: left,
                body: right,
                ..
            }
            | HirSpaceExprKind::Binary { left, right, .. }
            | HirSpaceExprKind::Relation { left, right } => {
                self.space_expr_bases_ready(left) && self.space_expr_bases_ready(right)
            }
        }
    }

    fn hir_space_is_mapping(&self, expr: &HirSpaceExpr) -> bool {
        match &expr.kind {
            HirSpaceExprKind::Mapping { .. } => true,
            HirSpaceExprKind::Named {
                def_id: Some(id), ..
            } => self.types.space_mapping(*id).is_some(),
            HirSpaceExprKind::Paren(inner) | HirSpaceExprKind::Specialize { base: inner, .. } => {
                self.hir_space_is_mapping(inner)
            }
            _ => false,
        }
    }

    fn check_mapping_expr(&mut self, expr: &mut HirSpaceExpr) -> Option<SpaceRef> {
        match &mut expr.kind {
            HirSpaceExprKind::Mapping { domain, codomain } => {
                let domain = self.check_mapping_operand(domain)?;
                let codomain = self.check_mapping_operand(codomain)?;
                Some(SpaceRef::Mapping {
                    domain: Box::new(domain),
                    codomain: Box::new(codomain),
                })
            }
            HirSpaceExprKind::Paren(inner) => self.check_mapping_expr(inner),
            HirSpaceExprKind::Named {
                def_id: Some(id), ..
            } => {
                self.types.space_mapping(*id)?;
                Some(SpaceRef::Named(*id))
            }
            HirSpaceExprKind::Specialize { base, args } => {
                let base = self.check_mapping_expr(base)?;
                let reference = SpaceRef::Specialize {
                    base: Box::new(base),
                    args: args.clone(),
                };
                let mut arena = radix_types::space_expr::SpaceExprArena::default();
                if let Err(radix_types::space_mapping::MappingCountError::Specialize(err)) =
                    radix_types::space_mapping::member_count(&reference, self.types, &mut arena)
                {
                    self.emit_space_specialize_error(None, &err, expr.span);
                    return None;
                }
                Some(reference)
            }
            _ => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceMappingNotImplemented,
                    expr.span,
                );
                None
            }
        }
    }

    fn check_binder_expr(
        &mut self,
        expr: &mut HirSpaceExpr,
    ) -> Option<radix_types::SpaceBinderSpec> {
        let expr_span = (expr.span.start, expr.span.end);
        let HirSpaceExprKind::Binder {
            op,
            binder_def_id,
            binder,
            domain,
            body,
            ..
        } = &mut expr.kind
        else {
            return None;
        };
        let op = *op;
        let binder_def_id = *binder_def_id;
        let binder_name = *binder;
        let domain_ref = hir_space_reference(domain)?;
        self.validate_space_ref(&domain_ref, domain.span);
        if matches!(&domain.kind, HirSpaceExprKind::Named { def_id: Some(id), .. } if self.is_family_space(*id))
        {
            return None;
        }
        let domain_point_ty = self.types.point(domain_ref.clone());
        let body_ref = hir_space_reference(body)?;
        let body_fiber = match &mut body.kind {
            HirSpaceExprKind::Apply { base, args } => {
                let empty = FxHashSet::default();
                let Some(family_spec) = self.resolve_family_spec_from_hir(base, body.span, &empty)
                else {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::SpaceFamilyWitnessMismatch,
                        body.span,
                    );
                    return None;
                };
                if !family_spec.params.is_empty() || args.len() != family_spec.value_params.len() {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::SpaceFamilyWitnessMismatch,
                        body.span,
                    );
                    return None;
                }
                if args.len() == 1
                    && let HirExpressionKind::Path(arg_def) = args[0].kind
                    && arg_def == binder_def_id
                {
                    let expected_param = &family_spec.value_params[0];
                    if !self.types.is_assignable(domain_point_ty, expected_param.ty) {
                        self.error_id(
                            SemanticErrorKind::TypeMismatch,
                            DiagnosticId::SpaceFamilyWitnessMismatch,
                            args[0].span,
                        );
                        return None;
                    }
                    if let Some(const_domain) = family_spec.constant_domain {
                        Some(radix_types::SpaceBinderFiber::ConstantDomain {
                            root_def_id: family_spec.root_def_id,
                            generic_args: family_spec.partial_args,
                            domain: const_domain,
                        })
                    } else {
                        Some(radix_types::SpaceBinderFiber::Family {
                            root_def_id: family_spec.root_def_id,
                            generic_args: family_spec.partial_args,
                            dependent_domain: family_spec.dependent_domain,
                            binder_param_def_id: Some(expected_param.def_id),
                            binder_param_index: 0,
                            binder_param_ty: expected_param.ty,
                        })
                    }
                } else {
                    let references_binder = args
                        .iter()
                        .any(|arg| matches!(arg.kind, HirExpressionKind::Path(def) if def == binder_def_id));
                    if references_binder {
                        self.error_id(
                            SemanticErrorKind::TypeMismatch,
                            DiagnosticId::SpaceBinderLiveUnsupported,
                            body.span,
                        );
                        return None;
                    }
                    self.validate_space_ref(&body_ref, body.span);
                    Some(radix_types::SpaceBinderFiber::Constant(body_ref.clone()))
                }
            }
            HirSpaceExprKind::Binder { .. } => {
                self.check_binder_expr(body)?;
                Some(radix_types::SpaceBinderFiber::Nested)
            }
            _ => {
                if matches!(&body.kind, HirSpaceExprKind::Named { def_id: Some(id), .. } if self.is_family_space(*id))
                {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::SpaceFamilyPartial,
                        body.span,
                    );
                    return None;
                }
                self.validate_space_ref(&body_ref, body.span);
                Some(radix_types::SpaceBinderFiber::Constant(body_ref.clone()))
            }
        };
        if op == radix_syntax::SpaceBinderOp::Sum {
            // Register the binder body's `SpaceRef::Apply` anchor under its own bound
            // parameter witness so `point<F(t)>` is reflexively self-equal in `find_equal`
            // and MIR validation without weakening Revised Ruling 8 for distinct witnesses.
            if let SpaceRef::Apply {
                span: body_span, ..
            } = &body_ref
            {
                match &body_fiber {
                    Some(radix_types::SpaceBinderFiber::ConstantDomain {
                        root_def_id,
                        generic_args,
                        domain,
                    }) => {
                        self.types.register_space_application(
                            *body_span,
                            radix_types::SpaceApplicationWitness {
                                root_def_id: *root_def_id,
                                generic_args: generic_args.clone(),
                                value_args: Vec::new(),
                                dependent_value_args: Vec::new(),
                                constant_domain: Some(domain.clone()),
                            },
                        );
                    }
                    Some(radix_types::SpaceBinderFiber::Family {
                        root_def_id,
                        generic_args,
                        binder_param_index,
                        ..
                    }) => {
                        self.types.register_space_application(
                            *body_span,
                            radix_types::SpaceApplicationWitness {
                                root_def_id: *root_def_id,
                                generic_args: generic_args.clone(),
                                value_args: vec![radix_types::SpaceWitnessArg {
                                    def_id: binder_def_id,
                                    ty: domain_point_ty,
                                }],
                                dependent_value_args: vec![*binder_param_index],
                                constant_domain: None,
                            },
                        );
                    }
                    _ => {}
                }
            }
            // Intern constituent point types so MIR validation and CLIF lowering
            // can resolve tagged sum fields immutably without mutating TypeTable.
            self.types.point(domain_ref.clone());
            match &body_fiber {
                Some(radix_types::SpaceBinderFiber::Constant(fiber_ref)) => {
                    self.types.point(fiber_ref.clone());
                }
                Some(
                    radix_types::SpaceBinderFiber::ConstantDomain { .. }
                    | radix_types::SpaceBinderFiber::Family { .. },
                ) => {
                    self.types.point(body_ref.clone());
                }
                Some(radix_types::SpaceBinderFiber::Nested) | None => {}
            }
        }
        Some(radix_types::SpaceBinderSpec {
            op,
            domain: domain_ref,
            binder_def_id,
            binder_name,
            body: body_ref,
            body_fiber,
            span: expr_span,
        })
    }

    fn check_mapping_operand(&mut self, expr: &mut HirSpaceExpr) -> Option<SpaceRef> {
        if matches!(&expr.kind, HirSpaceExprKind::Named { def_id: Some(id), .. } if self.types.space_mapping(*id).is_some())
        {
            return hir_space_reference(expr);
        }
        if self.hir_space_is_mapping(expr) {
            return self.check_mapping_expr(expr);
        }
        let reference = hir_space_reference(expr)?;
        self.resolve_and_check_hir_space_expr_inner(expr, None, Some(&reference))?;
        Some(reference)
    }

    fn check_relation_operands(&mut self, expr: &mut HirSpaceExpr) -> bool {
        match &mut expr.kind {
            HirSpaceExprKind::Relation { left, right }
            | HirSpaceExprKind::Binary { left, right, .. }
            | HirSpaceExprKind::Mapping {
                domain: left,
                codomain: right,
            } => {
                let left_ok = self.check_relation_operands(left);
                let right_ok = self.check_relation_operands(right);
                left_ok && right_ok
            }
            HirSpaceExprKind::Paren(inner) => self.check_relation_operands(inner),
            HirSpaceExprKind::Named {
                def_id: Some(id), ..
            } if self.types.space_relation(*id).is_some() => true,
            HirSpaceExprKind::Specialize { base, .. }
                if hir_contains_relation(base, self.types) =>
            {
                self.check_relation_operands(base)
            }
            _ => self.check_mapping_operand(expr).is_some(),
        }
    }

    /// Validate domain references nested inside `ty`, including specialized
    /// parameterized domains (`Patch<size 8>`, `Patch<size 16>`, etc.).
    pub fn validate_point_types_in_type(&mut self, ty: TypeId, span: Span) {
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
                if self.types.is_relation_ref(&space_ref)
                    && let Some(mut authored) = self.presentation.authored_spaces.remove(&resolved)
                {
                    if self.check_relation_operands(&mut authored) {
                        self.copy_authored_relation_refinements(&authored, &space_ref);
                    }
                }
                self.validate_space_ref(&space_ref, span);
            }
            Type::Field {
                domain, element, ..
            } => {
                self.validate_space_ref(&domain, span);
                self.validate_point_types_inner(element, span, seen);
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

    fn copy_authored_relation_refinements(&mut self, expr: &HirSpaceExpr, space: &SpaceRef) {
        match (&expr.kind, space) {
            (HirSpaceExprKind::Paren(inner), _) => {
                self.copy_authored_relation_refinements(inner, space)
            }
            (HirSpaceExprKind::Refine { base, .. }, SpaceRef::Refine { base: target, span }) => {
                if let Some(predicate) = self
                    .types
                    .space_refinement((expr.span.start, expr.span.end))
                    .cloned()
                {
                    self.types.register_space_refinement(*span, predicate);
                }
                self.copy_authored_relation_refinements(base, target);
            }
            (
                HirSpaceExprKind::Specialize { base, .. },
                SpaceRef::Specialize { base: target, .. },
            ) => self.copy_authored_relation_refinements(base, target),
            (
                HirSpaceExprKind::Relation { left, right },
                SpaceRef::Relation {
                    left: target_left,
                    right: target_right,
                },
            )
            | (
                HirSpaceExprKind::Binary { left, right, .. },
                SpaceRef::Binary {
                    left: target_left,
                    right: target_right,
                    ..
                },
            )
            | (
                HirSpaceExprKind::Mapping {
                    domain: left,
                    codomain: right,
                },
                SpaceRef::Mapping {
                    domain: target_left,
                    codomain: target_right,
                },
            ) => {
                self.copy_authored_relation_refinements(left, target_left);
                self.copy_authored_relation_refinements(right, target_right);
            }
            _ => {}
        }
    }

    /// Validate specialization and rectangular capacity metrics of a [`SpaceRef`] inside
    /// `Type::Point` or `Type::Field`.
    pub fn validate_space_ref(&mut self, space_ref: &SpaceRef, span: Span) {
        fn partial(space: &SpaceRef, checker: &TypeChecker<'_>) -> bool {
            match space {
                SpaceRef::Named(id) => checker.is_family_space(*id),
                SpaceRef::Specialize { base, .. } | SpaceRef::Refine { base, .. } => {
                    partial(base, checker)
                }
                SpaceRef::Apply { .. } | SpaceRef::Binder { .. } => false,
                SpaceRef::Mapping {
                    domain: left,
                    codomain: right,
                }
                | SpaceRef::Binary { left, right, .. }
                | SpaceRef::Relation { left, right } => {
                    partial(left, checker) || partial(right, checker)
                }
            }
        }
        if partial(space_ref, self) {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceFamilyPartial,
                span,
            );
            return;
        }
        if let SpaceRef::Apply {
            base,
            span: app_span,
        } = space_ref
        {
            self.validate_space_application_ref(base, *app_span, span);
            return;
        }
        if let SpaceRef::Binder {
            span: binder_span, ..
        } = space_ref
        {
            if self.types.space_binder_expr(*binder_span).is_some() {
                return;
            }
            if let Some(mut authored) = self
                .presentation
                .authored_space_exprs_by_span
                .get(binder_span)
                .cloned()
                && let Some(spec) = self.check_binder_expr(&mut authored)
            {
                self.types.register_space_binder_expr(*binder_span, spec);
            }
            return;
        }
        if let SpaceRef::Named(id) = space_ref
            && self.types.space_binder(*id).is_some()
        {
            return;
        }
        fn contains_mapping(space: &SpaceRef, types: &TypeTable) -> bool {
            match space {
                SpaceRef::Mapping { .. } => true,
                SpaceRef::Apply { .. } | SpaceRef::Binder { .. } => false,
                SpaceRef::Named(id) => types.space_mapping(*id).is_some(),
                SpaceRef::Specialize { base, .. } | SpaceRef::Refine { base, .. } => {
                    contains_mapping(base, types)
                }
                SpaceRef::Binary { left, right, .. } | SpaceRef::Relation { left, right } => {
                    contains_mapping(left, types) || contains_mapping(right, types)
                }
            }
        }
        if contains_mapping(space_ref, self.types) {
            self.types
                .sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf);
        }
        if matches!(space_ref, SpaceRef::Binary { .. } | SpaceRef::Refine { .. })
            && contains_mapping(space_ref, self.types)
        {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceMappingNotImplemented,
                span,
            );
            return;
        }
        if let SpaceRef::Mapping { domain, codomain } = space_ref {
            self.validate_space_ref(domain, span);
            self.validate_space_ref(codomain, span);
            return;
        }
        if let SpaceRef::Relation { left, right } = space_ref {
            self.validate_space_ref(left, span);
            self.validate_space_ref(right, span);
            return;
        }
        if let SpaceRef::Binary { left, right, .. } = space_ref {
            if left.has_application() {
                self.validate_space_ref(left, span);
            }
            if right.has_application() {
                self.validate_space_ref(right, span);
            }
            if left.has_application() || right.has_application() {
                return;
            }
        }
        if let SpaceRef::Specialize { base, .. } = space_ref
            && matches!(base.as_ref(), SpaceRef::Named(id) if self.types.space_mapping(*id).is_some())
        {
            let mut arena = radix_types::space_expr::SpaceExprArena::default();
            if let Err(radix_types::space_mapping::MappingCountError::Specialize(err)) =
                radix_types::space_mapping::member_count(space_ref, self.types, &mut arena)
            {
                self.emit_space_specialize_error(None, &err, span);
            }
            return;
        }
        match self.types.resolve_space_ref_domain(space_ref) {
            Ok(Some(spec)) => {
                self.validate_space_domain_metrics(&spec, span);
            }
            Ok(None) => {}
            Err(err) => {
                self.emit_space_specialize_error(None, &err, span);
            }
        }
    }

    /// Compute and validate domain metrics, reporting invalid axis arithmetic.
    pub fn validate_space_domain_metrics(&mut self, spec: &SpaceDomainSpec, span: Span) -> bool {
        match spec.metrics(self.types) {
            Ok(_) => true,
            Err(SpaceCapacityError::Arithmetic(arith)) => {
                let reason = index_arithmetic_reason(arith);
                self.errors.push(
                    SemanticError::from_id(
                        DiagnosticId::SpaceSpecializationInvalid,
                        SemanticErrorKind::TypeMismatch,
                        span,
                    )
                    .with_arg("axis", "capacity")
                    .with_arg("reason", reason),
                );
                false
            }
        }
    }

    /// Check an explicitly specialized space source expression (`Pixels<size N>`)
    /// used in a loop head, returning its base `Type::Space(DefId)` after validating
    /// specialization arity, sorts, duplicate coordinates, axis bounds, and capacity metrics.
    pub(in crate::typecheck) fn check_space_specialize_expr(
        &mut self,
        space: &mut HirSpaceExpr,
        _span: Span,
    ) -> TypeId {
        if let HirSpaceExprKind::Apply { base, args } = &mut space.kind {
            let span = space.span;
            return self.check_applied_space_loop_source(base, args, span);
        }
        let space_ref = space.to_space_ref();
        let Some(_spec) =
            self.resolve_and_check_hir_space_expr_inner(space, None, space_ref.as_ref())
        else {
            return self.error_type;
        };
        let Some(base_def) = space_expr_base_def(space) else {
            return self.error_type;
        };
        self.types.intern(Type::Space(base_def))
    }

    fn resolve_and_check_hir_space_expr(
        &mut self,
        expr: &mut HirSpaceExpr,
        space_name: Option<Symbol>,
    ) -> Option<SpaceDomainSpec> {
        self.resolve_and_check_hir_space_expr_inner(expr, space_name, None)
    }

    fn resolve_and_check_hir_space_expr_inner(
        &mut self,
        expr: &mut HirSpaceExpr,
        space_name: Option<Symbol>,
        space_ref: Option<&SpaceRef>,
    ) -> Option<SpaceDomainSpec> {
        let span = expr.span;
        match &mut expr.kind {
            HirSpaceExprKind::Apply { .. } => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceFamilyLiveUnsupported,
                    span,
                );
                None
            }
            HirSpaceExprKind::Binder { .. } => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceBinderLiveUnsupported,
                    span,
                );
                None
            }
            HirSpaceExprKind::Relation { .. } => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceRelationNotImplemented,
                    span,
                );
                None
            }
            HirSpaceExprKind::Mapping { .. } => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceMappingNotImplemented,
                    span,
                );
                None
            }
            HirSpaceExprKind::Named { def_id, .. } => {
                if def_id.is_some_and(|id| self.types.space_relation(id).is_some()) {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::SpaceRelationNotImplemented,
                        span,
                    );
                    return None;
                }
                if def_id.is_some_and(|id| self.types.space_mapping(id).is_some()) {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::SpaceMappingNotImplemented,
                        span,
                    );
                    return None;
                }
                def_id.and_then(|id| self.types.space_domain(id).cloned())
            }
            HirSpaceExprKind::Paren(inner) => {
                self.resolve_and_check_hir_space_expr_inner(inner, space_name, space_ref)
            }
            HirSpaceExprKind::Specialize { base, args } => {
                let inner_ref = match space_ref {
                    Some(SpaceRef::Specialize { base: ref_base, .. }) => Some(ref_base.as_ref()),
                    _ => None,
                };
                let base_spec =
                    self.resolve_and_check_hir_space_expr_inner(base, space_name, inner_ref)?;
                match base_spec.specialize(args, self.types) {
                    Ok(spec) => self
                        .validate_space_domain_metrics(&spec, span)
                        .then_some(spec),
                    Err(err) => {
                        self.emit_space_specialize_error(space_name, &err, span);
                        None
                    }
                }
            }
            HirSpaceExprKind::Refine { base, constraints } => {
                let (inner_ref, refine_span) = match space_ref {
                    Some(SpaceRef::Refine {
                        base: ref_base,
                        span: ref_span,
                    }) => (Some(ref_base.as_ref()), Some(*ref_span)),
                    _ => (None, None),
                };
                let base_spec =
                    self.resolve_and_check_hir_space_expr_inner(base, space_name, inner_ref);
                let (axis_bindings, axis_map, axis_types) = if let Some(spec) = &base_spec {
                    let bindings: Vec<(DefId, Symbol, TypeId)> = spec
                        .axes
                        .iter()
                        .map(|axis| (axis.def_id, axis.name, axis.ty))
                        .collect();
                    let map: FxHashMap<DefId, u32> = spec
                        .axes
                        .iter()
                        .map(|axis| (axis.def_id, axis.order))
                        .collect();
                    let types_map: FxHashMap<DefId, TypeId> = spec
                        .axes
                        .iter()
                        .map(|axis| (axis.def_id, axis.ty))
                        .collect();
                    (bindings, Some(map), Some(types_map))
                } else {
                    let bindings = self.collect_hir_space_expr_axis_bindings(base);
                    let types_map: FxHashMap<DefId, TypeId> = bindings
                        .iter()
                        .map(|(def_id, _, ty)| (*def_id, *ty))
                        .collect();
                    (bindings, None, Some(types_map))
                };

                self.push_scope();
                for (def_id, name, ty) in axis_bindings {
                    self.record_binding_name(def_id, name);
                    self.insert_binding(def_id, ty);
                }
                let refined_pred = self.check_and_normalize_space_constraints(
                    constraints,
                    axis_map.as_ref(),
                    axis_types.as_ref(),
                );
                self.pop_scope();

                if let (Some(ref_span), Some(pred)) = (refine_span, &refined_pred) {
                    self.types.register_space_refinement(ref_span, pred.clone());
                }

                match (base_spec, refined_pred) {
                    (Some(mut spec), Some(pred)) => {
                        spec.predicate = SpacePredicateExpr::conjoin(spec.predicate, pred);
                        self.validate_space_domain_metrics(&spec, span)
                            .then_some(spec)
                    }
                    _ => None,
                }
            }
            HirSpaceExprKind::Binary { left, op, right } => {
                let (left_ref, right_ref) = match space_ref {
                    Some(SpaceRef::Binary {
                        left: ref_left,
                        right: ref_right,
                        ..
                    }) => (Some(ref_left.as_ref()), Some(ref_right.as_ref())),
                    _ => (None, None),
                };
                let left = self.resolve_and_check_hir_space_expr_inner(left, space_name, left_ref);
                let right =
                    self.resolve_and_check_hir_space_expr_inner(right, space_name, right_ref);
                if *op != radix_syntax::SpaceBinOp::Product {
                    let (Some(left), Some(right)) = (left, right) else {
                        return None;
                    };
                    return match left.set_operation(&right, *op, self.types) {
                        Ok(spec) => self
                            .validate_space_domain_metrics(&spec, span)
                            .then_some(spec),
                        Err(radix_types::space::SpaceSetError::Unspecialized) => {
                            self.emit_space_specialize_error(
                                space_name,
                                &SpaceSpecializeError::ArityMismatch,
                                span,
                            );
                            None
                        }
                        Err(
                            radix_types::space::SpaceSetError::IncompatibleAxes
                            | radix_types::space::SpaceSetError::IncompatibleMethods,
                        ) => {
                            self.error_id(
                                SemanticErrorKind::TypeMismatch,
                                DiagnosticId::SpaceSetIncompatible,
                                span,
                            );
                            None
                        }
                    };
                }
                if let (radix_syntax::SpaceBinOp::Product, Some(left), Some(right)) =
                    (op, left, right)
                {
                    match left.product(&right) {
                        Ok(product) => {
                            return self
                                .validate_space_domain_metrics(&product, span)
                                .then_some(product);
                        }
                        Err(radix_types::space::SpaceProductError::Unspecialized) => {
                            self.emit_space_specialize_error(
                                space_name,
                                &SpaceSpecializeError::ArityMismatch,
                                span,
                            );
                        }
                        Err(radix_types::space::SpaceProductError::Axis(name)) => {
                            self.error_id_with_args(
                                SemanticErrorKind::DefinitionDuplicate,
                                DiagnosticId::SpaceDuplicateAxis,
                                span,
                                &[(
                                    "name",
                                    self.interner
                                        .map_or_else(String::new, |i| i.resolve(name).to_owned()),
                                )],
                            );
                        }
                        Err(radix_types::space::SpaceProductError::Method(name)) => {
                            self.error_id_with_args(
                                SemanticErrorKind::DefinitionDuplicate,
                                DiagnosticId::SpaceDuplicateMethod,
                                span,
                                &[(
                                    "name",
                                    self.interner
                                        .map_or_else(String::new, |i| i.resolve(name).to_owned()),
                                )],
                            );
                        }
                    }
                }
                None
            }
        }
    }

    fn collect_hir_space_expr_axis_bindings(
        &self,
        expr: &HirSpaceExpr,
    ) -> Vec<(DefId, Symbol, TypeId)> {
        fn visit(
            tc: &TypeChecker<'_>,
            expr: &HirSpaceExpr,
            seen: &mut FxHashSet<DefId>,
            out: &mut Vec<(DefId, Symbol, TypeId)>,
        ) {
            match &expr.kind {
                HirSpaceExprKind::Named {
                    def_id: Some(space_def),
                    ..
                } => {
                    if let Some(spec) = tc.types.space_domain(*space_def) {
                        for axis in &spec.axes {
                            if seen.insert(axis.def_id) {
                                out.push((axis.def_id, axis.name, axis.ty));
                            }
                        }
                    } else {
                        for (axis_def, axis_name) in tc.resolver.space_axes_for_def_id(*space_def) {
                            if seen.insert(axis_def) {
                                out.push((axis_def, axis_name, tc.error_type));
                            }
                        }
                    }
                }
                HirSpaceExprKind::Named { def_id: None, .. } => {}
                HirSpaceExprKind::Paren(inner)
                | HirSpaceExprKind::Apply { base: inner, .. }
                | HirSpaceExprKind::Specialize { base: inner, .. }
                | HirSpaceExprKind::Refine { base: inner, .. } => {
                    visit(tc, inner, seen, out);
                }
                HirSpaceExprKind::Mapping {
                    domain: left,
                    codomain: right,
                }
                | HirSpaceExprKind::Binder {
                    domain: left,
                    body: right,
                    ..
                }
                | HirSpaceExprKind::Binary { left, right, .. }
                | HirSpaceExprKind::Relation { left, right } => {
                    visit(tc, left, seen, out);
                    visit(tc, right, seen, out);
                }
            }
        }
        let mut out = Vec::new();
        let mut seen = FxHashSet::default();
        visit(self, expr, &mut seen, &mut out);
        out
    }

    /// Check one statically declared [`HirSpaceAxis`] domain against its declared type.
    fn check_space_axis(
        &mut self,
        space_name: Symbol,
        axis: &mut HirSpaceAxis,
    ) -> Option<SpaceAxisSpec> {
        let axis_ty = axis.ty;
        let axis_name = axis.name;
        let domain_span = axis.domain.span;
        if let Some(source_def) = self.named_space_axis_source(&axis.domain) {
            return self.check_space_axis_named_domain(space_name, axis, source_def);
        }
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
                    origin: None,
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
                    origin: None,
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
        let is_int_carrier = self.is_integer_step_carrier(axis_ty);
        extract_static_axis_value_with(
            expr,
            is_int_carrier,
            self.types,
            &|def_id| self.fn_scope.size_params.name_for_def(def_id),
            &self.const_values.const_int_values,
            &self.const_values.const_float_values,
            &|def_id| self.variants.variant_parent.contains_key(&def_id),
        )
    }

    pub(super) fn extract_static_int_axis_value(
        &mut self,
        expr: &HirExpression,
    ) -> Result<SpaceAxisValue, StaticValueError> {
        extract_static_int_axis_value_with(
            expr,
            self.types,
            &|def_id| self.fn_scope.size_params.name_for_def(def_id),
            &self.const_values.const_int_values,
        )
    }

    pub(super) fn emit_axis_error(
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

    pub(super) fn emit_axis_arithmetic_error(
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

    pub(super) fn emit_space_specialize_error(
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
            SpaceSpecializeError::IncompatibleSpaceOperands => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceSetIncompatible,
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
            SpaceSpecializeError::PredicateArithmetic(error) => {
                let reason = index_arithmetic_reason(*error);
                self.errors.push(
                    SemanticError::from_id(
                        DiagnosticId::SpaceSpecializationInvalid,
                        SemanticErrorKind::TypeMismatch,
                        span,
                    )
                    .with_arg("axis", "predicate")
                    .with_arg("reason", reason),
                );
            }
        }
    }

    pub(super) fn check_space_methods(
        &mut self,
        space_def_id: DefId,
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
            space_def_id,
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

        let mut specs: Vec<SpaceMethodSpec> = ctx.specs.into_iter().flatten().collect();
        let size_bindings: Vec<_> = type_params
            .iter()
            .filter(|p| p.kind == radix_syntax::GenericParamKind::Size)
            .map(|p| (p.name, self.types.intern_index(IndexExpr::Param(p.name))))
            .collect();
        for spec in &mut specs {
            spec.size_bindings = size_bindings.clone();
        }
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

        let method_name_text = self.interner.map_or_else(String::new, |interner| {
            interner.resolve(method.name).to_owned()
        });
        let collides_with_intrinsic = self
            .reserved_space_intrinsic_canonical(&method_name_text)
            .is_some();
        if collides_with_intrinsic {
            self.error_id_with_args(
                SemanticErrorKind::DefinitionDuplicate,
                DiagnosticId::SpaceIntrinsicMethodCollision,
                method.span,
                &[("name", method_name_text)],
            );
        }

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
            self.check_store_expr(&mut method.body, method.ret_ty, site);
        }

        // Omit colliding or impure/invalid methods from the domain spec so recovery
        // still resolves `p.<intrinsic>()` and dependent bounds only admit proved-pure
        // zero-argument methods (`#4421`).
        if !collides_with_intrinsic && restricted_ok && valid_ret {
            let order = u32::try_from(idx).unwrap_or(u32::MAX);
            let resolved_ret = self.resolve_inferred_type(method.ret_ty);
            ctx.specs[idx] = Some(SpaceMethodSpec {
                def_id: method.def_id,
                origin: None,
                name: method.name,
                order,
                return_ty: resolved_ret,
                axis_deps: ordered_deps,
                size_bindings: Vec::new(),
            });
            let mut numeric_tys = FxHashSet::default();
            self.collect_predicate_cmp_numeric_tys_expr(&method.body, &mut numeric_tys);
            let axis_types: FxHashMap<DefId, TypeId> = ctx
                .axis_order_by_def
                .keys()
                .filter_map(|&def_id| self.lookup_binding(def_id).map(|b| (def_id, b.ty)))
                .collect();
            let error_type = self.error_type;
            let norm = normalize_space_predicate_with(
                &method.body,
                Some(ctx.axis_order_by_def),
                self.types,
                &SpacePredicateEnv {
                    size_param_for_def: &|def_id| self.fn_scope.size_params.name_for_def(def_id),
                    axis_type_for_def: &|def_id| axis_types.get(&def_id).copied(),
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
                    is_space_axis: &|def_id| ctx.axis_order_by_def.contains_key(&def_id),
                    is_numeric: &|_, ty| numeric_tys.contains(&ty),
                    is_missing_symbol: &|def_id| self.resolver.get_symbol(def_id).is_none(),
                    error_type,
                },
                &mut |_, _| {},
            );
            if let Ok(Some(body_pred)) = norm {
                self.types
                    .register_space_method_body(ctx.space_def_id, order, body_pred);
            }
        }
        ctx.slots[idx] = Some(method);
        ctx.states[idx] = SpaceMethodVisitState::Done;
    }

    /// Return the canonical intrinsic name if `method_name` collides with a
    /// compiler-owned `space` or `point` intrinsic under the active locale pack.
    fn reserved_space_intrinsic_canonical(&self, method_name: &str) -> Option<&'static str> {
        let families = [
            radix_intrinsics::IntrinsicReceiver::Space,
            radix_intrinsics::IntrinsicReceiver::Point,
        ];
        if let Some(pack) = self.config.locale_pack {
            if let Some(canonical) = families
                .iter()
                .find_map(|family| pack.intrinsic_canonical(*family, method_name))
                && let Some(entry) = families
                    .iter()
                    .find_map(|family| radix_intrinsics::lookup_method_named(*family, canonical))
            {
                return Some(entry.faber_name);
            }
            // Latin pack rows without an explicit entry keep identity spelling.
            if pack.metadata.id == "la"
                && let Some(entry) = families
                    .iter()
                    .find_map(|family| radix_intrinsics::lookup_method_named(*family, method_name))
            {
                return Some(entry.faber_name);
            }
            None
        } else {
            families
                .iter()
                .find_map(|family| radix_intrinsics::lookup_method_named(*family, method_name))
                .map(|entry| entry.faber_name)
        }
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
                let mut check_range_or_expr = |side: &HirExpression, expect_range: bool| {
                    if expect_range
                        && let HirExpressionKind::Range {
                            start, end, step, ..
                        } = &peel_implicit_store_wrappers(side).kind
                    {
                        let start_ok =
                            self.validate_space_method_expr(method_name, start, ctx, deps);
                        let end_ok = self.validate_space_method_expr(method_name, end, ctx, deps);
                        let step_ok = step.as_deref().is_none_or(|s| {
                            self.validate_space_method_expr(method_name, s, ctx, deps)
                        });
                        start_ok && end_ok && step_ok
                    } else {
                        self.validate_space_method_expr(method_name, side, ctx, deps)
                    }
                };
                let lhs_ok = check_range_or_expr(
                    lhs,
                    matches!(op, HirBinOp::Contains | HirBinOp::NotContains),
                );
                let rhs_ok = check_range_or_expr(
                    rhs,
                    matches!(
                        op,
                        HirBinOp::Between
                            | HirBinOp::NotBetween
                            | HirBinOp::InRange
                            | HirBinOp::NotInRange
                    ),
                );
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

fn space_expr_base_def(expr: &HirSpaceExpr) -> Option<DefId> {
    match &expr.kind {
        HirSpaceExprKind::Named { def_id, .. } => *def_id,
        HirSpaceExprKind::Paren(inner)
        | HirSpaceExprKind::Apply { base: inner, .. }
        | HirSpaceExprKind::Specialize { base: inner, .. }
        | HirSpaceExprKind::Refine { base: inner, .. } => space_expr_base_def(inner),
        HirSpaceExprKind::Binary { .. }
        | HirSpaceExprKind::Binder { .. }
        | HirSpaceExprKind::Mapping { .. }
        | HirSpaceExprKind::Relation { .. } => None,
    }
}

fn hir_space_reference(expr: &HirSpaceExpr) -> Option<SpaceRef> {
    expr.to_space_ref()
}

fn hir_contains_binder(expr: &HirSpaceExpr) -> bool {
    match &expr.kind {
        HirSpaceExprKind::Binder { .. } => true,
        HirSpaceExprKind::Named { .. } => false,
        HirSpaceExprKind::Paren(inner)
        | HirSpaceExprKind::Apply { base: inner, .. }
        | HirSpaceExprKind::Specialize { base: inner, .. }
        | HirSpaceExprKind::Refine { base: inner, .. } => hir_contains_binder(inner),
        HirSpaceExprKind::Binary { left, right, .. }
        | HirSpaceExprKind::Relation { left, right }
        | HirSpaceExprKind::Mapping {
            domain: left,
            codomain: right,
        } => hir_contains_binder(left) || hir_contains_binder(right),
    }
}

fn hir_contains_relation(expr: &HirSpaceExpr, types: &TypeTable) -> bool {
    match &expr.kind {
        HirSpaceExprKind::Apply { .. } | HirSpaceExprKind::Binder { .. } => false,
        HirSpaceExprKind::Relation { .. } => true,
        HirSpaceExprKind::Named { def_id, .. } => {
            def_id.is_some_and(|id| types.space_relation(id).is_some())
        }
        HirSpaceExprKind::Paren(inner)
        | HirSpaceExprKind::Specialize { base: inner, .. }
        | HirSpaceExprKind::Refine { base: inner, .. } => hir_contains_relation(inner, types),
        HirSpaceExprKind::Mapping {
            domain: left,
            codomain: right,
        }
        | HirSpaceExprKind::Binary { left, right, .. } => {
            hir_contains_relation(left, types) || hir_contains_relation(right, types)
        }
    }
}

fn hir_mapping_reference(expr: &HirSpaceExpr, types: &TypeTable) -> Option<SpaceRef> {
    match &expr.kind {
        HirSpaceExprKind::Mapping { .. } => hir_space_reference(expr),
        HirSpaceExprKind::Paren(inner) => hir_mapping_reference(inner, types),
        HirSpaceExprKind::Named {
            def_id: Some(id), ..
        } => types.space_mapping(*id).map(|_| SpaceRef::Named(*id)),
        HirSpaceExprKind::Specialize { base, args } => Some(SpaceRef::Specialize {
            base: Box::new(hir_mapping_reference(base, types)?),
            args: args.clone(),
        }),
        _ => None,
    }
}

fn mapping_spec_from_ref(
    reference: &SpaceRef,
    types: &TypeTable,
) -> Option<radix_types::space::SpaceMappingSpec> {
    match reference {
        SpaceRef::Mapping { domain, codomain } => Some(radix_types::space::SpaceMappingSpec {
            type_param_names: Vec::new(),
            domain: (**domain).clone(),
            codomain: (**codomain).clone(),
            alias: None,
        }),
        SpaceRef::Named(id) => {
            let mut spec = types.space_mapping(*id)?.clone();
            spec.alias = Some(reference.clone());
            Some(spec)
        }
        SpaceRef::Specialize { base, .. } => {
            let mut spec = mapping_spec_from_ref(base, types)?;
            spec.alias = Some(reference.clone());
            Some(spec)
        }
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SpaceMethodVisitState {
    Unvisited,
    Visiting,
    Done,
}

struct SpaceMethodCheckCtx<'a> {
    space_def_id: DefId,
    axis_order_by_def: &'a FxHashMap<DefId, u32>,
    size_param_defs: &'a FxHashSet<DefId>,
    method_index_by_def: &'a FxHashMap<DefId, usize>,
    method_defs: &'a FxHashSet<DefId>,
    states: Vec<SpaceMethodVisitState>,
    deps_by_idx: Vec<Vec<DefId>>,
    specs: Vec<Option<SpaceMethodSpec>>,
    slots: &'a mut Vec<Option<HirSpaceMethod>>,
}

impl TypeChecker<'_> {
    fn check_and_normalize_space_constraints(
        &mut self,
        constraints: &mut [HirSpaceConstraint],
        axis_map: Option<&FxHashMap<DefId, u32>>,
        axis_types: Option<&FxHashMap<DefId, TypeId>>,
    ) -> Option<SpacePredicateExpr> {
        let mut clauses = Vec::with_capacity(constraints.len());
        let mut all_ok = true;
        for constraint in constraints.iter_mut() {
            let errors_before = self.errors.len();
            let pred_ty = self.check_expr(&mut constraint.predicate);
            let typecheck_ok = self.errors.len() == errors_before && pred_ty != self.error_type;
            match self.validate_and_normalize_predicate(&constraint.predicate, axis_map, axis_types)
            {
                Ok(normalized) => {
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
                    if let Some(expr) = normalized {
                        let clause = match constraint.polarity {
                            SpaceConstraintPolarity::With => expr,
                            SpaceConstraintPolarity::Without => SpacePredicateExpr::not(expr),
                        };
                        clauses.push(clause);
                    }
                }
                Err(()) => {
                    all_ok = false;
                }
            }
        }
        if all_ok {
            Some(SpacePredicateExpr::conjunction(clauses))
        } else {
            None
        }
    }

    fn validate_and_normalize_predicate(
        &mut self,
        expr: &HirExpression,
        axis_map: Option<&FxHashMap<DefId, u32>>,
        axis_types: Option<&FxHashMap<DefId, TypeId>>,
    ) -> Result<Option<SpacePredicateExpr>, ()> {
        let mut numeric_tys = FxHashSet::default();
        self.collect_predicate_cmp_numeric_tys_expr(expr, &mut numeric_tys);
        let mut errors_to_emit: Vec<(DiagnosticId, Span)> = Vec::new();
        let error_type = self.error_type;
        let result = normalize_space_predicate_with(
            expr,
            axis_map,
            self.types,
            &SpacePredicateEnv {
                size_param_for_def: &|def_id| self.fn_scope.size_params.name_for_def(def_id),
                axis_type_for_def: &|def_id| axis_types.and_then(|m| m.get(&def_id).copied()),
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
                is_space_axis: &|def_id| {
                    self.resolver
                        .get_symbol(def_id)
                        .is_some_and(|s| s.kind == crate::SymbolKind::SpaceAxis)
                },
                is_numeric: &|_, ty| numeric_tys.contains(&ty),
                is_missing_symbol: &|def_id| self.resolver.get_symbol(def_id).is_none(),
                error_type,
            },
            &mut |fail, span| match fail {
                SpacePredicateFail::UnsupportedExpr => {
                    errors_to_emit.push((DiagnosticId::SpacePredicateUnsupportedExpr, span));
                }
                SpacePredicateFail::RuntimeInput => {
                    errors_to_emit.push((DiagnosticId::SpacePredicateRuntimeInput, span));
                }
                SpacePredicateFail::CallForbidden => {
                    errors_to_emit.push((DiagnosticId::SpacePredicateCallForbidden, span));
                }
                SpacePredicateFail::MethodCall(hir_id, name) => {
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
                    errors_to_emit.push((id, span));
                }
                SpacePredicateFail::MutationForbidden => {
                    errors_to_emit.push((DiagnosticId::SpacePredicateMutationForbidden, span));
                }
            },
        );
        for (id, span) in errors_to_emit {
            self.error_id(SemanticErrorKind::TypeMismatch, id, span);
        }
        result
    }

    pub(super) fn collect_predicate_cmp_numeric_tys_expr(
        &self,
        expr: &HirExpression,
        out: &mut FxHashSet<TypeId>,
    ) {
        let inner = peel_implicit_store_wrappers(expr);
        match &inner.kind {
            HirExpressionKind::Unary(_, op) => {
                self.collect_predicate_cmp_numeric_tys_expr(op, out);
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                if matches!(
                    op,
                    HirBinOp::Lt | HirBinOp::LtEq | HirBinOp::Gt | HirBinOp::GtEq
                ) {
                    if let Some(ty) = lhs.ty
                        && self.is_numeric(ty)
                    {
                        out.insert(ty);
                    }
                    if let Some(ty) = rhs.ty
                        && self.is_numeric(ty)
                    {
                        out.insert(ty);
                    }
                }
                self.collect_predicate_cmp_numeric_tys_expr(lhs, out);
                self.collect_predicate_cmp_numeric_tys_expr(rhs, out);
            }
            HirExpressionKind::Range {
                start, end, step, ..
            } => {
                self.collect_predicate_cmp_numeric_tys_expr(start, out);
                self.collect_predicate_cmp_numeric_tys_expr(end, out);
                if let Some(step_expr) = step.as_deref() {
                    self.collect_predicate_cmp_numeric_tys_expr(step_expr, out);
                }
            }
            HirExpressionKind::Array(elems) => {
                for elem in elems {
                    if let HirArrayElement::Expr(e) = elem {
                        self.collect_predicate_cmp_numeric_tys_expr(e, out);
                    }
                }
            }
            HirExpressionKind::Block(block) => {
                self.collect_predicate_cmp_numeric_tys_block(block, out);
            }
            HirExpressionKind::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                self.collect_predicate_cmp_numeric_tys_expr(cond, out);
                self.collect_predicate_cmp_numeric_tys_block(then_block, out);
                if let Some(else_block) = else_block {
                    self.collect_predicate_cmp_numeric_tys_block(else_block, out);
                }
            }
            _ => {}
        }
    }

    fn collect_predicate_cmp_numeric_tys_block(
        &self,
        block: &HirBlock,
        out: &mut FxHashSet<TypeId>,
    ) {
        for stmt in &block.statements {
            match &stmt.kind {
                HirStatementKind::Local(local) => {
                    if let Some(init) = local.init.as_ref() {
                        self.collect_predicate_cmp_numeric_tys_expr(init, out);
                    }
                }
                HirStatementKind::Expr(expr)
                | HirStatementKind::Return(Some(expr))
                | HirStatementKind::ReturnThread(Some(expr))
                | HirStatementKind::ReduceNext(expr) => {
                    self.collect_predicate_cmp_numeric_tys_expr(expr, out);
                }
                HirStatementKind::Guard(guard) => {
                    for clause in &guard.clauses {
                        self.collect_predicate_cmp_numeric_tys_expr(&clause.cond, out);
                        self.collect_predicate_cmp_numeric_tys_block(&clause.body, out);
                    }
                }
                _ => {}
            }
        }
        if let Some(tail) = block.expr.as_deref() {
            self.collect_predicate_cmp_numeric_tys_expr(tail, out);
        }
    }
}

enum SpacePredicateFail {
    UnsupportedExpr,
    RuntimeInput,
    CallForbidden,
    MethodCall(radix_hir::HirId, Symbol),
    MutationForbidden,
}

struct SpacePredicateEnv<'a> {
    size_param_for_def: &'a dyn Fn(DefId) -> Option<Symbol>,
    axis_type_for_def: &'a dyn Fn(DefId) -> Option<TypeId>,
    const_int_values: &'a FxHashMap<DefId, i128>,
    is_static_const_int: &'a dyn Fn(DefId) -> bool,
    const_float_values: &'a FxHashMap<DefId, f64>,
    const_bool_values: &'a FxHashMap<DefId, bool>,
    const_text_values: &'a FxHashMap<DefId, Symbol>,
    is_variant: &'a dyn Fn(DefId) -> bool,
    is_space_axis: &'a dyn Fn(DefId) -> bool,
    is_numeric: &'a dyn Fn(&TypeTable, TypeId) -> bool,
    is_missing_symbol: &'a dyn Fn(DefId) -> bool,
    error_type: TypeId,
}

fn extract_static_axis_value_with(
    expr: &HirExpression,
    is_int_carrier: bool,
    types: &mut TypeTable,
    size_param_for_def: &dyn Fn(DefId) -> Option<Symbol>,
    const_int_values: &FxHashMap<DefId, i128>,
    const_float_values: &FxHashMap<DefId, f64>,
    is_variant: &dyn Fn(DefId) -> bool,
) -> Result<SpaceAxisValue, StaticValueError> {
    let inner = peel_implicit_store_wrappers(expr);
    if is_int_carrier {
        return extract_static_int_axis_value_with(
            inner,
            types,
            size_param_for_def,
            const_int_values,
        );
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
            if let Some(&f) = const_float_values.get(def_id) {
                if f.is_finite() {
                    Ok(SpaceAxisValue::FloatBits(
                        SpaceAxisValue::canonical_f64_bits(f),
                    ))
                } else {
                    Err(StaticValueError::Unbounded)
                }
            } else if is_variant(*def_id) {
                Ok(SpaceAxisValue::EnumVariant(*def_id))
            } else {
                Err(StaticValueError::RuntimeDependent)
            }
        }
        _ => Err(StaticValueError::RuntimeDependent),
    }
}

fn extract_static_int_axis_value_with(
    expr: &HirExpression,
    types: &mut TypeTable,
    size_param_for_def: &dyn Fn(DefId) -> Option<Symbol>,
    const_int_values: &FxHashMap<DefId, i128>,
) -> Result<SpaceAxisValue, StaticValueError> {
    let inner = peel_implicit_store_wrappers(expr);
    if is_unbounded_or_nonfinite_expr(inner) {
        return Err(StaticValueError::Unbounded);
    }
    if let Some(val) = super::integer_range::const_int_value_resolved(inner, const_int_values) {
        return Ok(SpaceAxisValue::Int(val));
    }
    let idx = expr_to_size_index_with(inner, types, size_param_for_def, const_int_values)?;
    Ok(SpaceAxisValue::SizeExpr(idx))
}

fn expr_to_size_index_with(
    expr: &HirExpression,
    types: &mut TypeTable,
    size_param_for_def: &dyn Fn(DefId) -> Option<Symbol>,
    const_int_values: &FxHashMap<DefId, i128>,
) -> Result<IndexId, StaticValueError> {
    let inner = peel_implicit_store_wrappers(expr);
    if is_unbounded_or_nonfinite_expr(inner) {
        return Err(StaticValueError::Unbounded);
    }
    if let Some(val) = super::integer_range::const_int_value_resolved(inner, const_int_values) {
        let natural = u64::try_from(val).map_err(|_| {
            if val < 0 {
                StaticValueError::Arithmetic(IndexArithmeticError::Negative)
            } else {
                StaticValueError::Arithmetic(IndexArithmeticError::Overflow)
            }
        })?;
        return Ok(types.intern_index(IndexExpr::Literal(natural)));
    }
    match &inner.kind {
        HirExpressionKind::Literal(HirLiteral::Int(v) | HirLiteral::IntText { value: v, .. }) => {
            Ok(types.intern_index(IndexExpr::Literal(*v)))
        }
        HirExpressionKind::Path(def_id) => {
            if let Some(name) = size_param_for_def(*def_id) {
                Ok(types.intern_index(IndexExpr::Param(name)))
            } else if let Some(&val) = const_int_values.get(def_id) {
                let natural = u64::try_from(val).map_err(|_| {
                    if val < 0 {
                        StaticValueError::Arithmetic(IndexArithmeticError::Negative)
                    } else {
                        StaticValueError::Arithmetic(IndexArithmeticError::Overflow)
                    }
                })?;
                Ok(types.intern_index(IndexExpr::Literal(natural)))
            } else {
                Err(StaticValueError::RuntimeDependent)
            }
        }
        HirExpressionKind::Binary(op, lhs, rhs) => match op {
            HirBinOp::Add => {
                let l = expr_to_size_index_with(lhs, types, size_param_for_def, const_int_values)?;
                let r = expr_to_size_index_with(rhs, types, size_param_for_def, const_int_values)?;
                add_index_terms(types, l, r).map_err(StaticValueError::Arithmetic)
            }
            HirBinOp::Sub => {
                let l = expr_to_size_index_with(lhs, types, size_param_for_def, const_int_values)?;
                let r = expr_to_size_index_with(rhs, types, size_param_for_def, const_int_values)?;
                subtract_index_terms(types, l, r).map_err(StaticValueError::Arithmetic)
            }
            HirBinOp::Mul => {
                if let Some(factor) = super::integer_range::const_int_value_resolved(
                    peel_implicit_store_wrappers(rhs),
                    const_int_values,
                ) {
                    let factor = u64::try_from(factor).map_err(|_| {
                        if factor < 0 {
                            StaticValueError::Arithmetic(IndexArithmeticError::Negative)
                        } else {
                            StaticValueError::Arithmetic(IndexArithmeticError::Overflow)
                        }
                    })?;
                    let base =
                        expr_to_size_index_with(lhs, types, size_param_for_def, const_int_values)?;
                    scale_index(types, base, factor).map_err(StaticValueError::Arithmetic)
                } else if let Some(factor) = super::integer_range::const_int_value_resolved(
                    peel_implicit_store_wrappers(lhs),
                    const_int_values,
                ) {
                    let factor = u64::try_from(factor).map_err(|_| {
                        if factor < 0 {
                            StaticValueError::Arithmetic(IndexArithmeticError::Negative)
                        } else {
                            StaticValueError::Arithmetic(IndexArithmeticError::Overflow)
                        }
                    })?;
                    let base =
                        expr_to_size_index_with(rhs, types, size_param_for_def, const_int_values)?;
                    scale_index(types, base, factor).map_err(StaticValueError::Arithmetic)
                } else {
                    Err(StaticValueError::RuntimeDependent)
                }
            }
            HirBinOp::Div => {
                let Some(divisor) = super::integer_range::const_int_value_resolved(
                    peel_implicit_store_wrappers(rhs),
                    const_int_values,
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
                let numerator =
                    expr_to_size_index_with(lhs, types, size_param_for_def, const_int_values)?;
                divide_index_exact(types, numerator, divisor).map_err(StaticValueError::Arithmetic)
            }
            _ => Err(StaticValueError::RuntimeDependent),
        },
        _ => Err(StaticValueError::RuntimeDependent),
    }
}

pub(super) fn static_const_int_expr_with(
    expr: &HirExpression,
    const_int_values: &FxHashMap<DefId, i128>,
    is_static_const_int: &dyn Fn(DefId) -> bool,
) -> Option<i128> {
    let inner = peel_implicit_store_wrappers(expr);
    if !expr_uses_only_static_int_leaves_with(inner, is_static_const_int) {
        return None;
    }
    super::integer_range::const_int_value_resolved(inner, const_int_values)
}

fn expr_uses_only_static_int_leaves_with(
    expr: &HirExpression,
    is_static_const_int: &dyn Fn(DefId) -> bool,
) -> bool {
    let inner = peel_implicit_store_wrappers(expr);
    match &inner.kind {
        HirExpressionKind::Literal(
            HirLiteral::Int(_) | HirLiteral::IntText { .. } | HirLiteral::BigInt(_),
        ) => true,
        HirExpressionKind::Path(def_id) => is_static_const_int(*def_id),
        HirExpressionKind::Unary(_, operand) => {
            expr_uses_only_static_int_leaves_with(operand, is_static_const_int)
        }
        HirExpressionKind::Binary(_, lhs, rhs) => {
            expr_uses_only_static_int_leaves_with(lhs, is_static_const_int)
                && expr_uses_only_static_int_leaves_with(rhs, is_static_const_int)
        }
        _ => false,
    }
}

pub(super) enum MembershipCarrierKind {
    RangeOnly,
    ArrayOnly,
    RangeOrArray,
}

pub(super) fn classify_membership_binop<'a>(
    op: HirBinOp,
    lhs: &'a HirExpression,
    rhs: &'a HirExpression,
) -> Option<(
    &'a HirExpression,
    &'a HirExpression,
    bool,
    MembershipCarrierKind,
    bool,
)> {
    match op {
        HirBinOp::InRange => Some((lhs, rhs, false, MembershipCarrierKind::RangeOnly, false)),
        HirBinOp::NotInRange => Some((lhs, rhs, true, MembershipCarrierKind::RangeOnly, false)),
        HirBinOp::Between => Some((lhs, rhs, false, MembershipCarrierKind::ArrayOnly, false)),
        HirBinOp::NotBetween => Some((lhs, rhs, true, MembershipCarrierKind::ArrayOnly, false)),
        HirBinOp::Contains => Some((rhs, lhs, false, MembershipCarrierKind::RangeOrArray, true)),
        HirBinOp::NotContains => Some((rhs, lhs, true, MembershipCarrierKind::RangeOrArray, true)),
        _ => None,
    }
}

enum NormalizedPredicateCarrier {
    Range {
        start: Option<SpacePredicateExpr>,
        end: Option<SpacePredicateExpr>,
        inclusive: bool,
        step: u64,
    },
    List(Option<Vec<SpacePredicateExpr>>),
}

fn normalize_space_predicate_membership_carrier(
    carrier: &HirExpression,
    carrier_kind: MembershipCarrierKind,
    axis_map: Option<&FxHashMap<DefId, u32>>,
    types: &mut TypeTable,
    env: &SpacePredicateEnv<'_>,
    report: &mut dyn FnMut(SpacePredicateFail, Span),
) -> Result<NormalizedPredicateCarrier, ()> {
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
                report(SpacePredicateFail::UnsupportedExpr, end.span);
                Err(())
            } else {
                let s = normalize_space_predicate_with(start, axis_map, types, env, report);
                let e = normalize_space_predicate_with(end, axis_map, types, env, report);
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
                        report(SpacePredicateFail::RuntimeInput, step_expr.span);
                        Err(())
                    }
                } else {
                    Ok(1)
                };
                match (s, e, step_val) {
                    (Ok(start), Ok(end), Ok(step)) => Ok(NormalizedPredicateCarrier::Range {
                        start,
                        end,
                        inclusive: matches!(kind, HirRangeKind::Inclusive),
                        step,
                    }),
                    _ => Err(()),
                }
            }
        }
        HirExpressionKind::Array(elements)
            if !matches!(carrier_kind, MembershipCarrierKind::RangeOnly) =>
        {
            let mut elems = Vec::with_capacity(elements.len());
            let mut all_present = true;
            let mut ok = true;
            for element in elements {
                match element {
                    HirArrayElement::Expr(elem_expr) => {
                        match normalize_space_predicate_with(
                            elem_expr, axis_map, types, env, report,
                        ) {
                            Ok(Some(norm)) => elems.push(norm),
                            Ok(None) => all_present = false,
                            Err(()) => ok = false,
                        }
                    }
                    HirArrayElement::Spread(spread_expr) => {
                        report(SpacePredicateFail::RuntimeInput, spread_expr.span);
                        ok = false;
                    }
                    HirArrayElement::Infer(span) => {
                        report(SpacePredicateFail::UnsupportedExpr, *span);
                        ok = false;
                    }
                }
            }
            if ok {
                Ok(NormalizedPredicateCarrier::List(
                    all_present.then_some(elems),
                ))
            } else {
                Err(())
            }
        }
        HirExpressionKind::Path(_) => {
            report(SpacePredicateFail::RuntimeInput, carrier_inner.span);
            Err(())
        }
        _ => {
            report(SpacePredicateFail::UnsupportedExpr, carrier_inner.span);
            Err(())
        }
    }
}

fn normalize_space_predicate_with(
    expr: &HirExpression,
    axis_map: Option<&FxHashMap<DefId, u32>>,
    types: &mut TypeTable,
    env: &SpacePredicateEnv<'_>,
    report: &mut dyn FnMut(SpacePredicateFail, Span),
) -> Result<Option<SpacePredicateExpr>, ()> {
    let inner = peel_implicit_store_wrappers(expr);
    if is_unbounded_or_nonfinite_expr(inner) {
        report(SpacePredicateFail::UnsupportedExpr, inner.span);
        return Err(());
    }
    match &inner.kind {
        HirExpressionKind::Literal(lit) => match lit {
            HirLiteral::Int(v) | HirLiteral::IntText { value: v, .. } => Ok(Some(
                SpacePredicateExpr::Value(SpaceAxisValue::Int(i128::from(*v))),
            )),
            HirLiteral::BigInt(digits) => {
                let Some(val) =
                    radix_types::big_literal::parse_big_literal(digits).and_then(|m| m.to_i128())
                else {
                    report(SpacePredicateFail::UnsupportedExpr, inner.span);
                    return Err(());
                };
                Ok(Some(SpacePredicateExpr::Value(SpaceAxisValue::Int(val))))
            }
            HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. } => {
                if v.is_finite() {
                    Ok(Some(SpacePredicateExpr::Value(SpaceAxisValue::FloatBits(
                        SpaceAxisValue::canonical_f64_bits(*v),
                    ))))
                } else {
                    report(SpacePredicateFail::UnsupportedExpr, inner.span);
                    Err(())
                }
            }
            HirLiteral::Bool(b) => Ok(Some(SpacePredicateExpr::Value(SpaceAxisValue::Bool(*b)))),
            HirLiteral::String(sym) | HirLiteral::Ascii(sym) => {
                Ok(Some(SpacePredicateExpr::Value(SpaceAxisValue::Text(*sym))))
            }
            HirLiteral::Nil => Ok(Some(SpacePredicateExpr::Value(SpaceAxisValue::Nil))),
            HirLiteral::Infinity
            | HirLiteral::NaN
            | HirLiteral::Bytes(_)
            | HirLiteral::JsonValue(_)
            | HirLiteral::Regex(..) => {
                report(SpacePredicateFail::UnsupportedExpr, inner.span);
                Err(())
            }
        },
        HirExpressionKind::Path(def_id) => {
            if let Some(order) = axis_map.and_then(|m| m.get(def_id).copied()) {
                Ok(Some(SpacePredicateExpr::Axis(order)))
            } else if axis_map.is_none() && (env.is_space_axis)(*def_id) {
                Ok(None)
            } else if let Some(param_name) = (env.size_param_for_def)(*def_id) {
                let idx = types.intern_index(IndexExpr::Param(param_name));
                Ok(Some(SpacePredicateExpr::Value(SpaceAxisValue::SizeExpr(
                    idx,
                ))))
            } else if (env.is_static_const_int)(*def_id)
                && let Some(&val) = env.const_int_values.get(def_id)
            {
                Ok(Some(SpacePredicateExpr::Value(SpaceAxisValue::Int(val))))
            } else if let Some(&f) = env.const_float_values.get(def_id) {
                if f.is_finite() {
                    Ok(Some(SpacePredicateExpr::Value(SpaceAxisValue::FloatBits(
                        SpaceAxisValue::canonical_f64_bits(f),
                    ))))
                } else {
                    report(SpacePredicateFail::UnsupportedExpr, inner.span);
                    Err(())
                }
            } else if let Some(&b) = env.const_bool_values.get(def_id) {
                Ok(Some(SpacePredicateExpr::Value(SpaceAxisValue::Bool(b))))
            } else if let Some(&sym) = env.const_text_values.get(def_id) {
                Ok(Some(SpacePredicateExpr::Value(SpaceAxisValue::Text(sym))))
            } else if (env.is_variant)(*def_id) {
                Ok(Some(SpacePredicateExpr::Value(
                    SpaceAxisValue::EnumVariant(*def_id),
                )))
            } else {
                if !(inner.ty == Some(env.error_type) && (env.is_missing_symbol)(*def_id)) {
                    report(SpacePredicateFail::RuntimeInput, inner.span);
                }
                Err(())
            }
        }
        HirExpressionKind::Unary(op, operand) => {
            if *op == HirUnOp::Neg
                && let Some(val) =
                    static_const_int_expr_with(inner, env.const_int_values, env.is_static_const_int)
            {
                return Ok(Some(SpacePredicateExpr::Value(SpaceAxisValue::Int(val))));
            }
            let pred_op = match op {
                HirUnOp::Not => SpacePredicateUnOp::Not,
                HirUnOp::Neg => SpacePredicateUnOp::Neg,
                HirUnOp::BitNot => SpacePredicateUnOp::BitNot,
            };
            let inner_pred = normalize_space_predicate_with(operand, axis_map, types, env, report)?;
            Ok(inner_pred.map(|op_expr| SpacePredicateExpr::Unary {
                op: pred_op,
                operand: Box::new(op_expr),
            }))
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            if let Some((probe, carrier, negated, carrier_kind, is_reverse)) =
                classify_membership_binop(*op, lhs, rhs)
            {
                let (probe_norm, carrier_norm) = if is_reverse {
                    let c = normalize_space_predicate_membership_carrier(
                        carrier,
                        carrier_kind,
                        axis_map,
                        types,
                        env,
                        report,
                    );
                    let p = normalize_space_predicate_with(probe, axis_map, types, env, report);
                    (p, c)
                } else {
                    let p = normalize_space_predicate_with(probe, axis_map, types, env, report);
                    let c = normalize_space_predicate_membership_carrier(
                        carrier,
                        carrier_kind,
                        axis_map,
                        types,
                        env,
                        report,
                    );
                    (p, c)
                };
                return match (probe_norm, carrier_norm) {
                    (
                        Ok(Some(value)),
                        Ok(NormalizedPredicateCarrier::Range {
                            start: Some(start),
                            end: Some(end),
                            inclusive,
                            step,
                        }),
                    ) => Ok(Some(SpacePredicateExpr::InRange {
                        value: Box::new(value),
                        start: Box::new(start),
                        end: Box::new(end),
                        inclusive,
                        step,
                        negated,
                    })),
                    (Ok(Some(value)), Ok(NormalizedPredicateCarrier::List(Some(elements)))) => {
                        Ok(Some(SpacePredicateExpr::InList {
                            value: Box::new(value),
                            elements,
                            negated,
                        }))
                    }
                    (Ok(_), Ok(_)) => Ok(None),
                    _ => Err(()),
                };
            }

            let lhs_norm = normalize_space_predicate_with(lhs, axis_map, types, env, report);
            let rhs_norm = normalize_space_predicate_with(rhs, axis_map, types, env, report);
            let (lhs_opt, rhs_opt) = match (lhs_norm, rhs_norm) {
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
                        report(SpacePredicateFail::UnsupportedExpr, inner.span);
                        return Err(());
                    }
                    match op {
                        HirBinOp::Lt => SpacePredicateBinOp::Lt,
                        HirBinOp::LtEq => SpacePredicateBinOp::LtEq,
                        HirBinOp::Gt => SpacePredicateBinOp::Gt,
                        HirBinOp::GtEq => SpacePredicateBinOp::GtEq,
                        _ => {
                            report(SpacePredicateFail::UnsupportedExpr, inner.span);
                            return Err(());
                        }
                    }
                }
                HirBinOp::FuzzyEq
                | HirBinOp::FuzzyNotEq
                | HirBinOp::Coalesce
                | HirBinOp::Dot
                | HirBinOp::Cross
                | HirBinOp::TensorProduct
                | HirBinOp::Hadamard
                | HirBinOp::HadamardDiv => {
                    report(SpacePredicateFail::UnsupportedExpr, inner.span);
                    return Err(());
                }
                HirBinOp::InRange
                | HirBinOp::NotInRange
                | HirBinOp::Between
                | HirBinOp::NotBetween
                | HirBinOp::Contains
                | HirBinOp::NotContains => {
                    report(SpacePredicateFail::UnsupportedExpr, inner.span);
                    return Err(());
                }
            };
            match (lhs_opt, rhs_opt) {
                (Some(l), Some(r)) => Ok(Some(SpacePredicateExpr::Binary {
                    op: pred_op,
                    lhs: Box::new(l),
                    rhs: Box::new(r),
                })),
                _ => Ok(None),
            }
        }
        HirExpressionKind::Call(..) => {
            report(SpacePredicateFail::CallForbidden, inner.span);
            Err(())
        }
        HirExpressionKind::Field(..) | HirExpressionKind::MethodCall(..) => {
            normalize_space_projection_with(inner, axis_map, types, env, report)
        }
        HirExpressionKind::Assign(..)
        | HirExpressionKind::ConversionAssign { .. }
        | HirExpressionKind::ShapedConversionAssign(_)
        | HirExpressionKind::CopyInto { .. }
        | HirExpressionKind::SinkInto { .. } => {
            report(SpacePredicateFail::MutationForbidden, inner.span);
            Err(())
        }
        HirExpressionKind::ReadLine
        | HirExpressionKind::Index(..)
        | HirExpressionKind::OptionalChain(..)
        | HirExpressionKind::NonNull(..)
        | HirExpressionKind::Ref(..)
        | HirExpressionKind::Deref(..) => {
            report(SpacePredicateFail::RuntimeInput, inner.span);
            Err(())
        }
        HirExpressionKind::Block(block) => {
            if !scan_block_for_predicate_errors_with(block, axis_map, types, env, report) {
                report(SpacePredicateFail::UnsupportedExpr, inner.span);
            }
            Err(())
        }
        HirExpressionKind::If {
            cond,
            then_block,
            else_block,
            ..
        } => {
            let mut reported = false;
            let _ =
                normalize_space_predicate_with(cond, axis_map, types, env, &mut |failure, span| {
                    reported = true;
                    report(failure, span);
                });
            reported |=
                scan_block_for_predicate_errors_with(then_block, axis_map, types, env, report);
            if let Some(else_block) = else_block {
                reported |=
                    scan_block_for_predicate_errors_with(else_block, axis_map, types, env, report);
            }
            if !reported {
                report(SpacePredicateFail::UnsupportedExpr, inner.span);
            }
            Err(())
        }
        HirExpressionKind::Error => Err(()),
        HirExpressionKind::Empty
        | HirExpressionKind::Gradient { .. }
        | HirExpressionKind::Match { .. }
        | HirExpressionKind::PolicyDispatch { .. }
        | HirExpressionKind::PolicyTest { .. }
        | HirExpressionKind::For { .. }
        | HirExpressionKind::ForLockstep { .. }
        | HirExpressionKind::ForFields { .. }
        | HirExpressionKind::MapFields { .. }
        | HirExpressionKind::ForRange { .. }
        | HirExpressionKind::Range { .. }
        | HirExpressionKind::Marked { .. }
        | HirExpressionKind::Array(_)
        | HirExpressionKind::Struct(..)
        | HirExpressionKind::Tuple(..)
        | HirExpressionKind::FormatCall(..)
        | HirExpressionKind::Comptime(_)
        | HirExpressionKind::Embed(_)
        | HirExpressionKind::Assert(..)
        | HirExpressionKind::Panic(_)
        | HirExpressionKind::Throw(_)
        | HirExpressionKind::Handled { .. }
        | HirExpressionKind::Trap(_)
        | HirExpressionKind::CallDefault { .. }
        | HirExpressionKind::Closure(..)
        | HirExpressionKind::LegacySuspend(_)
        | HirExpressionKind::ReturnAwait(_)
        | HirExpressionKind::Await(_)
        | HirExpressionKind::Yield(_)
        | HirExpressionKind::Ascribe { .. }
        | HirExpressionKind::Conversion { .. }
        | HirExpressionKind::Widen { .. }
        | HirExpressionKind::Route { .. }
        | HirExpressionKind::TypeCheck { .. }
        | HirExpressionKind::Format { .. }
        | HirExpressionKind::Reduction { .. }
        | HirExpressionKind::CarriedReduction { .. }
        | HirExpressionKind::CarriedReduce { .. }
        | HirExpressionKind::Scan { .. }
        | HirExpressionKind::Sort { .. }
        | HirExpressionKind::SortKeys { .. }
        | HirExpressionKind::ShapedCompare(_)
        | HirExpressionKind::ShapedConversion(_)
        | HirExpressionKind::PointConstruct { .. }
        | HirExpressionKind::SpaceSpecialize { .. } => {
            report(SpacePredicateFail::UnsupportedExpr, inner.span);
            Err(())
        }
    }
}

fn normalize_space_projection_with(
    outer: &HirExpression,
    axis_map: Option<&FxHashMap<DefId, u32>>,
    types: &TypeTable,
    env: &SpacePredicateEnv<'_>,
    report: &mut dyn FnMut(SpacePredicateFail, Span),
) -> Result<Option<SpacePredicateExpr>, ()> {
    enum RawProjectionStep {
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

    let report_outer = |report: &mut dyn FnMut(SpacePredicateFail, Span)| match &outer.kind {
        HirExpressionKind::MethodCall(_, name, _, _, _) => {
            report(SpacePredicateFail::MethodCall(outer.id, *name), outer.span);
        }
        _ => {
            report(SpacePredicateFail::RuntimeInput, outer.span);
        }
    };

    let mut raw_steps = Vec::new();
    let mut cursor = outer;
    loop {
        match &cursor.kind {
            HirExpressionKind::Field(object, name) => {
                raw_steps.push(RawProjectionStep::Field {
                    name: *name,
                    span: cursor.span,
                    ty: cursor.ty,
                });
                cursor = peel_implicit_store_wrappers(object);
            }
            HirExpressionKind::MethodCall(receiver, name, type_args, args, _) => {
                raw_steps.push(RawProjectionStep::Method {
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

    let Some(root_order) = axis_map.and_then(|m| m.get(root_def).copied()) else {
        if axis_map.is_none() && (env.is_space_axis)(*root_def) {
            return Ok(None);
        }
        report_outer(report);
        return Err(());
    };

    raw_steps.reverse();
    let mut current_ty = (env.axis_type_for_def)(*root_def).or(cursor.ty);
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
                RawProjectionStep::Method {
                    name,
                    hir_id,
                    span,
                    ty: step_ty,
                    ..
                } => {
                    if step_ty != Some(env.error_type) {
                        report(SpacePredicateFail::MethodCall(hir_id, name), span);
                    }
                }
                RawProjectionStep::Field {
                    span, ty: step_ty, ..
                } => {
                    if step_ty != Some(env.error_type) {
                        report(SpacePredicateFail::RuntimeInput, span);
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
                RawProjectionStep::Method {
                    name,
                    hir_id,
                    span,
                    ty: step_ty,
                    ..
                } => {
                    if step_ty != Some(env.error_type) {
                        report(SpacePredicateFail::MethodCall(hir_id, name), span);
                    }
                }
                RawProjectionStep::Field {
                    span, ty: step_ty, ..
                } => {
                    if step_ty != Some(env.error_type) {
                        report(SpacePredicateFail::RuntimeInput, span);
                    }
                }
            }
            return Err(());
        };
        match raw_step {
            RawProjectionStep::Field {
                name,
                span,
                ty: step_ty,
            } => {
                // Qualified fields resolve strictly through the coordinate's inner domain;
                // never fall back to outer axes or bare scope bindings.
                let Some(inner_axis) = domain.axis(name) else {
                    if step_ty != Some(env.error_type) {
                        let fail = if domain.method(name).is_some() {
                            SpacePredicateFail::UnsupportedExpr
                        } else {
                            SpacePredicateFail::RuntimeInput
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
            RawProjectionStep::Method {
                name,
                hir_id,
                span,
                ty: step_ty,
                has_args_or_type_args,
            } => {
                if has_args_or_type_args {
                    report(SpacePredicateFail::MethodCall(hir_id, name), span);
                    return Err(());
                }
                let Some(method) = domain.method(name) else {
                    if step_ty != Some(env.error_type) {
                        report(SpacePredicateFail::MethodCall(hir_id, name), span);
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
    Ok(Some(SpacePredicateExpr::Projection {
        axis: root_order,
        steps,
        ty: final_ty,
    }))
}

fn scan_block_for_predicate_errors_with(
    block: &HirBlock,
    axis_map: Option<&FxHashMap<DefId, u32>>,
    types: &mut TypeTable,
    env: &SpacePredicateEnv<'_>,
    report: &mut dyn FnMut(SpacePredicateFail, Span),
) -> bool {
    let mut reported = false;
    let mut report = |failure, span| {
        reported = true;
        report(failure, span);
    };
    for stmt in &block.statements {
        match &stmt.kind {
            HirStatementKind::IncDec(_) => {
                report(SpacePredicateFail::MutationForbidden, stmt.span);
            }
            HirStatementKind::Local(local) => {
                if let Some(init) = local.init.as_ref() {
                    let _ = normalize_space_predicate_with(init, axis_map, types, env, &mut report);
                }
            }
            HirStatementKind::Expr(expr)
            | HirStatementKind::Return(Some(expr))
            | HirStatementKind::ReturnThread(Some(expr))
            | HirStatementKind::ReduceNext(expr) => {
                let _ = normalize_space_predicate_with(expr, axis_map, types, env, &mut report);
            }
            HirStatementKind::Guard(guard) => {
                for clause in &guard.clauses {
                    let _ = normalize_space_predicate_with(
                        &clause.cond,
                        axis_map,
                        types,
                        env,
                        &mut report,
                    );
                    scan_block_for_predicate_errors_with(
                        &clause.body,
                        axis_map,
                        types,
                        env,
                        &mut report,
                    );
                }
            }
            HirStatementKind::Return(None)
            | HirStatementKind::ReturnThread(None)
            | HirStatementKind::ReduceStop
            | HirStatementKind::UnsupportedReduceStop
            | HirStatementKind::Break(_)
            | HirStatementKind::Continue(_)
            | HirStatementKind::Pass => {}
        }
    }
    if let Some(tail) = block.expr.as_deref() {
        let _ = normalize_space_predicate_with(tail, axis_map, types, env, &mut report);
    }
    reported
}

struct HirStaticConstEnv {
    int_consts: FxHashMap<DefId, i128>,
    float_consts: FxHashMap<DefId, f64>,
    bool_consts: FxHashMap<DefId, bool>,
    text_consts: FxHashMap<DefId, Symbol>,
    local_variants: FxHashSet<DefId>,
}

fn collect_hir_static_const_env(hir: &HirModule) -> HirStaticConstEnv {
    let mut env = HirStaticConstEnv {
        int_consts: FxHashMap::default(),
        float_consts: FxHashMap::default(),
        bool_consts: FxHashMap::default(),
        text_consts: FxHashMap::default(),
        local_variants: FxHashSet::default(),
    };
    for item in &hir.items {
        if let HirItemKind::Enum(enm) = &item.kind {
            for variant in &enm.variants {
                env.local_variants.insert(variant.def_id);
            }
        }
    }
    loop {
        let mut progressed = false;
        for item in &hir.items {
            let HirItemKind::Constant(const_item) = &item.kind else {
                continue;
            };
            if const_item.statica.is_none() || const_item.mutable {
                continue;
            }
            let inner = peel_implicit_store_wrappers(&const_item.value);
            if !env.float_consts.contains_key(&item.def_id) {
                let float_val = match &inner.kind {
                    HirExpressionKind::Literal(
                        HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. },
                    ) if v.is_finite() => Some(*v),
                    HirExpressionKind::Unary(HirUnOp::Neg, op) => match &op.kind {
                        HirExpressionKind::Literal(
                            HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. },
                        ) if (-*v).is_finite() => Some(-*v),
                        _ => None,
                    },
                    HirExpressionKind::Path(target) => env.float_consts.get(target).copied(),
                    _ => None,
                };
                if let Some(value) = float_val {
                    env.float_consts.insert(item.def_id, value);
                    progressed = true;
                }
            }
            if !env.bool_consts.contains_key(&item.def_id) {
                let bool_val = match &inner.kind {
                    HirExpressionKind::Literal(HirLiteral::Bool(b)) => Some(*b),
                    HirExpressionKind::Unary(HirUnOp::Not, op) => match &op.kind {
                        HirExpressionKind::Literal(HirLiteral::Bool(b)) => Some(!*b),
                        HirExpressionKind::Path(target) => env.bool_consts.get(target).map(|b| !*b),
                        _ => None,
                    },
                    HirExpressionKind::Path(target) => env.bool_consts.get(target).copied(),
                    _ => None,
                };
                if let Some(value) = bool_val {
                    env.bool_consts.insert(item.def_id, value);
                    progressed = true;
                }
            }
            if !env.text_consts.contains_key(&item.def_id) {
                let text_val = match &inner.kind {
                    HirExpressionKind::Literal(
                        HirLiteral::String(sym) | HirLiteral::Ascii(sym),
                    ) => Some(*sym),
                    HirExpressionKind::Path(target) => env.text_consts.get(target).copied(),
                    _ => None,
                };
                if let Some(value) = text_val {
                    env.text_consts.insert(item.def_id, value);
                    progressed = true;
                }
            }
            if !env.int_consts.contains_key(&item.def_id)
                && let Some(value) = super::integer_range::const_int_value_resolved(
                    &const_item.value,
                    &env.int_consts,
                )
            {
                env.int_consts.insert(item.def_id, value);
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    env
}

fn is_integer_standalone(
    types: &TypeTable,
    numeric_params: &FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    ty: TypeId,
) -> bool {
    let (_, mut payload) = types.peel_access_marker(ty);
    let mut depth = 0;
    while let Type::Alias(_, inner) = types.get(payload) {
        if depth > 64 {
            break;
        }
        depth += 1;
        payload = *inner;
    }
    matches!(
        types.get(payload),
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
            | Type::SizedNumeric(Primitive::Int, _)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
    ) || matches!(
        types.get(payload),
        Type::Param(sym)
            if matches!(
                numeric_params.get(sym),
                Some(
                    radix_syntax::NumericParamKind::Signed
                        | radix_syntax::NumericParamKind::Unsigned
                )
            )
    )
}

fn is_integer_step_carrier_standalone(
    types: &TypeTable,
    numeric_params: &FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    ty: TypeId,
) -> bool {
    let (_, payload) = types.peel_access_marker(ty);
    !matches!(
        types.get(payload),
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
    ) && is_integer_standalone(types, numeric_params, payload)
}

fn is_numeric_standalone(
    types: &TypeTable,
    numeric_params: &FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    ty: TypeId,
) -> bool {
    if is_integer_standalone(types, numeric_params, ty) {
        return true;
    }
    let (_, mut payload) = types.peel_access_marker(ty);
    let mut depth = 0;
    while let Type::Alias(_, inner) = types.get(payload) {
        if depth > 64 {
            break;
        }
        depth += 1;
        payload = *inner;
    }
    matches!(
        types.get(payload),
        Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, _)
            | Type::PolicyFloat(..)
    ) || matches!(
        types.get(payload),
        Type::Param(sym)
            if matches!(
                numeric_params.get(sym),
                Some(
                    radix_syntax::NumericParamKind::Float
                        | radix_syntax::NumericParamKind::Decimal
                )
            )
    )
}

/// Deterministically reconstruct [`TypeTable::space_domain`] entries for all checked
/// `spatium` declarations in `hir`.
///
/// Reuses the shared axis, constraint, method, and domain-expression normalization rules from
/// semantic checking so HIR reloads and package reconstruction observe identical shapes,
/// capacities, predicates, and `axis_deps` without changing wire schemas. Any imported base
/// spaces must already be present in `types.space_domains` before calling this function.
pub fn reconstruct_space_domains_from_hir(
    hir: &HirModule,
    types: &mut TypeTable,
    resolver: &Resolver,
) {
    let env = collect_hir_static_const_env(hir);
    let error_type = types.intern(Type::Error);

    let local_spaces: FxHashSet<DefId> = hir
        .items
        .iter()
        .filter_map(|item| matches!(&item.kind, HirItemKind::Space(_)).then_some(item.def_id))
        .collect();
    let mut space_indices: Vec<usize> = hir
        .items
        .iter()
        .enumerate()
        .filter_map(|(idx, item)| matches!(&item.kind, HirItemKind::Space(_)).then_some(idx))
        .collect();
    let max_rounds = space_indices.len();
    for round in 0..=max_rounds {
        let final_pass = round == max_rounds;
        let mut remaining = Vec::new();
        for idx in space_indices {
            let def_id = hir.items[idx].def_id;
            let HirItemKind::Space(space) = &hir.items[idx].kind else {
                continue;
            };
            if types.space_domain(def_id).is_some()
                || types.space_mapping(def_id).is_some()
                || types.space_relation(def_id).is_some()
            {
                continue;
            }
            if let Some(derived) = &space.derived {
                if !final_pass && !hir_space_expr_bases_ready_in(derived, &local_spaces, types) {
                    remaining.push(idx);
                    continue;
                }
                if hir_contains_relation(derived, types) {
                    let size_params = space
                        .type_params
                        .iter()
                        .filter(|p| p.kind == radix_syntax::GenericParamKind::Size)
                        .map(|p| (p.def_id, p.name))
                        .collect();
                    let numeric_params =
                        super::item::numeric_type_param_families(&space.type_params);
                    reconstruct_mapping_refinements(
                        derived,
                        &size_params,
                        &numeric_params,
                        &env,
                        types,
                        resolver,
                        error_type,
                    );
                    if let Some(reference) = hir_space_reference(derived) {
                        types.register_space_relation(def_id, reference);
                    }
                    continue;
                }
                if let Some(reference) = hir_mapping_reference(derived, types)
                    && let Some(mut spec) = mapping_spec_from_ref(&reference, types)
                {
                    let size_params = space
                        .type_params
                        .iter()
                        .filter(|p| p.kind == radix_syntax::GenericParamKind::Size)
                        .map(|p| (p.def_id, p.name))
                        .collect();
                    let numeric_params =
                        super::item::numeric_type_param_families(&space.type_params);
                    reconstruct_mapping_refinements(
                        derived,
                        &size_params,
                        &numeric_params,
                        &env,
                        types,
                        resolver,
                        error_type,
                    );
                    spec.type_param_names = space.type_params.iter().map(|p| p.name).collect();
                    types.register_space_mapping(def_id, spec);
                    continue;
                }
                let size_params: FxHashMap<DefId, Symbol> = space
                    .type_params
                    .iter()
                    .filter(|p| p.kind == radix_syntax::GenericParamKind::Size)
                    .map(|p| (p.def_id, p.name))
                    .collect();
                let numeric_params = super::item::numeric_type_param_families(&space.type_params);
                if let Some(mut spec) = reconstruct_hir_space_expr(
                    derived,
                    &size_params,
                    &numeric_params,
                    &env,
                    types,
                    resolver,
                    error_type,
                ) {
                    spec.space_def_id = def_id;
                    spec.type_param_names = space.type_params.iter().map(|p| p.name).collect();
                    types.register_space_domain(def_id, spec);
                }
            } else {
                let deps_ready = space.axes.iter().all(|axis| {
                    named_space_axis_source_with(&axis.domain, resolver).is_none_or(|source_def| {
                        !local_space_pending_in(source_def, &local_spaces, types)
                    })
                });
                if !final_pass && !deps_ready {
                    remaining.push(idx);
                    continue;
                }
                if let Some(spec) =
                    reconstruct_base_space_domain(def_id, space, &env, types, resolver, error_type)
                    && spec.metrics(types).is_ok()
                {
                    types.register_space_domain(def_id, spec);
                }
            }
        }
        space_indices = remaining;
        if space_indices.is_empty() {
            break;
        }
    }
}

fn local_space_pending_in(
    def_id: DefId,
    local_spaces: &FxHashSet<DefId>,
    types: &TypeTable,
) -> bool {
    local_spaces.contains(&def_id)
        && types.space_domain(def_id).is_none()
        && types.space_mapping(def_id).is_none()
        && types.space_relation(def_id).is_none()
}

fn hir_space_expr_bases_ready_in(
    expr: &HirSpaceExpr,
    local_spaces: &FxHashSet<DefId>,
    types: &TypeTable,
) -> bool {
    match &expr.kind {
        HirSpaceExprKind::Named {
            def_id: Some(def_id),
            ..
        } => !local_space_pending_in(*def_id, local_spaces, types),
        HirSpaceExprKind::Named { def_id: None, .. } => true,
        HirSpaceExprKind::Paren(inner)
        | HirSpaceExprKind::Apply { base: inner, .. }
        | HirSpaceExprKind::Specialize { base: inner, .. }
        | HirSpaceExprKind::Refine { base: inner, .. } => {
            hir_space_expr_bases_ready_in(inner, local_spaces, types)
        }
        HirSpaceExprKind::Mapping {
            domain: left,
            codomain: right,
        }
        | HirSpaceExprKind::Binder {
            domain: left,
            body: right,
            ..
        }
        | HirSpaceExprKind::Binary { left, right, .. }
        | HirSpaceExprKind::Relation { left, right } => {
            hir_space_expr_bases_ready_in(left, local_spaces, types)
                && hir_space_expr_bases_ready_in(right, local_spaces, types)
        }
    }
}

fn named_space_axis_source_with(expr: &HirExpression, resolver: &Resolver) -> Option<DefId> {
    let def_id = match &expr.kind {
        HirExpressionKind::Path(def_id) => *def_id,
        HirExpressionKind::Field(base, member) => {
            let HirExpressionKind::Path(namespace_def) = &base.kind else {
                return None;
            };
            let namespace = resolver.get_symbol(*namespace_def)?;
            if namespace.kind != crate::SymbolKind::Module {
                return None;
            }
            resolver.namespace_file_type(namespace.name, *member)?;
            resolver.namespace_file_type_def(namespace.name, *member)?
        }
        _ => return None,
    };
    resolver.bare_space_def_id(def_id)
}

fn reconstruct_base_space_domain(
    space_def_id: DefId,
    space: &HirSpaceDecl,
    env: &HirStaticConstEnv,
    types: &mut TypeTable,
    resolver: &Resolver,
    error_type: TypeId,
) -> Option<SpaceDomainSpec> {
    let size_params: FxHashMap<DefId, Symbol> = space
        .type_params
        .iter()
        .filter(|p| p.kind == radix_syntax::GenericParamKind::Size)
        .map(|p| (p.def_id, p.name))
        .collect();
    let numeric_params = super::item::numeric_type_param_families(&space.type_params);

    let mut axis_specs = Vec::with_capacity(space.axes.len());
    let mut axis_map = FxHashMap::default();
    let mut axis_types = FxHashMap::default();
    for axis in &space.axes {
        axis_map.insert(axis.def_id, axis.order);
        axis_types.insert(axis.def_id, axis.ty);
        let spec =
            reconstruct_space_axis(axis, &size_params, &numeric_params, env, types, resolver)?;
        axis_specs.push(spec);
    }

    let size_bindings: Vec<_> = space
        .type_params
        .iter()
        .filter(|p| p.kind == radix_syntax::GenericParamKind::Size)
        .map(|p| (p.name, types.intern_index(IndexExpr::Param(p.name))))
        .collect();
    let method_specs: Vec<SpaceMethodSpec> = space
        .methods
        .iter()
        .enumerate()
        .map(|(idx, method)| SpaceMethodSpec {
            def_id: method.def_id,
            origin: None,
            name: method.name,
            order: u32::try_from(idx).unwrap_or(u32::MAX),
            return_ty: method.ret_ty,
            axis_deps: method.axis_deps.clone(),
            size_bindings: size_bindings.clone(),
        })
        .collect();

    let predicate = reconstruct_space_constraints(
        &space.constraints,
        Some(&axis_map),
        Some(&axis_types),
        &size_params,
        &numeric_params,
        env,
        types,
        resolver,
        error_type,
    )?;

    Some(SpaceDomainSpec {
        space_def_id,
        type_param_names: space.type_params.iter().map(|p| p.name).collect(),
        axes: axis_specs,
        methods: method_specs,
        predicate,
    })
}

fn reconstruct_space_axis(
    axis: &HirSpaceAxis,
    size_params: &FxHashMap<DefId, Symbol>,
    numeric_params: &FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    env: &HirStaticConstEnv,
    types: &mut TypeTable,
    resolver: &Resolver,
) -> Option<SpaceAxisSpec> {
    let is_int_carrier = is_integer_step_carrier_standalone(types, numeric_params, axis.ty);
    let domain = match &axis.domain.kind {
        HirExpressionKind::Array(elements) => {
            let mut values = Vec::with_capacity(elements.len());
            for element in elements {
                let HirArrayElement::Expr(elem_expr) = element else {
                    return None;
                };
                let val = extract_static_axis_value_with(
                    elem_expr,
                    is_int_carrier,
                    types,
                    &|def_id| size_params.get(&def_id).copied(),
                    &env.int_consts,
                    &env.float_consts,
                    &|def_id| {
                        env.local_variants.contains(&def_id)
                            || resolver.variant_parent(def_id).is_some()
                    },
                )
                .ok()?;
                values.push(val);
            }
            let domain = SpaceAxisDomain::Values(values);
            if domain.find_static_duplicate(types).is_some() {
                return None;
            }
            domain
        }
        HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } => {
            if radix_hir::unbounded_range_direction(end).is_some() || !is_int_carrier {
                return None;
            }
            let start_val = extract_static_int_axis_value_with(
                start,
                types,
                &|def_id| size_params.get(&def_id).copied(),
                &env.int_consts,
            )
            .ok()?;
            let end_val = extract_static_int_axis_value_with(
                end,
                types,
                &|def_id| size_params.get(&def_id).copied(),
                &env.int_consts,
            )
            .ok()?;
            let step_val = if let Some(step_expr) = step.as_deref() {
                let v = super::integer_range::const_int_value_resolved(step_expr, &env.int_consts)?;
                u64::try_from(v).ok().filter(|&s| s > 0)?
            } else {
                1
            };
            SpaceAxisDomain::IntRange {
                start: start_val,
                end: end_val,
                inclusive: matches!(kind, HirRangeKind::Inclusive),
                step: step_val,
            }
        }
        _ => {
            let source_def = named_space_axis_source_with(&axis.domain, resolver)?;
            let Type::Point(dest_ref) = types.get(axis.ty).clone() else {
                return None;
            };
            let source_ref = SpaceRef::Named(source_def);
            if let Some(mapping_spec) = types.space_mapping(source_def) {
                if !mapping_spec.type_param_names.is_empty() {
                    return None;
                }
                match radix_types::space_mapping::mapping_operands(&source_ref, types) {
                    Ok(Some(operands)) if operands.refinements.is_empty() => {}
                    _ => return None,
                }
            } else {
                let source_spec = types.space_domain(source_def)?;
                if !source_spec.type_param_names.is_empty() {
                    return None;
                }
            }
            if types.space_ref_subset(&source_ref, &dest_ref) != Some(true) {
                return None;
            }
            SpaceAxisDomain::Space(source_ref)
        }
    };

    let extent = domain.compute_extent(types).ok()?;
    let requires_runtime_uniqueness_check = domain.has_symbolic_list_values();
    Some(SpaceAxisSpec {
        def_id: axis.def_id,
        origin: None,
        name: axis.name,
        order: axis.order,
        ty: axis.ty,
        domain,
        extent,
        requires_runtime_uniqueness_check,
    })
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_space_constraints(
    constraints: &[HirSpaceConstraint],
    axis_map: Option<&FxHashMap<DefId, u32>>,
    axis_types: Option<&FxHashMap<DefId, TypeId>>,
    size_params: &FxHashMap<DefId, Symbol>,
    numeric_params: &FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    env: &HirStaticConstEnv,
    types: &mut TypeTable,
    resolver: &Resolver,
    error_type: TypeId,
) -> Option<SpacePredicateExpr> {
    let pred_env = SpacePredicateEnv {
        size_param_for_def: &|def_id| size_params.get(&def_id).copied(),
        axis_type_for_def: &|def_id| axis_types.and_then(|m| m.get(&def_id).copied()),
        const_int_values: &env.int_consts,
        is_static_const_int: &|def_id| env.int_consts.contains_key(&def_id),
        const_float_values: &env.float_consts,
        const_bool_values: &env.bool_consts,
        const_text_values: &env.text_consts,
        is_variant: &|def_id| {
            env.local_variants.contains(&def_id) || resolver.variant_parent(def_id).is_some()
        },
        is_space_axis: &|def_id| {
            resolver
                .get_symbol(def_id)
                .is_some_and(|s| s.kind == crate::SymbolKind::SpaceAxis)
        },
        is_numeric: &|t, ty| is_numeric_standalone(t, numeric_params, ty),
        is_missing_symbol: &|def_id| resolver.get_symbol(def_id).is_none(),
        error_type,
    };
    let mut clauses = Vec::with_capacity(constraints.len());
    for constraint in constraints {
        let normalized = normalize_space_predicate_with(
            &constraint.predicate,
            axis_map,
            types,
            &pred_env,
            &mut |_, _| {},
        )
        .ok()??;
        let clause = match constraint.polarity {
            SpaceConstraintPolarity::With => normalized,
            SpaceConstraintPolarity::Without => SpacePredicateExpr::not(normalized),
        };
        clauses.push(clause);
    }
    Some(SpacePredicateExpr::conjunction(clauses))
}

fn reconstruct_mapping_refinements(
    expr: &HirSpaceExpr,
    size_params: &FxHashMap<DefId, Symbol>,
    numeric_params: &FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    env: &HirStaticConstEnv,
    types: &mut TypeTable,
    resolver: &Resolver,
    error_type: TypeId,
) {
    match &expr.kind {
        HirSpaceExprKind::Mapping { domain, codomain }
        | HirSpaceExprKind::Relation {
            left: domain,
            right: codomain,
        }
        | HirSpaceExprKind::Binary {
            left: domain,
            right: codomain,
            ..
        } => {
            reconstruct_mapping_refinements(
                domain,
                size_params,
                numeric_params,
                env,
                types,
                resolver,
                error_type,
            );
            reconstruct_mapping_refinements(
                codomain,
                size_params,
                numeric_params,
                env,
                types,
                resolver,
                error_type,
            );
        }
        HirSpaceExprKind::Paren(inner) => reconstruct_mapping_refinements(
            inner,
            size_params,
            numeric_params,
            env,
            types,
            resolver,
            error_type,
        ),
        _ => {
            let _ = reconstruct_hir_space_expr(
                expr,
                size_params,
                numeric_params,
                env,
                types,
                resolver,
                error_type,
            );
        }
    }
}

fn reconstruct_hir_space_expr(
    expr: &HirSpaceExpr,
    size_params: &FxHashMap<DefId, Symbol>,
    numeric_params: &FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    env: &HirStaticConstEnv,
    types: &mut TypeTable,
    resolver: &Resolver,
    error_type: TypeId,
) -> Option<SpaceDomainSpec> {
    match &expr.kind {
        HirSpaceExprKind::Mapping { .. }
        | HirSpaceExprKind::Relation { .. }
        | HirSpaceExprKind::Apply { .. }
        | HirSpaceExprKind::Binder { .. } => None,
        HirSpaceExprKind::Named { def_id, .. } => {
            def_id.and_then(|id| types.space_domain(id).cloned())
        }
        HirSpaceExprKind::Paren(inner) => reconstruct_hir_space_expr(
            inner,
            size_params,
            numeric_params,
            env,
            types,
            resolver,
            error_type,
        ),
        HirSpaceExprKind::Specialize { base, args } => {
            let base_spec = reconstruct_hir_space_expr(
                base,
                size_params,
                numeric_params,
                env,
                types,
                resolver,
                error_type,
            )?;
            let spec = base_spec.specialize(args, types).ok()?;
            spec.metrics(types).is_ok().then_some(spec)
        }
        HirSpaceExprKind::Refine { base, constraints } => {
            let mut spec = reconstruct_hir_space_expr(
                base,
                size_params,
                numeric_params,
                env,
                types,
                resolver,
                error_type,
            )?;
            let axis_map: FxHashMap<DefId, u32> = spec
                .axes
                .iter()
                .map(|axis| (axis.def_id, axis.order))
                .collect();
            let axis_types: FxHashMap<DefId, TypeId> = spec
                .axes
                .iter()
                .map(|axis| (axis.def_id, axis.ty))
                .collect();
            let pred = reconstruct_space_constraints(
                constraints,
                Some(&axis_map),
                Some(&axis_types),
                size_params,
                numeric_params,
                env,
                types,
                resolver,
                error_type,
            )?;
            types.register_space_refinement((expr.span.start, expr.span.end), pred.clone());
            spec.predicate = SpacePredicateExpr::conjoin(spec.predicate, pred);
            spec.metrics(types).is_ok().then_some(spec)
        }
        HirSpaceExprKind::Binary { left, op, right } => {
            let left = reconstruct_hir_space_expr(
                left,
                size_params,
                numeric_params,
                env,
                types,
                resolver,
                error_type,
            )?;
            let right = reconstruct_hir_space_expr(
                right,
                size_params,
                numeric_params,
                env,
                types,
                resolver,
                error_type,
            )?;
            let result = match op {
                radix_syntax::SpaceBinOp::Product => left.product(&right).ok()?,
                _ => left.set_operation(&right, *op, types).ok()?,
            };
            result.metrics(types).is_ok().then_some(result)
        }
    }
}

impl TypeChecker<'_> {
    pub fn space_def_display_name(&self, space_def_id: DefId) -> String {
        self.path_namespace_name(space_def_id)
            .and_then(|sym| self.interner.map(|i| i.resolve(sym).to_owned()))
            .unwrap_or_else(|| format!("spatium#{}", space_def_id.0))
    }

    pub fn check_point_construct(
        &mut self,
        expr_id: HirId,
        space: &mut HirSpaceExpr,
        target: TypeId,
        fields: &mut [radix_hir::HirObjectField],
        expr_span: Span,
    ) -> TypeId {
        let target_space_ref = match self.types.get(self.resolve_inferred_type(target)).clone() {
            Type::Point(space_ref) => Some(space_ref),
            _ => None,
        };
        let resolved_domain =
            self.resolve_and_check_hir_space_expr_inner(space, None, target_space_ref.as_ref());
        let domain = match resolved_domain {
            Some(spec) => Some(spec),
            None => {
                if target_space_ref.is_none() {
                    self.validate_point_types_in_type(target, expr_span);
                }
                None
            }
        };

        let Some(domain) = domain else {
            for field in fields.iter_mut() {
                match &mut field.key {
                    radix_hir::HirObjectKey::Computed(key_expr)
                    | radix_hir::HirObjectKey::Spread(key_expr) => {
                        self.check_expr(key_expr);
                    }
                    radix_hir::HirObjectKey::Ident(_) | radix_hir::HirObjectKey::String(_) => {}
                }
                if let Some(value) = &mut field.value {
                    self.check_expr(value);
                }
            }
            return target;
        };

        let space_label = self.space_def_display_name(domain.space_def_id);
        let mut supplied_axes = FxHashSet::default();
        let mut const_coords: Vec<Option<SpaceAxisValue>> = vec![None; domain.axes.len()];
        let mut has_source = false;

        for field in fields.iter_mut() {
            let is_ident = matches!(field.key, radix_hir::HirObjectKey::Ident(_));
            match &mut field.key {
                radix_hir::HirObjectKey::Ident(name) | radix_hir::HirObjectKey::String(name) => {
                    let name = *name;
                    let field_span = field.value.as_ref().map_or(expr_span, |v| v.span);
                    if let Some(axis_idx) = domain.axes.iter().position(|axis| axis.name == name) {
                        let axis = domain.axes[axis_idx].clone();
                        if !supplied_axes.insert(axis_idx) {
                            self.error_id_with_args(
                                SemanticErrorKind::DefinitionDuplicate,
                                DiagnosticId::SpacePointDuplicateCoordinate,
                                field_span,
                                &[
                                    ("axis", self.member_display_name(name)),
                                    ("spatium", space_label.clone()),
                                ],
                            );
                            if let Some(value) = &mut field.value {
                                let site = StoreSite::new(HirStoreKind::Field).named(name);
                                self.check_store_expr(value, axis.ty, site);
                            }
                            continue;
                        }
                        let Some(value) = &mut field.value else {
                            self.undefined_member(
                                DiagnosticId::StructFieldRequiresValue,
                                expr_span,
                            );
                            continue;
                        };
                        let site = StoreSite::new(HirStoreKind::Field).named(name);
                        let value_ty = self.check_store_expr(value, axis.ty, site);
                        self.unify_carrier_assign(
                            value_ty,
                            axis.ty,
                            value.span,
                            DiagnosticId::FieldInitializerTypeMismatch,
                        );
                        if self.resolve_inferred_type(value_ty) == self.error_type {
                            continue;
                        }
                        match self.extract_static_axis_value(value, axis.ty) {
                            Ok(axis_val) => {
                                match axis
                                    .domain
                                    .contains_value_static(&axis_val, Some(self.types))
                                {
                                    Ok(Some(false)) => {
                                        let value_str = self.interner.map_or_else(
                                            || format!("{axis_val:?}"),
                                            |interner| axis_val.display_key(interner, self.types),
                                        );
                                        self.error_id_with_args(
                                            SemanticErrorKind::TypeMismatch,
                                            DiagnosticId::SpacePointCoordinateOutOfDomain,
                                            value.span,
                                            &[
                                                ("axis", self.member_display_name(name)),
                                                ("value", value_str),
                                                ("spatium", space_label.clone()),
                                            ],
                                        );
                                    }
                                    Ok(Some(true)) | Ok(None) => {
                                        const_coords[axis_idx] = Some(axis_val);
                                    }
                                    Err(err) => {
                                        let reason = format!("{err:?}");
                                        self.errors.push(
                                            SemanticError::from_id(
                                                DiagnosticId::SpaceSpecializationInvalid,
                                                SemanticErrorKind::TypeMismatch,
                                                value.span,
                                            )
                                            .with_arg("axis", self.member_display_name(name))
                                            .with_arg("reason", reason),
                                        );
                                    }
                                }
                            }
                            Err(StaticValueError::Unbounded) => {
                                self.error_id_with_args(
                                    SemanticErrorKind::TypeMismatch,
                                    DiagnosticId::SpacePointCoordinateOutOfDomain,
                                    value.span,
                                    &[
                                        ("axis", self.member_display_name(name)),
                                        ("value", "unbounded".to_owned()),
                                        ("spatium", space_label.clone()),
                                    ],
                                );
                            }
                            Err(StaticValueError::RuntimeDependent) => {}
                            Err(StaticValueError::Arithmetic(arith)) => {
                                self.emit_axis_arithmetic_error(name, arith, value.span);
                            }
                        }
                    } else if is_ident && domain.method(name).is_some() {
                        self.error_id_with_args(
                            SemanticErrorKind::AssignmentTargetInvalid,
                            DiagnosticId::SpaceMethodNotWritableField,
                            field_span,
                            &[("method", self.member_display_name(name))],
                        );
                        if let Some(value) = &mut field.value {
                            self.check_expr(value);
                        }
                    } else {
                        self.undefined_member_with_args(
                            DiagnosticId::SpacePointUnknownAxis,
                            field_span,
                            &[
                                ("spatium", space_label.clone()),
                                ("axis", self.member_display_name(name)),
                            ],
                        );
                        if let Some(value) = &mut field.value {
                            self.check_expr(value);
                        }
                    }
                }
                radix_hir::HirObjectKey::Computed(key_expr) => {
                    self.check_expr(key_expr);
                    self.invalid_operand_types(
                        DiagnosticId::StructComputedKeyForbidden,
                        key_expr.span,
                    );
                    if let Some(value) = &mut field.value {
                        self.check_expr(value);
                    }
                }
                radix_hir::HirObjectKey::Spread(source_expr) => {
                    has_source = true;
                    self.check_point_construction_source(source_expr, target);
                    if let Some(value) = &mut field.value {
                        self.check_expr(value);
                    }
                }
            }
        }

        if !has_source {
            for (idx, axis) in domain.axes.iter().enumerate() {
                if !supplied_axes.contains(&idx) {
                    self.undefined_member_with_args(
                        DiagnosticId::SpacePointMissingCoordinate,
                        expr_span,
                        &[
                            ("axis", self.member_display_name(axis.name)),
                            ("spatium", space_label.clone()),
                        ],
                    );
                }
            }
        }

        if domain
            .predicate
            .eval_partial(&const_coords, Some(self.types))
            == Some(false)
        {
            self.error_id_with_args(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpacePointExcludedByPredicate,
                expr_span,
                &[("spatium", space_label)],
            );
        } else if const_coords.iter().any(Option::is_some) {
            self.flow.point_expr_coords.insert(expr_id, const_coords);
        }

        target
    }

    fn check_point_construction_source(&mut self, source: &mut HirExpression, target: TypeId) {
        let source_ty = self.check_expr(source);
        let resolved = self.resolve_inferred_type(source_ty);
        let resolved = match self.types.get(resolved) {
            Type::Ref(_, inner) => self.resolve_inferred_type(*inner),
            _ => resolved,
        };
        if resolved == self.error_type {
            return;
        }
        let target_resolved = self.resolve_inferred_type(target);
        if let (Type::Point(src_space), Type::Point(tgt_space)) = (
            self.types.get(resolved).clone(),
            self.types.get(target_resolved).clone(),
        ) {
            if self.types.space_refs_equal(&src_space, &tgt_space) {
                return;
            }
            if let SpaceRef::Refine { base, .. } = &tgt_space {
                let src_base = match &src_space {
                    SpaceRef::Refine { base: sbase, .. } => sbase.as_ref(),
                    other => other,
                };
                if self.types.space_refs_equal(src_base, base) {
                    return;
                }
            }
        }
        self.error_id(
            SemanticErrorKind::TypeMismatch,
            DiagnosticId::ConstructionSourceTypeMismatch,
            source.span,
        );
    }
}

pub(super) fn peel_implicit_store_wrappers(mut expr: &HirExpression) -> &HirExpression {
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

pub(super) fn is_unbounded_or_nonfinite_expr(expr: &HirExpression) -> bool {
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

pub(super) const fn index_arithmetic_reason(error: IndexArithmeticError) -> &'static str {
    match error {
        IndexArithmeticError::DivideByZero => "division by zero",
        IndexArithmeticError::Negative => "negative extent",
        IndexArithmeticError::NonIntegral => "non-integral quotient",
        IndexArithmeticError::Overflow => "integer overflow",
        IndexArithmeticError::NotScalar => "non-scalar extent",
    }
}

#[cfg(test)]
#[path = "space_predicate_block_test.rs"]
mod space_predicate_block_tests;
