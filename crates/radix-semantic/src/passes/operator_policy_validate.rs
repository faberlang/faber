//! Post-specialization resolution and compatibility validation for `<via V>`
//! policy parameters in `reduce via`, `scan via`, and `sort via` heads.
//!
//! `air_specialize` stays diagnostic-free and locale-agnostic: it records every
//! cloned `Reduction`, `Scan`, and `Sort` node whose operator or direction came
//! from a policy parameter in `AirSpecializationReport::operator_policy_exprs`.
//! Callers run [`validate_specialized_operator_policies`] immediately after
//! specialization with the active reader `LocalePack` to resolve concrete policy
//! words into `HirReductionOp` / `HirSortDirection`, rewrite the HIR nodes in
//! place, and enforce the same concrete operator, term-type, nullability,
//! identity, and result-type laws as non-generic typechecking.

use super::air_specialize::AirSpecializationReport;
use super::typecheck::expr::tensor_shape_rank;
use super::typecheck::reduction::{
    grouped_arg_reduced_axis, is_numeric_scalar, range_proven_nonempty,
};
use crate::locale::{
    LocalePack, OperatorPolicySlot, SpecializedOperatorPolicy, SpecializedPolicyLookup,
    specialized_operator_policy,
};
use crate::lower::expr::{localized_policy_slot_choices, policy_slot_choices};
use crate::{SemanticError, SemanticErrorKind, Type, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut, walk_stmt};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirModule, HirReductionLockstep,
    HirReductionOp, HirScanTotal, HirSortDirection, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, KeywordId, Span, Symbol};
use radix_types::{GenericPolicyArg, NumericWidth, Primitive};

/// Resolve and validate concrete `reduce via`, `scan via`, and `sort via` policy
/// bindings substituted by specialization.
///
/// Rewrites concrete `HirReductionOp::Param` and `HirSortDirection::Param` slots
/// in place on newly materialized instances and checks operator legality, term
/// types, extremum identity/nullability, and concrete result compatibility
/// against the written expected type.
pub fn validate_specialized_operator_policies(
    hir: &mut HirModule,
    report: &AirSpecializationReport,
    types: &mut TypeTable,
    interner: &Interner,
    locale_pack: Option<&LocalePack>,
) -> Vec<SemanticError> {
    if report.operator_policy_exprs.is_empty() {
        return Vec::new();
    }
    let instances: FxHashSet<DefId> = report.instance_defs.iter().map(|(_, def)| *def).collect();
    let targets: FxHashMap<HirId, GenericPolicyArg> =
        report.operator_policy_exprs.iter().copied().collect();
    let mut validator = OperatorPolicyValidator {
        types,
        interner,
        locale_pack,
        targets,
        in_kernel: false,
        remaining_policy_params: FxHashSet::default(),
        errors: Vec::new(),
    };
    for item in &mut hir.items {
        if instances.contains(&item.def_id)
            && let radix_hir::HirItemKind::Function(function) = &mut item.kind
        {
            validator.in_kernel = function.is_kernel;
            validator.remaining_policy_params = function
                .type_params
                .iter()
                .filter(|param| param.kind == radix_syntax::GenericParamKind::Policy)
                .map(|param| param.name)
                .collect();
            validator.visit_function_mut(function);
        }
    }
    validator.errors
}

struct OperatorPolicyValidator<'a> {
    types: &'a mut TypeTable,
    interner: &'a Interner,
    locale_pack: Option<&'a LocalePack>,
    targets: FxHashMap<HirId, GenericPolicyArg>,
    in_kernel: bool,
    remaining_policy_params: FxHashSet<Symbol>,
    errors: Vec<SemanticError>,
}

impl OperatorPolicyValidator<'_> {
    fn push_type_mismatch(&mut self, id: DiagnosticId, span: Span) {
        self.errors.push(SemanticError::from_id(
            id,
            SemanticErrorKind::TypeMismatch,
            span,
        ));
    }

    fn push_unknown_slot(&mut self, id: DiagnosticId, word: String, span: Span) {
        let (list_arg, keys) = policy_slot_choices(id);
        let choices = localized_policy_slot_choices(self.locale_pack, keys);
        self.errors.push(
            SemanticError::from_id(id, SemanticErrorKind::TypeMismatch, span)
                .with_arg("word", word)
                .with_arg(list_arg, choices),
        );
    }

    fn resolve_reduction_op(
        &mut self,
        binding: GenericPolicyArg,
        unknown_id: DiagnosticId,
        span: Span,
    ) -> Option<HirReductionOp> {
        match binding {
            GenericPolicyArg::Param(sym) => {
                if self.remaining_policy_params.contains(&sym) {
                    return None;
                }
                let word = self.interner.resolve(sym).to_owned();
                self.push_unknown_slot(unknown_id, word, span);
                None
            }
            GenericPolicyArg::Infer(_) => {
                self.push_unknown_slot(unknown_id, "_".to_owned(), span);
                None
            }
            GenericPolicyArg::Policy(word_sym) => {
                if let Some(pack) = self.locale_pack {
                    match specialized_operator_policy(
                        pack,
                        self.interner,
                        binding,
                        OperatorPolicySlot::ReductionOrScan,
                    ) {
                        SpecializedPolicyLookup::Resolved(
                            SpecializedOperatorPolicy::Reduction(op),
                        ) => Some(op),
                        SpecializedPolicyLookup::IncompatibleWord
                        | SpecializedPolicyLookup::Unresolved
                        | SpecializedPolicyLookup::Resolved(SpecializedOperatorPolicy::Sort(_)) => {
                            let word = self.interner.resolve(word_sym).to_owned();
                            self.push_unknown_slot(unknown_id, word, span);
                            None
                        }
                    }
                } else {
                    let word = self.interner.resolve(word_sym);
                    if let Some(op) = KeywordId::from_canonical_key(word)
                        .and_then(HirReductionOp::from_keyword_id)
                    {
                        Some(op)
                    } else {
                        self.push_unknown_slot(unknown_id, word.to_owned(), span);
                        None
                    }
                }
            }
        }
    }

    fn resolve_sort_direction(
        &mut self,
        binding: GenericPolicyArg,
        span: Span,
    ) -> Option<HirSortDirection> {
        match binding {
            GenericPolicyArg::Param(sym) => {
                if self.remaining_policy_params.contains(&sym) {
                    return None;
                }
                let word = self.interner.resolve(sym).to_owned();
                self.push_unknown_slot(DiagnosticId::SortUnknownDirection, word, span);
                None
            }
            GenericPolicyArg::Infer(_) => {
                self.push_unknown_slot(DiagnosticId::SortUnknownDirection, "_".to_owned(), span);
                None
            }
            GenericPolicyArg::Policy(word_sym) => {
                if let Some(pack) = self.locale_pack {
                    match specialized_operator_policy(
                        pack,
                        self.interner,
                        binding,
                        OperatorPolicySlot::Sort,
                    ) {
                        SpecializedPolicyLookup::Resolved(SpecializedOperatorPolicy::Sort(dir)) => {
                            Some(dir)
                        }
                        SpecializedPolicyLookup::IncompatibleWord
                        | SpecializedPolicyLookup::Unresolved
                        | SpecializedPolicyLookup::Resolved(
                            SpecializedOperatorPolicy::Reduction(_),
                        ) => {
                            let word = self.interner.resolve(word_sym).to_owned();
                            self.push_unknown_slot(DiagnosticId::SortUnknownDirection, word, span);
                            None
                        }
                    }
                } else {
                    let word = self.interner.resolve(word_sym);
                    if let Some(dir) = KeywordId::from_canonical_key(word)
                        .and_then(HirSortDirection::from_keyword_id)
                    {
                        Some(dir)
                    } else {
                        self.push_unknown_slot(
                            DiagnosticId::SortUnknownDirection,
                            word.to_owned(),
                            span,
                        );
                        None
                    }
                }
            }
        }
    }

    fn validate_scan(&mut self, expr: &mut HirExpression, binding: GenericPolicyArg) {
        let span = expr.span;
        let HirExpressionKind::Scan {
            op,
            total,
            source,
            body,
            ..
        } = &mut expr.kind
        else {
            return;
        };
        if !matches!(op, HirReductionOp::Param(_)) {
            return;
        }
        let Some(concrete_op) =
            self.resolve_reduction_op(binding, DiagnosticId::ScanUnknownOperator, span)
        else {
            return;
        };
        *op = concrete_op;

        if matches!(
            concrete_op,
            HirReductionOp::ArgMax | HirReductionOp::ArgMin | HirReductionOp::First
        ) {
            self.push_type_mismatch(DiagnosticId::ScanOperatorUnsupported, span);
            return;
        }
        if *total == HirScanTotal::Exclusive
            && matches!(concrete_op, HirReductionOp::Max | HirReductionOp::Min)
        {
            self.push_type_mismatch(DiagnosticId::ScanExclusiveExtremumUnsupported, span);
        }

        let Some(term_ty) = block_return_type(body).map(|ty| peel_alias_and_access(self.types, ty))
        else {
            return;
        };
        if matches!(self.types.get(term_ty), Type::Error) {
            return;
        }
        let boolean = self.types.primitive(Primitive::Bool);
        if matches!(
            concrete_op,
            HirReductionOp::All | HirReductionOp::Any | HirReductionOp::Count
        ) {
            if term_ty != boolean {
                self.push_type_mismatch(DiagnosticId::ScanTermTypeNotBool, body.span);
                return;
            }
        } else if !is_numeric_scalar(self.types, term_ty) {
            self.push_type_mismatch(DiagnosticId::ScanTermTypeNotScalar, body.span);
            return;
        }

        let coordinate_ty = self.coordinate_integer_type();
        let output_element = match concrete_op {
            HirReductionOp::Count => coordinate_ty,
            HirReductionOp::All | HirReductionOp::Any => boolean,
            HirReductionOp::Sum | HirReductionOp::Product => {
                sum_result_type(self.types, term_ty, self.in_kernel)
            }
            HirReductionOp::Max | HirReductionOp::Min => term_ty,
            HirReductionOp::ArgMax
            | HirReductionOp::ArgMin
            | HirReductionOp::First
            | HirReductionOp::Param(_) => return,
        };
        let Some(written_ty) = expr.ty.map(|ty| peel_alias_and_access(self.types, ty)) else {
            return;
        };
        if matches!(self.types.get(written_ty), Type::Error) {
            return;
        }
        let Some(source_ty) = source.ty.map(|ty| peel_alias_and_access(self.types, ty)) else {
            return;
        };
        let shape = match self.types.get(source_ty) {
            Type::Tensor(_, shape) | Type::Matrix(_, shape) => *shape,
            _ => return,
        };
        self.types.array(output_element);
        let concrete_ty = self.types.tensor_with_shape(output_element, shape);
        if !self.types.is_assignable(concrete_ty, written_ty) {
            self.push_type_mismatch(DiagnosticId::TypeMismatch, span);
        } else {
            expr.ty = Some(concrete_ty);
        }
    }

    fn validate_reduction(&mut self, expr: &mut HirExpression, binding: GenericPolicyArg) {
        let span = expr.span;
        let HirExpressionKind::Reduction {
            op,
            source,
            lockstep,
            coordinates,
            group,
            binding: elem_binding,
            filter,
            body,
            identity,
            ..
        } = &mut expr.kind
        else {
            return;
        };
        if !matches!(op, HirReductionOp::Param(_)) {
            return;
        }
        let Some(concrete_op) =
            self.resolve_reduction_op(binding, DiagnosticId::ReductionUnknownOperator, span)
        else {
            return;
        };
        *op = concrete_op;

        let source_ty = source.ty.map(|ty| peel_alias_and_access(self.types, ty));
        let range_bound = source_ty.and_then(|ty| match self.types.get(ty) {
            Type::Range(bound, _) => Some(*bound),
            _ => None,
        });
        let is_range = matches!(source.kind, HirExpressionKind::Range { .. })
            && (range_bound.is_some() || !lockstep.is_empty());

        let updated_ty = if is_range {
            let bound = range_bound.unwrap_or_else(|| self.types.primitive(Primitive::Int));
            self.validate_range_reduction(
                concrete_op,
                source,
                bound,
                lockstep,
                elem_binding.is_some(),
                filter.is_some(),
                body.as_ref(),
                identity.as_deref(),
                expr.ty,
                span,
            )
        } else {
            let Some(source_ty) = source_ty else {
                return;
            };
            self.validate_shaped_reduction(
                concrete_op,
                source_ty,
                coordinates,
                group.as_deref(),
                filter.is_some(),
                body.as_ref(),
                identity.as_deref(),
                expr.ty,
                span,
            )
        };
        if let Some(ty) = updated_ty {
            expr.ty = Some(ty);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_range_reduction(
        &mut self,
        concrete_op: HirReductionOp,
        source: &HirExpression,
        bound: TypeId,
        lockstep: &[HirReductionLockstep],
        has_binding: bool,
        has_filter: bool,
        body: Option<&HirBlock>,
        identity: Option<&HirExpression>,
        written_ty: Option<TypeId>,
        span: Span,
    ) -> Option<TypeId> {
        if matches!(concrete_op, HirReductionOp::ArgMax | HirReductionOp::ArgMin) {
            self.push_type_mismatch(DiagnosticId::ReductionRangeSourcePositional, span);
            return None;
        }
        let bodyless = !has_binding && body.is_none();
        if bodyless {
            let allowed = matches!(
                concrete_op,
                HirReductionOp::Sum
                    | HirReductionOp::Product
                    | HirReductionOp::Max
                    | HirReductionOp::Min
                    | HirReductionOp::First
            ) || (concrete_op == HirReductionOp::Count
                && matches!(
                    &source.kind,
                    HirExpressionKind::Range {
                        implied_start: true,
                        ..
                    }
                ));
            if !allowed {
                self.push_type_mismatch(DiagnosticId::ReductionRangeSourceRequiresBody, span);
                return None;
            }
        }

        let term_ty = match body {
            Some(block) => {
                block_return_type(block).map(|ty| peel_alias_and_access(self.types, ty))?
            }
            None => peel_alias_and_access(self.types, bound),
        };
        if matches!(self.types.get(term_ty), Type::Error) {
            return None;
        }
        let boolean = self.types.primitive(Primitive::Bool);
        if matches!(
            concrete_op,
            HirReductionOp::All
                | HirReductionOp::Any
                | HirReductionOp::Count
                | HirReductionOp::First
        ) {
            let bodyless_fold =
                bodyless && matches!(concrete_op, HirReductionOp::Count | HirReductionOp::First);
            if !bodyless_fold && term_ty != boolean {
                self.push_type_mismatch(DiagnosticId::ReductionTermTypeNotBool, span);
                return None;
            }
        } else if !is_numeric_scalar(self.types, term_ty) {
            self.push_type_mismatch(DiagnosticId::ReductionTermTypeNotScalar, span);
            return None;
        }

        let result = match concrete_op {
            HirReductionOp::All | HirReductionOp::Any => boolean,
            HirReductionOp::Count => self.coordinate_integer_type(),
            HirReductionOp::Sum | HirReductionOp::Product => {
                sum_result_type(self.types, term_ty, self.in_kernel)
            }
            HirReductionOp::First => bound,
            _ => term_ty,
        };
        let extremum = matches!(concrete_op, HirReductionOp::Max | HirReductionOp::Min);
        let nullable = if let Some(identity) = identity {
            self.validate_identity(extremum, identity, result);
            false
        } else {
            let extras_nonempty = lockstep_extras_proven_nonempty(lockstep, self.types);
            concrete_op == HirReductionOp::First
                || (extremum && (has_filter || !range_proven_nonempty(source) || !extras_nonempty))
        };
        self.check_ungrouped_result(result, nullable, written_ty, span)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn validate_shaped_reduction(
        &mut self,
        concrete_op: HirReductionOp,
        source_ty: TypeId,
        coordinates: &[(DefId, Symbol)],
        group: Option<&HirExpression>,
        has_filter: bool,
        body: Option<&HirBlock>,
        identity: Option<&HirExpression>,
        written_ty: Option<TypeId>,
        span: Span,
    ) -> Option<TypeId> {
        let (element, shape) = match self.types.get(source_ty) {
            Type::Tensor(element, shape) | Type::Matrix(element, shape) => (*element, *shape),
            _ => return None,
        };
        let element = peel_alias_and_access(self.types, element);
        let dimensions = crate::i64s_from_literal_index(shape, self.types);
        let rank = tensor_shape_rank(self.types, shape)
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or_else(|| coordinates.len().max(1));
        let grouped = group.is_some();
        let grouped_arg_axis =
            group.and_then(|group_expr| grouped_arg_reduced_axis(group_expr, coordinates));

        if grouped
            && (concrete_op == HirReductionOp::First
                || (matches!(concrete_op, HirReductionOp::ArgMax | HirReductionOp::ArgMin)
                    && (self.in_kernel || (rank > 1 && grouped_arg_axis.is_none()))))
        {
            self.push_type_mismatch(DiagnosticId::ReductionGroupOpUnsupported, span);
            return None;
        }
        let body_missing = body.is_none();
        if concrete_op == HirReductionOp::First && body_missing {
            self.push_type_mismatch(DiagnosticId::ReductionFirstRequiresBody, span);
            return None;
        }

        let term_ty = match body {
            Some(block) => {
                block_return_type(block).map(|ty| peel_alias_and_access(self.types, ty))?
            }
            None => element,
        };
        if matches!(self.types.get(term_ty), Type::Error) {
            return None;
        }
        let boolean = self.types.primitive(Primitive::Bool);
        let bool_op = matches!(
            concrete_op,
            HirReductionOp::All
                | HirReductionOp::Any
                | HirReductionOp::Count
                | HirReductionOp::First
        );
        if bool_op {
            if term_ty != boolean {
                self.push_type_mismatch(DiagnosticId::ReductionTermTypeNotBool, span);
                return None;
            }
        } else if !is_numeric_scalar(self.types, term_ty) {
            self.push_type_mismatch(DiagnosticId::ReductionTermTypeNotScalar, span);
            return None;
        }

        let integer = self.coordinate_integer_type();
        self.types.array(integer);
        let result = match concrete_op {
            HirReductionOp::All | HirReductionOp::Any => boolean,
            HirReductionOp::ArgMax | HirReductionOp::ArgMin
                if rank > 1 && (!grouped || grouped_arg_axis.is_none()) =>
            {
                self.types.tuple(vec![integer; rank])
            }
            HirReductionOp::Count | HirReductionOp::ArgMax | HirReductionOp::ArgMin => integer,
            HirReductionOp::Sum | HirReductionOp::Product => {
                sum_result_type(self.types, term_ty, self.in_kernel)
            }
            HirReductionOp::First => element,
            _ => term_ty,
        };
        let extremum = matches!(
            concrete_op,
            HirReductionOp::Max
                | HirReductionOp::Min
                | HirReductionOp::ArgMax
                | HirReductionOp::ArgMin
        );
        let identity_absent = identity.is_none();
        if let Some(identity) = identity {
            self.validate_identity(extremum, identity, result);
        } else if !grouped
            && (concrete_op == HirReductionOp::First
                || (extremum
                    && (has_filter
                        || dimensions
                            .as_deref()
                            .is_none_or(|d| d.is_empty() || d.contains(&0)))))
        {
            return self.check_ungrouped_result(result, true, written_ty, span);
        }

        if grouped {
            let written = written_ty.map(|ty| peel_alias_and_access(self.types, ty))?;
            if matches!(self.types.get(written), Type::Error) {
                return None;
            }
            let Type::Tensor(expected_cell, expected_shape) = self.types.get(written) else {
                self.push_type_mismatch(DiagnosticId::TypeMismatch, span);
                return None;
            };
            let (expected_cell, expected_shape) = (
                peel_alias_and_access(self.types, *expected_cell),
                *expected_shape,
            );
            let cell = if extremum && identity_absent {
                if !matches!(
                    self.types.get(expected_cell),
                    Type::Option(_) | Type::Union(_) | Type::Error
                ) {
                    self.push_type_mismatch(DiagnosticId::ReductionGroupCellsMayBeEmpty, span);
                    return None;
                }
                self.types.option(result)
            } else {
                result
            };
            self.types.array(cell);
            let concrete_ty = self.types.tensor_with_shape(cell, expected_shape);
            if !self.types.is_assignable(concrete_ty, written) {
                self.push_type_mismatch(DiagnosticId::TypeMismatch, span);
                return None;
            }
            return Some(concrete_ty);
        }

        self.check_ungrouped_result(result, false, written_ty, span)
    }

    fn validate_identity(&mut self, extremum: bool, identity: &HirExpression, result: TypeId) {
        if !extremum {
            self.push_type_mismatch(DiagnosticId::ReductionIdentityNotApplicable, identity.span);
            return;
        }
        let Some(identity_ty) = identity.ty else {
            return;
        };
        let identity_ty = peel_alias_and_access(self.types, identity_ty);
        if matches!(self.types.get(identity_ty), Type::Error) {
            return;
        }
        if !self.types.is_assignable(identity_ty, result) {
            self.push_type_mismatch(DiagnosticId::ReductionIdentityTypeMismatch, identity.span);
        }
    }

    fn check_ungrouped_result(
        &mut self,
        result: TypeId,
        nullable: bool,
        written_ty: Option<TypeId>,
        span: Span,
    ) -> Option<TypeId> {
        let concrete_ty = if nullable {
            self.types.option(result)
        } else {
            result
        };
        let written = written_ty.map(|ty| peel_alias_and_access(self.types, ty))?;
        if matches!(self.types.get(written), Type::Error) {
            return None;
        }
        if nullable && !matches!(self.types.get(written), Type::Option(_) | Type::Union(_)) {
            self.push_type_mismatch(DiagnosticId::ReductionNullableResultRequiresCoalesce, span);
            return None;
        }
        if !self.types.is_assignable(concrete_ty, written) {
            self.push_type_mismatch(DiagnosticId::TypeMismatch, span);
            return None;
        }
        Some(concrete_ty)
    }

    fn coordinate_integer_type(&mut self) -> TypeId {
        if self.in_kernel {
            self.types.sized_numeric(Primitive::Int, NumericWidth::I32)
        } else {
            self.types.primitive(Primitive::Int)
        }
    }
}

impl HirVisitorMut for OperatorPolicyValidator<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        // Validate nested heads bottom-up so an outer reduction/scan observes the
        // finalized concrete types of any nested parameterized head in its body/source.
        walk_expr_mut(self, expr);
        let Some(&binding) = self.targets.get(&expr.id) else {
            return;
        };
        match &mut expr.kind {
            HirExpressionKind::Sort { direction, .. } => {
                if matches!(direction, HirSortDirection::Param(_))
                    && let Some(concrete) = self.resolve_sort_direction(binding, expr.span)
                {
                    *direction = concrete;
                }
            }
            HirExpressionKind::Scan { .. } => self.validate_scan(expr, binding),
            HirExpressionKind::Reduction { .. } => self.validate_reduction(expr, binding),
            _ => {}
        }
    }
}

/// Extract the return expression type from a reduction or scan body without crossing
/// nested closures, reductions, scans, or sorts.
fn block_return_type(block: &HirBlock) -> Option<TypeId> {
    struct TermTypeVisitor(Option<TypeId>);

    impl HirVisitor for TermTypeVisitor {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::Return(Some(value)) = &stmt.kind
                && self.0.is_none()
            {
                self.0 = value.ty;
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(
                expr.kind,
                HirExpressionKind::Closure { .. }
                    | HirExpressionKind::Reduction { .. }
                    | HirExpressionKind::CarriedReduction { .. }
                    | HirExpressionKind::CarriedReduce { .. }
                    | HirExpressionKind::Scan { .. }
                    | HirExpressionKind::Sort { .. }
            ) {
                return;
            }
            walk_expr(self, expr);
        }
    }

    let mut visitor = TermTypeVisitor(None);
    visitor.visit_block(block);
    visitor.0.or_else(|| block.expr.as_ref().and_then(|e| e.ty))
}

fn peel_alias_and_access(types: &TypeTable, mut ty: TypeId) -> TypeId {
    loop {
        ty = types.peel_access_marker(ty).1;
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            _ => return ty,
        }
    }
}

fn sum_result_type(types: &mut TypeTable, elem: TypeId, is_device: bool) -> TypeId {
    if is_device {
        return elem;
    }
    let width = match types.get(elem) {
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width) => Some(*width),
        _ => None,
    };
    let Some((lo, _)) = width.and_then(NumericWidth::integer_range) else {
        return elem;
    };
    if lo < 0 {
        types.primitive(Primitive::Int)
    } else {
        types.sized_numeric(Primitive::Int, NumericWidth::U64)
    }
}

fn lockstep_extras_proven_nonempty(lockstep: &[HirReductionLockstep], types: &TypeTable) -> bool {
    lockstep.iter().all(|extra| {
        if matches!(extra.source.kind, HirExpressionKind::Range { .. }) {
            return range_proven_nonempty(&extra.source);
        }
        let Some(ty) = extra.source.ty.map(|ty| peel_alias_and_access(types, ty)) else {
            return false;
        };
        match types.get(ty) {
            Type::Tensor(_, shape) | Type::Matrix(_, shape) => {
                crate::i64s_from_literal_index(*shape, types)
                    .is_some_and(|dims| !dims.is_empty() && dims.iter().all(|&d| d > 0))
            }
            _ => false,
        }
    })
}
