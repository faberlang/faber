//! Concrete `reduce via` policy resolution and compatibility validation for
//! range and shaped sources.

use super::super::typecheck::expr::tensor_shape_rank;
use super::super::typecheck::reduction::{
    grouped_arg_reduced_axis, is_numeric_scalar, range_proven_nonempty,
};
use super::{OperatorPolicyValidator, block_return_type, peel_alias_and_access, sum_result_type};
use crate::{Type, TypeId, TypeTable};
use radix_diagnostics::DiagnosticId;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirReductionLockstep, HirReductionOp,
};
use radix_lexer::{Span, Symbol};
use radix_types::{GenericPolicyArg, Primitive};

impl OperatorPolicyValidator<'_> {
    pub(super) fn validate_reduction(
        &mut self,
        expr: &mut HirExpression,
        binding: GenericPolicyArg,
    ) {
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
            HirReductionOp::Max | HirReductionOp::Min => term_ty,
            HirReductionOp::ArgMax | HirReductionOp::ArgMin | HirReductionOp::Param(_) => {
                return None;
            }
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
            HirReductionOp::Max | HirReductionOp::Min => term_ty,
            HirReductionOp::Param(_) => return None,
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
