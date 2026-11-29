//! Sparse-tensor and interval collection-op validation for MIR.
//!
//! Validates `SparseNonzeroCount`, `SparseDensify`, `SparseGet`, `SparseSet`,
//! `IntervalLength`, `IntervalContains`, `IntervalIntersect`, `IntervalUnion`,
//! `IntervalClamp`, and `IntervalMaterialize`.

use super::super::{FunctionScope, Validator};
use crate::{MirRuntimeCall, MirType};
use radix_lexer::Span;
use radix_types::{Primitive, Type};

impl Validator<'_, '_> {
    pub(super) fn validate_sparse_nonzero_count(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        if !matches!(self.type_kind(receiver_ty), Type::Sparsa(_, _)) {
            self.error(span, "sparse nonzero-count receiver is not sparsa");
        }
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Numerus),
            span,
            "sparse nonzero-count result is not numerus",
        );
    }

    pub(super) fn validate_sparse_densify(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        let (
            Type::Sparsa(source_element, source_shape),
            Type::Tensor(target_element, target_shape),
        ) = (self.type_kind(receiver_ty), self.type_kind(call.return_ty))
        else {
            self.error(
                span,
                "sparse densify requires sparsa receiver and tensor result",
            );
            return;
        };
        let elements_match = self
            .context
            .types
            .is_assignable(*source_element, *target_element)
            && self
                .context
                .types
                .is_assignable(*target_element, *source_element);
        let shapes_match = self.context.types.get_index(*source_shape)
            == self.context.types.get_index(*target_shape);
        if !elements_match || !shapes_match {
            self.error(span, "sparse densify element or shape mismatch");
        }
    }

    pub(super) fn validate_sparse_get(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        let Type::Sparsa(element, _) = self.type_kind(receiver_ty) else {
            self.error(span, "sparse get receiver is not sparsa");
            return;
        };
        self.require_assignable(
            call.return_ty,
            MirType::semantic(*element),
            span,
            "sparse get result type mismatch",
        );
    }

    pub(super) fn validate_sparse_set(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Vacuum),
            span,
            "sparse set result is not vacuum",
        );
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        let Type::Sparsa(element, _) = self.type_kind(receiver_ty) else {
            self.error(span, "sparse set receiver is not sparsa");
            return;
        };
        let element = *element;
        if let Some(value) = call
            .args
            .get(2)
            .and_then(|value| self.validate_operand(scope, value, span))
        {
            self.require_assignable(
                value,
                MirType::semantic(element),
                span,
                "sparse set value type mismatch",
            );
        }
    }

    pub(super) fn validate_interval_length(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        if !first_arg_ty.is_some_and(|ty| matches!(self.type_kind(ty), Type::Intervallum(..))) {
            self.error(span, "interval length receiver is not intervallum");
        }
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Numerus),
            span,
            "interval length result is not numerus",
        );
    }

    pub(super) fn validate_interval_contains(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        let Type::Intervallum(element, _) = self.type_kind(receiver_ty) else {
            self.error(span, "interval contains receiver is not intervallum");
            return;
        };
        let element = *element;
        if let Some(value) = call
            .args
            .get(1)
            .and_then(|arg| self.validate_operand(scope, arg, span))
        {
            self.require_assignable(
                value,
                MirType::semantic(element),
                span,
                "interval contains value mismatch",
            );
        }
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Bivalens),
            span,
            "interval contains result is not bivalens",
        );
    }

    pub(super) fn validate_interval_algebra(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        if !matches!(self.type_kind(receiver_ty), Type::Intervallum(..)) {
            self.error(span, "interval algebra receiver is not intervallum");
        }
        if let Some(other_ty) = call
            .args
            .get(1)
            .and_then(|arg| self.validate_operand(scope, arg, span))
        {
            self.require_assignable(
                other_ty,
                receiver_ty,
                span,
                "interval algebra argument mismatch",
            );
        }
        if !matches!(
            self.type_kind(call.return_ty),
            Type::Option(_) | Type::Union(_)
        ) {
            self.error(span, "interval algebra result is not nullable interval");
        }
    }

    pub(super) fn validate_interval_clamp(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(target_ty) = call
            .args
            .get(1)
            .and_then(|arg| self.validate_operand(scope, arg, span))
        else {
            return;
        };
        if !matches!(self.type_kind(target_ty), Type::Intervallum(..)) {
            self.error(span, "interval clamp target is not intervallum");
        }
    }

    pub(super) fn validate_interval_materialize(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        if !first_arg_ty.is_some_and(|ty| matches!(self.type_kind(ty), Type::Intervallum(..))) {
            self.error(span, "interval materialize receiver is not intervallum");
        }
        if !matches!(
            self.type_kind(call.return_ty),
            Type::Array(_) | Type::Tensor(_, _)
        ) {
            self.error(span, "interval materialize result is not lista or tensor");
        }
    }
}
