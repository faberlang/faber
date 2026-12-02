//! Concrete `scan via` policy resolution and compatibility validation.

use super::super::typecheck::reduction::is_numeric_scalar;
use super::{OperatorPolicyValidator, block_return_type, peel_alias_and_access, sum_result_type};
use crate::Type;
use radix_diagnostics::DiagnosticId;
use radix_hir::{HirExpression, HirExpressionKind, HirReductionOp, HirScanTotal};
use radix_types::{GenericPolicyArg, Primitive};

impl OperatorPolicyValidator<'_> {
    pub(super) fn validate_scan(&mut self, expr: &mut HirExpression, binding: GenericPolicyArg) {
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
}
