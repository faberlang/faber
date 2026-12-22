//! Gradient runtime-call validation for MIR.
//!
//! Checks arity, rejected primitive handle types on read/zero, and integer
//! rank/kind/scale operands on create/accumulate.

use super::super::{FunctionScope, Validator};
use crate::{MirGradientOp, MirRuntimeCall, MirType};
use radix_lexer::Span;
use radix_types::{Primitive, Type};

impl Validator<'_, '_> {
    /// Check gradient operation arity and the operand roles inspected by this validator.
    ///
    /// Read/zero reject selected primitive handle types. Using zero-based argument indices,
    /// create checks rank/kind at 1/2 and accumulate checks rank/scale at 3/4 as assignable to
    /// `number`. These are partial signature checks: result types and the other operand roles
    /// are not checked here. General operand validation belongs to `validate_runtime_call`.
    pub(crate) fn validate_gradient_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: MirGradientOp,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let expected = match op {
            MirGradientOp::Read | MirGradientOp::Zero => 1,
            MirGradientOp::Create | MirGradientOp::Accumulate => 5,
        };
        self.require_arg_count(call.args.len(), expected, span, "gradient runtime call");

        match op {
            MirGradientOp::Read | MirGradientOp::Zero => {
                if let Some(handle_ty) = call
                    .args
                    .first()
                    .and_then(|arg| self.validate_operand(scope, arg, span))
                    && self.is_gradient_handle_type_invalid(handle_ty)
                {
                    self.error(span, "gradient handle type is not an opaque handle");
                }
            }
            MirGradientOp::Create => {
                self.validate_gradient_number_arg(
                    scope,
                    call,
                    1,
                    span,
                    "gradient create rank is not numerus",
                );
                self.validate_gradient_number_arg(
                    scope,
                    call,
                    2,
                    span,
                    "gradient create kind is not numerus",
                );
            }
            MirGradientOp::Accumulate => {
                self.validate_gradient_number_arg(
                    scope,
                    call,
                    3,
                    span,
                    "gradient accumulate rank is not numerus",
                );
                self.validate_gradient_number_arg(
                    scope,
                    call,
                    4,
                    span,
                    "gradient accumulate scale is not numerus",
                );
            }
        }
    }

    fn validate_gradient_number_arg(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        call: &MirRuntimeCall,
        index: usize,
        span: Span,
        message: &'static str,
    ) {
        if let Some(arg_ty) = call
            .args
            .get(index)
            .and_then(|arg| self.validate_operand(scope, arg, span))
        {
            self.require_assignable(arg_ty, self.primitive(Primitive::Int), span, message);
        }
    }

    /// Identify the primitive types explicitly refused as gradient read/zero handles.
    ///
    /// `false` means only that this blacklist did not match, not that `ty` is a recognized opaque
    /// handle. Other primitives and compound types are not positively classified by this check.
    pub(crate) fn is_gradient_handle_type_invalid(&self, ty: MirType) -> bool {
        matches!(
            self.type_kind(ty),
            Type::Primitive(
                Primitive::Int
                    | Primitive::Signed
                    | Primitive::Float
                    | Primitive::Bool
                    | Primitive::None
                    | Primitive::Void
                    | Primitive::String
            )
        )
    }
}
