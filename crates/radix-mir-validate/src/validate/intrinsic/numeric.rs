//! Numeric, scalar-math, complex, and rounding intrinsic validation for MIR.
//!
//! Validates `Pow`, `Complex`, `ScalarMath`, `Atan2`, `Hypot`, `Ldexp`,
//! `Absolute`, `Signum`, `Minimum`, `Maximum`, `Approximate`, and integer
//! rounding (`Round`, `Floor`, `Ceiling`, `Truncate`).

use super::super::{FunctionScope, Validator};
use crate::{MirCollectionOp, MirRuntimeCall, MirType};
use radix_lexer::Span;
use radix_types::{MirComplexOp, NumericWidth, Primitive, Type};

/// Operation-specific diagnostic strings for binary scalar-float math intrinsics.
pub(super) struct BinaryFloatMathMessages {
    pub(super) receiver: &'static str,
    pub(super) operand: &'static str,
    pub(super) result: &'static str,
}

impl Validator<'_, '_> {
    pub(super) fn validate_pow_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_arg_count(call.args.len(), 2, span, "pow runtime call");
        for arg in &call.args {
            if let Some(ty) = self.validate_operand(scope, arg, span)
                && !self.is_float_operand_type(ty)
            {
                self.error(span, "pow operand is not fractus");
            }
        }
        if !self.is_float_operand_type(call.return_ty) {
            self.error(span, "pow result is not fractus");
        }
    }

    pub(super) fn validate_complex_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: MirComplexOp,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_arg_count(call.args.len(), op.arity(), span, op.name());
        let mut first_ty = None;
        for arg in &call.args {
            let Some(arg_ty) = self.validate_operand(scope, arg, span) else {
                continue;
            };
            if self
                .context
                .types
                .complex_component(arg_ty.semantic_id())
                .is_none()
            {
                self.error(span, "complex intrinsic operand is not complex");
            }
            if first_ty.is_none() {
                first_ty = Some(arg_ty);
            }
        }
        match op {
            MirComplexOp::Eq
            | MirComplexOp::Ne
            | MirComplexOp::ApproxEq
            | MirComplexOp::ApproxNe => {
                self.require_exact(
                    call.return_ty,
                    self.primitive(Primitive::Bool),
                    span,
                    "complex comparison does not return bivalens",
                );
            }
            MirComplexOp::Abs => {
                if let Some(recv) = first_ty
                    && let Some(component) =
                        self.context.types.complex_component(recv.semantic_id())
                {
                    self.require_exact(
                        call.return_ty,
                        MirType::semantic(component),
                        span,
                        "complex abs does not return component float type",
                    );
                }
            }
            _ => {
                if let Some(recv) = first_ty {
                    self.require_exact(
                        call.return_ty,
                        recv,
                        span,
                        "complex operation return type mismatch",
                    );
                }
            }
        }
    }

    pub(super) fn validate_scalar_math(
        &mut self,
        function: radix_types::MirMathFunction,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        if function == radix_types::MirMathFunction::Sqrt
            && matches!(
                self.type_kind(receiver_ty),
                Type::Primitive(Primitive::Decimal)
                    | Type::SizedNumeric(Primitive::Int, NumericWidth::D64)
            )
        {
            self.require_exact(
                call.return_ty,
                receiver_ty,
                span,
                "scalar math result type mismatch",
            );
            return;
        }
        if !self.is_float_type(receiver_ty) {
            self.error(span, "scalar math receiver is not fractus");
            return;
        }
        self.require_exact(
            call.return_ty,
            self.policy_float_scalar_value(receiver_ty),
            span,
            "scalar math result type mismatch",
        );
    }

    pub(super) fn validate_sincos(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        if !self.is_float_type(receiver_ty) {
            self.error(span, "sincos receiver is not a scalar float");
            return;
        }
        let Type::Tuple(members) = self.type_kind(call.return_ty) else {
            self.error(span, "sincos result is not a tuple");
            return;
        };
        let [sine, cosine] = members.as_slice() else {
            self.error(span, "sincos result does not have two members");
            return;
        };
        let expected = self.policy_float_scalar_value(receiver_ty);
        for member in [*sine, *cosine] {
            self.require_exact(
                MirType::semantic(member),
                expected,
                span,
                "sincos member type mismatch",
            );
        }
    }

    pub(super) fn validate_binary_float_math(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
        messages: &BinaryFloatMathMessages,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        if !self.is_float_type(receiver_ty) {
            self.error(span, messages.receiver);
            return;
        }
        if let Some(arg) = call.args.get(1)
            && let Some(actual_ty) = self.validate_operand(scope, arg, span)
        {
            self.require_assignable(actual_ty, receiver_ty, span, messages.operand);
        }
        self.require_exact(
            call.return_ty,
            self.policy_float_scalar_value(receiver_ty),
            span,
            messages.result,
        );
    }

    pub(super) fn validate_ldexp(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        if !self.is_float_type(receiver_ty) {
            self.error(span, "ldexp receiver is not fractus");
            return;
        }
        if let Some(arg) = call.args.get(1)
            && let Some(actual_ty) = self.validate_operand(scope, arg, span)
            && !self.is_fixed_integer_type(actual_ty)
        {
            self.error(span, "ldexp exponent is not a fixed integer");
        }
        self.require_exact(
            call.return_ty,
            self.policy_float_scalar_value(receiver_ty),
            span,
            "ldexp result type mismatch",
        );
    }

    pub(super) fn validate_fma(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        if !self.is_float_type(receiver_ty) {
            self.error(span, "fma receiver is not fractus");
            return;
        }
        for index in 1..=2 {
            if let Some(arg) = call.args.get(index)
                && let Some(actual_ty) = self.validate_operand(scope, arg, span)
            {
                self.require_assignable(actual_ty, receiver_ty, span, "fma operand type mismatch");
            }
        }
        self.require_exact(
            call.return_ty,
            self.policy_float_scalar_value(receiver_ty),
            span,
            "fma result type mismatch",
        );
    }

    fn is_fixed_integer_type(&self, ty: MirType) -> bool {
        match self.type_kind(ty) {
            Type::Primitive(Primitive::Int | Primitive::Signed)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. } => true,
            Type::SizedNumeric(Primitive::Int, width) => !matches!(width, NumericWidth::Inf),
            _ => false,
        }
    }

    pub(super) fn validate_abs_or_sign(
        &mut self,
        op: MirCollectionOp,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        let integer_receiver = matches!(
            self.type_kind(receiver_ty),
            Type::Primitive(Primitive::Int | Primitive::Signed)
                | Type::SizedNumeric(Primitive::Int, _)
        );
        if !integer_receiver && !self.is_float_type(receiver_ty) {
            self.error(
                span,
                "numeric intrinsic receiver is not signatus or fractus",
            );
            return;
        }
        // `|x|` of an integer is typed by the range rule (`|int<i8>|`
        // is `u8`), so the result only has to be an integer type.
        if integer_receiver && matches!(op, MirCollectionOp::Absolute) {
            if !matches!(
                self.type_kind(call.return_ty),
                Type::Primitive(Primitive::Int | Primitive::Signed)
                    | Type::SizedNumeric(Primitive::Int, _)
            ) {
                self.error(span, "numeric intrinsic result type mismatch");
            }
            return;
        }
        self.require_exact(
            call.return_ty,
            self.policy_float_scalar_value(receiver_ty),
            span,
            "numeric intrinsic result type mismatch",
        );
    }

    pub(super) fn validate_numeric_clamp(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        if matches!(self.type_kind(receiver_ty), Type::Tensor(..)) {
            self.validate_tensor_clamp(scope, receiver_ty, call, span);
            return;
        }
        let arg_ty = match self.type_kind(receiver_ty) {
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
            | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. } => receiver_ty,
            // Tensors returned above; a list receiver clamps by its element type.
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } => MirType::semantic(*element),
            _ => {
                self.error(
                    span,
                    "numeric clamp receiver is not scalar, lista, or tensor",
                );
                return;
            }
        };
        let policy_receiver = matches!(
            self.type_kind(receiver_ty),
            Type::PolicyFloat(_, _) | Type::RangedFloat { .. }
        );
        if policy_receiver {
            // A trapping cell reads as the bare width; the destination
            // applies the cell policy at the store.
            self.require_exact(
                call.return_ty,
                self.policy_float_scalar_value(receiver_ty),
                span,
                "numeric clamp result type mismatch",
            );
        } else if !self
            .context
            .types
            .is_assignable(call.return_ty.semantic_id(), receiver_ty.semantic_id())
            || !self
                .context
                .types
                .is_assignable(receiver_ty.semantic_id(), call.return_ty.semantic_id())
        {
            self.error(span, "numeric clamp result type mismatch");
        }
        if let Some(arg) = call.args.get(1)
            && let Some(actual_ty) = self.validate_operand(scope, arg, span)
        {
            // A written constant may stand beside a policy cell, as it
            // does beside a policy operand of arithmetic.
            if policy_receiver {
                self.require_assignable_or_fitting_constant(
                    arg,
                    actual_ty,
                    arg_ty,
                    span,
                    "numeric clamp argument type mismatch",
                );
            } else {
                self.require_assignable(
                    actual_ty,
                    arg_ty,
                    span,
                    "numeric clamp argument type mismatch",
                );
            }
        }
    }

    fn validate_tensor_clamp(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        receiver_ty: MirType,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        // The tensor branch checks categories rather than reconstructing the
        // element join. Scalar peers must flow into the receiver element type;
        // tensor peers are accepted without comparing extents or element types.
        if !matches!(self.type_kind(call.return_ty), Type::Tensor(..)) {
            self.error(span, "numeric clamp result type mismatch");
        }
        let element_ty = match self.type_kind(receiver_ty) {
            Type::Tensor(element, _) => MirType::semantic(*element),
            _ => receiver_ty,
        };
        if let Some(arg) = call.args.get(1)
            && let Some(actual_ty) = self.validate_operand(scope, arg, span)
            && !matches!(self.type_kind(actual_ty), Type::Tensor(..))
        {
            self.require_assignable(
                actual_ty,
                element_ty,
                span,
                "numeric clamp argument type mismatch",
            );
        }
    }

    pub(super) fn validate_approximate(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Bool),
            span,
            "approximate comparison result is not bivalens",
        );
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        if call.args.len() == 5 {
            // The five-operand fuzzy form checks only the receiver's numeric category
            // here. Resolving its peers is not a proof of their numeric compatibility
            // or of valid tolerances; the three-operand form below also compares types.
            if !matches!(
                self.type_kind(receiver_ty),
                Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
                    | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
                    | Type::PolicyFloat(_, _)
                    | Type::RangedFloat { .. }
            ) {
                self.error(span, "fuzzy comparison receiver is not numeric");
            }
            for arg in call.args.iter().skip(1) {
                self.validate_operand(scope, arg, span);
            }
            return;
        }
        if !self.is_float_type(receiver_ty) {
            self.error(span, "approximate comparison receiver is not fractus");
            return;
        }
        for arg in call.args.iter().skip(1).take(2) {
            if let Some(arg_ty) = self.validate_operand(scope, arg, span) {
                self.require_assignable(
                    arg_ty,
                    receiver_ty,
                    span,
                    "approximate comparison argument type mismatch",
                );
            }
        }
    }

    pub(super) fn validate_numeric_rounding(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        // A rounding expression is typed by its destination slot, so an
        // explicit signed integer slot reaches MIR as a sized signed
        // result. Unsigned widths convert before this call. The runner
        // handles sized results, so accept every signed width.
        if !matches!(
            self.type_kind(call.return_ty),
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
                | Type::SizedNumeric(
                    Primitive::Int,
                    NumericWidth::I8
                        | NumericWidth::I16
                        | NumericWidth::I32
                        | NumericWidth::I64
                        | NumericWidth::D64
                )
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(..)
                | Type::RangedFloat { .. }
        ) {
            self.error(span, "numeric rounding result is not numerus");
        }
        if let Some(receiver_ty) = first_arg_ty
            && !self.is_float_type(receiver_ty)
            && !matches!(
                self.type_kind(receiver_ty),
                Type::SizedNumeric(Primitive::Int, NumericWidth::D64)
            )
        {
            self.error(span, "numeric rounding receiver is not fractus");
        }
    }
}
