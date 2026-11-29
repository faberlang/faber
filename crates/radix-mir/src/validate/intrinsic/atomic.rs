//! Atomic runtime-call validation for MIR.
//!
//! Verifies arity, semantic `Atomic` receiver category, realizable atomic layout,
//! and value/result assignability without checking target memory models.

use super::super::{FunctionScope, Validator};
use crate::{MirAtomicOp, MirLayoutKind, MirRuntimeCall, MirType};
use radix_lexer::Span;
use radix_types::{Primitive, Type};

impl Validator<'_, '_> {
    /// Check atomic arity, semantic receiver category, physical layout, and value/result types.
    ///
    /// The receiver must be `Atomic` and resolve to an atomic layout in the context. An explicit
    /// layout ID takes precedence over the semantic type's layout mapping. Load/exchange results
    /// must receive the element type; store returns `vacuum`, compare-exchange `bivalens`.
    /// Supplied store/exchange/replacement values must be assignable to the element type, without
    /// the fitting-literal exception used by some collections. Missing arguments are diagnosed by
    /// the arity check; an unresolved or non-atomic receiver stops dependent checks. A missing or
    /// non-atomic layout reports a validation error rather than propagating a `MirLayoutError`.
    /// Value/result checks continue after that error. No atomic memory access, synchronization,
    /// or target capability check occurs here.
    pub(crate) fn validate_atomic_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: MirAtomicOp,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let expected_args = match op {
            MirAtomicOp::Load => 1,
            MirAtomicOp::Store | MirAtomicOp::Exchange => 2,
            MirAtomicOp::CompareExchange => 3,
        };
        self.require_arg_count(call.args.len(), expected_args, span, "atomic runtime call");

        let Some(receiver_ty) = call
            .args
            .first()
            .and_then(|receiver| self.validate_operand(scope, receiver, span))
        else {
            return;
        };
        let Type::Atomic(element_id) = self.type_kind(receiver_ty) else {
            self.error(span, "atomic runtime receiver is not atomic");
            return;
        };
        let element_ty = MirType::semantic(*element_id);
        // Semantic `Atomic` alone is insufficient: the receiver must also have a realizable
        // atomic representation. Keep checking its value/result types after a layout error.
        match self.context.layouts.layout_for_type(receiver_ty) {
            Ok(layout) if matches!(layout.kind, MirLayoutKind::Atomic(_)) => {}
            Ok(_) => self.error(span, "atomic runtime receiver layout is not atomic"),
            Err(_) => self.error(span, "atomic runtime receiver has no atomic layout"),
        }

        match op {
            MirAtomicOp::Load => {
                self.require_assignable(
                    element_ty,
                    call.return_ty,
                    span,
                    "atomic load result type mismatch",
                );
            }
            MirAtomicOp::Store => {
                self.require_exact(
                    call.return_ty,
                    self.primitive(Primitive::Vacuum),
                    span,
                    "atomic store does not return vacuum",
                );
                self.validate_atomic_value_arg(
                    scope,
                    call,
                    1,
                    element_ty,
                    span,
                    "atomic store value type mismatch",
                );
            }
            MirAtomicOp::Exchange => {
                self.require_assignable(
                    element_ty,
                    call.return_ty,
                    span,
                    "atomic exchange result type mismatch",
                );
                self.validate_atomic_value_arg(
                    scope,
                    call,
                    1,
                    element_ty,
                    span,
                    "atomic exchange value type mismatch",
                );
            }
            MirAtomicOp::CompareExchange => {
                self.require_exact(
                    call.return_ty,
                    self.primitive(Primitive::Bivalens),
                    span,
                    "atomic compare_exchange result is not bivalens",
                );
                self.validate_atomic_value_arg(
                    scope,
                    call,
                    1,
                    element_ty,
                    span,
                    "atomic compare_exchange expected type mismatch",
                );
                self.validate_atomic_value_arg(
                    scope,
                    call,
                    2,
                    element_ty,
                    span,
                    "atomic compare_exchange replacement type mismatch",
                );
            }
        }
    }

    /// Check an available atomic value argument for assignability to the receiver element type.
    ///
    /// `index` addresses `call.args`, including the receiver at zero. A missing argument or failed
    /// operand resolution skips assignability; the caller owns arity diagnostics. Type mismatches
    /// append `message` at `span` without attempting literal narrowing or modifying the operand.
    pub(crate) fn validate_atomic_value_arg(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        call: &MirRuntimeCall,
        index: usize,
        element_ty: MirType,
        span: Span,
        message: &'static str,
    ) {
        if let Some(arg) = call.args.get(index)
            && let Some(arg_ty) = self.validate_operand(scope, arg, span)
        {
            self.require_assignable(arg_ty, element_ty, span, message);
        }
    }
}
