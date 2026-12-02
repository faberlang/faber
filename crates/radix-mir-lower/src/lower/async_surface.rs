//! Lower yield and await expressions using MIR's existing payload carriers.
//!
//! `expr.rs` dispatches analyzed HIR `Yield`, `Await`, and `ReturnAwait` here.
//! These helpers consume the inner expression plus the enclosing expression's
//! type/span and return an operand in the current function. Call and error-edge
//! construction belongs to `runtime.rs`; awaited local stores use its separate
//! `lower_await_store` path. No scheduler or suspension-state machine is built
//! here: await operations rely on the payload carriers produced upstream.
//!
//! HIR IDs/types must match the builder's semantic arenas and context. Emission
//! requires an open frontier, and child lowering may change that frontier.
//! `None` propagates a child failure/control transfer or a missing required
//! result type; missing types record `MirError`. `Some` can coexist with builder
//! errors, and neither outcome rolls back earlier statements or temps.
//! This module does not execute async work or perform file/process I/O.
//! `lower.rs` assembles and validates the function; `Cede` typing lives in
//! `radix-mir/src/validate/intrinsic.rs`, and execution in a MIR consumer such
//! as `radix-mir-interpreter`. This lowering shape is not a scheduling guarantee.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for lowering
use super::*;

impl FunctionBuilder<'_> {
    pub(super) fn lower_await_operand(&mut self, inner: &HirExpression) -> Option<MirOperand> {
        let previous = self.awaited_operand.replace(inner.id);
        let result = self.lower_expr_value(inner);
        self.awaited_operand = previous;
        result
    }

    /// Emit `Cede` after evaluating `inner`, using `expr`'s analyzed result type.
    ///
    /// The enclosing MIR function's generator flag determines the validator's
    /// interpretation: a generator's argument is its yielded value, while a
    /// non-generator's argument must have `Promissum` type and is compared by
    /// payload type. The caller must preserve that function flag during assembly;
    /// this helper neither inspects it nor checks argument compatibility.
    /// Returns `Unit` for the canonical vacuum result or a typed result temp.
    /// `Cede` is a runtime-call statement, not a CFG suspension terminator.
    ///
    /// # Errors
    ///
    /// Returns `None` if `inner` fails to lower or `expr` has no type. Child
    /// diagnostics are retained; a missing result type is diagnosed here.
    pub(super) fn lower_cede_expr(&mut self, inner: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        let value = self.lower_expr_value(inner)?;
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(MirIntrinsic::Suspend, vec![value], ty, expr.span))
    }

    /// Evaluate `Await`'s operand for effects and return the vacuum carrier.
    ///
    /// The inner expression is lowered once, including any call/error edges.
    /// Its successful payload is discarded; an alternate exit is not caught
    /// here. `expr`'s type is deliberately not read, and no return terminator
    /// or separate await operation is emitted.
    ///
    /// # Errors
    ///
    /// Returns `None` if operand lowering fails; otherwise returns constant
    /// `Unit`, even when the discarded payload had a non-vacuum type.
    pub(super) fn lower_await_expr(&mut self, inner: &HirExpression, _expr: &HirExpression) -> Option<MirOperand> {
        self.lower_await_operand(inner)?;
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Materialize `ReturnAwait`'s resolved payload at the analyzed expression type.
    ///
    /// The caller supplies a payload-typed `expr` and an `inner` whose lowered
    /// operand carries that payload. A typed temp exposes this type to validation
    /// of the enclosing return; the helper does not inspect or unwrap a promise
    /// type itself. The canonical vacuum result instead returns constant `Unit`,
    /// after lowering the operand. Statement lowering owns the return edge.
    ///
    /// # Errors
    ///
    /// Returns `None` for child failure or a diagnosed missing result type.
    pub(super) fn lower_return_await_expr(
        &mut self,
        inner: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let value = self.lower_await_operand(inner)?;
        let ty = self.expr_ty(expr)?;
        if self.is_vacuum(ty) {
            return Some(MirOperand::Constant(MirConstant::Unit));
        }
        // Keep the payload type on addressable storage: the inner HIR type may
        // still describe a promise, and this helper must not re-run its call.
        Some(self.assign_temp(MirValueKind::Operand(value), ty, expr.span))
    }
}
