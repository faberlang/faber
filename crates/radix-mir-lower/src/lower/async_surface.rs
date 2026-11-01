//! Lower yield and await expressions using MIR's existing payload carriers.
//!
//! `expr.rs` dispatches analyzed HIR `Yield`, `Tacebit`, and `Reddet` here.
//! Operand evaluation and call/error edges belong to the shared expression and
//! runtime lowering paths, not to a scheduler or suspension-state machine here.
//! Promise-producing calls already carry their success payload; discarding or
//! retyping that operand therefore needs no separate wait instruction.
//!
//! Requires coherent expression types and builder context from semantic analysis.
//! Helpers append statements/temps and propagate child failures as `None`;
//! missing required result types record `MirError`. A returned operand is not
//! validated MIR, and failed lowering does not undo earlier builder mutations.
//! This code neither executes async work nor performs file/process I/O. Runtime
//! `Cede` typing is checked in `radix-mir/src/validate/intrinsic.rs`; execution
//! belongs to the MIR consumer, such as `radix-mir-runner`.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for lowering
use super::*;

impl FunctionBuilder<'_> {
    /// Emit `Cede` after evaluating `inner`, using `expr`'s analyzed result type.
    ///
    /// The enclosing function's generator posture determines whether MIR
    /// validation treats the argument as a yielded value or a promise payload.
    /// This helper does not inspect that posture or validate the argument type.
    ///
    /// # Errors
    ///
    /// Returns `None` if `inner` fails to lower or `expr` has no type. Child
    /// diagnostics are retained; a missing result type is diagnosed here.
    pub(super) fn lower_cede_expr(&mut self, inner: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        let value = self.lower_expr_value(inner)?;
        let ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(MirIntrinsic::Cede, vec![value], ty, expr.span))
    }

    /// Evaluate `tacebit`'s operand for effects and return the vacuum carrier.
    ///
    /// Awaited calls already produce their payload through shared call lowering;
    /// this helper only discards it. `expr`'s type is deliberately not read, and
    /// no return terminator or separate await operation is emitted.
    ///
    /// # Errors
    ///
    /// Returns `None` if operand lowering fails; otherwise returns constant
    /// `Unit`, even when the discarded payload had a non-vacuum type.
    pub(super) fn lower_tacebit_expr(&mut self, inner: &HirExpression, _expr: &HirExpression) -> Option<MirOperand> {
        self.lower_expr_value(inner)?;
        Some(MirOperand::Constant(MirConstant::Unit))
    }

    /// Materialize `reddet`'s resolved payload at the analyzed expression type.
    ///
    /// A promise-typed operand already holds its success payload. A typed temp
    /// exposes the payload type to validation of the enclosing return. Vacuum
    /// results instead return constant `Unit`, after evaluating the operand.
    /// This helper supplies an operand; statement lowering owns the return edge.
    ///
    /// # Errors
    ///
    /// Returns `None` for child failure or a diagnosed missing result type.
    pub(super) fn lower_reddet_expr(&mut self, inner: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        let value = self.lower_expr_value(inner)?;
        let ty = self.expr_ty(expr)?;
        if self.is_vacuum(ty) {
            return Some(MirOperand::Constant(MirConstant::Unit));
        }
        Some(self.assign_temp(MirValueKind::Operand(value), ty, expr.span))
    }
}
