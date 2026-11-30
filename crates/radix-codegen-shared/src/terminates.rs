//! Conservative HIR fallthrough classification for source emitters.
//!
//! Reads only a borrowed block and returns a boolean, without rewriting HIR, consulting semantic
//! side tables, or performing I/O. Emitters can use a positive result when omitting trailing glue;
//! a negative result means "not proven", not "execution must reach the end". CFG reachability and
//! general divergence analysis belong elsewhere, notably MIR control flow.
//!
//! Only the tail expression, or the last statement when no tail exists, supplies a proof. Return,
//! throw, panic, nested blocks and an unhandled conditional with two terminating arms qualify.
//! Loops, matches, handled expressions and other forms do not. Any nested `rumpe` in a block with
//! a breakable marker prevents a positive result, even if that break belongs to a nested scope.

use crate::breakable::block_contains_rumpe;
use radix_hir::{HirBlock, HirExpression, HirExpressionKind, HirStatementKind};

#[cfg(test)]
#[path = "terminates_test.rs"]
mod tests;

/// Whether the recognized final element proves that `block` cannot fall through.
///
/// Assumes well-formed HIR control flow. `true` is a structural proof, not a claim that execution
/// finishes: throwing or panicking also qualifies. Empty blocks and unrecognized final forms
/// return `false`; earlier terminating statements are not searched. No type facts are needed.
#[must_use]
pub fn block_always_terminates(block: &HirBlock) -> bool {
    // A break can resume after the wrapper even when the syntactic tail terminates. The shared
    // finder over-approximates nested breaks; keeping extra glue is safer than deleting live glue.
    if block.breakable.is_some() && block_contains_rumpe(block) {
        return false;
    }
    // A tail is the final element; examining the last statement as well would give a different
    // answer for malformed or unreachable-tail HIR, which this predicate does not normalize.
    if let Some(tail) = &block.expr {
        return expression_always_terminates(tail);
    }
    match block.statements.last() {
        Some(stmt) => match &stmt.kind {
            // `Redde` is the only statement kind that ends the function
            // outright: `rumpe` and `perge` exit into loop machinery that can
            // run again, a lane return does not end the function, and the
            // remaining kinds prove nothing on their own.
            HirStatementKind::Return(_) => true,
            HirStatementKind::Expr(expr) => expression_always_terminates(expr),
            _ => false,
        },
        None => false,
    }
}

/// Recognize only forms whose fallthrough behavior is known without evaluating conditions.
///
/// A conditional with a catch on its then arm is excluded because recovery may resume execution.
fn expression_always_terminates(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Throw(_) | HirExpressionKind::Panic(_) => true,
        HirExpressionKind::Block(block) => block_always_terminates(block),
        // A conditional needs both arms present and terminating: without an
        // `else` arm the untaken condition still produces a value and control
        // continues past the expression.
        HirExpressionKind::If {
            then_block,
            then_catch: None,
            else_block: Some(else_block),
            ..
        } => block_always_terminates(then_block) && block_always_terminates(else_block),
        _ => false,
    }
}
