//! HIR operator-shape rejection for selected elementwise list operations.
//!
//! This visitor reads expression and operand types from the matching analyzed
//! arena. It detects unary negation/not, selected binary arithmetic/boolean and
//! comparison forms, and ordinary arithmetic whose result element differs from
//! the first list operand's element type. It handles unbounded, bounded, and ranged
//! arrays behind aliases/access markers. It does not lower or evaluate operators.
//!
//! The Faber and Python target identities bypass this gate. Other targets are
//! checked without consulting availability or whether they are HIR/MIR consumers;
//! callers must choose the appropriate route. Missing types can prevent a match
//! and must be diagnosed upstream. Success proves only absence of a gated shape,
//! not full list-operation support. The first match returns a structured error
//! with operator and target labels, without I/O or direct diagnostic emission.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind, HirModule, HirUnOp};
use radix_target::Target;
use radix_types::{Type, TypeId, TypeTable};

const ISSUE: &str = "lista_lift_unsupported_on_target";

/// Refuse a selected elementwise list shape unless the target bypasses the gate.
///
/// Requires coherent analyzed HIR and types. Empty or unmatched HIR succeeds;
/// Faber and Python return success without visiting expressions. The visitor
/// preserves encounter order when selecting the first offending operator.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `lista_lift_unsupported_on_target` and
/// `op`/`target` facts for the first recognized shape. It carries no source span.
pub fn reject_lista_lift(
    hir: &HirModule,
    types: &TypeTable,
    target: Target,
) -> Result<(), CodegenError> {
    struct Gate<'a> {
        types: &'a TypeTable,
        found: Option<&'static str>,
    }
    impl HirVisitor for Gate<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found.is_some() {
                return;
            }
            self.found = lista_form(self.types, expr);
            if self.found.is_none() {
                walk_expr(self, expr);
            }
        }
    }
    if matches!(target, Target::HirFaber) {
        return Ok(());
    }
    // Python and TypeScript carry their own admission exemptions; do not
    // infer support for other target identities from this shape check.
    if matches!(target, Target::HirPython | Target::HirTypeScript) {
        return Ok(());
    }
    let mut gate = Gate { types, found: None };
    walk_program(&mut gate, hir);
    match gate.found {
        None => Ok(()),
        Some(label) => Err(CodegenError {
            message: format!(
                "list elementwise {label} is not supported on the {target:?} target: \
                 the form has only the MIR runner as its executor"
            ),
            args: vec![
                DiagnosticArg::new("issue", ISSUE),
                DiagnosticArg::new("op", label),
                DiagnosticArg::new("target", format!("{target:?}")),
            ],
        }),
    }
}

/// The element type of a list type, aliases and access markers peeled.
fn lista_element(types: &TypeTable, ty: Option<TypeId>) -> Option<TypeId> {
    let mut ty = types.peel_access_marker(ty?).1;
    while let Type::Alias(_, inner) = types.get(ty) {
        ty = *inner;
    }
    match types.get(ty) {
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. } => Some(*element),
        _ => None,
    }
}

/// Diagnostic operator label for a gated list form, or `None` when unmatched.
///
/// Comparisons require a list result to distinguish elementwise results from
/// whole-value equality. Ordinary arithmetic compares result and operand element
/// types; it does not independently recompute the numeric join.
fn lista_form(types: &TypeTable, expr: &HirExpression) -> Option<&'static str> {
    match &expr.kind {
        HirExpressionKind::Unary(HirUnOp::Neg, operand) => {
            lista_element(types, operand.ty).map(|_| "-")
        }
        HirExpressionKind::Unary(HirUnOp::Not, operand) => {
            lista_element(types, operand.ty).map(|_| "not")
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            let (left, right) = (lista_element(types, lhs.ty), lista_element(types, rhs.ty));
            if left.is_none() && right.is_none() {
                return None;
            }
            let spelling = match op {
                HirBinOp::Mod => "%",
                HirBinOp::TrueDiv => "÷",
                HirBinOp::Hadamard => "⊙",
                HirBinOp::HadamardDiv => "⊘",
                // `and` / `or` over a `lista<bivalens>` lift per element; the
                // scalar form never has a list operand.
                HirBinOp::And => "and",
                HirBinOp::Or => "or",
                // A numeric list compared per element types as a list of
                // `bivalens`; a whole-value `≅` over other lists stays one
                // `bivalens` and keeps its emitters.
                HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq => {
                    lista_element(types, expr.ty)?;
                    match op {
                        HirBinOp::Lt => "≺",
                        HirBinOp::Gt => "≻",
                        HirBinOp::LtEq => "≤",
                        HirBinOp::GtEq => "≥",
                        HirBinOp::ApproxEq => "≅",
                        _ => "≇",
                    }
                }
                HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div => {
                    // A result with a different element type needs more than the
                    // same-element carrier operations this gate leaves admitted.
                    let result = lista_element(types, expr.ty)?;
                    let operand = left.or(right)?;
                    return (!types.equals(result, operand)).then_some(match op {
                        HirBinOp::Add => "+",
                        HirBinOp::Sub => "-",
                        HirBinOp::Mul => "*",
                        _ => "/",
                    });
                }
                _ => return None,
            };
            Some(spelling)
        }
        _ => None,
    }
}
