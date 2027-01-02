//! Named refusals for ledger operations outside the implemented HIR subset.
//!
//! `check` reads HIR and its matching type arena after typechecking, including
//! the recovery path. It identifies selected operations on `Type::Ledger`
//! through aliases and access wrappers, returning `TypeMismatch` diagnostics
//! with issue `ledger_operation_not_implemented`. It neither validates all
//! ledger uses nor implements their typing: accepted indexing, methods,
//! membership, equality, iteration, and formatting belong to typecheck.
//!
//! The coordinator passes these refusals to `replace_cascades`, which replaces
//! contained hard diagnostics while preserving warnings. A rejected expression
//! or local initializer prunes its subtree so nested refusals do not multiply.
//! Missing type facts are nonmatches, not evidence of an implemented operation;
//! existing typecheck diagnostics remain necessary. HIR and types are unchanged,
//! there is no output side table, and neither operation performs I/O.

use crate::{SemanticError, SemanticErrorKind, Type, TypeId, TypeTable};
use radix_hir::visit::{HirVisitor, walk_expr, walk_local, walk_program};
use radix_hir::{
    HirBinOp, HirConversionTarget, HirExpression, HirExpressionKind, HirLiteral, HirLocal,
    HirModule,
};

/// Shared issue identity for every operation refused by this gate.
/// Find unsupported ledger operations in typed or partially typed `hir`.
///
/// Supply the same `TypeTable` used to typecheck this tree, with valid IDs and
/// acyclic alias/reference chains. Checks non-membership/non-equality binary
/// operations, selected unary/wrapper forms, conversions, sort, and unsupported
/// in-place constructors at ledger cells. Brace JSON literals and `Vacua` are
/// not refused as ledger initializers. Named values, calls, and field reads are
/// not classified as constructors here.
///
/// Results follow structural visitation order, with at most one refusal per
/// rejected subtree. An empty vector means no recognized operation was refused,
/// not that typechecking succeeded. No input is mutated. Use `replace_cascades`
/// to integrate findings with earlier diagnostics.
///
/// # Panics
///
/// Panics if an inspected type ID is outside `types`.
#[must_use]
pub fn check(hir: &HirModule, types: &TypeTable) -> Vec<SemanticError> {
    let mut gate = Gate {
        types,
        errors: Vec::new(),
    };
    walk_program(&mut gate, hir);
    gate.errors
}

/// Replace hard diagnostics contained by refused spans, then append `refusals`.
///
/// Aggregate-source refusals take precedence over containing ledger refusals.
/// Both vectors must describe the same source coordinate space; callers normally
/// obtain `refusals` from `check`. Containment includes equal boundaries and does
/// otherwise does not inspect diagnostic kind, issue, or causal relationship. Warnings and hard
/// errors only partially overlapping a refusal survive. Retained diagnostics and
/// appended refusals each keep their original relative order; the combined list
/// is not sorted or deduplicated. Empty refusals leave `diagnostics` unchanged.
pub fn replace_cascades(diagnostics: &mut Vec<SemanticError>, mut refusals: Vec<SemanticError>) {
    // The typechecker's aggregate source refusal owns an invalid ascription,
    // even when the ledger gate would otherwise claim its enclosing initializer.
    refusals.retain(|refusal| {
        !diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::VerteSourceNotConstructor)
                && diagnostic.span.start >= refusal.span.start
                && diagnostic.span.end <= refusal.span.end
        })
    });
    if refusals.is_empty() {
        return;
    }
    diagnostics.retain(|diagnostic| {
        !diagnostic.is_error()
            || !refusals.iter().any(|refusal| {
                diagnostic.span.start >= refusal.span.start
                    && diagnostic.span.end <= refusal.span.end
            })
    });
    diagnostics.extend(refusals);
}

/// Read-only type access plus refusals accumulated by the pruning visitor.
struct Gate<'a> {
    types: &'a TypeTable,
    errors: Vec<SemanticError>,
}

impl Gate<'_> {
    /// Missing types and wrappers other than aliases/references are nonmatches.
    fn is_ledger(&self, ty: Option<TypeId>) -> bool {
        let mut current = ty;
        while let Some(id) = current {
            match self.types.get(id) {
                Type::Ledger(_, _) => return true,
                Type::Alias(_, inner) | Type::Ref(_, inner) => current = Some(*inner),
                _ => return false,
            }
        }
        false
    }

    /// A value built in place (literal, empty, ascription, conversion) rather
    /// than read from a name, a call or a field.
    fn constructs(expr: &HirExpression) -> bool {
        matches!(
            expr.kind,
            HirExpressionKind::Array(_)
                | HirExpressionKind::Struct(..)
                | HirExpressionKind::Tuple(..)
                | HirExpressionKind::Empty
                | HirExpressionKind::Literal(_)
                | HirExpressionKind::Ascribe { .. }
                | HirExpressionKind::Conversion { .. }
        )
    }

    /// The two constructor shapes not refused at a ledger cell: a brace JSON
    /// literal and the empty-collection marker. Typing still checks their contents.
    fn literal_or_empty(expr: &HirExpression) -> bool {
        matches!(
            expr.kind,
            HirExpressionKind::Empty | HirExpressionKind::Literal(HirLiteral::JsonValue(_))
        )
    }

    /// Test the operand's own type; a ledger nested in an aggregate does not match.
    fn operand(&self, expr: &HirExpression) -> bool {
        self.is_ledger(expr.ty)
    }

    /// Select refusals without claiming that every other HIR form is supported.
    fn operates_on_ledger(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            // Typecheck owns the implemented ledger operations. Membership and
            // equality are excluded so this gate does not overwrite their own
            // operand-compatibility diagnostics with an implementation refusal.
            HirExpressionKind::Binary(op, left, right)
                if !matches!(
                    op,
                    HirBinOp::InRange
                        | HirBinOp::NotInRange
                        | HirBinOp::Between
                        | HirBinOp::NotBetween
                        | HirBinOp::Contains
                        | HirBinOp::NotContains
                        | HirBinOp::Eq
                        | HirBinOp::NotEq
                ) =>
            {
                self.operand(left) || self.operand(right)
            }
            HirExpressionKind::OptionalChain(object, _)
            | HirExpressionKind::NonNull(object, _)
            | HirExpressionKind::Unary(_, object) => self.operand(object),
            HirExpressionKind::Conversion { source, target, .. } => {
                self.operand(source)
                    || matches!(target, HirConversionTarget::Type(ty) if self.is_ledger(Some(*ty)))
            }
            HirExpressionKind::Ascribe { source, target, .. } => {
                self.operand(source) || self.is_ledger(Some(*target))
            }
            HirExpressionKind::Sort { source, .. } => self.operand(source),
            HirExpressionKind::Assign(target, value) => {
                self.operand(target) && Self::constructs(value) && !Self::literal_or_empty(value)
            }
            HirExpressionKind::Array(_)
            | HirExpressionKind::Struct(..)
            | HirExpressionKind::Tuple(..) => self.is_ledger(expr.ty),
            _ => false,
        }
    }
}

impl HirVisitor for Gate<'_> {
    fn visit_local(&mut self, local: &HirLocal) {
        if let Some(init) = &local.init
            && self.is_ledger(local.ty)
            && Self::constructs(init)
            && !Self::literal_or_empty(init)
        {
            self.errors.push(SemanticError::from_id(
                radix_diagnostics::DiagnosticId::LedgerOperationNotImplemented,
                SemanticErrorKind::TypeMismatch,
                init.span,
            ));
            // This initializer already has a named refusal; descending would
            // add less useful nested findings inside the same rejected value.
            return;
        }
        walk_local(self, local);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.operates_on_ledger(expr) {
            self.errors.push(SemanticError::from_id(
                radix_diagnostics::DiagnosticId::LedgerOperationNotImplemented,
                SemanticErrorKind::TypeMismatch,
                expr.span,
            ));
            return;
        }
        walk_expr(self, expr);
    }
}
