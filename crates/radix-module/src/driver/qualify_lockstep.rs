//! Qualification refusal for lockstep reductions that no lowering implements.
//!
//! Authored `et` clauses can join sources onto a reduction head, and the analyzed HIR keeps
//! them as `lockstep` entries. Supported tensor heads are desugared before this scan;
//! remaining heads are refused by name, except the plain range shape the Haskell emitter
//! lowers. Faber re-emission and the FHIR artifact return before this check. The visitor
//! reads the module without mutation, loading, or I/O and reports the first offending
//! reduction in walk order.

use crate::codegen::Target;
use crate::hir::visit::{HirVisitor, walk_expr};
use crate::hir::{HirExpression, HirExpressionKind, HirModule};
use crate::semantic::{SemanticError, SemanticErrorKind};

/// Visitor that reports the first reduction carrying lockstep sources no lowering accepts.
struct LockstepScan {
    target: Target,
    found: Option<SemanticError>,
}

impl HirVisitor for LockstepScan {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.found.is_some() {
            return;
        }
        if let HirExpressionKind::Reduction {
            source,
            lockstep,
            coordinates,
            walk_coordinates,
            group,
            filum,
            binding,
            body,
            ..
        } = &expr.kind
            && !lockstep.is_empty()
        {
            // The Haskell emitter lowers only the plain shape: every source is a
            // range and the head binds a written body item. An accepted head keeps
            // being walked, so a nested unsupported lockstep still refuses.
            let supported = self.target == Target::HirHaskell
                && binding.is_some()
                && body.is_some()
                && coordinates.is_empty()
                && walk_coordinates.is_empty()
                && group.is_none()
                && !*filum
                && matches!(source.kind, HirExpressionKind::Intervallum { .. })
                && lockstep
                    .iter()
                    .all(|joined| matches!(joined.source.kind, HirExpressionKind::Intervallum { .. }));
            if !supported {
                self.found = Some(
                    SemanticError::structured(SemanticErrorKind::LoweringError, expr.span)
                        .with_arg("issue", "reducta_lockstep_unsupported"),
                );
                return;
            }
        }
        walk_expr(self, expr);
    }
}

/// The first lockstep reduction in the module that no lowering accepts, as a named refusal;
/// `None` when `target` lowers every lockstep head present.
///
/// The module must be coherently analyzed; this check reads `lockstep` fields only and never
/// resolves definitions or interned names. Walk order picks the reported site, not severity.
#[must_use]
pub fn find(hir: &HirModule, target: Target) -> Option<SemanticError> {
    let mut scan = LockstepScan { target, found: None };
    scan.visit_program(hir);
    scan.found
}
#[cfg(test)]
#[path = "qualify_lockstep_test.rs"]
mod tests;
