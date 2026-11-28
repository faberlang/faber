//! Qualification refusal for lockstep reductions that no lowering implements.
//!
//! Authored `et` clauses can join sources onto a reduction head, and the analyzed HIR keeps
//! them as `lockstep` entries. No target below the authored forms lowers them yet: Faber
//! re-emission and the FHIR artifact return before this check, while every compiling or
//! lowering target is refused by name. The visitor reads the module without mutation,
//! loading, or I/O and reports the first offending reduction in walk order.

use crate::hir::visit::{HirVisitor, walk_expr};
use crate::hir::{HirExpression, HirExpressionKind, HirModule};
use crate::semantic::{SemanticError, SemanticErrorKind};

/// Visitor that reports the first reduction carrying lockstep sources.
struct LockstepScan {
    found: Option<SemanticError>,
}

impl HirVisitor for LockstepScan {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.found.is_some() {
            return;
        }
        if let HirExpressionKind::Reduction { lockstep, .. } = &expr.kind
            && !lockstep.is_empty()
        {
            self.found = Some(
                SemanticError::structured(SemanticErrorKind::LoweringError, expr.span)
                    .with_arg("issue", "reducta_lockstep_unsupported"),
            );
            return;
        }
        walk_expr(self, expr);
    }
}

/// The first lockstep reduction in the module, as a named refusal; `None` when none remains.
///
/// The module must be coherently analyzed; this check reads `lockstep` fields only and never
/// resolves definitions or interned names. Walk order picks the reported site, not severity.
#[must_use]
pub fn find(hir: &HirModule) -> Option<SemanticError> {
    let mut scan = LockstepScan { found: None };
    scan.visit_program(hir);
    scan.found
}

#[cfg(test)]
#[path = "qualify_lockstep_test.rs"]
mod tests;
