//! Refuse incomplete executable expressions when reconstructing portable HIR.
//!
//! This is not a semantic or target-admission certificate. The wire codec permits
//! missing optional expression types, which do not establish an analyzed body.

use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirAnnotation, HirExpression, HirExpressionKind, HirModule};
use radix_hir_fhir::{HirArtifact, HirArtifactError, ProviderCarriageEntryWire};
use std::collections::BTreeMap;

struct ExecutableCheck {
    incomplete: bool,
}

impl HirVisitor for ExecutableCheck {
    fn visit_expr(&mut self, expr: &HirExpression) {
        // Assignment places can retain untyped path nodes even after successful analysis.
        // Other expression nodes must carry the type used by emission/lowering.
        self.incomplete |= expr.ty.is_none() && !matches!(expr.kind, HirExpressionKind::Path(_));
        walk_expr(self, expr);
    }

    // Annotation payloads preserve authored forms and are not executable expressions.
    fn visit_annotation(&mut self, _annotation: &HirAnnotation) {}
}

fn check_module(hir: &HirModule) -> Result<(), HirArtifactError> {
    let mut check = ExecutableCheck { incomplete: false };
    check.visit_program(hir);
    if check.incomplete {
        return Err(HirArtifactError::MalformedSnapshot {
            kind: "HIR",
            detail: "incomplete expression in analyzed unit".to_owned(),
        });
    }
    Ok(())
}

fn check_providers(providers: &BTreeMap<String, ProviderCarriageEntryWire>) -> Result<(), HirArtifactError> {
    for provider in providers.values() {
        if let ProviderCarriageEntryWire::Unit(unit) = provider {
            check_module(&unit.hir)?;
            check_providers(&unit.nested)?;
        }
    }
    Ok(())
}

pub(super) fn check(artifact: &HirArtifact) -> Result<(), HirArtifactError> {
    check_module(&artifact.hir)?;
    check_providers(&artifact.provider_units)
}
