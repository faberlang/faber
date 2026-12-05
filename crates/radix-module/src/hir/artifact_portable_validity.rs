//! Refuse incomplete executable expressions when reconstructing portable HIR.
//!
//! This is not a semantic or target-admission certificate. The wire codec permits
//! missing optional expression types, which do not establish an analyzed body.

use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirAnnotation, HirExpression, HirExpressionKind, HirModule};
use radix_hir_fhir::{HirArtifact, HirArtifactError, ProviderCarriageEntryWire};
use radix_types::{Type, TypeTable, TypeTableSnapshot};
use std::collections::BTreeMap;

struct ExecutableCheck<'a> {
    incomplete: bool,
    types: &'a TypeTable,
}

impl HirVisitor for ExecutableCheck<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        // Assignment places can retain untyped path nodes even after successful analysis.
        // Other expression nodes must carry the type used by emission/lowering.
        self.incomplete |= matches!(expr.kind, HirExpressionKind::Error)
            || (expr.ty.is_none() && !matches!(expr.kind, HirExpressionKind::Path(_)))
            || expr.ty.is_some_and(|id| {
                id.0 as usize >= self.types.types().len() || matches!(self.types.get(id), Type::Error)
            });
        walk_expr(self, expr);
    }

    // Annotation payloads preserve authored forms and are not executable expressions.
    fn visit_annotation(&mut self, _annotation: &HirAnnotation) {}
}

fn check_module(hir: &HirModule, types: &TypeTableSnapshot) -> Result<(), HirArtifactError> {
    let table = TypeTable::from_snapshot(types.clone())
        .map_err(|detail| HirArtifactError::MalformedSnapshot { kind: "types", detail })?;
    let mut check = ExecutableCheck { incomplete: false, types: &table };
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
            check_module(&unit.hir, &unit.types)?;
            check_providers(&unit.nested)?;
        }
    }
    Ok(())
}

pub(super) fn check(artifact: &HirArtifact) -> Result<(), HirArtifactError> {
    check_module(&artifact.hir, &artifact.types)?;
    check_providers(&artifact.provider_units)
}

#[cfg(test)]
#[path = "artifact_portable_validity_test.rs"]
mod tests;
