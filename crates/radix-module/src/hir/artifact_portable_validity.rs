//! Refuse incomplete executable expressions when reconstructing portable HIR.
//!
//! This is not a semantic or target-admission certificate. The wire codec permits
//! missing optional expression types, which do not establish an analyzed body.

use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{
    HirAnnotation, HirArrayElement, HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirModule,
    HirStatement, HirStatementKind,
};
use radix_hir_fhir::{HirArtifact, HirArtifactError, ProviderCarriageEntryWire};
use radix_types::{Type, TypeTable, TypeTableSnapshot};
use std::collections::BTreeMap;

struct ExecutableCheck<'a> {
    incomplete: bool,
    types: &'a TypeTable,
    module_defs: handroll::FxHashSet<radix_hir::DefId>,
}

impl ExecutableCheck<'_> {
    fn check_expression_type(&mut self, expr: &HirExpression) {
        // Assignment places and function-name paths can remain untyped.
        self.incomplete |= matches!(expr.kind, HirExpressionKind::Error)
            || (expr.ty.is_none() && !matches!(expr.kind, HirExpressionKind::Path(_)))
            || expr.ty.is_some_and(|id| {
                id.0 as usize >= self.types.types().len() || matches!(self.types.get(id), Type::Error)
            });
    }

    fn visit_index_component(&mut self, expr: &HirExpression) {
        // An untyped bracket range is selector syntax, not a range value. Its
        // start, end and optional step are still executable expressions.
        if expr.ty.is_none() && matches!(expr.kind, HirExpressionKind::Range { .. }) {
            walk_expr(self, expr);
        } else {
            self.visit_expr(expr);
        }
    }
}

impl HirVisitor for ExecutableCheck<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        self.check_expression_type(expr);
        if let HirExpressionKind::Index(base, subscript) = &expr.kind {
            self.visit_expr(base);
            if let HirExpressionKind::Array(components) = &subscript.kind {
                self.check_expression_type(subscript);
                for component in components {
                    match component {
                        HirArrayElement::Expr(component) => self.visit_index_component(component),
                        HirArrayElement::Spread(component) => self.visit_expr(component),
                        HirArrayElement::Infer(_) => {}
                    }
                }
            } else {
                self.visit_index_component(subscript);
            }
            return;
        }
        if let HirExpressionKind::MapFields { source, additional, space_map, authored_body, steps, .. } = &expr.kind {
            self.visit_expr(source);
            for (source, _, _) in additional {
                self.visit_expr(source);
            }
            if *space_map {
                self.visit_block(authored_body);
            }
            for step in steps {
                self.visit_block(&step.body);
            }
            return;
        }
        // Concrete field walks/maps execute the checked step clones. The
        // original body and guard spellings describe pre-specialization source.
        if let HirExpressionKind::ForFields { source, steps, .. } = &expr.kind {
            self.visit_expr(source);
            for step in steps {
                self.visit_block(&step.body);
            }
            return;
        }
        // A typed object constructor carries its operands in `entries`. The
        // empty, untyped tuple in `source` is a lowering placeholder, not an
        // executable expression. Keep checking every key and value.
        if let HirExpressionKind::Ascribe { source, entries: Some(entries), .. } = &expr.kind
            && source.ty.is_none()
            && matches!(&source.kind, HirExpressionKind::Tuple(elements, None) if elements.is_empty())
        {
            for field in entries {
                self.visit_object_field(field);
            }
        } else {
            walk_expr(self, expr);
        }
    }

    fn visit_function(&mut self, function: &HirFunction) {
        if !function.field_walk_template {
            radix_hir::visit::walk_function(self, function);
            return;
        }
        // The template's body is authored HIR. Only its concrete instances
        // have analyzed executable bodies. Defaults are still checked.
        for param in function.params.iter().chain(function.cli_args.iter()) {
            self.visit_param(param);
        }
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        // A direct return of a local value needs its inferred type. Top-level
        // declarations and import bindings may be untyped function names.
        if let HirStatementKind::Return(Some(expr)) | HirStatementKind::ReturnThread(Some(expr)) = &stmt.kind
            && let HirExpressionKind::Path(id) = &expr.kind
            && !self.module_defs.contains(id)
            && expr.ty.is_none()
        {
            self.incomplete = true;
        }
        walk_stmt(self, stmt);
    }

    // Annotation payloads preserve authored forms and are not executable expressions.
    fn visit_annotation(&mut self, _annotation: &HirAnnotation) {}
}

fn check_module(hir: &HirModule, types: &TypeTableSnapshot) -> Result<(), HirArtifactError> {
    let table = TypeTable::from_snapshot(types.clone())
        .map_err(|detail| HirArtifactError::MalformedSnapshot { kind: "types", detail })?;
    let mut module_defs = handroll::FxHashSet::default();
    for item in &hir.items {
        module_defs.insert(item.def_id);
        if let HirItemKind::Import(import) = &item.kind {
            module_defs.extend(import.items.iter().map(|item| item.def_id));
        }
    }
    let mut check = ExecutableCheck { incomplete: false, types: &table, module_defs };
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
