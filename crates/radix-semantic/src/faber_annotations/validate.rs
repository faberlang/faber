//! Validation and HIR deprecation/policy table construction for `@ faber` directives.

use std::str::FromStr;

use radix_diagnostics::{DiagnosticGroups, DiagnosticId, Edition, lookup_by_code};
use radix_hir::{
    HirAnnotation, HirAnnotationValue, HirDeprecation, HirDeprecationTable, HirDiagnosticDirective,
    HirDiagnosticLevel, HirItemKind, HirModule,
};
use radix_lexer::{Interner, Span, TokenKind};
use radix_syntax::{
    Annotation, AnnotationFamily, AnnotationKind, DiagnosticDirectiveLevel, Program, StmtKind,
    deprecation_view_strict, diagnostic_directive_view_strict, faber_kernel_view_strict,
};

use super::{FaberAnnotationFacts, ScopedPolicyDirective};
use crate::{SemanticError, SemanticErrorKind};

pub(super) fn validate_annotations(
    annotations: &[Annotation],
    scope_span: Span,
    is_kernel_target: bool,
    interner: &Interner,
    facts: &mut FaberAnnotationFacts,
    errors: &mut Vec<SemanticError>,
) {
    let mut is_deprecated = false;
    let mut seen_faber_kernel = false;

    for annotation in annotations {
        match &annotation.kind {
            AnnotationKind::FaberDeprecated(dep) => {
                is_deprecated = true;
                match deprecation_view_strict(annotation) {
                    radix_syntax::AnnotationView::Malformed(invalid) => {
                        let reason = dep
                            .malformed
                            .as_ref()
                            .map(|(msg, _)| msg.clone())
                            .unwrap_or_else(|| invalid.issue.to_owned());
                        errors.push(
                            SemanticError::from_id(
                                DiagnosticId::FaberDirectiveInvalid,
                                SemanticErrorKind::AnnotationInvalid,
                                invalid.span,
                            )
                            .with_arg("reason", reason),
                        );
                    }
                    radix_syntax::AnnotationView::Valid(view) => {
                        if let Some(retired_sym) = view.retired {
                            let retired_text = interner.resolve(retired_sym);
                            if Edition::from_str(retired_text).is_err() {
                                errors.push(
                                    SemanticError::from_id(
                                        DiagnosticId::FaberDirectiveInvalid,
                                        SemanticErrorKind::AnnotationInvalid,
                                        view.retired_span.unwrap_or(view.span),
                                    )
                                    .with_arg(
                                        "reason",
                                        format!("unknown edition '{retired_text}' in 'retired'"),
                                    ),
                                );
                            }
                        }
                    }
                    radix_syntax::AnnotationView::Absent => {}
                }
            }
            AnnotationKind::FaberDiagnostic(_) => {
                match diagnostic_directive_view_strict(annotation) {
                    radix_syntax::AnnotationView::Malformed(invalid) => {
                        errors.push(
                            SemanticError::from_id(
                                DiagnosticId::FaberDirectiveInvalid,
                                SemanticErrorKind::AnnotationInvalid,
                                invalid.span,
                            )
                            .with_arg("reason", "expected at least one diagnostic target"),
                        );
                    }
                    radix_syntax::AnnotationView::Valid(view) => {
                        let mut valid_targets = Vec::new();
                        for target in view.targets {
                            if is_valid_policy_target(&target.name) {
                                valid_targets.push(target.name.clone());
                            } else {
                                errors.push(
                                    SemanticError::from_id(
                                        DiagnosticId::FaberPolicyTargetInvalid,
                                        SemanticErrorKind::AnnotationInvalid,
                                        target.span,
                                    )
                                    .with_arg("target", target.name.clone())
                                    .with_arg("level", view.level.as_str()),
                                );
                            }
                        }
                        if !valid_targets.is_empty() {
                            facts.scoped_policies.push(ScopedPolicyDirective {
                                scope_span,
                                level: view.level,
                                targets: valid_targets,
                            });
                        }
                    }
                    radix_syntax::AnnotationView::Absent => {}
                }
            }
            AnnotationKind::FaberKernel(kernel) => {
                if !is_kernel_target {
                    errors.push(
                        SemanticError::from_id(
                            DiagnosticId::FaberDirectiveInvalid,
                            SemanticErrorKind::AnnotationInvalid,
                            annotation.span,
                        )
                        .with_arg(
                            "reason",
                            "'@ faber kernel' is only valid on kernel declarations",
                        ),
                    );
                } else if seen_faber_kernel {
                    errors.push(
                        SemanticError::from_id(
                            DiagnosticId::FaberDirectiveInvalid,
                            SemanticErrorKind::AnnotationInvalid,
                            annotation.span,
                        )
                        .with_arg("reason", "duplicate '@ faber kernel' directive"),
                    );
                }
                seen_faber_kernel = true;
                match faber_kernel_view_strict(annotation) {
                    radix_syntax::AnnotationView::Malformed(invalid) => {
                        let reason = kernel
                            .malformed
                            .as_ref()
                            .map(|(msg, _)| msg.clone())
                            .unwrap_or_else(|| invalid.issue.to_owned());
                        errors.push(
                            SemanticError::from_id(
                                DiagnosticId::FaberDirectiveInvalid,
                                SemanticErrorKind::AnnotationInvalid,
                                invalid.span,
                            )
                            .with_arg("reason", reason),
                        );
                    }
                    radix_syntax::AnnotationView::Valid(view) => {
                        let suffix = interner.resolve(view.suffix);
                        if suffix.is_empty() {
                            errors.push(
                                SemanticError::from_id(
                                    DiagnosticId::FaberDirectiveInvalid,
                                    SemanticErrorKind::AnnotationInvalid,
                                    view.suffix_span,
                                )
                                .with_arg("reason", "'@ faber kernel' suffix must not be empty"),
                            );
                        } else if !is_valid_kernel_suffix(suffix) {
                            errors.push(
                                SemanticError::from_id(
                                    DiagnosticId::FaberDirectiveInvalid,
                                    SemanticErrorKind::AnnotationInvalid,
                                    view.suffix_span,
                                )
                                .with_arg(
                                    "reason",
                                    format!(
                                        "'@ faber kernel' suffix '{suffix}' must contain only ASCII letters, digits, and '_'"
                                    ),
                                ),
                            );
                        }
                    }
                    radix_syntax::AnnotationView::Absent => {}
                }
            }
            AnnotationKind::Statement(stmt) if stmt.family == Some(AnnotationFamily::Faber) => {
                let first_word = stmt.args.first().and_then(|tok| match tok.kind {
                    TokenKind::Ident(sym) => Some(interner.resolve(sym)),
                    _ => None,
                });
                if !matches!(first_word, Some("lane" | "backward" | "contract")) {
                    let detail = match first_word {
                        Some(word) => format!("unknown directive '{word}'"),
                        None => "missing directive name".to_owned(),
                    };
                    errors.push(
                        SemanticError::from_id(
                            DiagnosticId::FaberDirectiveInvalid,
                            SemanticErrorKind::AnnotationInvalid,
                            annotation.span,
                        )
                        .with_arg("reason", detail),
                    );
                }
            }
            _ => {}
        }
    }

    if is_deprecated {
        facts.deprecated_body_spans.push(scope_span);
    }
}

/// Return whether `suffix` is a non-empty ASCII identifier fragment (`[A-Za-z0-9_]+`)
/// safe to append verbatim to emitted device kernel entry symbols.
fn is_valid_kernel_suffix(suffix: &str) -> bool {
    !suffix.is_empty()
        && suffix
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

/// Return whether `target` names a valid diagnostic group, `"warnings"`, or flat `[EWI]nnnn` code
/// recognized by `DiagnosticPolicy`.
#[must_use]
pub fn is_valid_policy_target(target: &str) -> bool {
    target == "warnings"
        || DiagnosticGroups::parse_group(target).is_some()
        || lookup_by_code(target).is_some()
}

/// Extract lowered [`HirDeprecation`] from AST annotations, if any `@ faber deprecated` is present.
#[must_use]
pub fn extract_hir_deprecation(annotations: &[Annotation]) -> Option<HirDeprecation> {
    annotations.iter().find_map(|annotation| {
        if let radix_syntax::AnnotationView::Valid(view) = deprecation_view_strict(annotation) {
            Some(HirDeprecation {
                since: view.since,
                note: view.note,
                replace: view.replace,
                retired: view.retired,
            })
        } else {
            None
        }
    })
}

/// Extract module-scoped `@ faber allow/warn/deny(...)` directives from AST annotations.
fn extract_hir_diagnostic_directives(
    annotations: &[Annotation],
    interner: &mut Interner,
) -> Vec<HirDiagnosticDirective> {
    let mut directives = Vec::new();
    for annotation in annotations {
        if let radix_syntax::AnnotationView::Valid(view) =
            diagnostic_directive_view_strict(annotation)
        {
            let level = match view.level {
                DiagnosticDirectiveLevel::Allow => HirDiagnosticLevel::Allow,
                DiagnosticDirectiveLevel::Warn => HirDiagnosticLevel::Warn,
                DiagnosticDirectiveLevel::Deny => HirDiagnosticLevel::Deny,
            };
            let targets = view
                .targets
                .iter()
                .map(|target| interner.intern(&target.name))
                .collect();
            directives.push(HirDiagnosticDirective { level, targets });
        }
    }
    directives
}

/// Extract [`HirDeprecation`] from lowered [`HirAnnotation`]s, if any `@ faber deprecated` is present.
#[must_use]
pub fn extract_hir_deprecation_from_hir(
    annotations: &[HirAnnotation],
    interner: &Interner,
) -> Option<HirDeprecation> {
    annotations.iter().find_map(|ann| {
        if AnnotationFamily::from_symbol(ann.family, interner) != Some(AnnotationFamily::Faber) {
            return None;
        }
        let is_dep = ann.raw_args.first().is_some_and(|tok| {
            matches!(
                tok.kind,
                TokenKind::Ident(sym)
                    if radix_lexer::KeywordId::from_canonical_key(interner.resolve(sym))
                        == Some(radix_lexer::KeywordId::Obsoletum)
            )
        });
        if !is_dep {
            return None;
        }
        let mut dep = HirDeprecation::default();
        for field in &ann.fields {
            let HirAnnotationValue::String(sym) = field.value else {
                continue;
            };
            match radix_syntax::AnnotationFieldKey::from_symbol(field.name, interner) {
                Some(radix_syntax::AnnotationFieldKey::Since) => dep.since = Some(sym),
                Some(
                    radix_syntax::AnnotationFieldKey::Note
                    | radix_syntax::AnnotationFieldKey::Reason,
                ) => dep.note = Some(sym),
                Some(radix_syntax::AnnotationFieldKey::Replace) => dep.replace = Some(sym),
                Some(radix_syntax::AnnotationFieldKey::Retired) => dep.retired = Some(sym),
                _ => {}
            }
        }
        Some(dep)
    })
}

/// Build the per-module [`HirDeprecationTable`] from parsed AST annotations and lowered HIR.
#[must_use]
pub fn build_hir_deprecation_table(
    program: &Program,
    hir: &HirModule,
    interner: &mut Interner,
) -> HirDeprecationTable {
    let mut table = HirDeprecationTable {
        module: program
            .region
            .as_ref()
            .and_then(|region| extract_hir_deprecation(&region.annotations)),
        module_policies: program
            .region
            .as_ref()
            .map(|region| extract_hir_diagnostic_directives(&region.annotations, interner))
            .unwrap_or_default(),
        ..HirDeprecationTable::default()
    };

    for item in &hir.items {
        if let Some(dep) = extract_hir_deprecation_from_hir(&item.annotations, interner) {
            table.insert_def(item.def_id, dep);
        }
        if let HirItemKind::Struct(strukt) = &item.kind {
            for field in &strukt.fields {
                if let Some(dep) = extract_hir_deprecation_from_hir(&field.annotations, interner) {
                    table.insert_member(item.def_id, field.name, dep);
                }
            }
            for method in &strukt.methods {
                if let Some(dep) = extract_hir_deprecation_from_hir(&method.annotations, interner) {
                    table.insert_def(method.def_id, dep.clone());
                    table.insert_member(item.def_id, method.func.name, dep);
                }
            }
        }
    }

    // Enum members, union variants, and interface methods carry their annotations on AST nodes
    // (HIR does not retain full annotation vectors on those member nodes).
    for stmt in &program.statements {
        match &stmt.kind {
            StmtKind::Enum(decl) => {
                if let Some(item) = hir.items.iter().find(
                    |item| matches!(&item.kind, HirItemKind::Enum(e) if e.name == decl.name.name),
                ) && let HirItemKind::Enum(e) = &item.kind
                {
                    for member in &decl.members {
                        if let Some(dep) = extract_hir_deprecation(&member.annotations)
                            && let Some(variant) =
                                e.variants.iter().find(|v| v.name == member.name.name)
                        {
                            table.insert_def(variant.def_id, dep.clone());
                            table.insert_member(item.def_id, variant.name, dep);
                        }
                    }
                }
            }
            StmtKind::Union(decl) => {
                if let Some(item) = hir.items.iter().find(
                    |item| matches!(&item.kind, HirItemKind::Enum(e) if e.name == decl.name.name),
                ) && let HirItemKind::Enum(e) = &item.kind
                {
                    for shared in &decl.shared_fields {
                        if let Some(dep) = extract_hir_deprecation(&shared.annotations) {
                            table.insert_member(item.def_id, shared.field.name.name, dep);
                        }
                    }
                    for ast_variant in &decl.variants {
                        if let Some(dep) = extract_hir_deprecation(&ast_variant.annotations)
                            && let Some(variant) =
                                e.variants.iter().find(|v| v.name == ast_variant.name.name)
                        {
                            table.insert_def(variant.def_id, dep.clone());
                            table.insert_member(item.def_id, variant.name, dep);
                        }
                    }
                }
            }
            StmtKind::Interface(decl) => {
                if let Some(item) = hir.items.iter().find(|item| {
                    matches!(&item.kind, HirItemKind::Interface(i) if i.name == decl.name.name)
                }) && let HirItemKind::Interface(iface) = &item.kind
                {
                    for ast_method in &decl.methods {
                        if let Some(dep) = extract_hir_deprecation(&ast_method.annotations)
                            && let Some(method) =
                                iface.methods.iter().find(|m| m.name == ast_method.name.name)
                        {
                            table.insert_def(method.def_id, dep.clone());
                            table.insert_member(item.def_id, method.name, dep);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    table
}
