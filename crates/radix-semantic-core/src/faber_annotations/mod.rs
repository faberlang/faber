//! Validation, scoped diagnostic policy extraction, and deprecation builders for `@ faber`.
//!
//! Covers:
//! - Strict validation of `@ faber deprecated` (`la`: `@ faber obsoletum`), including
//!   `retired` edition parsing via `Edition::from_str`.
//! - Strict validation of `@ faber allow/warn/deny(...)` (`la`: `permitte`/`mone`/`nega`)
//!   targets against `DiagnosticGroups` and the central diagnostic registry.
//! - Rejection of unrecognized `@ faber` statement directives.
//! - Collection of source-span scoped policy directives (`ScopedPolicyDirective`) and
//!   deprecated declaration body spans (for automatic suppression of soft API-deprecation
//!   advisories inside deprecated wrappers).
//! - Construction of `DeprecatedApiUse` (`I0009` / `WARN043`) and `RadixAnnotationDeprecated`
//!   (`I0010` / `WARN044`) diagnostics.

mod diagnostics;
mod validate;

pub use diagnostics::{deprecated_api_use_error, radix_annotation_deprecated_error};
pub use validate::{
    build_hir_deprecation_table, extract_hir_deprecation, extract_hir_deprecation_from_hir,
    is_valid_policy_target,
};

use radix_lexer::{Interner, Span};
use radix_syntax::{
    Annotation, AnnotationKind, ClassMemberKind, DiagnosticDirectiveLevel, Program, Stmt, StmtKind,
};

use crate::SemanticError;

/// One validated `@ faber allow/warn/deny(...)` directive anchored to its lexical scope span.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopedPolicyDirective {
    /// Lexical byte span covered by this directive (`0..u32::MAX` for module `regio`).
    pub scope_span: Span,
    /// Policy level (`Allow`, `Warn`, or `Deny`).
    pub level: DiagnosticDirectiveLevel,
    /// Validated diagnostic group or code target names in source order.
    pub targets: Vec<String>,
}

/// Collected `@ faber` policy scopes and deprecated declaration spans for one parsed module.
#[derive(Debug, Clone, Default)]
pub struct FaberAnnotationFacts {
    /// Scoped `@ faber allow/warn/deny(...)` directives in discovery order.
    pub scoped_policies: Vec<ScopedPolicyDirective>,
    /// Byte spans of declarations that are themselves marked `@ faber deprecated`.
    /// Soft API-deprecation advisories inside these spans are automatically suppressed;
    /// hard errors (`edition >= retired`) still fire.
    pub deprecated_body_spans: Vec<Span>,
}

/// Validate all `@ faber` directives in `program` and collect scoped policies + deprecated spans.
pub fn collect_and_validate(
    program: &Program,
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) -> FaberAnnotationFacts {
    let mut facts = FaberAnnotationFacts::default();
    let module_span = Span::new(0, u32::MAX);

    if let Some(region) = &program.region {
        validate::validate_annotations(
            &region.annotations,
            module_span,
            false,
            interner,
            &mut facts,
            errors,
        );
    }

    for stmt in &program.statements {
        visit_stmt(stmt, interner, &mut facts, errors);
    }

    facts
}

fn has_kernel_marker(annotations: &[Annotation]) -> bool {
    annotations
        .iter()
        .any(|annotation| matches!(annotation.kind, AnnotationKind::Kernel(_)))
}

fn visit_stmt(
    stmt: &Stmt,
    interner: &Interner,
    facts: &mut FaberAnnotationFacts,
    errors: &mut Vec<SemanticError>,
) {
    let is_kernel_target =
        matches!(stmt.kind, StmtKind::Func(_)) && has_kernel_marker(&stmt.annotations);
    validate::validate_annotations(
        &stmt.annotations,
        stmt.span,
        is_kernel_target,
        interner,
        facts,
        errors,
    );

    match &stmt.kind {
        StmtKind::Block(block) => {
            for inner in &block.statements {
                visit_stmt(inner, interner, facts, errors);
            }
        }
        StmtKind::Func(func) => {
            if let Some(body) = &func.body {
                for inner in &body.statements {
                    visit_stmt(inner, interner, facts, errors);
                }
            }
        }
        StmtKind::Class(class) => {
            for member in &class.members {
                let is_kernel_method = matches!(member.kind, ClassMemberKind::Method(_))
                    && has_kernel_marker(&member.annotations);
                validate::validate_annotations(
                    &member.annotations,
                    member.span,
                    is_kernel_method,
                    interner,
                    facts,
                    errors,
                );
                if let ClassMemberKind::Method(method) = &member.kind
                    && let Some(body) = &method.body
                {
                    for inner in &body.statements {
                        visit_stmt(inner, interner, facts, errors);
                    }
                }
            }
        }
        StmtKind::Interface(iface) => {
            for method in &iface.methods {
                validate::validate_annotations(
                    &method.annotations,
                    method.span,
                    false,
                    interner,
                    facts,
                    errors,
                );
            }
        }
        StmtKind::Enum(decl) => {
            for member in &decl.members {
                validate::validate_annotations(
                    &member.annotations,
                    member.span,
                    false,
                    interner,
                    facts,
                    errors,
                );
            }
        }
        StmtKind::Union(decl) => {
            for shared in &decl.shared_fields {
                validate::validate_annotations(
                    &shared.annotations,
                    shared.span,
                    false,
                    interner,
                    facts,
                    errors,
                );
            }
            for variant in &decl.variants {
                validate::validate_annotations(
                    &variant.annotations,
                    variant.span,
                    false,
                    interner,
                    facts,
                    errors,
                );
            }
        }
        StmtKind::If(si) => visit_if_stmt(si, interner, facts, errors),
        StmtKind::For(itera) => {
            visit_if_body(&itera.body, interner, facts, errors);
            if let Some(catch) = &itera.catch {
                for inner in &catch.body.statements {
                    visit_stmt(inner, interner, facts, errors);
                }
            }
        }
        StmtKind::Do(fac) => {
            for inner in &fac.body.statements {
                visit_stmt(inner, interner, facts, errors);
            }
            if let Some(catch) = &fac.catch {
                for inner in &catch.body.statements {
                    visit_stmt(inner, interner, facts, errors);
                }
            }
        }
        StmtKind::Switch(elige) => {
            for arm in &elige.cases {
                visit_if_body(&arm.body, interner, facts, errors);
            }
            if let Some(default) = &elige.default {
                visit_if_body(&default.body, interner, facts, errors);
            }
            if let Some(catch) = &elige.catch {
                for inner in &catch.body.statements {
                    visit_stmt(inner, interner, facts, errors);
                }
            }
        }
        StmtKind::Match(discerne) => {
            for arm in &discerne.arms {
                visit_if_body(&arm.body, interner, facts, errors);
            }
            if let Some(default) = &discerne.default {
                visit_if_body(&default.body, interner, facts, errors);
            }
        }
        StmtKind::Guard(custodi) => {
            for clause in &custodi.clauses {
                visit_if_body(&clause.body, interner, facts, errors);
            }
        }
        StmtKind::Entry(entry) => visit_if_body(&entry.body, interner, facts, errors),
        StmtKind::Describe(describe) => visit_describe(describe, interner, facts, errors),
        StmtKind::Test(test) => {
            for inner in &test.body.statements {
                visit_stmt(inner, interner, facts, errors);
            }
        }
        _ => {}
    }
}

fn visit_if_body(
    body: &radix_syntax::IfBody,
    interner: &Interner,
    facts: &mut FaberAnnotationFacts,
    errors: &mut Vec<SemanticError>,
) {
    match body {
        radix_syntax::IfBody::Block(block) => {
            for inner in &block.statements {
                visit_stmt(inner, interner, facts, errors);
            }
        }
        radix_syntax::IfBody::Then(stmt) => visit_stmt(stmt, interner, facts, errors),
    }
}

fn visit_if_stmt(
    si: &radix_syntax::IfStmt,
    interner: &Interner,
    facts: &mut FaberAnnotationFacts,
    errors: &mut Vec<SemanticError>,
) {
    visit_if_body(&si.then, interner, facts, errors);
    if let Some(catch) = &si.catch {
        for inner in &catch.body.statements {
            visit_stmt(inner, interner, facts, errors);
        }
    }
    if let Some(else_clause) = &si.else_ {
        match else_clause {
            radix_syntax::ElseClause::ElseIf { stmt, .. } => {
                visit_if_stmt(stmt, interner, facts, errors);
            }
            radix_syntax::ElseClause::Block { body, catch, .. } => {
                for inner in &body.statements {
                    visit_stmt(inner, interner, facts, errors);
                }
                if let Some(catch) = catch {
                    for inner in &catch.body.statements {
                        visit_stmt(inner, interner, facts, errors);
                    }
                }
            }
            radix_syntax::ElseClause::Stmt { stmt, catch, .. } => {
                visit_stmt(stmt, interner, facts, errors);
                if let Some(catch) = catch {
                    for inner in &catch.body.statements {
                        visit_stmt(inner, interner, facts, errors);
                    }
                }
            }
        }
    }
}

fn visit_describe(
    describe: &radix_syntax::DescribeDecl,
    interner: &Interner,
    facts: &mut FaberAnnotationFacts,
    errors: &mut Vec<SemanticError>,
) {
    for hook in &describe.body.setup {
        for inner in &hook.body.statements {
            visit_stmt(inner, interner, facts, errors);
        }
    }
    for test in &describe.body.tests {
        for inner in &test.body.statements {
            visit_stmt(inner, interner, facts, errors);
        }
    }
    for nested in &describe.body.nested {
        visit_describe(nested, interner, facts, errors);
    }
}
