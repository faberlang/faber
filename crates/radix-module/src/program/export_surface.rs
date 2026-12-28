//! Syntax-level declaration and export visibility for import discovery.
//!
//! Given one parsed program and its interner, build owned, spelling-keyed tier
//! maps for file namespaces and package/library imports. `Public` names are
//! importable everywhere; `Internal` names require a compatible package seam.
//! This module records tiers, while the semantic import-seam checks enforce
//! access. `Private` and unmarked declarations appear only in the declaration
//! map, so a consumer can distinguish inaccessible names from absent names.
//!
//! Apply default import names before building either map. Public imports expose
//! a namespace binding, and backward companions inherit their function's tier.
//! These are syntax inventories, not validated interfaces: duplicate keys are
//! overwritten in traversal order, and annotation payloads are not validated
//! here. Visibility conflicts must be diagnosed by semantic annotation checks,
//! not resolved by treating these inventories as authoritative access decisions.
//! No files are read and no diagnostics are produced; `program::compile` builds
//! the corresponding typed import interfaces.

use std::collections::BTreeMap;

use crate::lexer::{Interner, TokenKind};
use crate::semantic::passes::visibility_annotation::{VisibilityTier, statement_export_tier};
use crate::syntax::{AnnotationKind, BindingPattern, ImportKind, Program, Stmt, StmtKind, Visibility};

/// Every importable name of one file with its tier. Module-private
/// declarations (unmarked or `@ privata`) are absent.
///
/// Uses `program_declaration_surface` and removes private tiers without applying
/// the consumer's package-access policy. An empty map means no recognized
/// importable names, not necessarily an empty or valid program. Symbols must
/// belong to `interner`; the returned map is independent of its lifetime.
///
/// # Panics
///
/// Panics if an inspected name or annotation symbol is outside `interner`.
#[must_use]
pub fn program_export_surface(program: &Program, interner: &Interner) -> BTreeMap<String, VisibilityTier> {
    let mut surface = program_declaration_surface(program, interner);
    surface.retain(|_, tier| *tier != VisibilityTier::Private);
    surface
}

/// Recognized top-level names with their effective tiers, including private names.
///
/// Unmarked and explicitly private declarations use `VisibilityTier::Private`.
///
/// Recognizes named declarations, identifier variable bindings, public namespace
/// imports, and annotated backward companion names. Destructuring bindings and
/// non-public imports contribute no names; schemas, size declarations, and
/// declarations nested in blocks are also outside this inventory. The program
/// must use `interner`, and inferred import names must already be rewritten to
/// match their providers.
///
/// Keys are sorted interned spellings, not source slices or definition identities.
/// Later insertions win
/// collisions; this function neither diagnoses duplicates nor validates the
/// companion annotation's full argument list. For non-imports, the first public
/// or internal statement annotation wins; private markers are skipped by tier
/// extraction, so conflicting private/public input can still appear importable.
///
/// # Panics
///
/// Panics if an inspected name or annotation symbol is outside `interner`.
#[must_use]
pub fn program_declaration_surface(program: &Program, interner: &Interner) -> BTreeMap<String, VisibilityTier> {
    let mut surface = BTreeMap::new();
    for stmt in &program.statements {
        let Some(tier) = statement_tier(stmt, interner) else {
            continue;
        };
        if let Some(name) = declared_name(stmt, interner) {
            surface.insert(name, tier);
        }
        for companion in backward_companion_export_names(stmt, interner) {
            surface.insert(companion, tier);
        }
    }
    surface
}

/// First non-private statement tier, falling back to module-private.
///
/// Import visibility comes from the declaration instead of the annotation list:
/// non-`publica` imports declare nothing here and yield `None`. Conflicting
/// annotations are recovery input, not a request to choose the strictest tier.
fn statement_tier(stmt: &Stmt, interner: &Interner) -> Option<VisibilityTier> {
    if let StmtKind::Import(decl) = &stmt.kind {
        return (decl.visibility == Visibility::Public).then_some(VisibilityTier::Public);
    }
    Some(statement_export_tier(stmt, interner).unwrap_or(VisibilityTier::Private))
}

/// Extract one recognized declaration's spelling; destructuring and statements
/// without a namespace-visible name return `None`.
fn declared_name(stmt: &Stmt, interner: &Interner) -> Option<String> {
    let symbol = match &stmt.kind {
        StmtKind::Func(decl) => decl.name.name,
        StmtKind::Class(decl) => decl.name.name,
        StmtKind::Interface(decl) => decl.name.name,
        StmtKind::TypeAlias(decl) => decl.name.name,
        StmtKind::Enum(decl) => decl.name.name,
        StmtKind::Space(decl) => decl.name.name,
        StmtKind::Union(decl) => decl.name.name,
        StmtKind::Var(decl) => {
            let BindingPattern::Ident(ident) = &decl.binding else {
                return None;
            };
            ident.name
        }
        StmtKind::Import(decl) if decl.visibility == Visibility::Public => {
            return import_binding(interner, &decl.kind);
        }
        _ => return None,
    };
    Some(interner.resolve(symbol).to_owned())
}

/// Return the local namespace binding of a re-export, preferring its alias.
///
/// Selective imports return `None`: their members are value locals rather than
/// one namespace. The symbols must come from `interner`; an out-of-range
/// selected name or alias panics during resolution.
pub(crate) fn import_binding(interner: &Interner, kind: &ImportKind) -> Option<String> {
    match kind {
        ImportKind::Named { name, alias, .. } => Some(
            interner
                .resolve(alias.as_ref().unwrap_or(name).name)
                .to_owned(),
        ),
        ImportKind::Wildcard { alias } => Some(interner.resolve(alias.name).to_owned()),
        // Selective members are caller-owned value locals, not a namespace
        // binding that this surface can re-export.
        ImportKind::Selective { .. } => None,
    }
}

/// Companion names from `@ radix backward "name"` annotations on a function
/// statement. Companions have no source statement of their own, so their
/// names are derived from the annotation. Both statement and declaration
/// annotation lists are scanned, without deduplication or trailing-token checks.
fn backward_companion_export_names(stmt: &Stmt, interner: &Interner) -> Vec<String> {
    let StmtKind::Func(decl) = &stmt.kind else {
        return Vec::new();
    };
    let mut names = Vec::new();
    for annotation in stmt.annotations.iter().chain(decl.annotations.iter()) {
        let AnnotationKind::Statement(annotation_stmt) = &annotation.kind else {
            continue;
        };
        if interner.resolve(annotation_stmt.name.name) != "radix" {
            continue;
        }
        let mut args = annotation_stmt.args.iter();
        let Some(TokenKind::Ident(directive)) = args.next().map(|arg| &arg.kind) else {
            continue;
        };
        if interner.resolve(*directive) != "backward" {
            continue;
        }
        let Some(TokenKind::String(name)) = args.next().map(|arg| &arg.kind) else {
            continue;
        };
        names.push(interner.resolve(*name).to_owned());
    }
    names
}
