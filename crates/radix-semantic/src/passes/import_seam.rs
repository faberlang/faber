//! Import-validator seams: declaration tier × package boundary.
//!
//! Same package → `@ publica` and `@ interna` names are importable. Different
//! package → `@ publica` only. Module-private names (unmarked or `@ privata`)
//! are never importable. The package relationship is a caller-supplied fact:
//! the resolver answers it from its `namespace_seams` table, and this module
//! never probes package roots itself, so script and bare-file contexts with
//! no package root classify as cross-package by default.
//!
//! This module is pure classification. The resolver (`Scope` in
//! `scope.rs`, `namespace_member_rejection_issue`) and the typechecker's
//! call and qualified-type paths call [`importability`] /
//! [`violation_issue`] and then render the outcome with [`diagnostic`],
//! which owns the structured shape (`SEM006`, `ImportAbsent`) every use
//! site shares.

use crate::passes::visibility_annotation::VisibilityTier;
use crate::{SemanticError, SemanticErrorKind};
use radix_lexer::Span;

/// Issue of a cross-package `@ interna` reference.
pub const ISSUE_IMPORT_INTERNA_CROSS_PACKAGE: &str = "import_interna_cross_package";
/// Issue of an import of an unmarked or `@ privata` name from another file.
pub const ISSUE_IMPORT_MODULE_PRIVATE: &str = "import_module_private";

/// Package relationship between the importing file and the imported target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportSeam {
    /// Both files share a `faber.toml` package root.
    SamePackage,
    /// Different package roots, or either file has no package root.
    CrossPackage,
}

/// Whether a named declaration may be referenced across `seam`.
///
/// `tier` is the declaration's visibility in the target module, or `None`
/// when the resolver does not know the name as a declaration of that module;
/// an unknown name is the caller's "missing" outcome, never a seam refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Importability {
    /// The name may be referenced at this seam.
    Allowed,
    /// The name is not a known declaration of the target.
    Missing,
    /// The name exists and is module-private.
    ModulePrivate,
    /// The name is `@ interna` and the consumer is a different package.
    InternaCrossPackage,
}

/// Translate the caller-supplied same-package flag into a seam.
///
/// The flag comes from the resolver's per-namespace `namespace_seams` table;
/// a namespace with no entry is conservatively cross-package.
#[must_use]
pub fn seam_from_flag(same_package: bool) -> ImportSeam {
    if same_package {
        ImportSeam::SamePackage
    } else {
        ImportSeam::CrossPackage
    }
}

/// Classify a target declaration (if known) against the consumer's package seam.
#[must_use]
pub fn importability(tier: Option<VisibilityTier>, seam: ImportSeam) -> Importability {
    match tier {
        Some(VisibilityTier::Publica) => Importability::Allowed,
        Some(VisibilityTier::Interna) => match seam {
            ImportSeam::SamePackage => Importability::Allowed,
            ImportSeam::CrossPackage => Importability::InternaCrossPackage,
        },
        Some(VisibilityTier::Privata) => Importability::ModulePrivate,
        None => Importability::Missing,
    }
}

/// Structured issue slug when `tier` is not importable at `seam`.
#[must_use]
pub fn violation_issue(tier: Option<VisibilityTier>, seam: ImportSeam) -> Option<&'static str> {
    match importability(tier, seam) {
        Importability::Allowed | Importability::Missing => None,
        Importability::ModulePrivate => Some(ISSUE_IMPORT_MODULE_PRIVATE),
        Importability::InternaCrossPackage => Some(ISSUE_IMPORT_INTERNA_CROSS_PACKAGE),
    }
}

/// The structured import-seam refusal for one use site (`SEM006`,
/// [`SemanticErrorKind::ImportAbsent`]).
///
/// `issue` is one of [`ISSUE_IMPORT_MODULE_PRIVATE`] or
/// [`ISSUE_IMPORT_INTERNA_CROSS_PACKAGE`] (from [`violation_issue`]); `name`
/// is the member as the user spelled it.
#[must_use]
pub fn diagnostic(span: Span, issue: &'static str, name: &str) -> SemanticError {
    SemanticError::structured(SemanticErrorKind::ImportAbsent, span)
        .with_arg("issue", issue)
        .with_arg("name", name)
}
