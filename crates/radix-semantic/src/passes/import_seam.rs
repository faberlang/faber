//! Import-validator seams: declaration tier × package boundary.
//!
//! Same package → `@ publica` and `@ interna` names are importable. Different
//! package → `@ publica` only. Module-private names (unmarked or `@ privata`)
//! are never importable. The package relationship is a caller-supplied fact:
//! the resolver answers it from its `namespace_seams` table, and this module
//! never probes package roots itself, so script and bare-file contexts with
//! no package root classify as cross-package by default.
//!
//! This module classifies a caller-supplied optional visibility tier and seam;
//! it does not discover packages, check member existence, or load files. `None`
//! tier metadata is `Missing`, not a visibility violation and not permission to
//! import. Callers must separately establish existence and any surface restrictions.
//!
//! `Resolver::namespace_member_rejection_issue` in `scope.rs` and typechecking's
//! member/type paths share this policy through `importability` and `violation_issue`.
//! `diagnostic` constructs their common SEM006 `ImportAbsent` payload but does not
//! emit it. No compiler tables are mutated and no I/O or process execution occurs.

use crate::passes::visibility_annotation::VisibilityTier;
use crate::{SemanticError, SemanticErrorKind};
use radix_lexer::Span;

/// Issue of a cross-package `@ interna` reference.
pub const ISSUE_IMPORT_INTERNA_CROSS_PACKAGE: &str = "import_interna_cross_package";
/// Issue of an import of an unmarked or `@ privata` name from another file.
pub const ISSUE_IMPORT_MODULE_PRIVATE: &str = "import_module_private";

/// Caller-established package relationship between importing and imported files.
/// This value carries policy input, not evidence obtained by probing package roots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportSeam {
    /// Both files share a `faber.toml` package root.
    SamePackage,
    /// Different package roots, or either file has no package root.
    CrossPackage,
}

/// Visibility-only classification of an imported declaration at a package seam.
/// `Allowed` presumes the supplied tier belongs to the requested declaration;
/// neither it nor `Missing` proves that member lookup or surface admission succeeds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Importability {
    /// The name may be referenced at this seam.
    Allowed,
    /// The name is not a known declaration of the target.
    Missing,
    /// The name exists and is module-private.
    ModulePrivate,
    /// The name is `@ interna` and the consumer is a different package.
    InternalCrossPackage,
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

/// Classify a target declaration's visibility against the consumer's package seam.
///
/// `tier` must be the target declaration's tier; `None` means missing declaration
/// metadata and returns `Missing`, not a refusal. Public names cross either seam,
/// internal names require the same package, and private names cross neither.
/// The result covers visibility only; no names, roots, or compiler state are queried.
#[must_use]
pub fn importability(tier: Option<VisibilityTier>, seam: ImportSeam) -> Importability {
    match tier {
        Some(VisibilityTier::Public) => Importability::Allowed,
        Some(VisibilityTier::Internal) => match seam {
            ImportSeam::SamePackage => Importability::Allowed,
            ImportSeam::CrossPackage => Importability::InternalCrossPackage,
        },
        Some(VisibilityTier::Private) => Importability::ModulePrivate,
        None => Importability::Missing,
    }
}

/// Return a stable issue slug only for a known visibility violation.
///
/// `None` means either admitted visibility or missing tier metadata. Callers must
/// still handle missing members separately; absence of an issue is not an existence
/// check. Use `importability` when that distinction matters, and `diagnostic` to
/// attach a returned issue to a use-site span and member name.
#[must_use]
pub fn violation_issue(tier: Option<VisibilityTier>, seam: ImportSeam) -> Option<&'static str> {
    match importability(tier, seam) {
        Importability::Allowed | Importability::Missing => None,
        Importability::ModulePrivate => Some(ISSUE_IMPORT_MODULE_PRIVATE),
        Importability::InternalCrossPackage => Some(ISSUE_IMPORT_INTERNA_CROSS_PACKAGE),
    }
}

/// The structured import-seam refusal for one use site (`SEM006`,
/// [`SemanticErrorKind::ImportAbsent`]).
///
/// `issue` is one of [`ISSUE_IMPORT_MODULE_PRIVATE`] or
/// [`ISSUE_IMPORT_INTERNA_CROSS_PACKAGE`] (from [`violation_issue`]); `name`
/// is the member as the user spelled it. The span must identify that use site
/// in the caller's source. The issue is not validated here: the function merely
/// copies these arguments into an owned error and neither emits nor stores it.
#[must_use]
pub fn diagnostic(span: Span, issue: &'static str, name: &str) -> SemanticError {
    let id = match issue {
        ISSUE_IMPORT_MODULE_PRIVATE => radix_diagnostics::DiagnosticId::ImportModulePrivate,
        ISSUE_IMPORT_INTERNA_CROSS_PACKAGE => {
            radix_diagnostics::DiagnosticId::ImportInternalCrossPackage
        }
        _ => {
            debug_assert!(false, "unregistered import_seam issue: {issue}");
            radix_diagnostics::DiagnosticId::ImportModulePrivate
        }
    };
    SemanticError::from_id(id, SemanticErrorKind::ImportAbsent, span).with_arg("name", name)
}
