//! Post-typecheck `future-incompat` behavioral compatibility pass (`compat`).
//!
//! Runs after typechecking and before MIR lowering so MIR and target backends remain
//! completely edition-agnostic. Each registered [`CompatRule`] detects expressions or
//! declarations whose runtime/semantic meaning changes in `edition.next()` and emits a
//! `future-incompat` warning (`W####`) with a semantics-preserving `MachineApplicable`
//! `TextEdit` rewrite.
//!
//! When `edition.next()` is `None` (the module is already on [`Edition::LATEST`]), no
//! forward-compatibility rules fire.

use radix_diagnostics::{DiagnosticFix, DiagnosticId, Edition};
use radix_hir::HirModule;
use radix_lexer::{Interner, Span};
use radix_types::TypeTable;

use crate::{Resolver, SemanticError, SemanticErrorKind, WarningKind};

/// Shared read-only context passed to every registered [`CompatRule`].
pub struct CompatContext<'a> {
    /// Analyzed HIR module to inspect.
    pub hir: &'a HirModule,
    /// Resolved symbol and import tables.
    pub resolver: &'a Resolver,
    /// Analyzed semantic type arena.
    pub types: &'a TypeTable,
    /// Matching symbol interner.
    pub interner: &'a Interner,
    /// Current module edition (always precedes `target_edition`).
    pub edition: Edition,
    /// Immediate next edition (`edition.next()`), whose behavioral change is being guarded.
    pub target_edition: Edition,
}

/// One forward-compatibility check targeting a specific `target_edition = edition.next()`.
pub struct CompatRule {
    /// Stable rule identifier (for migration/diagnostic tracing).
    pub id: &'static str,
    /// Edition whose behavioral change this rule guards against.
    pub target_edition: Edition,
    /// Post-typecheck inspection callback pushing `W####` diagnostics with semantics-preserving fixes.
    pub run: fn(&CompatContext<'_>, &mut Vec<SemanticError>),
}

/// Active built-in `future-incompat` rules run by [`check`].
///
/// New behavioral edition transitions register their post-typecheck detectors here so
/// `faber check` and `faber migrate --to-edition <next>` automatically surface and apply
/// their semantics-preserving rewrites.
pub const COMPAT_RULES: &[CompatRule] = &[];

/// Construct a `future-incompat` warning carrying a semantics-preserving [`DiagnosticFix`].
///
/// The caller supplies both the central-registry [`DiagnosticId`] and its matching [`WarningKind`]
/// so invalid registrations fail fast under [`SemanticError::from_id`] instead of silently falling
/// back to an unrelated warning category.
#[must_use]
pub fn future_incompat_warning(
    id: DiagnosticId,
    kind: WarningKind,
    span: Span,
    fix: DiagnosticFix,
) -> SemanticError {
    SemanticError::from_id(id, SemanticErrorKind::Warning(kind), span).with_fix(fix)
}

/// Run all built-in `future-incompat` rules applicable to `edition -> edition.next()`.
#[must_use]
pub fn check(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    edition: Edition,
) -> Vec<SemanticError> {
    check_with_rules(hir, resolver, types, interner, edition, COMPAT_RULES)
}

/// Run an explicit slice of [`CompatRule`]s for `edition -> edition.next()`.
///
/// Returns an empty list immediately when `edition.next()` is `None` (already on
/// [`Edition::LATEST`]).
#[must_use]
pub fn check_with_rules(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    edition: Edition,
    rules: &[CompatRule],
) -> Vec<SemanticError> {
    let Some(target_edition) = edition.next() else {
        return Vec::new();
    };
    let ctx = CompatContext {
        hir,
        resolver,
        types,
        interner,
        edition,
        target_edition,
    };
    let mut diagnostics = Vec::new();
    for rule in rules {
        if rule.target_edition == target_edition {
            (rule.run)(&ctx, &mut diagnostics);
        }
    }
    diagnostics
}

#[cfg(test)]
#[path = "compat_test.rs"]
mod tests;
