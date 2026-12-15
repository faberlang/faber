//! Target qualification for HIR imports that name a target-native module space.
//!
//! Given an import and its interner, compare the retained target word with a concrete build
//! `Target`. Ordinary imports impose no binding. A mismatch or unrecognized retained word
//! returns SEM017 `UnavailableDeclaration` with issue `import_target_bound`; no imported module
//! is loaded, no availability or capability check is performed, and HIR stays unchanged.
//!
//! Typechecking's `collect_target_import` invokes `mismatch` during callable collection when
//! backend checking selects a concrete target and an interner is available. Common checking
//! and FHIR analysis defer it. The module driver's qualification step uses `check` again for
//! analyzed HIR, including artifact replay, and refuses mismatches before code generation.
//! This file only constructs errors; those callers decide whether analysis or emission proceeds.
//! It performs no file access or process execution.

use crate::{SemanticError, SemanticErrorKind};
use radix_hir::{HirImport, HirItemKind, HirModule};
use radix_lexer::{Interner, Span};
use radix_target::Target;

/// The `import_target_bound` refusal of one target-native `import` when
/// `build` is not the target it names; `None` when it matches.
///
/// `import` symbols must belong to `interner`, and `span` identifies the
/// containing import for diagnostics. `None` means either an ordinary import
/// with no target word or an exact target match. Parser input already rejects
/// unknown words (`PARSE050 import_target_unknown`), but this check also refuses
/// an unrecognized word retained in manually constructed or loaded HIR.
///
/// The returned error owns `target`, `specifier`, and `build` arguments; the
/// MIR stepper is spelled `"interpreter"` in `build` to match its user-facing name.
/// No target feature availability or module existence is inferred from a match.
///
/// # Panics
///
/// Panics if a target or diagnostic path symbol is out of bounds in `interner`.
#[must_use]
pub fn mismatch(
    import: &HirImport,
    span: Span,
    interner: &Interner,
    build: Target,
) -> Option<SemanticError> {
    // No target word: an ordinary import, bound to no target.
    let word = interner.resolve(import.target?);
    if Target::from_import_word(word).is_some_and(|bound| bound == build) {
        return None;
    }
    Some(
        SemanticError::from_id(
            radix_diagnostics::DiagnosticId::ImportTargetBound,
            SemanticErrorKind::UnavailableDeclaration,
            span,
        )
        .with_arg("target", word.to_owned())
        .with_arg("specifier", interner.resolve(import.path).to_owned())
        .with_arg(
            "build",
            if build == Target::MirStepper {
                "interpreter".to_owned()
            } else {
                build.as_str().to_owned()
            },
        ),
    )
}

/// Collect target-binding refusals from top-level HIR imports in item order.
///
/// HIR import symbols must use `interner`; non-import items are ignored. An
/// empty result means no import imposed a conflicting binding, including when
/// the module has no imports. All mismatches are collected without mutation,
/// module loading, or deciding whether the caller should stop compilation.
/// Callers performing authored-form emission (`HirFhir`, `HirFaber`) skip
/// this check and retain the authored import, target word included.
///
/// # Panics
///
/// Panics under the invalid-symbol conditions documented by `mismatch`.
#[must_use]
pub fn check(hir: &HirModule, interner: &Interner, build: Target) -> Vec<SemanticError> {
    hir.items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Import(import) => mismatch(import, item.span, interner, build),
            _ => None,
        })
        .collect()
}
