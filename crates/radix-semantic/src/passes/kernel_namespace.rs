//! Validate residual `faber:` imports in the parsed, pre-HIR program.
//!
//! This gate owns import-shape diagnostics, not device-function legality. The public
//! `crate::kernel` manifest currently has no individual modules: every flat named module lookup
//! fails, but an exact `faber:*` glob with a named local alias is accepted and later expands the
//! empty manifest during HIR import lowering. General path templates belong to `import_path`;
//! package import policy belongs to the import graph in `radix-program`.
//!
//! `analyze_with_cli` calls this after collection and before resolution, using the parsed
//! `Program` and its original `Interner`. Only top-level import statements are inspected;
//! target-native imports are exempt because their path strings belong to a foreign toolchain.
//! The pass returns accumulated structured errors without changing syntax or resolver state.
//! It performs no filesystem lookup, provider loading, or process execution.
//!
//! Acceptance proves only these prefix, glob-shape, and manifest checks. The coordinator appends
//! failures to its shared diagnostics and still runs resolution for recovery; these import errors
//! stop analysis before HIR lowering. HIR import lowering consumes accepted glob forms later.

use crate::kernel::is_kernel_glob_import_path;
use crate::{SemanticError, SemanticErrorKind};
use radix_lexer::Interner;
use radix_syntax::{ImportKind, Program, StmtKind, Visibility};

/// Reject invalid residual `faber:*` glob imports before name resolution.
///
/// Named `faber:<module>` imports resolve through the built-in standard library
/// alongside `norma:<module>`. Only the exact `faber:*` glob remains a residual
/// kernel form: it may bind a named local alias, may not be re-exported
/// (`publica`), and may not use wildcard or selective syntax.
///
/// Target-native imports are skipped because their path belongs to the foreign
/// toolchain's module namespace.
///
/// # Errors
///
/// Returns `Err` with all findings in statement order, each a `SemanticError` of kind
/// `ImportAbsent`, distinguished by its `issue` argument: `kernel_glob_reexport` or
/// `kernel_glob_named_alias`. `Ok(())` reports no glob-shape problem.
///
/// # Panics
///
/// Import path symbols must belong to `interner`; invalid symbols can panic during resolution.
pub fn validate_kernel_imports(
    program: &Program,
    interner: &Interner,
) -> Result<(), Vec<SemanticError>> {
    let mut errors = Vec::new();

    for stmt in &program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        // A target-native import (`import python "math" m`) copies the foreign
        // toolchain's own specifier into `path`; a `faber:*` string there is
        // not a Faber glob path.
        if decl.target.is_some() {
            continue;
        }
        let path = interner.resolve(decl.path);
        // Only the exact `faber:*` glob remains a residual kernel import;
        // named `faber:<module>` imports resolve through the built-in stdlib.
        if !is_kernel_glob_import_path(path) {
            continue;
        }
        // Re-exporting the manifest surface under the importer's own
        // visibility is refused: the glob may only bind a local alias.
        if matches!(decl.visibility, Visibility::Public) {
            errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::KernelGlobReexport,
                    SemanticErrorKind::ImportAbsent,
                    decl.span,
                )
                .with_arg("path", "faber:*"),
            );
        }
        // Only a named alias can carry the expansion; the wildcard and
        // selective spellings have no single binding to expand into.
        if !matches!(decl.kind, ImportKind::Named { .. }) {
            errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::SemanticKernelGlobNamedAlias,
                    SemanticErrorKind::ImportAbsent,
                    decl.span,
                )
                .with_arg("path", "faber:*"),
            );
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}
