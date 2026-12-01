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

use crate::kernel::{
    KernelResolveError, is_kernel_glob_import_path, is_kernel_import_path, resolve_kernel_module,
};
use crate::{SemanticError, SemanticErrorKind};
use radix_lexer::Interner;
use radix_syntax::{ImportKind, Program, StmtKind, Visibility};

/// Reject unknown or malformed `faber:` import paths before name resolution.
///
/// Each top-level import with the exact `faber:` prefix is checked using the program's interner:
///
/// - the glob `faber:*` may bind a named local alias, but may not be
///   re-exported (`publica`) and may not use the wildcard or selective
///   spelling;
/// - a named `faber:<module>` path must be flat (non-empty module name, no
///   `/` or `:`) and must name a module of the kernel manifest. The manifest
///   is empty, so every such import is reported as an unknown module today;
///   this function does not probe the filesystem or ordinary package names.
///
/// Imports without the `faber:` prefix are not this function's question.
/// Target-native imports are skipped: their path is the foreign toolchain's
/// own module specifier, where a `faber:` prefix has no Faber meaning.
///
/// # Errors
///
/// Returns `Err` with all findings in statement order, each a `SemanticError` of kind
/// `ImportAbsent`, distinguished by its `issue` argument: `kernel_glob_reexport`,
/// `kernel_glob_named_alias`, `kernel_invalid_path` (with the path and the
/// reason), or `kernel_unknown_module` (with the module name). `Ok(())`
/// reports no kernel-import problem; it does not certify the program. A glob violating both
/// visibility and alias requirements contributes two errors, visibility first. Named-module
/// resolution contributes at most one error per import. No findings means `Ok(())`, not an empty
/// `Err` vector.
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
        // toolchain's own specifier into `path`; a `faber:` prefix there is
        // not a Faber kernel path.
        if decl.target.is_some() {
            continue;
        }
        let path = interner.resolve(decl.path);
        if !is_kernel_import_path(path) {
            continue;
        }
        // The glob's shape is checked here; its expansion happens later, in
        // HIR import lowering, from the same manifest this pass reads.
        if is_kernel_glob_import_path(path) {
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
            continue;
        }

        if let Err(err) = resolve_kernel_module(path) {
            let diagnostic = match err {
                // Unreachable here (the path was filtered to the `faber:`
                // prefix above); the arm keeps the match total.
                KernelResolveError::NotKernelPath => continue,
                KernelResolveError::InvalidPath { reason, .. } => SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::KernelInvalidPath,
                    SemanticErrorKind::ImportAbsent,
                    decl.span,
                )
                .with_arg("path", path)
                .with_arg("reason", reason),
                KernelResolveError::UnknownModule { name } => SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::SemanticKernelUnknownModule,
                    SemanticErrorKind::ImportAbsent,
                    decl.span,
                )
                .with_arg("module", name),
            };
            errors.push(diagnostic);
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}
