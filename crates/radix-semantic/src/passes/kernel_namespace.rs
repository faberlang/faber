//! Validation of `faber:*` kernel import paths on the parsed program.
//!
//! The `faber:` prefix is the retired script-mode kernel import surface:
//! [`crate::kernel`] keeps the prefix spelling, the glob form, and a manifest
//! that lists no modules, so any surviving `faber:*` import fails closed with
//! a named diagnostic instead of reaching name resolution as an ordinary
//! path. This pass is that gate. It walks import statements, checks the shape
//! of the glob form, and resolves each named `faber:<module>` path against
//! the manifest.
//!
//! Boundary: runs inside [`crate::analyze_with_cli`] after `collect` and
//! before `resolve`. Input is the parsed [`Program`] plus its [`Interner`];
//! output is structured [`SemanticError`]s, accumulated without early exit,
//! which the caller folds into the shared diagnostic list. The program is
//! only read; no resolver state is touched.
//!
//! Deliberately elsewhere: the prefix and manifest vocabulary live in
//! [`crate::kernel`]; general import-path shape rules belong to
//! [`crate::passes::import_path`]; package-mode refusal of `faber:` imports
//! (kernel imports are script-mode only) is the package import graph's
//! decision in `radix-program`.
//!
//! Effect invariant: when this pass accepts, `resolve` and every later pass
//! never see an invalid kernel import path; acceptance says nothing about
//! other import problems.

use crate::kernel::{
    KernelResolveError, is_kernel_glob_import_path, is_kernel_import_path, resolve_kernel_module,
};
use crate::{SemanticError, SemanticErrorKind};
use radix_lexer::Interner;
use radix_syntax::{ImportKind, Program, StmtKind, Visibility};

/// Reject unknown or malformed `faber:*` import paths before name resolution.
///
/// Every import statement whose path carries the `faber:` prefix is checked:
///
/// - the glob `faber:*` may bind a named local alias, but may not be
///   re-exported (`publica`) and may not use the wildcard or selective
///   spelling;
/// - a named `faber:<module>` path must be flat (non-empty module name, no
///   `/` or `:`) and must name a module of the kernel manifest. The manifest
///   is empty, so every such import is reported as an unknown module today;
///   this function only reads the manifest, so a repopulated one would
///   resolve those names again.
///
/// Imports without the `faber:` prefix are not this function's question.
/// Target-native imports are skipped: their path is the foreign toolchain's
/// own module specifier, where a `faber:` prefix has no Faber meaning.
///
/// # Errors
///
/// Returns one [`SemanticError`] of kind `ImportAbsent` per offending import,
/// distinguished by its `issue` argument: `kernel_glob_reexport`,
/// `kernel_glob_named_alias`, `kernel_invalid_path` (with the path and the
/// reason), or `kernel_unknown_module` (with the module name). `Ok(())`
/// reports no kernel-import problem; it does not certify the program.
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
            if matches!(decl.visibility, Visibility::Publica) {
                errors.push(
                    SemanticError::structured(SemanticErrorKind::ImportAbsent, decl.span)
                        .with_arg("issue", "kernel_glob_reexport")
                        .with_arg("path", "faber:*"),
                );
            }
            // Only a named alias can carry the expansion; the wildcard and
            // selective spellings have no single binding to expand into.
            if !matches!(decl.kind, ImportKind::Named { .. }) {
                errors.push(
                    SemanticError::structured(SemanticErrorKind::ImportAbsent, decl.span)
                        .with_arg("issue", "kernel_glob_named_alias")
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
                KernelResolveError::InvalidPath { reason, .. } => {
                    SemanticError::structured(SemanticErrorKind::ImportAbsent, decl.span)
                        .with_arg("issue", "kernel_invalid_path")
                        .with_arg("path", path)
                        .with_arg("reason", reason)
                }
                KernelResolveError::UnknownModule { name } => {
                    SemanticError::structured(SemanticErrorKind::ImportAbsent, decl.span)
                        .with_arg("issue", "kernel_unknown_module")
                        .with_arg("module", name)
                }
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
