//! Residual `faber:` import recognition and structured path rejection.
//!
//! Inputs are authored path strings or short provider-module names; outputs are
//! recognition predicates, retained `KernelModule` identities, or classified
//! errors. The adjacent manifest owns availability and currently has no rows,
//! so no individual module name resolves. Prefix recognition intentionally
//! survives to reject unsupported imports rather than treat them as ordinary
//! package paths. A named `faber:*` glob is handled separately by semantic import
//! validation and HIR lowering, where it expands the empty manifest.
//!
//! `passes/kernel_namespace.rs` attaches spans and diagnostic issue identities;
//! package import handling supplies its own policy. These helpers neither emit
//! diagnostics nor read files or launch providers. Strings are compared exactly,
//! without trimming, case folding, or package lookup; display-message helpers
//! retain diagnostic wording, not a guarantee of executable kernel support.
//! The only individual-path grammar checks are a nonempty suffix with no `/`
//! or `:` and special rejection of the exact glob. Other spellings reach manifest
//! lookup and fail as unknown names; this is not a general identifier validator.

mod manifest;

/// Expose the immutable manifest API and canonical provider identities.
/// The manifest, not the identity enum, determines available modules and verbs.
pub use manifest::{
    KERNEL_GLOB_IMPORT, KERNEL_MANIFEST_VERSION, KERNEL_PREFIX, KernelManifestEntry, KernelModule,
    kernel_manifest_entries, kernel_module_count, kernel_module_supports_verb,
};

/// Failure to resolve an individual `faber:<module>` import.
///
/// Errors own the authored fragments needed for caller-side diagnostics. Glob
/// imports use a separate expansion path; none is resolved as an individual row.
/// Classification order is non-kernel prefix, exact glob, empty suffix, nested
/// separators, then manifest lookup. Callers should match variants rather than
/// parse `InvalidPath`'s human-readable reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelResolveError {
    /// The input does not start with the exact `faber:` prefix.
    NotKernelPath,
    /// The prefix is recognized, but the path violates the individual-module grammar.
    /// `path` is the complete authored spelling without normalization; `reason`
    /// is a human-readable explanation of the rejected shape.
    InvalidPath { path: String, reason: String },
    /// A flat, nonempty name has no active manifest row. This does not prove the
    /// name satisfies an identifier grammar; only path-shape checks preceded lookup.
    /// `name` is the portion after `faber:`, retained without normalization.
    UnknownModule { name: String },
}

/// Whether `path` starts with the exact `faber:` prefix.
/// True includes the empty-name and glob forms; this is recognition, not validation.
#[must_use]
pub fn is_kernel_import_path(path: &str) -> bool {
    path.starts_with(KERNEL_PREFIX)
}

/// Whether `path` is exactly `faber:*`, with no suffix or normalization.
/// This predicate does not check the import's alias or visibility requirements.
#[must_use]
pub fn is_kernel_glob_import_path(path: &str) -> bool {
    path == KERNEL_GLOB_IMPORT
}

/// Resolve a short provider-module name, returning `None` when unavailable.
///
/// Filesystem, console, random, and process names in either retained spelling
/// are explicitly refused; other names use exact manifest lookup. The manifest
/// is empty, so every name currently yields `None`. This never loads a Norma
/// package or turns a recognized provider name into executable host support.
#[must_use]
pub fn resolve_kernel_module_name(name: &str) -> Option<KernelModule> {
    match name {
        // I/O provider names must not alias retired kernel modules; their
        // effects belong to the ordinary host-materialization route.
        "fs" | "solum" | "console" | "consolum" | "random" | "aleator" | "process"
        | "processus" => None,
        _ => manifest::lookup_module(name),
    }
}

/// Resolve an individual flat kernel import to an active manifest identity.
///
/// After the exact prefix, only a nonempty name without `/` or `:` is accepted
/// for lookup. Whitespace and `*` embedded in a longer name are not separately
/// validated; with no matching row they are unknown names. The exact glob is
/// refused here because semantic import handling expands it separately.
/// No trimming or provider loading occurs.
///
/// # Errors
///
/// Returns [`KernelResolveError`] if the path is not a kernel path, is
/// malformed (empty, glob, or contains `/` or `:`), or names an unknown module.
/// With the current empty manifest, every syntactically valid individual kernel
/// path returns `UnknownModule`; there is no successful module resolution.
pub fn resolve_kernel_module(path: &str) -> Result<KernelModule, KernelResolveError> {
    if !is_kernel_import_path(path) {
        return Err(KernelResolveError::NotKernelPath);
    }
    if is_kernel_glob_import_path(path) {
        return Err(KernelResolveError::InvalidPath {
            path: path.to_owned(),
            reason: "`faber:*` must be imported as a named glob alias".to_owned(),
        });
    }

    let module_name = &path[KERNEL_PREFIX.len()..];
    if module_name.is_empty() {
        return Err(KernelResolveError::InvalidPath {
            path: path.to_owned(),
            reason: "kernel module name must not be empty".to_owned(),
        });
    }
    if module_name.contains('/') || module_name.contains(':') {
        return Err(KernelResolveError::InvalidPath {
            path: path.to_owned(),
            reason: "kernel import paths are flat (`faber:<module>` only)".to_owned(),
        });
    }

    manifest::lookup_module(module_name).ok_or_else(|| KernelResolveError::UnknownModule {
        name: module_name.to_owned(),
    })
}

/// Allocate fallback diagnostic text for an unknown kernel module name.
/// `name` is inserted verbatim, normally without the `faber:` prefix. This helper
/// does not verify the name, localize the text, or emit a diagnostic.
#[must_use]
pub fn unknown_kernel_module_message(name: &str) -> String {
    format!("unknown faber kernel module '{name}'; see faber host manifest")
}

/// Borrow the package-import rejection message for the `faber:` namespace.
/// The retained wording recommends script mode, but does not establish that any
/// kernel module is currently available there. No diagnostic is emitted here.
#[must_use]
pub fn kernel_script_mode_only_message() -> &'static str {
    "`faber:` kernel imports are script-mode only; use `faber run` for kernel scripts"
}
