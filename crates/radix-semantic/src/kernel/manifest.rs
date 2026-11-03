//! Static metadata behind residual kernel-import recognition.
//!
//! The manifest is empty: individual `faber:<module>` lookups find no module,
//! glob expansion yields no rows, and verb-support queries return false. The
//! retained `radix-types` identities do not imply an available import or host
//! implementation. Import spelling and error classification live in `mod.rs`;
//! package/provider execution is not selected by this metadata alone.
//!
//! Consumers borrow immutable rows for semantic glob expansion, provider checks,
//! and host-manifest display. There is no dynamic registration or environment-
//! dependent discovery: availability is exactly the compiled-in slice below.
//! Queries are exact string comparisons with no normalization, diagnostics,
//! filesystem access, or process execution.

/// Exact, case-sensitive prefix used to recognize authored kernel paths.
/// Recognition alone does not prove that a path is valid or resolvable.
pub const KERNEL_PREFIX: &str = "faber:";

/// Exact spelling handled specially by named-glob import expansion.
/// It is not an individual module name; the current expansion is empty.
pub const KERNEL_GLOB_IMPORT: &str = "faber:*";

/// Manifest display version, taken from this crate's Cargo package version.
/// This string does not by itself validate a wire schema or host compatibility.
pub const KERNEL_MANIFEST_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Canonical kernel identity enum retained by `radix-types` for provider data.
/// Its variants can exist even though none has a row in the active manifest.
pub use radix_types::KernelModule;

/// Static description of a kernel module for expansion and introspection.
///
/// There are currently no active rows. Constructing this public record neither
/// registers a module nor verifies a provider implementation or its API. All
/// string references are static metadata; `provider_module` is not a path that
/// these queries open, and `since` is not an availability condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelManifestEntry {
    /// Canonical identity used for lookup and verb-membership checks.
    pub module: KernelModule,
    /// Authored import spelling exposed by manifest display.
    pub import_path: &'static str,
    /// Provider-module coordinate exposed as metadata, not an executable route.
    pub provider_module: &'static str,
    /// Exact supported verb spellings; an empty slice supports no verbs.
    pub verbs: &'static [&'static str],
    /// Release label exposed as `since`; not parsed or compared by these queries.
    pub since: &'static str,
}

/// Keep recognition separate from availability: an empty table makes individual
/// kernel imports fail as unknown modules without reviving retired providers.
const MANIFEST: &[KernelManifestEntry] = &[];

/// Borrow all active rows in manifest order; currently an empty static slice.
/// This is the expansion source for a named `faber:*` glob import.
#[must_use]
pub fn kernel_manifest_entries() -> &'static [KernelManifestEntry] {
    MANIFEST
}

/// Number of active manifest rows, currently zero; not the enum variant count.
#[must_use]
pub fn kernel_module_count() -> usize {
    MANIFEST.len()
}

/// Look up an exact `KernelModule::name()` spelling in the active manifest.
/// Returns `None` for every input while the manifest is empty; no aliases,
/// prefixes, or case folding are applied. Pass only the short name, not an
/// authored `faber:` path; `resolve_kernel_module` in the parent module owns
/// prefix stripping and path-shape errors.
pub fn lookup_module(name: &str) -> Option<KernelModule> {
    MANIFEST
        .iter()
        .find(|entry| entry.module.name() == name)
        .map(|entry| entry.module)
}

/// Whether an active row for `module` lists the exact verb spelling.
///
/// Returns false for every module and verb while the manifest is empty. This
/// membership check is used by package provider qualification; it does not
/// inspect library declarations, load a provider, or prove a host can execute it.
#[must_use]
pub fn kernel_module_supports_verb(module: KernelModule, verb: &str) -> bool {
    MANIFEST
        .iter()
        .any(|entry| entry.module == module && entry.verbs.contains(&verb))
}
