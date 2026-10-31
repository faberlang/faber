//! Library import resolution for package compilation (faber seam).
//!
//! The specifier-to-interface resolver lives in `radix-program`, which receives
//! explicit inputs and does not inspect ambient state. This module owns Faber's
//! ambient discovery seam — the configured library home and the Norma library
//! embedded in the binary — and constructs the explicit resolver inputs the
//! compiler crate requires.

#[cfg(test)]
#[path = "library_test.rs"]
mod tests;

use std::path::{Path, PathBuf};

use radix::program::library::LibraryResolver;

use crate::package::embedded_runtime::embedded_runtime_root;

/// Well-known sibling library names doctor always reports (found or not).
///
/// The faber lib artifact does not call doctor/check-library; the binary does.
pub const KNOWN_LIBRARIES: &[&str] = &["norma", "triga", "gradus", "tela"];

/// How the library home was selected. The configured home — the
/// `--library-home` flag or the manifest `[paths] library_home` — wins over
/// the `lib/` the binary materializes from its embedded Norma sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibraryHomeSource {
    Configured,
    Embedded,
}

impl LibraryHomeSource {
    pub fn as_key(self) -> &'static str {
        match self {
            Self::Configured => "configured",
            Self::Embedded => "embedded",
        }
    }
}

/// Resolved library home plus the provenance `faber doctor` reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedLibraryHome {
    pub path: PathBuf,
    pub source: LibraryHomeSource,
}

/// Identity derived from the import specifier's provider segment.
///
/// Never inspects a manifest: `norma` remains the built-in provider based on
/// the import specifier, even if its checkout contains `cista.toml` or
/// `faber.toml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecifierIdentity {
    Builtin,
    Package,
}

impl SpecifierIdentity {
    pub fn as_key(self) -> &'static str {
        match self {
            Self::Builtin => "builtin",
            Self::Package => "package",
        }
    }
}

/// On-disk availability at a provider checkout. Presence only — never a parse
/// of `cista.toml` (v1 does not read that schema).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibraryAvailability {
    FaberPackage,
    CistaSourcePackage,
    NotFound,
}

impl LibraryAvailability {
    pub fn as_key(self) -> &'static str {
        match self {
            Self::FaberPackage => "faber-package",
            Self::CistaSourcePackage => "cista-source-package",
            Self::NotFound => "not-found",
        }
    }
}

/// Build a resolver from the ambient library home: the configured home
/// (`--library-home` / `[paths] library_home`), or the embedded `lib/`
/// (holds `norma/`).
pub(crate) fn default_library_resolver() -> LibraryResolver {
    LibraryResolver::with_optional_home(default_library_home())
}

pub(crate) fn default_library_home() -> Option<PathBuf> {
    resolved_library_home().map(|home| home.path)
}

/// Configure the process-wide library home for this run.
///
/// Precedence: `flag` (the `--library-home` CLI flag, made absolute against
/// the current directory), else the nearest
/// `faber.toml`'s `[paths] library_home` walked up from `probe` (a directory,
/// or a file's parent; the current directory when `probe` is `None`). A
/// relative manifest path is joined onto the manifest directory. When nothing
/// is chosen the process-wide setting is left untouched.
pub fn configure_library_home(flag: Option<&Path>, probe: Option<&Path>) {
    // A relative flag is relative to the working directory, and the library
    // resolver needs an absolute home: later steps resolve provider paths
    // against other directories (a package root), where `..` names another place.
    let chosen = flag
        .map(|flag| std::path::absolute(flag).unwrap_or_else(|_| flag.to_path_buf()))
        .or_else(|| manifest_library_home(probe));
    if let Some(home) = chosen {
        radix::program::set_configured_library_home(Some(home));
    }
}

/// Set the product's embedded Norma root for commands that use the standalone
/// module import resolver when no explicit or manifest-selected library home
/// has already been installed.
pub fn configure_embedded_library_home_if_unset() {
    if radix::program::configured_library_home_setting().is_none()
        && let Some(home) = embedded_library_home()
    {
        radix::program::set_configured_library_home(Some(home));
    }
}

/// Re-resolve the process-wide library home for one input path.
///
/// `faber format` accepts several inputs, each potentially governed by a
/// different manifest: every file gets its own `[paths] library_home` instead
/// of sharing the first input's. A file whose manifest selects no home resets
/// the setting (or installs the embedded home when `embedded_fallback` holds,
/// matching a single-input run of the same gated command).
pub fn reconfigure_library_home_for_input(probe: &Path, embedded_fallback: bool) {
    let chosen = manifest_library_home(Some(probe))
        .or_else(|| embedded_fallback.then(embedded_library_home).flatten());
    radix::program::set_configured_library_home(chosen);
}

fn manifest_library_home(probe: Option<&Path>) -> Option<PathBuf> {
    let start = probe_start_dir(probe)?;
    for dir in start.ancestors() {
        let manifest = dir.join("faber.toml");
        if manifest.is_file() {
            return manifest_paths_library_home(&manifest);
        }
    }
    None
}

/// The start directory of the manifest walk for a probe path: the probe
/// itself when it names a directory, else its parent.
///
/// The probe is made absolute first: a relative start (`.` from a
/// subdirectory, `src/main.fab` at the package root) has ancestors that stop
/// at the empty path, so the walk never reaches a manifest above the current
/// directory.
fn probe_start_dir(probe: Option<&Path>) -> Option<PathBuf> {
    match probe {
        None => std::env::current_dir().ok(),
        Some(path) => {
            let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
            if absolute.is_dir() {
                return Some(absolute);
            }
            match absolute.parent() {
                Some(parent) if !parent.as_os_str().is_empty() => Some(parent.to_path_buf()),
                _ => std::env::current_dir().ok(),
            }
        }
    }
}

fn manifest_paths_library_home(manifest: &Path) -> Option<PathBuf> {
    let text = std::fs::read_to_string(manifest).ok()?;
    let value: toml::Value = toml::from_str(&text).ok()?;
    let raw = value.get("paths")?.get("library_home")?.as_str()?;
    let path = Path::new(raw);
    if path.is_absolute() {
        Some(path.to_path_buf())
    } else {
        Some(manifest.parent()?.join(path))
    }
}

/// Ambient library home with provenance for doctor / check-library reporting.
pub fn resolved_library_home() -> Option<ResolvedLibraryHome> {
    if let Some(path) = radix::program::configured_library_home_setting() {
        return Some(ResolvedLibraryHome {
            path,
            source: LibraryHomeSource::Configured,
        });
    }

    // Embedded home: `lib/` (holds `norma/`) under the materialized runtime
    // root, so a released or relocated binary needs no checkout.
    embedded_library_home().map(|path| ResolvedLibraryHome {
        path,
        source: LibraryHomeSource::Embedded,
    })
}

/// `lib/` under the materialized embedded runtime root, when it holds a
/// `norma/` provider directory.
fn embedded_library_home() -> Option<PathBuf> {
    let embedded = embedded_runtime_root()?.join("lib");
    embedded.join("norma").is_dir().then_some(embedded)
}

/// Identity from the provider name in an import specifier (`norma:fs`).
///
/// Never inspects a manifest. Passing `faber.toml` / `cista.toml` metadata
/// here would make identity depend on checkout contents instead of the
/// provider named by the import specifier.
pub fn specifier_identity(provider: &str) -> SpecifierIdentity {
    if provider == "norma" {
        SpecifierIdentity::Builtin
    } else {
        SpecifierIdentity::Package
    }
}

/// Classify a provider checkout without parsing Cista schema.
pub fn library_availability(provider_repo: &Path) -> LibraryAvailability {
    if !provider_repo.is_dir() {
        return LibraryAvailability::NotFound;
    }
    if provider_repo.join("faber.toml").is_file() {
        return LibraryAvailability::FaberPackage;
    }
    // Presence of `cista.toml` only — never a schema parse.
    if provider_repo.join("cista.toml").is_file() {
        return LibraryAvailability::CistaSourcePackage;
    }
    LibraryAvailability::NotFound
}

/// Resolver root rule for a provider checkout: `faber.toml` else `<repo>/src`.
///
/// Presence only — this does not parse `cista.toml`. `None` means the checkout
/// has neither a Faber manifest nor a `src` directory.
pub fn library_root_rule(provider_repo: &Path) -> Option<LibraryRootRule> {
    if provider_repo.join("faber.toml").is_file() {
        return Some(LibraryRootRule::FaberToml);
    }
    if provider_repo.join("src").is_dir() {
        return Some(LibraryRootRule::SrcFallback);
    }
    None
}

/// Which resolver root rule selected the checkout source tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibraryRootRule {
    FaberToml,
    SrcFallback,
}

impl LibraryRootRule {
    pub fn as_key(self) -> &'static str {
        match self {
            Self::FaberToml => "faber.toml",
            Self::SrcFallback => "src-fallback",
        }
    }
}
