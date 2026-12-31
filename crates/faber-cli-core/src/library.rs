//! Product-owned library discovery inputs for module and package compilation.
//!
//! Compiler resolvers consume explicit library homes and resolve import specifiers; this module
//! selects the ambient home from CLI/manifest policy or embedded Norma sources. Returned paths are
//! provider-parent directories, not source roots, and configured paths are not validated here.
//! Provider identity comes from the specifier, independently of checkout availability/root rules.
//!
//! Configuration functions change a process-wide compiler setting; callers selecting different
//! inputs must serialize that policy change with compilation. Manifest probing reads files and
//! silently treats read/parse/key failures as no selection, stopping at the nearest manifest.
//! The embedded provider uses virtual source paths backed by the in-memory bundle.
//! No diagnostics or processes are launched here. Package compilation
//! receives these choices through `default_library_resolver`; standalone module commands can
//! install the same fallback into the shared setting. Provider identity, manifest availability,
//! and root selection are independent reports: a `src` fallback can exist without a recognized
//! manifest, and a recognized manifest can still be invalid when the resolver reads it. Compiler
//! setting access is best-effort: a poisoned setting lock reads as absent and ignores writes.

#[cfg(test)]
#[path = "library_test.rs"]
mod tests;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use radix::program::library::{EmbeddedCacheError, LibraryHomeKind, LibraryResolver};

use crate::package::embedded_runtime::stdlib_bundle;

pub(crate) fn install_stdlib_bundle() {
    #[cfg(feature = "mir-clif")]
    crate::package::clif_std::install();
    radix_program::stdlib_bundle::set_stdlib_bundle(stdlib_bundle());
}

/// Host-provided fallback, registered before command setup and never replaced.
static HOST_LIBRARY_HOME: OnceLock<PathBuf> = OnceLock::new();

/// Register a process-scoped default provider root for an embedding executable.
///
/// Call before configuring or dispatching a command. The directory must exist; relative paths
/// are made absolute at registration so later working-directory changes do not change its meaning.
/// CLI and nearest-manifest selections take precedence; absent those, this root takes precedence
/// over managed and embedded defaults. Embedded Norma remains a secondary fallback.
/// Invalid paths and every subsequent registration return an error without terminating the process.
/// A failed validation does not consume the one available registration.
pub fn set_host_library_home(home: PathBuf) -> Result<(), String> {
    if HOST_LIBRARY_HOME.get().is_some() {
        return Err("host library home is already registered".into());
    }
    let home = std::path::absolute(&home)
        .map_err(|error| format!("cannot resolve host library home: {error}"))?;
    if !home.is_dir() {
        return Err(format!(
            "host library home is not a directory: {}",
            home.display()
        ));
    }
    HOST_LIBRARY_HOME
        .set(home)
        .map_err(|_| "host library home is already registered".to_string())
}

fn host_library_home() -> Option<PathBuf> {
    HOST_LIBRARY_HOME.get().cloned()
}

/// Provider names the binary's doctor command reports even when no checkout is found.
///
/// This is a reporting inventory, not a restriction on providers accepted by the resolver.
pub const KNOWN_LIBRARIES: &[&str] = &["norma", "triga", "gradus", "tela", "pagina"];

/// How the primary library home was selected. The configured home — the `--library-home` flag or
/// manifest `[paths] library_home` — takes precedence; `norma:*` imports use the embedded Norma
/// when that home has no `norma/` checkout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibraryHomeSource {
    /// Taken from the shared configured setting or the host default. Shared settings are not
    /// validated here; this also covers an embedded home previously installed into that setting.
    Configured,
    /// Discovered directly by materializing the embedded runtime, not read from the setting.
    Embedded,
    /// Managed source libraries under the user's Faber home.
    Managed,
}

impl LibraryHomeSource {
    /// Return the lowercase provenance key used in doctor/report output.
    pub fn as_key(self) -> &'static str {
        match self {
            Self::Configured => "configured",
            Self::Embedded => "embedded",
            Self::Managed => "managed",
        }
    }
}

/// Resolved library home plus the provenance `faber doctor` reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedLibraryHome {
    /// Directory under which provider checkouts live, such as `<path>/norma`. A configured path may
    /// be missing or inaccessible; resolution checks it later.
    pub path: PathBuf,
    /// How this lookup obtained the path, not necessarily its original configuration source.
    pub source: LibraryHomeSource,
}

/// Identity derived from the import specifier's provider segment.
///
/// Never inspects a manifest: `norma` remains the built-in provider based on the import specifier,
/// even if its checkout contains `cista.toml` or `faber.toml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecifierIdentity {
    /// The exact provider segment `norma`, regardless of the checkout's manifest files.
    Builtin,
    /// Any other provider segment; this does not prove a package is available.
    Package,
}

impl SpecifierIdentity {
    /// Return the lowercase provider-identity key used in reports.
    pub fn as_key(self) -> &'static str {
        match self {
            Self::Builtin => "builtin",
            Self::Package => "package",
        }
    }
}

/// On-disk availability at a provider checkout. Presence only — never a parse of `cista.toml`; its
/// schema is not read here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibraryAvailability {
    /// A directory containing a file named `faber.toml`; wins if both manifests exist.
    FaberPackage,
    /// A directory with `cista.toml` but no `faber.toml`; contents are not validated.
    CistaSourcePackage,
    /// No provider directory or neither recognized manifest file, including metadata failures.
    NotFound,
}

impl LibraryAvailability {
    /// Return the kebab-case availability key used in reports.
    pub fn as_key(self) -> &'static str {
        match self {
            Self::FaberPackage => "faber-package",
            Self::CistaSourcePackage => "cista-source-package",
            Self::NotFound => "not-found",
        }
    }
}

/// Build a resolver from the ambient library home: the configured home (`--library-home` / `[paths]
/// library_home`), or the embedded `native/` (holds `norma/`).
///
/// Captures the current optional path; later changes to the shared setting do not update this
/// resolver. Dependency declarations and package locks are attached by package orchestration,
/// not by this constructor. This does not snapshot or validate provider checkout contents.
pub(crate) fn default_library_resolver() -> LibraryResolver {
    install_stdlib_bundle();
    if let Some(path) = radix::program::configured_library_home_setting() {
        let resolver = if radix::program::configured_library_home_is_managed() {
            LibraryResolver::new(path).with_home_kind(LibraryHomeKind::Managed)
        } else {
            LibraryResolver::new(path)
        };
        return with_embedded_norma_fallback(resolver);
    }
    if let Some(path) = host_library_home() {
        return with_embedded_norma_fallback(LibraryResolver::new(path));
    }
    if let Some(path) = managed_library_home() {
        return with_embedded_norma_fallback(
            LibraryResolver::new(path).with_home_kind(LibraryHomeKind::Managed),
        );
    }
    match try_embedded_library_home() {
        Ok(Some(path)) => LibraryResolver::new(path.clone()).with_norma_fallback_home(Some(path)),
        Ok(None) => LibraryResolver::with_optional_home(None),
        Err(err) => LibraryResolver::with_optional_home(None).with_embedded_cache_error(Some(err)),
    }
}

/// Add the virtual Norma home as a provider-specific fallback.
pub(crate) fn with_embedded_norma_fallback(resolver: LibraryResolver) -> LibraryResolver {
    match try_embedded_library_home() {
        Ok(home) => resolver.with_norma_fallback_home(home),
        Err(err) => resolver.with_embedded_cache_error(Some(err)),
    }
}

/// Whether this invocation resolves Norma from the compiler's bundled
/// distribution. A configured provider directory takes precedence as a whole,
/// so any override stays on the inline emission path.
pub(crate) fn uses_builtin_norma(library_home: Option<&Path>, input: &Path) -> bool {
    if library_home.is_some_and(|home| home.join("norma").exists()) {
        return false;
    }
    let Ok(package) = crate::package::discover_package(input) else {
        return false;
    };
    if package.manifest_backed {
        let Ok(manifest) = crate::package::read_manifest(&package.package_root.join("faber.toml"))
        else {
            return false;
        };
        // Locked dependencies and manifest-selected homes can override the
        // provider chosen by the ambient resolver.
        if manifest.dependencies.contains_key("norma")
            || manifest.dependencies.contains_key("faber")
            || manifest.paths.library_home.is_some()
        {
            return false;
        }
    }
    let resolver = library_home.map_or_else(default_library_resolver, |home| {
        with_embedded_norma_fallback(LibraryResolver::new(crate::package::absolutize_path(home)))
    });
    let Ok(Some(console)) = resolver.resolve("norma:console") else {
        return false;
    };
    is_builtin_norma_path(&console.interface_path, embedded_library_home().as_deref())
}

fn is_builtin_norma_path(path: &Path, embedded_home: Option<&Path>) -> bool {
    // Bundled resources can be represented by a virtual source path.
    if path == Path::new("<faber-embedded-stdlib>/norma/src/console.fab") {
        return true;
    }
    let Some(home) = embedded_home else {
        return false;
    };
    let expected = home.join("norma/src/console.fab");
    match (path.canonicalize(), expected.canonicalize()) {
        (Ok(actual), Ok(expected)) => actual == expected,
        _ => false,
    }
}

/// Resolve a provider-parent path, discarding provenance; `None` means no usable fallback. May
/// materialize the embedded runtime when the shared configured setting is absent.
#[cfg(test)]
pub(crate) fn default_library_home() -> Option<PathBuf> {
    resolved_library_home().map(|home| home.path)
}

/// Configure the process-wide library home for this run.
///
/// Precedence: `flag` (the `--library-home` CLI flag, made absolute against the current directory),
/// else the nearest `faber.toml`'s `[paths] library_home` walked up from `probe` (a directory, or a
/// file's parent; the current directory when `probe` is `None`). A relative manifest path is joined
/// onto the manifest directory. The registered host default is next. When nothing is chosen the
/// process-wide setting is left untouched.
///
/// The nearest manifest ends the walk even if it is unreadable, malformed, or lacks the key. These
/// failures are ignored; this is discovery, not full manifest validation. Failure to make the flag
/// absolute preserves its supplied path. No directory-existence check is performed. Callers must
/// coordinate this shared setting with concurrent compilations; it is not scoped to a resolver or
/// automatically restored after use. Absolute paths are not canonicalized: symlinks and `..`
/// retain their supplied spelling. A manifest string is used as-is, without trimming or rejecting
/// an empty value; an empty string therefore selects the manifest directory.
pub fn configure_library_home(flag: Option<&Path>, probe: Option<&Path>) {
    // A relative flag is relative to the working directory, and the library resolver needs an
    // absolute home: later steps resolve provider paths against other directories (a package root),
    // where `..` names another place.
    let chosen = flag
        .map(|flag| std::path::absolute(flag).unwrap_or_else(|_| flag.to_path_buf()))
        .or_else(|| manifest_library_home(probe))
        .or_else(host_library_home);
    if let Some(home) = chosen {
        radix::program::set_configured_library_home(Some(home));
    }
}

/// Configure embedded Norma for commands that use the standalone module import resolver.
///
/// The embedded home is always installed as the Norma-only secondary home. When no primary home
/// is configured, prefer the registered host default, then the managed home, then the embedded
/// home. Materialization failure is ignored; an existing configured home is kept. The unset check
/// and install are separate operations, not an atomic compare-and-set; the caller's policy
/// coordination must also cover this fallback step.
pub fn configure_embedded_library_home_if_unset() {
    install_stdlib_bundle();
    let embedded = embedded_library_home();
    radix::program::set_norma_fallback_library_home(embedded.clone());
    if radix::program::configured_library_home_setting().is_none() {
        if let Some(host) = host_library_home() {
            radix::program::set_configured_library_home(Some(host));
        } else if let Some(managed) = managed_library_home() {
            radix::program::set_managed_library_home(Some(managed));
        } else if let Some(embedded) = embedded {
            radix::program::set_configured_library_home(Some(embedded));
        }
    }
}

/// Re-resolve the process-wide library home for one input path.
///
/// `faber format` accepts several inputs, each potentially governed by a different manifest: every
/// file gets its own `[paths] library_home` instead of sharing the first input's. A file whose
/// manifest selects no home resets the setting (or selects the managed/embedded home when
/// `embedded_fallback` holds, matching a single-input run of the same gated command).
///
/// Does not retain an earlier CLI flag selection: callers that accept `--library-home` should use
/// [`reconfigure_library_home_for_input_with_override`] so an explicit flag wins over per-file
/// discovery. Reads manifests and may materialize cache files; failures act as no selection. As
/// with [`configure_library_home`], setting and compilation must be coordinated across threads.
pub fn reconfigure_library_home_for_input(probe: &Path, embedded_fallback: bool) {
    reconfigure_library_home_for_input_with_override(None, probe, embedded_fallback);
}

/// Re-resolve the process-wide library home for one input path, honoring an explicit CLI override.
///
/// Precedence matches [`configure_library_home`]: `flag` (made absolute against the current
/// directory), else the nearest manifest's `[paths] library_home` walked up from `probe`, else the
/// host default, else the managed home or embedded Norma home when `embedded_fallback` holds.
/// The Norma-only secondary home is updated from `embedded_fallback` so `norma:*` imports keep
/// working even when `flag` or the
/// manifest points to a directory without `norma/`.
pub fn reconfigure_library_home_for_input_with_override(
    flag: Option<&Path>,
    probe: &Path,
    embedded_fallback: bool,
) {
    install_stdlib_bundle();
    let embedded = embedded_fallback.then(embedded_library_home).flatten();
    radix::program::set_norma_fallback_library_home(embedded.clone());
    let explicit = flag
        .map(|flag| std::path::absolute(flag).unwrap_or_else(|_| flag.to_path_buf()))
        .or_else(|| manifest_library_home(Some(probe)))
        .or_else(host_library_home);
    if let Some(home) = explicit {
        radix::program::set_configured_library_home(Some(home));
    } else if let Some(managed) = embedded_fallback.then(managed_library_home).flatten() {
        radix::program::set_managed_library_home(Some(managed));
    } else {
        radix::program::set_configured_library_home(embedded);
    }
}

/// Stop at the nearest manifest, including one that selects no home or fails to parse. Looking
/// farther up would accidentally inherit a parent package's library policy.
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

/// The start directory of the manifest walk for a probe path: the probe itself when it names a
/// directory, else its parent.
///
/// The probe is made absolute first: a relative start (`.` from a subdirectory, `src/main.fab` at
/// the package root) has ancestors that stop at the empty path, so the walk never reaches a
/// manifest above the current directory.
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

/// Best-effort extraction of only `[paths].library_home`, not a full package validation. Relative
/// values remain anchored to the manifest directory; no canonicalization is required. The string
/// is not trimmed, expanded as a shell path, or required to name an existing directory.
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

/// Resolve the ambient provider-parent directory with provenance for doctor/check-library output.
///
/// A configured path wins unchanged, even if missing. Otherwise this may materialize the embedded
/// runtime cache. `None` means fallback materialization failed or did not yield `native/norma`. Does
/// not install the fallback into the shared setting or emit a diagnostic. This checks only the
/// fallback's directory shape: embedded cache reuse does not revalidate each source file.
pub fn resolved_library_home() -> Option<ResolvedLibraryHome> {
    if let Some(home) = configured_or_managed_library_home_with_source() {
        return Some(home);
    }
    embedded_library_home().map(|path| ResolvedLibraryHome {
        path,
        source: LibraryHomeSource::Embedded,
    })
}

/// Return a configured or existing managed home without materializing the embedded runtime.
/// A configured path wins even when it does not exist; `None` leaves embedded availability unknown.
pub fn configured_or_managed_library_home() -> Option<PathBuf> {
    configured_or_managed_library_home_with_source().map(|home| home.path)
}

fn configured_or_managed_library_home_with_source() -> Option<ResolvedLibraryHome> {
    if let Some(path) = radix::program::configured_library_home_setting() {
        let source = if radix::program::configured_library_home_is_managed() {
            LibraryHomeSource::Managed
        } else {
            LibraryHomeSource::Configured
        };
        return Some(ResolvedLibraryHome { path, source });
    }

    if let Some(path) = host_library_home() {
        return Some(ResolvedLibraryHome {
            path,
            source: LibraryHomeSource::Configured,
        });
    }
    managed_library_home().map(|path| ResolvedLibraryHome {
        path,
        source: LibraryHomeSource::Managed,
    })
}

/// Resolve the user's home directory from `HOME` (and `USERPROFILE` on Windows when `HOME` is unset or empty).
pub fn user_home_dir() -> Option<PathBuf> {
    user_home_dir_from(
        std::env::var_os("HOME").as_deref(),
        #[cfg(windows)]
        std::env::var_os("USERPROFILE").as_deref(),
        #[cfg(not(windows))]
        None,
    )
}

fn user_home_dir_from(
    home: Option<&std::ffi::OsStr>,
    userprofile: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    if let Some(value) = home.filter(|value| !value.is_empty()) {
        return Some(PathBuf::from(value));
    }
    userprofile
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// Managed library home, when already present.
///
/// Precedence:
/// 1. Running toolchain's `libraries/` (`<canon_exe_dir>/../libraries`)
/// 2. Active managed toolchain (`~/.faber/current/libraries`)
/// 3. Legacy flat `~/.faber/libraries`
fn managed_library_home() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok();
    let home = user_home_dir().filter(|dir| dir.is_absolute());
    managed_library_home_from(home.as_deref(), exe.as_deref())
}

/// Resolve the managed library home from explicit `home` and `exe` inputs.
#[must_use]
pub fn managed_library_home_from(home: Option<&Path>, exe: Option<&Path>) -> Option<PathBuf> {
    if let Some(exe) = exe
        && let Some(tc_root) = crate::package::toolchain::toolchain_root_from_exe(exe)
    {
        let tc_libs = tc_root.join("libraries");
        if tc_libs.is_dir() {
            return Some(tc_libs);
        }
    }
    let home = home?;
    let current_libs = home.join(".faber").join("current").join("libraries");
    if current_libs.is_dir() {
        return Some(current_libs);
    }
    let legacy_libs = home.join(".faber").join("libraries");
    legacy_libs.is_dir().then_some(legacy_libs)
}

/// Virtual home for the in-memory Norma provider.
fn try_embedded_library_home() -> Result<Option<PathBuf>, EmbeddedCacheError> {
    Ok(Some(PathBuf::from("<faber-embedded-stdlib>")))
}

/// Return the virtual home for the in-memory Norma provider.
fn embedded_library_home() -> Option<PathBuf> {
    try_embedded_library_home().ok().flatten()
}

/// Identity from the provider name in an import specifier (`norma:fs`).
///
/// Never inspects a manifest. Passing `faber.toml` / `cista.toml` metadata here would make identity
/// depend on checkout contents instead of the provider named by the import specifier. The caller
/// supplies just the provider segment, not the full `provider:module` text; matching is
/// case-sensitive and no spelling is rejected.
pub fn specifier_identity(provider: &str) -> SpecifierIdentity {
    if matches!(provider, "norma" | "faber") {
        SpecifierIdentity::Builtin
    } else {
        SpecifierIdentity::Package
    }
}

/// Classify a provider checkout by directory and manifest-file presence, without parsing either.
///
/// `faber.toml` wins over `cista.toml`. Missing paths and metadata failures yield
/// [`LibraryAvailability::NotFound`]; a recognized manifest proves presence, not valid contents.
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
/// Presence only — this does not parse `cista.toml`. `None` means the checkout has neither a Faber
/// manifest file nor a `src` directory (or metadata cannot be read). This can return a source
/// fallback even when [`library_availability`] reports `NotFound`: availability requires a
/// manifest, whereas this rule only needs a source directory. The returned enum describes the
/// selection rule, not a loaded or validated manifest and not the final source-root path.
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
    /// A `faber.toml` file selects the manifest-driven root; its contents are resolved elsewhere.
    FaberToml,
    /// No Faber manifest file exists, but `<provider_repo>/src` is a directory.
    SrcFallback,
}

impl LibraryRootRule {
    /// Return the root-rule label used in reports (`faber.toml` or `src-fallback`).
    pub fn as_key(self) -> &'static str {
        match self {
            Self::FaberToml => "faber.toml",
            Self::SrcFallback => "src-fallback",
        }
    }
}
