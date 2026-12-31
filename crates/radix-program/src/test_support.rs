//! Test-only package orchestration callbacks and temporary-directory ownership.
//!
//! Compiled only for this crate's tests, not exposed as a downstream fixture API.
//! These callbacks let tests exercise the real source-analysis and MIR paths
//! without importing product policy. They load workspace reader packs, configure
//! an optional `Config::library_home` while retaining the resolver's in-tree
//! library fallback, and attach manifest dependencies and lock entries. Strict
//! product manifest validation is skipped; compiler-view manifest and lock
//! parsing still happen in the resolver.
//!
//! With `package-mir`, the MIR callbacks supply a fixed test toolchain identity,
//! an empty device-manifest projection, no device section, and a binary-FMIR
//! target fallback. They do not reset the caller's compilation `device_mode`,
//! check backend availability, or construct an execution host.
//! Callback construction itself performs no I/O; invoking loaders/resolvers can
//! read files and return diagnostics. Temporary directories are created eagerly
//! and are removed by their owning guard on drop, subject to filesystem errors.
//! These are fixture policies, not a complete model of product execution policy;
//! callback contracts live in `analyze::AnalysisSeams` and `mir::MirSeams`.

use std::collections::BTreeMap;
use std::ops::Deref;
use std::path::{Path, PathBuf};

use radix_module::diagnostics::Diagnostic;
use radix_module::driver::Config;

use crate::analyze::AnalysisSeams;
use crate::discovery::PackageSpec;
use crate::library::{LibraryResolver, LockedLibraryPackage};
#[cfg(all(test, feature = "package-mir"))]
use crate::mir::{DeviceManifestConfig, MirSeams, PreparedPackageMir};

/// Serializes tests that observe the process-wide library cache-hit counters.
///
/// The portable-HIR and portable-MIR hit counters are global to this crate's test
/// binary, so every test that resets or asserts on either one holds this single
/// lock; separate locks would let two such tests run concurrently and steal hits.
pub static CACHE_HIT_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Load the explicit reader locale, the discovered manifest locale, or English.
///
/// `cli_locale = Some` is trimmed and used without discovery, including an empty
/// string. With `None`, build-layout discovery and manifest reads are best-effort:
/// failures are ignored and select `en`. Manifest locale text is used as stored.
/// File frontmatter is not inspected here; source loading passes any declared
/// frontmatter locale through the explicit argument.
///
/// Pack lookup starts at the workspace locale tree, not an installed product
/// layout. Locale text is joined as a path fragment without validation; fixture
/// callers must supply trusted identifiers, not paths intended to escape that
/// tree. Success always returns `Some(pack)`, never a pack-less success. Each
/// call loads afresh, without installing a global reader selection or cache.
///
/// # Errors
///
/// Returns a boxed lex-phase diagnostic when loading, inheritance resolution,
/// parsing, or validation of the selected pack fails. The diagnostic has no file
/// attachment; discovery/manifest failures are not returned through this channel.
/// This can therefore load English successfully after ignoring malformed package
/// metadata; a later compiler-view manifest read remains responsible for that error.
pub fn test_locale_pack(
    input: &Path,
    cli_locale: Option<&str>,
) -> Result<Option<radix_module::locale::LocalePack>, Box<Diagnostic>> {
    let locale = if let Some(locale) = cli_locale {
        locale.trim().to_owned()
    } else {
        crate::discovery::discover_build_layout(input)
            .ok()
            .map(|layout| layout.package_root.join(crate::MANIFEST_FILE))
            .filter(|path| path.is_file())
            .and_then(|path| crate::manifest::read_manifest(&path).ok())
            .and_then(|manifest| manifest.locale.locale.clone())
            .unwrap_or_else(|| "en".to_owned())
    };
    let path = radix_module::locale::workspace_locale_pack_path(&locale);
    let pack = radix_module::locale::LocalePack::from_toml_path(path).map_err(|err| {
        Box::new(
            Diagnostic::error(format!(
                "failed to load reader locale '{locale}' pack: {err}"
            ))
            .with_phase(radix_module::diagnostics::DiagnosticPhase::Lex),
        )
    })?;
    Ok(Some(pack))
}

/// Accept any package spec without product-specific validation or filesystem I/O.
///
/// Always returns `Ok(())`. This bypass does not prevent later compiler-view
/// manifest parsing from rejecting a malformed fixture.
pub fn accept_manifest(_spec: &PackageSpec) -> Result<(), Box<Diagnostic>> {
    Ok(())
}

/// Attach manifest dependency policy and lock-backed interfaces to a test resolver.
///
/// No manifest file means the config-rooted resolver is returned unchanged,
/// without consulting a standalone lock file. Otherwise the compiler-view
/// manifest and optional lock are read; lock entries take precedence over the
/// source-root fallback for a package's own provider. The fallback uses manifest
/// paths as parsed, joining them to `package_root` without discovering sources.
/// Lock diagnostics abort construction rather than silently resolving unlocked.
/// This does not perform the strict product-view validation skipped by
/// `accept_manifest`.
///
/// # Errors
///
/// Read, parse, or lock-index failures return diagnostics. A nonexistent manifest
/// is a successful manifestless fixture, not a construction error.
fn test_resolver_for_package(
    config: &Config,
    package_root: &Path,
) -> Result<LibraryResolver, Vec<Diagnostic>> {
    let resolver = test_library_resolver(config);
    let manifest_path = package_root.join(crate::MANIFEST_FILE);
    if !manifest_path.is_file() {
        return Ok(resolver);
    }
    let manifest = crate::manifest::read_manifest(&manifest_path).map_err(|diag| vec![*diag])?;
    let lock = crate::lockfile::read_lock(package_root).map_err(|diag| vec![*diag])?;
    let mut locked = BTreeMap::new();
    if let Some(lock) = lock.as_ref() {
        let lock_index =
            crate::lockfile::lock_index(&package_root.join(crate::lockfile::LOCK_FILE), lock)?;
        for package in lock_index.values() {
            locked.insert(
                package.name.clone(),
                LockedLibraryPackage {
                    name: package.name.clone(),
                    version: package.version.clone(),
                    interface_root: package.interface_root_path_for(package_root),
                },
            );
        }
    }
    // A package that declares `[library] provider = "X"` resolves its own
    // source root for `X:*` self-imports (a lock entry always wins).
    if let Some(library) = manifest.library.as_ref() {
        locked
            .entry(library.provider.clone())
            .or_insert_with(|| LockedLibraryPackage {
                name: manifest.package.name.clone(),
                version: manifest.package.version.clone(),
                interface_root: package_root.join(&manifest.paths.source),
            });
    }
    let aliases =
        crate::manifest::validate_dependencies_table(&manifest.dependencies, &manifest_path)
            .map_err(|diag| vec![*diag])?;
    let lock_dependencies = crate::manifest::lock_managed_dependencies(&manifest.dependencies);
    Ok(resolver
        .with_dependency_aliases(aliases)
        .with_package_lock(lock_dependencies, locked))
}

/// Assemble analysis callbacks using workspace packs and config-rooted libraries.
///
/// The returned function pointers own no fixture state and do no I/O until
/// called. Product manifest validation is replaced with `accept_manifest`;
/// resolver and locale-loading failures retain their ordinary diagnostic results.
/// Callers must still supply a config and input paths suitable for package
/// discovery; these callbacks do not create source fixtures or infer test roots.
pub fn test_analysis_seams() -> AnalysisSeams {
    // Build-time `praefixum` evaluation runs on the Cranelift JIT in this process. This crate
    // never links a `runtime/*` crate, so the product that does supplies its symbols and host
    // calls; registration is process-wide and repeated calls are ignored.
    #[cfg(all(test, feature = "mir-clif"))]
    faber_cli::package::register_clif_runtime();
    AnalysisSeams {
        locale_loader: test_locale_pack,
        manifest_validator: accept_manifest,
        resolver_for_package: test_resolver_for_package,
    }
}

// Package-MIR callbacks are absent when the test build omits `package-mir`.

/// Keep the explicitly enumerated MIR targets; otherwise choose clif.
///
/// The input path is deliberately ignored: no manifest target is consulted.
/// This is an allowlist of enum variants, not a compiled-backend availability
/// check, and the callback always returns `Ok`. Unlisted targets are replaced
/// even when they belong to another MIR route.
#[cfg(all(test, feature = "package-mir"))]
fn test_executed_lane_target(
    config: &Config,
    _input: &Path,
) -> Result<radix_module::codegen::Target, Box<radix_module::Diagnostic>> {
    use radix_module::codegen::Target;
    if matches!(
        config.target,
        Target::MirStepper
            | Target::MirWasm
            | Target::MirClif
            | Target::MirMetal
            | Target::MirScena
    ) {
        return Ok(config.target);
    }
    // Use the host-native route as the fixture fallback without requiring a
    // manifest target or selecting a device backend during analysis.
    Ok(radix_module::codegen::Target::MirClif)
}

/// Construct a resolver with only the caller's optional home configured.
///
/// `None` stores no configured home; the resolver's normal in-tree library
/// fallback is still available during resolution. This helper does not probe
/// the environment or filesystem while constructing the resolver.
fn test_library_resolver(config: &Config) -> LibraryResolver {
    if let Some(path) = config.library_home.as_ref() {
        return LibraryResolver::new(path.clone());
    }
    LibraryResolver::with_optional_home(None)
}

/// Create an empty interface cache forwarding target and compilation device mode.
///
/// `LibraryInterfaceCache::with_config` copies `config.target` and
/// `config.device_mode`, enables bodyless functions, and takes other settings
/// from `Config::default`, rather than cloning the full config. In particular,
/// configured reader packs and library-home paths are not copied into the cache.
/// Interfaces loaded later select reader packs through `test_locale_pack`.
#[cfg(all(test, feature = "package-mir"))]
fn test_library_cache_for_config(config: &Config) -> crate::library::LibraryInterfaceCache {
    crate::library::LibraryInterfaceCache::with_config(config).with_locale_loader(test_locale_pack)
}

/// Ignore the input's device-manifest settings and return an undeclared, empty config.
/// No manifest is read; inputs, selection, and step count remain at their defaults.
/// This does not override the driver's separately configured compilation device mode.
#[cfg(all(test, feature = "package-mir"))]
fn test_device_config_for_input(_input: &Path) -> Result<DeviceManifestConfig, Vec<Diagnostic>> {
    Ok(DeviceManifestConfig::default())
}

/// Omit device payloads from fixture images, regardless of the prepared MIR.
/// `Ok(None)` means no device section is serialized, not a failed computation.
#[cfg(all(test, feature = "package-mir"))]
fn test_device_section_builder(
    _prepared: &PreparedPackageMir<'_>,
    _lowered: &radix_mir_lower::lower::LoweredMirUnit<'_>,
    _diagnostic_path: &Path,
) -> Result<Option<radix_mir_fmir::FmirDeviceSection>, Vec<Diagnostic>> {
    Ok(None)
}

/// Assemble MIR callbacks with analysis fixtures and no device image payload.
///
/// Available only with `package-mir`. Uses `test_analysis_seams`, config-based
/// library caching, and the enumerated-target-or-binary-FMIR fixture policy.
/// The fixed `test-toolchain` version is recorded in images; decoding tests must
/// supply the same expected version for a compatible round trip. It is not the
/// product version. Constructing these callbacks neither prepares MIR nor does I/O.
#[cfg(all(test, feature = "package-mir"))]
pub fn test_mir_seams() -> MirSeams {
    MirSeams {
        analysis: test_analysis_seams(),
        executed_lane_target: test_executed_lane_target,
        library_cache_for_config: test_library_cache_for_config,
        device_config_for_input: test_device_config_for_input,
        device_section_builder: test_device_section_builder,
        toolchain_version: "test-toolchain",
    }
}

/// Own a temporary fixture directory while exposing its path ergonomically.
///
/// Dereferencing and `AsRef<Path>` borrow the same directory; conversion from
/// `&TestDir` to `PathBuf` copies only the path and does not extend its lifetime.
/// Dropping the guard asks `tempfile` to remove the tree; cleanup errors on drop
/// are not reported. Keep the guard alive while fixtures or output paths are used.
pub struct TestDir {
    /// The cleanup owner; borrowed paths and copied `PathBuf`s carry no such ownership.
    inner: tempfile::TempDir,
}

impl TestDir {
    /// Borrow the fixture directory path for the lifetime of this guard.
    /// Does not check that the directory has not been removed externally.
    pub fn path(&self) -> &Path {
        self.inner.path()
    }
}

impl Deref for TestDir {
    /// Expose path operations while keeping deletion responsibility in the guard.
    type Target = Path;

    /// Borrow the path without transferring or extending cleanup ownership.
    fn deref(&self) -> &Path {
        self.inner.path()
    }
}

impl AsRef<Path> for TestDir {
    /// Borrow the same path as `TestDir::path`; performs no filesystem probe.
    fn as_ref(&self) -> &Path {
        self.inner.path()
    }
}

impl From<&TestDir> for PathBuf {
    /// Copy only the pathname; the returned buffer may outlive the directory's guard.
    fn from(dir: &TestDir) -> PathBuf {
        dir.path().to_path_buf()
    }
}

impl std::fmt::Debug for TestDir {
    /// Format the fixture path, without inspecting directory contents or cleanup state.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("TestDir").field(&self.path()).finish()
    }
}

/// Create a uniquely suffixed fixture directory under the system temp root.
///
/// `label` is used verbatim in the `radix-program-{label}-` filename prefix
/// and should not contain path separators. The random suffix allows repeated
/// labels without deliberately sharing fixture storage. The returned guard owns
/// cleanup, including files later added beneath it; cleanup on drop is best-effort.
/// Moving the guard transfers that ownership, but copying its path does not.
/// This creates a directory but runs no tool.
///
/// # Panics
///
/// Panics if `tempfile` cannot create the directory, treating unavailable test
/// storage or an invalid prefix as fixture setup failure.
pub fn test_temp_dir(label: &str) -> TestDir {
    let inner = tempfile::Builder::new()
        .prefix(&format!("radix-program-{label}-"))
        .tempdir()
        .expect("create temp dir");
    TestDir { inner }
}
