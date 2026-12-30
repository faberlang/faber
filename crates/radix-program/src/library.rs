//! Provider-qualified library resolution and per-compilation interface state.
//!
//! This module maps import spellings to `.fab` sources, expands their library dependencies, and
//! caches syntax, analyzed modules, typed file interfaces, and provenance for consuming modules.
//! Local source imports belong to `import_graph`; parsing and semantic analysis use the ordinary
//! module driver, not a library-specific front end. Runtime delivery and tool invocation live
//! outside this module.
//!
//! Resolution prefers caller-supplied locked roots, refuses declared-but-unlocked dependencies,
//! then searches the configured home, an optional Norma-only fallback, and in-tree Norma.
//! Roots are not discovered from package-manager stores. A resolved path proves neither readable
//! source nor successful analysis: the cache performs those later checks. Non-provider imports
//! return `Ok(None)` so local resolution can handle them.
//!
//! Cache keys contain provider class, provider name, and ordered module segments, but not paths or
//! versions. Callers must keep their identity-to-source mapping, file contents, and locale policy
//! stable for the cache's lifetime. Each parse retains its own interner and peeled body; syntax
//! spans are byte offsets in that body. Analysis retains its matching HIR, arenas, and side tables.
//! Successful analysis installs the analyzed module, extracted interface, and import closure
//! together. Target and device policy belong to the cache, while reader locale belongs to each
//! library module independently of the consumer.
//!
//! Resolution probes directories and reads installed manifests; cache misses also read sources
//! and locale data. Failures return structured resolution errors or diagnostics, without rendering
//! or exiting. Import expansion returns no partial closure on error; analysis rejects re-entry.
//! Successful dependency entries can remain cached after a later failure. This module writes no
//! files and starts no processes; a caller-supplied locale loader can have its own effects.
//!
//! `analyze` supplies these facts to module import contracts; `file_interface` owns typed export
//! extraction. Package linking and lowering in `mir` consume the cached analyses with their arenas.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Caller-supplied package metadata and interface root for locked resolution.
///
/// The product normally derives this record from `faber.lock`; it may also supply a library's
/// own source root for self-imports. [`LibraryResolver`] uses the map key and `interface_root`,
/// not `name` or `version`, to resolve imports. It does not validate pins, normalize paths, or
/// discover a package-manager store. Callers must resolve roots against their package context
/// before supplying them; relative paths would otherwise be interpreted against process CWD.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockedLibraryPackage {
    /// Package metadata name; it need not equal the provider key used in the resolver map.
    pub name: String,
    /// Exact version metadata; callers must check dependency/lock consistency before setup.
    pub version: String,
    /// Directory under which resolution appends `<module_path>.fab`, without reading a manifest.
    pub interface_root: PathBuf,
}

/// Provider/module identity paired with its Faber interface-source path.
///
/// The path is source, not generated code or a runtime artifact. Resolver-produced records have
/// a nonempty provider and module path and an existing `.fab` path; existence alone does not
/// prove that the path is a regular file, is readable, or contains valid source. Public fields
/// and [`Self::new`] allow unchecked records. The cache keys by provider and segments, not path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedLibraryModule {
    /// Provider key from the import, such as `norma`; not necessarily the manifest package name.
    pub package: String,

    /// Provider spelling at the import site, before alias resolution.
    pub import_provider: String,

    /// Ordered `/`-separated segments, excluding the provider and `.fab` extension.
    /// Resolver-produced paths are nonempty; an unchecked empty vector has no terminal name.
    pub module_path: Vec<String>,

    /// Source path consumed by the cache, neither canonicalized nor made absolute here.
    pub interface_path: PathBuf,
}

impl ResolvedLibraryModule {
    /// Assemble an unchecked module identity and source path without I/O.
    ///
    /// Performs conversions only: empty names/segments, relative paths, and missing files are
    /// accepted. Callers bypassing [`LibraryResolver::resolve`] must establish the spelling and
    /// source-mapping invariants themselves before using the record with an interface cache.
    pub fn new(
        package: impl Into<String>,
        module_path: Vec<String>,
        interface_path: impl Into<PathBuf>,
    ) -> Self {
        let package = package.into();
        Self {
            import_provider: package.clone(),
            package,
            module_path,
            interface_path: interface_path.into(),
        }
    }

    fn with_import_provider(mut self, provider: &str) -> Self {
        self.import_provider = provider.to_owned();
        self
    }

    /// Borrow the last module segment, or `None` for an unchecked empty module path.
    ///
    /// Named-import alias validation compares against this segment, not a declared `regio` name.
    /// This accessor does not validate the segment or derive a name from `interface_path`.
    pub fn module_name(&self) -> Option<&str> {
        self.module_path.last().map(String::as_str)
    }
}

/// Structured refusal of a provider import, before source parsing or typechecking.
///
/// Carries lookup facts for `import_graph` to turn into a diagnostic at the import site. An error
/// is distinct from `Ok(None)`, which delegates non-library imports to local resolution. No
/// variant proves that the named provider is installed correctly or supported by a target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LibraryResolveError {
    /// The old built-in slash form was used for a Norma module.
    OldBuiltinNormaSpecifier {
        /// Original import specifier from source.
        specifier: String,

        /// Provider-qualified replacement.
        replacement: String,
    },

    /// The specifier is provider-shaped but malformed.
    ProviderSpecifierInvalid {
        /// Original import specifier from source.
        specifier: String,

        /// Targeted reason for the invalid shape.
        reason: String,
    },

    /// No searched home contains the provider directory, and a configured home is available
    /// for the diagnostic. This does not mean a compiled-in provider implementation is missing.
    ProviderUnknown {
        /// Original import specifier from source.
        specifier: String,

        /// Provider segment from the source specifier.
        provider: String,

        /// Configured library home used to label the failure, not every searched fallback root.
        library_home: PathBuf,
    },

    /// An installed provider has no usable manifest or `src/` fallback, or its manifest fails
    /// discovery, parsing, library-kind, or provider-name checks.
    InstalledManifestInvalid {
        /// Original import specifier from source.
        specifier: String,

        /// Provider package selected by the specifier.
        provider: String,

        /// Manifest path that failed validation.
        manifest_path: PathBuf,

        /// Targeted reason for the invalid package install.
        reason: String,

        /// Underlying diagnostic's issue key, when supplied by discovery or manifest parsing.
        /// `None` also covers checks made here, which have no underlying diagnostic.
        cause_issue: Option<Box<str>>,
    },

    /// A provider manifest's source root does not pass the directory existence probe.
    InstalledSourceRootMissing {
        /// Original import specifier from source.
        specifier: String,

        /// Provider package selected by the specifier.
        provider: String,

        /// Source root computed from the installed top-level manifest.
        source_root: PathBuf,
    },

    /// A provider package was named, but no matching interface exists.
    ModuleUnknown {
        /// Original import specifier from source.
        specifier: String,

        /// Provider package selected by the specifier.
        package: String,

        /// Module file expected for the import.
        expected_path: PathBuf,

        /// Sorted, extension-free module paths relative to the selected source root.
        /// Best-effort hints: unreadable directories/entries are skipped, so empty is not proof
        /// that the provider contains no modules.
        known_modules: Vec<String>,
    },

    /// Provider lookup found no directory and no explicit home was supplied to label the
    /// failure, even if the in-tree Norma fallback exists.
    LibraryHomeMissing {
        /// Original import specifier from source.
        specifier: String,

        /// Setup hint for the operator.
        hint: String,

        /// Cache directory and I/O error when unpacking the binary's embedded library failed.
        embedded_cache_error: Option<EmbeddedCacheError>,
    },

    /// Provider is declared in faber.toml but missing from faber.lock.
    LockedPackageMissing {
        /// Original import specifier from source.
        specifier: String,

        /// Provider package name.
        provider: String,

        /// Declared version pin. Resolution currently supplies `Some` for every such error;
        /// `None` is available for callers constructing the error without a known pin.
        version: Option<String>,
    },

    /// No provider directory was found, some dependencies were declared, and this non-`norma`
    /// provider is absent from them. Requires a configured home; otherwise home setup fails first.
    ProviderUndeclared {
        /// Original import specifier from source.
        specifier: String,

        /// Provider package name.
        provider: String,
    },

    /// An unscoped non-`norma` provider was imported against the managed library store without a
    /// matching `[dependencies]` alias in `faber.toml`.
    UnscopedManagedProvider {
        /// Original import specifier from source.
        specifier: String,

        /// Unscoped provider segment from the source specifier.
        provider: String,

        /// Module path segment from the source specifier.
        module_path: String,
    },
}

/// Failure recorded when extracting the binary's embedded library into its cache directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddedCacheError {
    /// Cache directory path that extraction attempted to create or write into.
    pub cache_dir: PathBuf,
    /// Underlying filesystem I/O error description.
    pub error: String,
}

/// Resolution policy for a [`LibraryResolver`]'s primary library home.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LibraryHomeKind {
    /// Explicit `--library-home <DIR>` or `[paths] library_home`: probes scoped
    /// `@<owner>/<pkg>`, `<owner>/<pkg>`, and matching flat `<pkg>` checkouts, while keeping
    /// unscoped flat `<name>` lookup for local dev checkouts.
    #[default]
    Explicit,
    /// Managed library cache (`~/.faber/libraries`): resolves scoped `@<owner>/<pkg>` (and
    /// package-local `[dependencies]` aliases) strictly under `<home>/@<owner>/<pkg>`, and
    /// refuses unscoped non-`norma` providers.
    Managed,
}

/// Resolve library spellings using explicit lock/dependency maps and library-home layout.
///
/// Locked map entries win unconditionally, even for undeclared providers or `norma`. A declared
/// provider without a lock entry fails rather than falling back. Providers search the configured
/// home. `norma` also searches its optional fallback and then in-tree `native/norma`. Scoped
/// providers search only the configured home. A provider found in the first matching home wins;
/// an invalid installation or missing module does not retry later homes. Dependency declarations
/// are not an allowlist for installed layouts.
///
/// The product owns lock validation and resolving configured roots. This resolver does not read
/// a lockfile or environment variables, fetch packages, or cache lookup results. Its answers also
/// depend on current filesystem contents and the build-time source-tree fallback. See
/// [`Self::resolve`] for the distinction between library errors and local-import delegation.
#[derive(Debug, Clone)]
pub struct LibraryResolver {
    /// Preferred home for provider directories; `None` omits this lookup.
    library_home: Option<PathBuf>,
    /// Whether `library_home` is the managed cache (`~/.faber/libraries`) or an explicit home.
    home_kind: LibraryHomeKind,
    /// Secondary source for `norma`, searched after the preferred home and before the source tree.
    norma_fallback_home: Option<PathBuf>,
    /// Embedded-library extraction failure, when ambient resolution failed to unpack the cache.
    embedded_cache_error: Option<EmbeddedCacheError>,
    #[cfg(test)]
    omit_in_tree_home: bool,
    /// Authoritative provider-keyed roots; validation and path context are the caller's duty.
    locked: BTreeMap<String, LockedLibraryPackage>,
    /// Manifest pins used to reject declared-but-unlocked providers before home lookup.
    declared: BTreeMap<String, String>,
    /// Package-local `[dependencies]` aliases (`alias -> "@<owner>/<pkg>"`).
    aliases: BTreeMap<String, String>,
}

impl LibraryResolver {
    /// Build a resolver with a preferred library home and empty dependency/lock maps.
    ///
    /// The in-tree Norma package remains a fallback for `norma` imports.
    /// Construction neither probes nor normalizes the supplied path. Use
    /// [`Self::with_package_lock`] to replace the empty maps.
    pub fn new(library_home: impl Into<PathBuf>) -> Self {
        Self {
            library_home: Some(library_home.into()),
            home_kind: LibraryHomeKind::Explicit,
            norma_fallback_home: None,
            embedded_cache_error: None,
            #[cfg(test)]
            omit_in_tree_home: false,
            locked: BTreeMap::new(),
            declared: BTreeMap::new(),
            aliases: BTreeMap::new(),
        }
    }

    /// Build a resolver with an optional preferred home and empty dependency/lock maps.
    ///
    /// `None` disables only this lookup, not the source-tree fallback or a separately set Norma
    /// fallback.
    /// Paths are stored as supplied without I/O; the product resolves user configuration first.
    #[must_use]
    pub fn with_optional_home(library_home: Option<PathBuf>) -> Self {
        Self {
            library_home,
            home_kind: LibraryHomeKind::Explicit,
            norma_fallback_home: None,
            embedded_cache_error: None,
            #[cfg(test)]
            omit_in_tree_home: false,
            locked: BTreeMap::new(),
            declared: BTreeMap::new(),
            aliases: BTreeMap::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn without_in_tree_home(mut self) -> Self {
        self.omit_in_tree_home = true;
        self
    }

    /// Set whether the primary library home uses explicit dev-checkout or managed cache rules.
    #[must_use]
    pub fn with_home_kind(mut self, home_kind: LibraryHomeKind) -> Self {
        self.home_kind = home_kind;
        self
    }

    /// Set the secondary source for built-in `norma` modules.
    ///
    /// It is searched only when the preferred home lacks a `norma/` provider, before the
    /// build-time source-tree fallback. A `norma/` in the preferred home shadows this path,
    /// including when that checkout lacks the requested module. Other providers never search it.
    #[must_use]
    pub fn with_norma_fallback_home(mut self, home: Option<PathBuf>) -> Self {
        self.norma_fallback_home = home;
        self
    }

    /// Preferred library home configured on this resolver, if any.
    #[must_use]
    pub fn library_home(&self) -> Option<&Path> {
        self.library_home.as_deref()
    }

    /// Whether [`Self::library_home`] uses explicit dev-checkout or managed store rules.
    #[must_use]
    pub fn home_kind(&self) -> LibraryHomeKind {
        self.home_kind
    }

    /// Secondary library home searched only for `norma:*` imports, if any.
    #[must_use]
    pub fn norma_fallback_home(&self) -> Option<&Path> {
        self.norma_fallback_home.as_deref()
    }

    /// Authoritative locked library packages configured on this resolver.
    #[must_use]
    pub(crate) fn locked_packages(&self) -> &BTreeMap<String, LockedLibraryPackage> {
        &self.locked
    }

    /// Declared dependency pins from `faber.toml`.
    #[must_use]
    pub(crate) fn declared_dependencies(&self) -> &BTreeMap<String, String> {
        &self.declared
    }

    /// Package-local `[dependencies]` aliases (`alias -> "@<owner>/<pkg>"`).
    #[must_use]
    pub(crate) fn dependency_aliases(&self) -> &BTreeMap<String, String> {
        &self.aliases
    }

    /// Active in-tree Norma fallback home, honoring test overrides.
    #[must_use]
    pub(crate) fn effective_in_tree_home(&self) -> Option<PathBuf> {
        #[cfg(test)]
        if self.omit_in_tree_home {
            return None;
        }
        in_tree_library_home()
    }

    /// Record an embedded-library cache extraction failure to surface if home resolution fails.
    ///
    /// When set, `norma` resolution does not fall back to the build-time source tree so an
    /// unwritable cache directory produces the same `LibraryHomeMissing` diagnostic in both
    /// checkout and installed builds.
    #[must_use]
    pub fn with_embedded_cache_error(mut self, error: Option<EmbeddedCacheError>) -> Self {
        self.embedded_cache_error = error;
        self
    }

    /// Replace package-local `[dependencies]` aliases (`alias -> "@<owner>/<pkg>"`).
    ///
    /// Any `norma` key is ignored defensively so the built-in standard library namespace cannot
    /// be shadowed even if a caller bypasses manifest validation.
    #[must_use]
    pub fn with_dependency_aliases(mut self, mut aliases: BTreeMap<String, String>) -> Self {
        aliases.remove("norma");
        aliases.remove("faber");
        self.aliases = aliases;
        self
    }

    /// Replace declared dependencies and locked interface roots, retaining the selected home.
    ///
    /// Map keys are provider spellings. `declared` values are manifest version pins used in
    /// missing-lock diagnostics; `locked` values provide the roots searched before any home.
    /// Empty maps remove prior declarations/locks. Every lock row is trusted, including rows
    /// absent from `declared`; callers must validate visibility, versions, and root context.
    /// No paths, manifests, pins, or map-key/metadata-name agreement are checked here.
    ///
    /// A declared-but-unlocked provider returns [`LibraryResolveError::LockedPackageMissing`]
    /// instead of falling back to a home installation.
    #[must_use]
    pub fn with_package_lock(
        mut self,
        declared: BTreeMap<String, String>,
        locked: BTreeMap<String, LockedLibraryPackage>,
    ) -> Self {
        self.declared = declared;
        self.locked = locked;
        self
    }

    /// Resolve an import spelling to an existing library-source path, if applicable.
    ///
    /// Relative `./` and `../` spellings and paths without `:` return `Ok(None)` for local
    /// resolution, except `norma/...`, which returns a replacement-spelling error. A claimed
    /// specifier must have one `:`, a nonempty provider, and nonempty `/`-separated module
    /// segments. Both provider and segments accept only ASCII alphanumerics, `_`, and `-`.
    /// These checks prevent lexical traversal but do not resolve symlinks or confine their targets.
    ///
    /// `Ok(Some(module))` records the provider, ordered segments, and `<module_path>.fab` under
    /// the chosen root. The final path is checked with `exists`, not `is_file`; reading, parsing,
    /// typechecking, and target admission happen later. Locked roots bypass installed manifests;
    /// home installations use their manifest source root or the manifestless `src/` fallback.
    ///
    /// # Effects
    ///
    /// Probes filesystem metadata, reads installed manifests through discovery and manifest
    /// parsing, and recursively lists `.fab` candidates for missing-module hints. Does not read
    /// interface source, mutate the resolver, write files, or start processes.
    ///
    /// # Errors
    ///
    /// Returns [`LibraryResolveError`] for legacy or malformed spellings, declared-but-unlocked
    /// providers, missing providers/home configuration, invalid installed manifests/source roots,
    /// or a missing module. Metadata probe failures can appear as missing paths; module hint
    /// collection is best-effort and does not replace the primary failure.
    pub fn resolve(
        &self,
        specifier: &str,
    ) -> Result<Option<ResolvedLibraryModule>, LibraryResolveError> {
        if specifier.starts_with("./") || specifier.starts_with("../") {
            return Ok(None);
        }

        if let Some(module_path) = specifier.strip_prefix("norma/") {
            return Err(LibraryResolveError::OldBuiltinNormaSpecifier {
                specifier: specifier.to_owned(),
                replacement: format!("norma:{module_path}"),
            });
        }

        let Some((raw_provider, module_path)) = specifier.split_once(':') else {
            return Ok(None);
        };

        validate_library_specifier(specifier, raw_provider, module_path)?;

        let segments = module_path.split('/').collect::<Vec<_>>();
        if !segments
            .iter()
            .all(|segment| is_valid_module_segment(segment))
        {
            return Err(LibraryResolveError::ProviderSpecifierInvalid {
                specifier: specifier.to_owned(),
                reason: "module path must not contain empty, dot, or dot-dot segments".to_owned(),
            });
        }

        // Package-local `[dependencies]` aliases map an unscoped name to a canonical scoped
        // provider (`@<owner>/<pkg>`). `faber` and `norma` are reserved built-in stdlib spellings
        // that resolve to the same canonical embedded standard library and are never aliased.
        let canonical_raw = if raw_provider == "faber" {
            "norma"
        } else {
            raw_provider
        };
        let provider = if canonical_raw != "norma" && !canonical_raw.starts_with('@') {
            self.aliases
                .get(canonical_raw)
                .map_or(canonical_raw, String::as_str)
        } else {
            canonical_raw
        };

        // A lock row is authoritative: a missing locked module must not silently select a
        // different installed version from a home. Version validation belongs to the caller.
        if let Some(locked) = self
            .locked
            .get(provider)
            .or_else(|| self.locked.get(raw_provider))
        {
            let interface_path = locked.interface_root.join(format!("{module_path}.fab"));
            if !interface_path.exists() {
                return Err(LibraryResolveError::ModuleUnknown {
                    specifier: specifier.to_owned(),
                    package: provider.to_owned(),
                    expected_path: interface_path,
                    known_modules: known_modules(&locked.interface_root),
                });
            }
            return Ok(Some(
                ResolvedLibraryModule::new(
                    provider,
                    segments
                        .iter()
                        .map(|segment| (*segment).to_owned())
                        .collect(),
                    interface_path,
                )
                .with_import_provider(raw_provider),
            ));
        }

        if let Some(version) = self
            .declared
            .get(provider)
            .or_else(|| self.declared.get(raw_provider))
        {
            return Err(LibraryResolveError::LockedPackageMissing {
                specifier: specifier.to_owned(),
                provider: provider.to_owned(),
                version: Some(version.clone()),
            });
        }

        // Managed `~/.faber/libraries` requires scoped `@<owner>/<pkg>` imports (or a matching
        // `[dependencies]` alias) for every non-`norma` library.
        if self.home_kind == LibraryHomeKind::Managed
            && provider != "norma"
            && !provider.starts_with('@')
        {
            return Err(LibraryResolveError::UnscopedManagedProvider {
                specifier: specifier.to_owned(),
                provider: raw_provider.to_owned(),
                module_path: module_path.to_owned(),
            });
        }

        // Explicit installations shadow the embedded library as a whole.
        let has_norma_home = self
            .library_home
            .iter()
            .chain(self.norma_fallback_home.iter())
            .any(|home| home.join("norma").is_dir());
        if provider == "norma"
            && !has_norma_home
            && let Some(bundle) = crate::stdlib_bundle::stdlib_bundle()
        {
            let module_path: Vec<String> = segments
                .iter()
                .map(|segment| (*segment).to_owned())
                .collect();
            let interface_path = crate::stdlib_bundle::virtual_norma_path(&module_path);
            if !bundle
                .modules
                .contains_key(module_path.as_slice().join("/").as_str())
            {
                return Err(LibraryResolveError::ModuleUnknown {
                    specifier: specifier.to_owned(),
                    package: provider.to_owned(),
                    expected_path: interface_path,
                    known_modules: bundle.modules.keys().cloned().collect(),
                });
            }
            return Ok(Some(
                ResolvedLibraryModule::new(provider, module_path, interface_path)
                    .with_import_provider(raw_provider),
            ));
        }

        // Search the preferred home, the configured Norma-only fallback, then the in-tree
        // `<repo>/native/norma`, even when embedded extraction failed.
        let in_tree_home = in_tree_library_home();
        #[cfg(test)]
        let in_tree_home = if self.omit_in_tree_home {
            None
        } else {
            in_tree_home
        };
        let found_repo = if let Some((owner, pkg)) = parse_scoped_provider(provider) {
            if self.home_kind == LibraryHomeKind::Managed {
                self.library_home
                    .as_ref()
                    .and_then(|home| find_scoped_repo_managed(home, owner, pkg))
            } else {
                self.library_home
                    .as_ref()
                    .and_then(|home| find_scoped_repo_explicit(home, owner, pkg, provider))
            }
        } else {
            let norma_fallback_home = if provider == "norma" {
                self.norma_fallback_home.as_ref()
            } else {
                None
            };
            self.library_home
                .iter()
                .chain(norma_fallback_home)
                .chain(in_tree_home.iter().filter(|_| provider == "norma"))
                .map(|home| home.join(provider))
                .find(|repo| repo.is_dir())
        };
        let Some(provider_repo) = found_repo else {
            if provider == "norma"
                && let Some(cache_err) = &self.embedded_cache_error
            {
                return Err(LibraryResolveError::LibraryHomeMissing {
                    specifier: specifier.to_owned(),
                    hint: embedded_cache_error_hint(cache_err),
                    embedded_cache_error: Some(cache_err.clone()),
                });
            }
            let library_home = self.library_home_missing(specifier)?;
            // Prefer the dependency-declaration diagnostic when the package
            // declares any legacy locked dependencies: the provider is missing because it
            // is undeclared, not because no home is configured. Norma is the
            // bundled provider and never needs declaring.
            if !self.declared.is_empty() && provider != "norma" && !provider.starts_with('@') {
                return Err(LibraryResolveError::ProviderUndeclared {
                    specifier: specifier.to_owned(),
                    provider: provider.to_owned(),
                });
            }
            return Err(LibraryResolveError::ProviderUnknown {
                specifier: specifier.to_owned(),
                provider: provider.to_owned(),
                library_home,
            });
        };

        let provider_root = installed_provider_source_root(specifier, provider, &provider_repo)?;
        let interface_path = provider_root.join(format!("{module_path}.fab"));
        if !interface_path.exists() {
            return Err(LibraryResolveError::ModuleUnknown {
                specifier: specifier.to_owned(),
                package: provider.to_owned(),
                expected_path: interface_path,
                known_modules: known_modules(&provider_root),
            });
        }

        Ok(Some(
            ResolvedLibraryModule::new(
                provider,
                segments
                    .iter()
                    .map(|segment| (*segment).to_owned())
                    .collect(),
                interface_path,
            )
            .with_import_provider(raw_provider),
        ))
    }

    /// Resolve an import occurring inside an already-resolved library module.
    ///
    /// A library installed under a scoped identity (`@<owner>/<pkg>`) may import its own sibling
    /// modules via its manifest `[library] provider` spelling (e.g. `gradus:tensor` inside
    /// `@faberlang/gradus`) or via its own `faber.toml` `[dependencies]` aliases. Those imports
    /// resolve in the library's own context while preserving the canonical package identity.
    pub fn resolve_from_library(
        &self,
        from_module: &ResolvedLibraryModule,
        specifier: &str,
    ) -> Result<Option<ResolvedLibraryModule>, LibraryResolveError> {
        if specifier.starts_with("./") || specifier.starts_with("../") {
            return resolve_relative_from_library(from_module, specifier);
        }
        if specifier.starts_with("norma/") {
            return self.resolve(specifier);
        }
        let Some((raw_provider, module_path)) = specifier.split_once(':') else {
            return Ok(None);
        };
        if crate::stdlib_bundle::embedded_norma_module(&from_module.interface_path).is_none()
            && !matches!(raw_provider, "norma" | "faber")
            && !raw_provider.starts_with('@')
            && let Some(lib_root) =
                radix_module::program::find_package_root(&from_module.interface_path)
            && let Ok(lib_manifest) =
                crate::manifest::read_manifest(&lib_root.join(crate::MANIFEST_FILE))
        {
            if lib_manifest
                .library
                .as_ref()
                .is_some_and(|library| library.provider == raw_provider)
            {
                validate_library_specifier(specifier, raw_provider, module_path)?;
                let segments = module_path.split('/').collect::<Vec<_>>();
                if !segments
                    .iter()
                    .all(|segment| is_valid_module_segment(segment))
                {
                    return Err(LibraryResolveError::ProviderSpecifierInvalid {
                        specifier: specifier.to_owned(),
                        reason: "module path must not contain empty, dot, or dot-dot segments"
                            .to_owned(),
                    });
                }
                let source_root = lib_root.join(&lib_manifest.paths.source);
                if !source_root.is_dir() {
                    return Err(LibraryResolveError::InstalledSourceRootMissing {
                        specifier: specifier.to_owned(),
                        provider: from_module.package.clone(),
                        source_root,
                    });
                }
                let interface_path = source_root.join(format!("{module_path}.fab"));
                if !interface_path.exists() {
                    return Err(LibraryResolveError::ModuleUnknown {
                        specifier: specifier.to_owned(),
                        package: from_module.package.clone(),
                        expected_path: interface_path,
                        known_modules: known_modules(&source_root),
                    });
                }
                return Ok(Some(ResolvedLibraryModule::new(
                    from_module.package.clone(),
                    segments
                        .iter()
                        .map(|segment| (*segment).to_owned())
                        .collect(),
                    interface_path,
                )));
            }
            let lib_aliases =
                crate::manifest::manifest_dependency_aliases(&lib_manifest.dependencies);
            if let Some(canonical) = lib_aliases.get(raw_provider) {
                return self.resolve(&format!("{canonical}:{module_path}"));
            }
        }
        self.resolve(specifier)
    }

    /// Return the configured home for an unsuccessful provider lookup, or a setup error.
    ///
    /// This labels the failure; it does not test home existence or return the in-tree fallback.
    /// Consequently, without an explicit home an absent provider reports `LibraryHomeMissing`
    /// even when a fallback home was searched.
    fn library_home_missing(&self, specifier: &str) -> Result<PathBuf, LibraryResolveError> {
        self.library_home.clone().ok_or_else(|| {
            // The embedded-cache error is attached only for `norma` in `resolve`
            // (which returns before calling this for that provider); a missing
            // non-norma home keeps the plain --library-home hint.
            LibraryResolveError::LibraryHomeMissing {
                specifier: specifier.to_owned(),
                hint: "pass --library-home <DIR> (or set [paths] library_home in faber.toml) to a directory containing provider repos, such as <home>/gradus/src (the faber binary embeds norma and needs no home for it)".to_string(),
                embedded_cache_error: None,
            }
        })
    }
}

/// Format an operator-facing setup hint naming the failed cache directory and `XDG_CACHE_HOME`.
fn embedded_cache_error_hint(cache_err: &EmbeddedCacheError) -> String {
    format!(
        "failed to extract embedded library into `{}` ({}); set `XDG_CACHE_HOME` to a writable directory or pass --library-home <DIR>",
        cache_err.cache_dir.display(),
        cache_err.error,
    )
}

/// Validate the provider alphabet and separator-level shape after `split_once(':')`.
///
/// The split establishes only the first separator. Rejecting further colons here prevents a
/// second provider-like suffix; per-segment module checks follow in `resolve`. This helper
/// retains the complete original spelling for diagnostics and performs no filesystem work.
fn validate_library_specifier(
    specifier: &str,
    provider: &str,
    module_path: &str,
) -> Result<(), LibraryResolveError> {
    if provider.is_empty() {
        return Err(LibraryResolveError::ProviderSpecifierInvalid {
            specifier: specifier.to_owned(),
            reason: "provider segment must not be empty".to_owned(),
        });
    }

    if provider.starts_with('@') {
        if parse_scoped_provider(provider).is_none() {
            return Err(LibraryResolveError::ProviderSpecifierInvalid {
                specifier: specifier.to_owned(),
                reason: "scoped provider must have the form `@<owner>/<pkg>` with valid owner and package segments".to_owned(),
            });
        }
    } else if !is_valid_provider_segment(provider) {
        return Err(LibraryResolveError::ProviderSpecifierInvalid {
            specifier: specifier.to_owned(),
            reason:
                "provider segment must contain only ASCII letters, numbers, underscore, or hyphen"
                    .to_owned(),
        });
    }

    if module_path.is_empty() {
        return Err(LibraryResolveError::ProviderSpecifierInvalid {
            specifier: specifier.to_owned(),
            reason: "module path segment must not be empty".to_owned(),
        });
    }

    if module_path.contains(':') {
        return Err(LibraryResolveError::ProviderSpecifierInvalid {
            specifier: specifier.to_owned(),
            reason: "library specifier must contain exactly one provider separator".to_owned(),
        });
    }

    Ok(())
}

/// Source-tree Norma fallback, anchored to the manifest directory recorded at compiler build
/// time rather than process CWD. Returns `None` when that directory no longer exists on disk.
/// The path is neither canonicalized nor an installed/embedded library lookup.
fn in_tree_library_home() -> Option<PathBuf> {
    let home = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native");
    home.is_dir().then_some(home)
}

/// The `.fab` source root of an installed provider repo.
///
/// A top-level `faber.toml` is authoritative: it must declare
/// `build.kind = "lib"`, a `[library]` whose `provider` matches the import,
/// and an existing `paths.source` directory. Repos without a manifest fall
/// back to `src/` so plain interface-only checkouts still resolve; anything
/// else is a setup diagnostic carrying the manifest-validation issue when
/// one exists.
fn installed_provider_source_root(
    specifier: &str,
    provider: &str,
    provider_repo: &Path,
) -> Result<PathBuf, LibraryResolveError> {
    let manifest_path = provider_repo.join("faber.toml");
    if !manifest_path.is_file() {
        let fallback = provider_repo.join("src");
        if fallback.is_dir() {
            return Ok(fallback);
        }
        return Err(LibraryResolveError::InstalledManifestInvalid {
            specifier: specifier.to_owned(),
            provider: provider.to_owned(),
            manifest_path,
            reason: "missing top-level faber.toml".to_owned(),
            cause_issue: None,
        });
    }

    crate::discovery::discover_package(provider_repo).map_err(|diag| {
        LibraryResolveError::InstalledManifestInvalid {
            specifier: specifier.to_owned(),
            provider: provider.to_owned(),
            manifest_path: manifest_path.clone(),
            cause_issue: diag.issue().map(Box::from),
            reason: diag.message,
        }
    })?;
    let manifest = crate::manifest::read_manifest(&manifest_path).map_err(|diag| {
        LibraryResolveError::InstalledManifestInvalid {
            specifier: specifier.to_owned(),
            provider: provider.to_owned(),
            manifest_path: manifest_path.clone(),
            cause_issue: diag.issue().map(Box::from),
            reason: diag.message,
        }
    })?;

    if manifest.build.kind != "lib" {
        return Err(LibraryResolveError::InstalledManifestInvalid {
            specifier: specifier.to_owned(),
            provider: provider.to_owned(),
            manifest_path,
            reason: "faber.toml build.kind must be \"lib\"".to_owned(),
            cause_issue: None,
        });
    }

    let Some(library) = manifest.library.as_ref() else {
        return Err(LibraryResolveError::InstalledManifestInvalid {
            specifier: specifier.to_owned(),
            provider: provider.to_owned(),
            manifest_path,
            reason: "faber.toml [library] is required".to_owned(),
            cause_issue: None,
        });
    };

    // Unscoped flat checkouts must declare matching `[library].provider`. Scoped installs
    // (`@<owner>/<pkg>`) are already keyed by owner and package on disk and may declare a short
    // provider segment such as `gradus` inside `faber.toml`.
    if parse_scoped_provider(provider).is_none() && library.provider != provider {
        return Err(LibraryResolveError::InstalledManifestInvalid {
            specifier: specifier.to_owned(),
            provider: provider.to_owned(),
            manifest_path,
            reason: format!(
                "faber.toml library.provider is `{}`, expected `{provider}`",
                library.provider
            ),
            cause_issue: None,
        });
    }

    let source_root = provider_repo.join(&manifest.paths.source);
    if !source_root.is_dir() {
        return Err(LibraryResolveError::InstalledSourceRootMissing {
            specifier: specifier.to_owned(),
            provider: provider.to_owned(),
            source_root,
        });
    }
    Ok(source_root)
}

/// Resolve a relative import inside a library module while confining the target to that
/// library's own source root.
///
/// WHY: Multi-file `library_home` packages (such as generated pure-Faber libraries) import
/// intra-package siblings via `./adts` or `./adapters/foo`, and nested submodules may reach
/// back up with `../adts`. Both lexical and canonical containment checks enforce the source
/// root boundary so escaping `../` paths and escaping symlinks stay rejected.
fn resolve_relative_from_library(
    from_module: &ResolvedLibraryModule,
    specifier: &str,
) -> Result<Option<ResolvedLibraryModule>, LibraryResolveError> {
    if crate::stdlib_bundle::embedded_norma_module(&from_module.interface_path).is_some() {
        return resolve_relative_embedded_norma(from_module, specifier);
    }
    if crate::source_files::is_proba_source_path(Path::new(specifier)) {
        return Err(LibraryResolveError::ProviderSpecifierInvalid {
            specifier: specifier.to_owned(),
            reason: ".proba files are test sources and cannot be imported".to_owned(),
        });
    }
    let Some(source_root) = library_source_root(from_module) else {
        return Ok(None);
    };
    let Some(parent) = from_module.interface_path.parent() else {
        return Ok(None);
    };

    let raw_candidate = parent.join(specifier);
    let norm_source_root = crate::paths::normalize_path(&source_root);
    let norm_raw = crate::paths::normalize_path(&raw_candidate);
    if !norm_raw.starts_with(&norm_source_root) {
        return Err(LibraryResolveError::ProviderSpecifierInvalid {
            specifier: specifier.to_owned(),
            reason: "relative import resolves outside library source root".to_owned(),
        });
    }

    let Some(target) = crate::import_graph::resolve_module_candidates(&raw_candidate) else {
        let expected_path = if norm_raw.extension().is_some() {
            norm_raw
        } else {
            norm_raw.with_extension("fab")
        };
        return Err(LibraryResolveError::ModuleUnknown {
            specifier: specifier.to_owned(),
            package: from_module.package.clone(),
            expected_path,
            known_modules: known_modules(&source_root),
        });
    };

    if crate::source_files::is_proba_source_path(&target) {
        return Err(LibraryResolveError::ProviderSpecifierInvalid {
            specifier: specifier.to_owned(),
            reason: ".proba files are test sources and cannot be imported".to_owned(),
        });
    }

    let canonical_source_root = std::fs::canonicalize(&source_root).map_err(|error| {
        LibraryResolveError::ProviderSpecifierInvalid {
            specifier: specifier.to_owned(),
            reason: format!("cannot canonicalize library source root: {error}"),
        }
    })?;
    let canonical_target = std::fs::canonicalize(&target).map_err(|error| {
        LibraryResolveError::ProviderSpecifierInvalid {
            specifier: specifier.to_owned(),
            reason: format!("cannot canonicalize relative import target: {error}"),
        }
    })?;
    if !canonical_target.starts_with(&canonical_source_root) {
        return Err(LibraryResolveError::ProviderSpecifierInvalid {
            specifier: specifier.to_owned(),
            reason: "relative import resolves outside library source root".to_owned(),
        });
    }

    let segments = relative_module_segments(&canonical_source_root, &canonical_target, specifier)?;
    Ok(Some(ResolvedLibraryModule::new(
        from_module.package.clone(),
        segments,
        target,
    )))
}

/// Resolve a relative import within the virtual standard library root.
fn resolve_relative_embedded_norma(
    from_module: &ResolvedLibraryModule,
    specifier: &str,
) -> Result<Option<ResolvedLibraryModule>, LibraryResolveError> {
    let root = Path::new(crate::stdlib_bundle::VIRTUAL_ROOT);
    let parent = from_module.interface_path.parent().unwrap_or(root);
    let target = crate::paths::normalize_path(&parent.join(specifier));
    let relative =
        target
            .strip_prefix(root)
            .map_err(|_| LibraryResolveError::ProviderSpecifierInvalid {
                specifier: specifier.to_owned(),
                reason: "relative import resolves outside library source root".to_owned(),
            })?;
    let relative = if relative.extension().is_some() {
        relative.to_path_buf()
    } else {
        relative.with_extension("fab")
    };
    let path = root.join(&relative);
    let Some(bundle) = crate::stdlib_bundle::stdlib_bundle() else {
        return Ok(None);
    };
    if crate::stdlib_bundle::embedded_norma_module(&path).is_none() {
        return Err(LibraryResolveError::ModuleUnknown {
            specifier: specifier.to_owned(),
            package: from_module.package.clone(),
            expected_path: path,
            known_modules: bundle.modules.keys().cloned().collect(),
        });
    }
    let segments = relative
        .with_extension("")
        .components()
        .map(|part| part.as_os_str().to_string_lossy().into_owned())
        .collect();
    Ok(Some(ResolvedLibraryModule::new(
        from_module.package.clone(),
        segments,
        path,
    )))
}

/// Recover the source root owning `from_module`.
///
/// Prefers matching `from_module.module_path` against the tail of `interface_path` so a
/// manifestless checkout nested under a consumer package never climbs into the consumer's
/// `faber.toml`. Falls back to `find_package_root` when `module_path` is empty (such as
/// fingerprint byte scans).
fn library_source_root(from_module: &ResolvedLibraryModule) -> Option<PathBuf> {
    if !from_module.module_path.is_empty()
        && let Some(root) = derive_source_root_from_module_path(
            &from_module.interface_path,
            &from_module.module_path,
        )
    {
        return Some(root);
    }
    let lib_root = radix_module::program::find_package_root(&from_module.interface_path)?;
    let lib_manifest = crate::manifest::read_manifest(&lib_root.join(crate::MANIFEST_FILE)).ok()?;
    let source_root = lib_root.join(&lib_manifest.paths.source);
    let norm_root = crate::paths::normalize_path(&source_root);
    let norm_file = crate::paths::normalize_path(&from_module.interface_path);
    (source_root.is_dir() && norm_file.starts_with(&norm_root)).then_some(source_root)
}

/// Strip matching trailing `module_path` segments from `interface_path` to find the source root.
fn derive_source_root_from_module_path(
    interface_path: &Path,
    module_path: &[String],
) -> Option<PathBuf> {
    let last = module_path.last()?;
    if interface_path.extension().and_then(|ext| ext.to_str()) != Some("fab") {
        return None;
    }
    let stem = interface_path.file_stem().and_then(|s| s.to_str())?;
    let mut cursor = interface_path.parent()?;
    let remaining = if stem == last.as_str() {
        &module_path[..module_path.len() - 1]
    } else if matches!(stem, "main" | "mod") {
        module_path
    } else {
        return None;
    };
    for segment in remaining.iter().rev() {
        if cursor.file_name().and_then(|name| name.to_str()) != Some(segment.as_str()) {
            return None;
        }
        cursor = cursor.parent()?;
    }
    cursor.is_dir().then(|| cursor.to_path_buf())
}

/// Derive validated provider-relative module segments from a canonicalized target inside
/// `canonical_source_root`.
fn relative_module_segments(
    canonical_source_root: &Path,
    canonical_target: &Path,
    specifier: &str,
) -> Result<Vec<String>, LibraryResolveError> {
    let relative = canonical_target
        .strip_prefix(canonical_source_root)
        .map_err(|_| LibraryResolveError::ProviderSpecifierInvalid {
            specifier: specifier.to_owned(),
            reason: "relative import resolves outside library source root".to_owned(),
        })?;
    if relative.extension().and_then(|ext| ext.to_str()) != Some("fab") {
        return Err(LibraryResolveError::ProviderSpecifierInvalid {
            specifier: specifier.to_owned(),
            reason: "relative library import must resolve to a .fab module".to_owned(),
        });
    }
    let stem_path = relative.with_extension("");
    let mut segments = Vec::new();
    for component in stem_path.components() {
        let std::path::Component::Normal(raw) = component else {
            return Err(LibraryResolveError::ProviderSpecifierInvalid {
                specifier: specifier.to_owned(),
                reason: "module path must not contain empty, dot, or dot-dot segments".to_owned(),
            });
        };
        let Some(segment) = raw.to_str() else {
            return Err(LibraryResolveError::ProviderSpecifierInvalid {
                specifier: specifier.to_owned(),
                reason: "module path segment must be valid UTF-8".to_owned(),
            });
        };
        if !is_valid_module_segment(segment) {
            return Err(LibraryResolveError::ProviderSpecifierInvalid {
                specifier: specifier.to_owned(),
                reason: "module path must not contain empty, dot, or dot-dot segments".to_owned(),
            });
        }
        segments.push(segment.to_owned());
    }
    if segments.is_empty() {
        return Err(LibraryResolveError::ProviderSpecifierInvalid {
            specifier: specifier.to_owned(),
            reason: "module path segment must not be empty".to_owned(),
        });
    }
    Ok(segments)
}

/// Accept only nonempty ASCII alphanumeric/underscore/hyphen module segments.
///
/// Separators and dot segments cannot redirect the lexical join; symlink containment is not
/// checked here. Keep the alphabet aligned with provider validation below.
fn is_valid_module_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && segment != ".."
        && segment
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-'))
}

/// Whether a provider spelling is nonempty and contains only ASCII alphanumerics, `_`, or `-`.
///
/// Digits and separators are accepted in the first position; whitespace, dots, Unicode letters,
/// slashes, and colons are rejected. This is a pure shape check, not installation or dependency
/// validation. Keep this alphabet aligned with manifest validation and module import resolution.
#[must_use]
pub fn is_valid_provider_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-'))
}

/// Whether an owner or package segment inside `@<owner>/<pkg>` is valid.
///
/// Accepts nonempty ASCII alphanumerics, `_`, `-`, and `.`, rejecting `.`, `..`, or any `..`
/// substring to prevent path traversal.
#[must_use]
pub fn is_valid_scoped_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && segment != ".."
        && !segment.contains("..")
        && segment
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
}

/// Parse a scoped library provider (`@<owner>/<pkg>`) into `(owner, pkg)`.
#[must_use]
pub fn parse_scoped_provider(provider: &str) -> Option<(&str, &str)> {
    let rest = provider.strip_prefix('@')?;
    let (owner, pkg) = rest.split_once('/')?;
    if pkg.contains('/') {
        return None;
    }
    (is_valid_scoped_segment(owner) && is_valid_scoped_segment(pkg)).then_some((owner, pkg))
}

/// Whether `provider` is either a valid unscoped provider segment or a valid `@<owner>/<pkg>`.
#[must_use]
pub fn is_valid_provider(provider: &str) -> bool {
    if provider.starts_with('@') {
        parse_scoped_provider(provider).is_some()
    } else {
        is_valid_provider_segment(provider)
    }
}

/// Deterministic, injective identifier segment for a scoped library package (`@<owner>/<pkg>`).
///
/// Returns `None` for unscoped providers (`norma` and legacy flat checkouts). Escapes `_`, `-`,
/// and `.` losslessly so distinct scopes (such as `@foo/util` vs `@bar/util` or `@a-b/c` vs
/// `@a_b/c`) never collide and never emit raw `@` or `/`.
#[must_use]
pub fn scoped_package_module_segment(package: &str) -> Option<String> {
    let (owner, pkg) = parse_scoped_provider(package)?;
    let mut out = String::from("__pkg_");
    encode_scoped_ident_part(owner, &mut out);
    out.push_str("_s_");
    encode_scoped_ident_part(pkg, &mut out);
    Some(out)
}

/// Losslessly encode an owner or package segment into `[A-Za-z0-9_]`.
fn encode_scoped_ident_part(part: &str, out: &mut String) {
    for ch in part.chars() {
        match ch {
            '_' => out.push_str("_u"),
            '-' => out.push_str("_h"),
            '.' => out.push_str("_d"),
            other => out.push(other),
        }
    }
}

/// Managed cache lookup: strictly `<home>/@<owner>/<pkg>`.
fn find_scoped_repo_managed(home: &Path, owner: &str, pkg: &str) -> Option<PathBuf> {
    let scoped = home.join(format!("@{owner}")).join(pkg);
    scoped.is_dir().then_some(scoped)
}

/// Explicit library-home lookup: `<home>/@<owner>/<pkg>`, `<home>/<owner>/<pkg>`, then
/// `<home>/<pkg>` when `<home>/<pkg>/faber.toml` exists and matches `<pkg>` or `@<owner>/<pkg>`.
fn find_scoped_repo_explicit(
    home: &Path,
    owner: &str,
    pkg: &str,
    canonical: &str,
) -> Option<PathBuf> {
    let at_scoped = home.join(format!("@{owner}")).join(pkg);
    if at_scoped.is_dir() {
        return Some(at_scoped);
    }
    let owner_scoped = home.join(owner).join(pkg);
    if owner_scoped.is_dir() {
        return Some(owner_scoped);
    }
    let flat = home.join(pkg);
    if flat.is_dir() && flat_checkout_matches_scoped(&flat, pkg, canonical) {
        return Some(flat);
    }
    None
}

/// Verify `<home>/<pkg>/faber.toml` exists and declares `package.name` or `library.provider`
/// matching `<pkg>` or `@<owner>/<pkg>`.
fn flat_checkout_matches_scoped(repo: &Path, pkg: &str, canonical: &str) -> bool {
    let manifest_path = repo.join(crate::MANIFEST_FILE);
    if !manifest_path.is_file() {
        return false;
    }
    let Ok(manifest) = crate::manifest::read_manifest(&manifest_path) else {
        return false;
    };
    manifest.package.name == pkg
        || manifest
            .library
            .as_ref()
            .is_some_and(|library| library.provider == pkg || library.provider == canonical)
}

/// Sorted, extension-free `.fab` candidates relative to a provider root, for corrective hints.
///
/// Unreadable directories/entries are skipped; paths use `/` separators and lossy Unicode
/// conversion. The list is not filtered through specifier validation and is not an export map.
fn known_modules(provider_root: &Path) -> Vec<String> {
    let mut modules = Vec::new();
    collect_fab_modules(provider_root, provider_root, &mut modules);
    modules.sort();
    modules
}

/// Best-effort recursive hint collector; directory/entry read errors cannot mask the import
/// failure it decorates. `is_dir` follows symlinks, so this assumes an acyclic directory layout;
/// it does not track visited directories or enforce confinement to the provider root.
fn collect_fab_modules(root: &Path, dir: &Path, modules: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_fab_modules(root, &path, modules);
            continue;
        }

        if path.extension().and_then(|ext| ext.to_str()) != Some("fab") {
            continue;
        }

        let Ok(relative) = path.strip_prefix(root) else {
            continue;
        };
        let mut module = relative
            .with_extension("")
            .to_string_lossy()
            .replace('\\', "/");
        if module.starts_with('/') {
            module.remove(0);
        }
        modules.push(module);
    }
}

// ── Library interface cache, expansion, and provenance ─────────────────────

use std::collections::BTreeSet;
use std::fs;
use std::hash::{Hash, Hasher};

use radix_module::diagnostics::Diagnostic;
use radix_module::driver::{
    AnalyzeRequest, AnalyzedModule, Config, ModuleImportContract, PackageKernelTemplateAdmissions,
    Session, analyze_source_with_kernel_template_admissions, peel_raw_source,
    source_load_diagnostic,
};
use radix_module::file_interface::FileInterface;
use radix_module::hir::{
    DefId, HirItemKind, LibraryBinding, LibraryIdentity, LibraryItem, LibraryItemKind,
    LibraryProvider,
};
use radix_module::lexer::{Interner, Span, Symbol};
use radix_module::parser;
use radix_module::program::program_export_surface;
use radix_module::semantic::passes::visibility_annotation::{
    VisibilityTier, has_private_visibility_annotation,
};
use radix_module::syntax::{Expr, ExprKind, Program, StmtKind, Visibility, Visitor, walk_expr};

use crate::import_graph::{
    inner_library_import_unresolved_diagnostic, library_import_binding,
    library_import_kind_diagnostic, library_resolve_diagnostic,
};
use crate::{LibraryImportBinding, PackageFile};
use radix_module::diagnostics::DiagnosticConvert;

/// One non-explicitly-private interface declaration represented in the provenance registry.
/// Importability is determined separately by the export surface, not by presence of this row.
struct LibraryInterfaceItem {
    /// Source spelling used as an item/provenance lookup key; not proof the item is exported.
    exported_name: String,
    /// Declaration kind, mapped onto the registry's kind vocabulary.
    kind: LibraryItemKind,
    /// Whether calls to this item can fail (declared or host-stream shape).
    is_failable: bool,
    /// Async callable fact from an already-cached typed interface; false if unavailable.
    is_async: bool,
}

/// One cached discovery parse and its lazily installed semantic results.
///
/// A successful read installs the peeled body, syntax, owning interner, and reader pack only.
/// `analysis` and `file_interface` remain `None` until analysis and interface extraction both
/// succeed; `expanded_imports` is installed with them. Failed analysis leaves the parse reusable.
/// The mutable-analysis callback can subsequently change analysis without rebuilding its peers.
struct CachedLibraryInterface {
    /// Identity of the exact source read for this entry.
    source_path: PathBuf,
    source_hash: String,
    /// Peeled Faber body (frontmatter removed): the source every cached
    /// fact derives from, and the mapping source for body-relative spans.
    peeled_body: String,
    /// Parsed top-level statements of the interface.
    program: Program,
    /// Symbols of `program`, for resolving names during interface scans.
    interner: Interner,
    /// Full driver analysis, filled on demand.
    analysis: Option<AnalyzedModule>,
    /// Extracted file interface (exports), filled together with `analysis`.
    file_interface: Option<FileInterface>,
    /// Shared provider-carriage handle derived lazily from `analysis`.
    provider_unit: Option<radix_module::driver::CarriedProviderUnit>,
    /// Authored `(import_path, binding)` pairs for direct non-target imports, used to populate
    /// `ProviderUnit.nested` in memory without inflating `analysis.provider_units`.
    direct_imports: Vec<(String, LibraryImportBinding)>,
    /// Dependencies-first closure including this module; empty before analysis is installed.
    expanded_imports: Vec<LibraryImportBinding>,
    /// Reader pack chosen from this file's frontmatter, its package manifest, or default `en`.
    /// Successful reads store `Some`, so later driver analysis uses the same reader surface.
    /// The optional representation is accepted by session construction but is not a pending load.
    locale_pack: Option<radix_module::locale::LocalePack>,
    /// Merged `[routes]` aliases from the library's `faber.toml` and this file's frontmatter.
    route_aliases: BTreeMap<String, String>,
}

/// Comparable identity: provider-class tag (`norma`/built-in = 0, other/package = 1), provider
/// spelling, and ordered module segments. Paths and versions deliberately do not participate;
/// the caller must not map one identity to different source files while reusing the cache.
pub(crate) type LibraryIdentityKey = (u8, String, Vec<String>);

/// Product callback for loading a library interface's declared reader locale.
///
/// Receives the interface-source path as package context and an optional requested reader id.
/// Library loading currently calls it only with a trimmed, nonempty `Some(id)`, selected from
/// file frontmatter first, then the module package's `[reader] locale`.
/// Other package-source consumers of this callback may pass `None` for a product-selected id.
/// The callback owns pack lookup/validation and may read files. Library loading never uses the
/// consuming package's locale.
///
/// `Ok(Some(pack))` supplies the pack used for both discovery parsing and driver analysis;
/// the cache does not recheck its id. In the library cache, `Ok(None)` asks for the module driver's
/// default `en` pack via a fresh default config, as does having no locale declaration. It does
/// not request a pack-free Latin read. Default-pack lookup does not use this callback. No
/// attached callback for a declared locale is an error, not an implicit default.
///
/// # Errors
///
/// Returns the loader's boxed diagnostic unchanged when locale selection or loading fails;
/// callers unbox it into their diagnostic result. The callback must reject an unusable declared
/// locale rather than returning a different reader language.
pub type LocaleLoader =
    fn(&Path, Option<&str>) -> Result<Option<radix_module::locale::LocalePack>, Box<Diagnostic>>;

/// Caller-owned memo of library discovery parses and on-demand analyzed interfaces.
///
/// Entries use provider/module identity, not source path, version, consumer alias, or file
/// timestamps. Keep the resolver mapping, source/manifest/pack contents, and loader behavior
/// stable for the entire compilation; there is no invalidation or automatic freshness check.
/// The cache retains a syntax parse and its interner separately from the analyzed unit,
/// which comes from a validated bundle or a driver reparse and owns its HIR and arenas.
/// Reading syntax or an export surface alone does not establish typechecked input.
///
/// Analysis uses the selected target/device mode and each library's reader pack, allowing
/// bodyless signatures. A re-entry set rejects unfinished recursive analysis. Successful
/// analysis, typed file interface, and dependency closure are installed together; ordinary
/// failures can leave parsed entries and completed dependencies available for another query.
/// [`with_library_cached_analysis_mut`] permits later mutation without rebuilding derived facts.
///
/// `Default` selects the default driver policy and no locale callback. See [`Self::with_config`]
/// for copied policy and [`Self::with_locale_loader`] before loading declared locales. Cache
/// population reads files and returns diagnostics; construction does not load interface source.
pub struct LibraryInterfaceCache {
    /// Loaded interfaces by identity key.
    entries: BTreeMap<LibraryIdentityKey, CachedLibraryInterface>,
    /// Consumer analysis config with provider diagnostics capped and bodyless interfaces enabled.
    /// Reader packs are installed per module rather than inherited from the consumer.
    analysis_config: Config,
    /// Whether the consumer policy permits reuse of producer-neutral HIR.
    #[cfg(feature = "hir-fhir")]
    bundle_policy_neutral: bool,
    /// Successfully loaded `hir` bundles by canonical root, so a bundle is decoded once per
    /// compilation rather than once per module resolved into it. A failed load is a miss, not
    /// an entry. Decoding is policy-independent; admission policy is applied by the caller, and
    /// the entries follow the same stable-input assumptions as `entries`.
    #[cfg(feature = "hir-fhir")]
    bundles: BTreeMap<PathBuf, radix_module::hir::package::LoadedHirPackage>,
    /// Product reader loader; absence rejects a declared locale but still permits default `en`.
    locale_loader: Option<LocaleLoader>,
    /// Modules whose `analyze_cached_library_interface` frame is live.
    /// Re-entry before `file_interface` is stored would restart analysis of
    /// the same key and never terminate.
    analyzing: BTreeSet<LibraryIdentityKey>,
    /// Modules whose nested provider units are currently being resolved.
    resolving_provider: BTreeSet<LibraryIdentityKey>,
}

impl Default for LibraryInterfaceCache {
    /// Construct empty state using the module driver's default target/device policy and no
    /// locale callback, equivalent to `with_config(&Config::default())`.
    fn default() -> Self {
        Self::with_config(&Config::default())
    }
}

impl LibraryInterfaceCache {
    /// Build an empty cache using the consumer's analysis policy. Library readers are
    /// resolved per module and provider diagnostics remain capped.
    #[must_use]
    pub fn with_config(config: &Config) -> Self {
        let analysis_config = Self::normalize_analysis_config(config);
        Self {
            entries: BTreeMap::new(),
            #[cfg(feature = "hir-fhir")]
            bundle_policy_neutral: crate::fhir::bundle_analysis_policy_is_neutral(config),
            #[cfg(feature = "hir-fhir")]
            bundles: BTreeMap::new(),
            analysis_config,
            locale_loader: None,
            analyzing: BTreeSet::new(),
            resolving_provider: BTreeSet::new(),
        }
    }

    /// Refresh the analysis policy carried by a parse-only cache returned from package loading.
    ///
    /// Discovery parses do not depend on post-manifest `route_aliases` or `import_path_templates`,
    /// so retaining `entries` avoids re-reading and re-parsing every imported library module.
    pub(crate) fn update_config(&mut self, config: &Config) {
        self.analysis_config = Self::normalize_analysis_config(config);
        #[cfg(feature = "hir-fhir")]
        {
            self.bundle_policy_neutral = crate::fhir::bundle_analysis_policy_is_neutral(config);
        }
    }

    fn normalize_analysis_config(config: &Config) -> Config {
        let mut analysis_config = config
            .clone()
            .with_bodyless_functions()
            .with_diagnostic_policy(radix_module::driver::DiagnosticPolicy::capped(
                radix_module::driver::CapLevel::Allow,
            ));
        analysis_config.locale_pack = None;
        analysis_config.route_aliases.clear();
        analysis_config.locale_pack_explicit = false;
        analysis_config
    }

    /// Replace the product reader-locale callback without loading a pack.
    ///
    /// Install this before any interface is loaded. Existing entries are not invalidated or
    /// reparsed when the callback changes; declared locales use [`LocaleLoader`]'s contract.
    #[must_use]
    pub fn with_locale_loader(mut self, loader: LocaleLoader) -> Self {
        self.locale_loader = Some(loader);
        self
    }

    /// Borrow the analysis config used when parsing and checking library interfaces.
    #[must_use]
    pub fn analysis_config(&self) -> &Config {
        &self.analysis_config
    }

    /// Borrow the bundle rooted at `root`, loading and retaining it on first use.
    ///
    /// A root that cannot be canonicalized or whose bundle fails to load is a miss and is
    /// retried on the next lookup; only successful loads are retained.
    #[cfg(feature = "hir-fhir")]
    fn loaded_bundle(
        &mut self,
        root: &Path,
    ) -> Option<&radix_module::hir::package::LoadedHirPackage> {
        let root = root.canonicalize().ok()?;
        if !self.bundles.contains_key(&root) {
            #[cfg(test)]
            LIBRARY_BUNDLE_LOADS.with(|loads| loads.set(loads.get() + 1));
            let package = crate::fhir::load_bundle(&root).ok()?;
            self.bundles.insert(root.clone(), package);
        }
        self.bundles.get(&root)
    }

    /// Whether the relevant analysis policy and locale-callback address match for reuse.
    ///
    /// This checks analysis policy only, not entries, resolver roots, source freshness, or the
    /// callback's external state. Equal callback addresses are not proof of byte-identical
    /// results. Callers must also preserve the cache's stable-input assumptions.
    pub(crate) fn analyzes_like(&self, other: &Self) -> bool {
        #[cfg(feature = "hir-fhir")]
        if self.bundle_policy_neutral != other.bundle_policy_neutral {
            return false;
        }
        self.analysis_config.target == other.analysis_config.target
            && self.analysis_config.device_mode == other.analysis_config.device_mode
            && self.analysis_config.target_explicit == other.analysis_config.target_explicit
            && self.analysis_config.cross_module_numeric_specialize
                == other.analysis_config.cross_module_numeric_specialize
            && self.analysis_config.locale_root == other.analysis_config.locale_root
            && self.analysis_config.library_home == other.analysis_config.library_home
            && self.analysis_config.library_home_managed
                == other.analysis_config.library_home_managed
            && self.analysis_config.norma_fallback_home == other.analysis_config.norma_fallback_home
            && self.analysis_config.locale_pack_loader.is_none()
            && other.analysis_config.locale_pack_loader.is_none()
            && self.analysis_config.edition == other.analysis_config.edition
            && self.analysis_config.edition_explicit == other.analysis_config.edition_explicit
            && self.analysis_config.complexity_budget == other.analysis_config.complexity_budget
            && self.analysis_config.kernel_complexity_budget
                == other.analysis_config.kernel_complexity_budget
            && self.analysis_config.header_comment_budget
                == other.analysis_config.header_comment_budget
            && self.analysis_config.deny_kernel_tiers == other.analysis_config.deny_kernel_tiers
            && self.analysis_config.deterministic_kernels
                == other.analysis_config.deterministic_kernels
            && self.analysis_config.providers_none == other.analysis_config.providers_none
            && self.analysis_config.keep_authored_constants
                == other.analysis_config.keep_authored_constants
            && self.analysis_config.import_path_templates
                == other.analysis_config.import_path_templates
            && self.analysis_config.identity_library_member_surfaces
                == other.analysis_config.identity_library_member_surfaces
            && self.analysis_config.defer_imported_praefixum
                == other.analysis_config.defer_imported_praefixum
            && self.analysis_config.preserve_imported_param_access_markers
                == other.analysis_config.preserve_imported_param_access_markers
            && self.analysis_config.lint_annotation_bindings
                == other.analysis_config.lint_annotation_bindings
            && !self.analysis_config.has_explicit_target_bindings()
            && !other.analysis_config.has_explicit_target_bindings()
            && match (self.locale_loader, other.locale_loader) {
                (Some(left), Some(right)) => std::ptr::fn_addr_eq(left, right),
                (None, None) => true,
                _ => false,
            }
    }
}

#[cfg(test)]
thread_local! {
    /// Test counter: one `(target, library identity)` record per library
    /// interface analysis performed on this thread.
    pub(crate) static LIBRARY_ANALYSIS_LOG: std::cell::RefCell<Vec<(String, String)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Library units served from a fresh `+++ sexp hir` section, for tests that must observe a hit.
#[cfg(feature = "hir-fhir")]
static HIR_SECTION_CACHE_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Read and reset the `+++ sexp hir` library cache-hit counter.
#[cfg(feature = "hir-fhir")]
#[doc(hidden)]
pub fn take_hir_section_cache_hits() -> usize {
    HIR_SECTION_CACHE_HITS.swap(0, std::sync::atomic::Ordering::SeqCst)
}

#[cfg(all(test, feature = "hir-fhir"))]
thread_local! {
    /// Test counter: bundle loads attempted on this thread.
    pub(crate) static LIBRARY_BUNDLE_LOADS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Clone a loaded package file's peeled body for module-driver analysis.
///
/// `file.source` must already be the body paired with the file's parse and source mapping.
/// Neither resolver nor cache is consulted or modified, and no imports are inlined or files
/// read. An empty source produces an empty string; library interfaces use cache analysis instead.
///
/// # Errors
///
/// Currently always succeeds. The `Result` preserves the package per-file analysis call shape.
pub fn analysis_source_for_file(
    file: &PackageFile,
    _library_resolver: &LibraryResolver,
    _library_cache: &mut LibraryInterfaceCache,
) -> Result<String, Diagnostic> {
    Ok(file.source.clone())
}

/// Build a spelling-keyed visibility map from a library's cached syntax and public re-exports.
///
/// Direct `Public` and `Internal` declarations retain their tiers; unmarked and `Privata` names
/// are absent for non-conflicting visibility annotations. A `publica` library import contributes
/// its namespace at `Public` and recursively contributes `alias.member` names with the child's
/// tiers. Access across package seams remains a semantic-analysis check. The map owns its sorted
/// names; an empty map means no recognized exports, not an empty or typechecked module. Later
/// insertions replace colliding keys.
///
/// Callers must first establish an acyclic import closure with [`expand_library_imports`] and
/// reject its errors: this recursive surface traversal has no cycle guard. The query loads
/// missing parses and resolves imports (including non-public imports before filtering), but does
/// not run typechecking or mutate the cached syntax's default import names.
///
/// # Errors
///
/// Returns a diagnostic for source/frontmatter/reader/parse failures or failed library import
/// resolution/binding, including failures in modules traversed through public imports.
pub fn library_interface_export_surface(
    import: &LibraryImportBinding,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<BTreeMap<String, VisibilityTier>, Diagnostic> {
    let cached = load_cached_library_interface(&import.module, library_cache)?;
    let mut surface = program_export_surface(&cached.program, &cached.interner);
    for child in public_library_imports(import, library_resolver, library_cache)? {
        surface.insert(child.binding.clone(), VisibilityTier::Public);
        for (child_member, tier) in
            library_interface_export_surface(&child, library_resolver, library_cache)?
        {
            surface.insert(format!("{}.{}", child.binding, child_member), tier);
        }
    }
    Ok(surface)
}

/// Supply a library declaration surface using the export-only import boundary.
///
/// Delegates to [`library_interface_export_surface`], including its acyclic-graph precondition,
/// cache effects, re-export names, and visibility tiers. Unlike local-source declaration maps,
/// unmarked and `Private` declarations are omitted. Consumers therefore diagnose such names as
/// missing exports rather than as present but inaccessible declarations. Empty means no known
/// importable declarations; it is not an analysis-success marker.
///
/// # Errors
///
/// Returns the same load, reader, parse, and import-resolution diagnostics as the export query.
pub fn library_interface_declaration_surface(
    import: &LibraryImportBinding,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<BTreeMap<String, VisibilityTier>, Diagnostic> {
    library_interface_export_surface(import, library_resolver, library_cache)
}

/// Human-facing module label for diagnostics: the last segment, or the provider key for an
/// unchecked empty path. This is not a globally unique label or a declared region name.
fn library_module_label(import: &LibraryImportBinding) -> String {
    import
        .module
        .module_name()
        .map_or_else(|| import.module.package.clone(), str::to_owned)
}

/// Comparable cache key of a library identity (see `LibraryIdentityKey`).
pub(crate) fn library_identity_key(identity: &LibraryIdentity) -> LibraryIdentityKey {
    match &identity.provider {
        LibraryProvider::Builtin(package) => (0, package.clone(), identity.module_path.clone()),
        LibraryProvider::Package(package) => (1, package.clone(), identity.module_path.clone()),
    }
}

/// Make a deterministic fallback definition handle for an imported item absent from local HIR.
///
/// Hashes the provider spelling, ordered module segments, exported name, and item kind with
/// `DefaultHasher`, retaining 31 bits and setting the companion/high bit. This stays outside
/// the ordinary local allocator's low-half range, but is not allocated by a companion allocator.
/// The interface path, version, and consumer alias do not affect the result.
///
/// Identical inputs give identical handles within a compiler build; persistence across compiler
/// or standard-library versions is not promised. Distinct hashes can collide in the low 31 bits
/// and collisions are not checked, including collisions with other companion-range definitions
/// or the `DefId::INVALID` sentinel. Prefer an actual analyzed definition id when available.
/// This function only constructs a registry key: it neither creates a HIR definition nor
/// verifies uniqueness.
#[must_use]
pub fn synthetic_library_item_def_id(
    module: &ResolvedLibraryModule,
    exported_name: &str,
    kind: &LibraryItemKind,
) -> DefId {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    module.package.hash(&mut hasher);
    module.module_path.hash(&mut hasher);
    exported_name.hash(&mut hasher);
    kind.hash(&mut hasher);
    DefId(0x8000_0000 | ((hasher.finish() & 0x7fff_ffff) as u32))
}

/// Target-neutral identity string for a re-exported library module:
/// `<package>:<segment>/<segment>`, matching Faber's provider import grammar.
///
/// Contains no Rust crate names, `::` separators, or target identifier
/// sanitization; target consumers derive their own path syntax downstream.
fn library_reexport_identity(module: &ResolvedLibraryModule) -> String {
    format!("{}:{}", module.package, module.module_path.join("/"))
}

/// Parse a target-neutral `<package>:<segment>/<segment>` re-export identity.
///
/// Returns `None` for empty packages, missing or repeated `:` separators
/// (including Rust `::` paths), or empty path segments.
#[must_use]
pub fn parse_library_reexport_identity(target: &str) -> Option<LibraryIdentity> {
    let (package, module_part) = target.split_once(':')?;
    if package.is_empty() || module_part.contains(':') {
        return None;
    }
    let module_path = if module_part.is_empty() {
        Vec::new()
    } else {
        let segments: Vec<String> = module_part.split('/').map(str::to_owned).collect();
        if segments.iter().any(String::is_empty) {
            return None;
        }
        segments
    };
    let provider = if package == "norma" {
        LibraryProvider::Builtin(package.to_owned())
    } else {
        LibraryProvider::Package(package.to_owned())
    };
    Some(LibraryIdentity {
        provider,
        module_path,
    })
}

/// Borrow the package/provider spelling carried by a target-neutral [`LibraryIdentity`].
fn library_identity_package(identity: &LibraryIdentity) -> &str {
    match &identity.provider {
        LibraryProvider::Builtin(package) | LibraryProvider::Package(package) => package.as_str(),
    }
}

/// Derive a generated-Rust module path strictly from target-neutral library identity.
///
/// Uses `linked_crate` (sanitized) when provided, otherwise `crate` with scoped
/// package prefixes from [`library_identity_module_segments`].
#[must_use]
pub fn rust_library_module_path(identity: &LibraryIdentity, linked_crate: Option<&str>) -> String {
    let mut path = match linked_crate {
        Some(crate_name) => rust_ident(crate_name),
        None => String::from("crate"),
    };
    let segments = if linked_crate.is_some() {
        identity.module_path.clone()
    } else {
        library_identity_module_segments(identity)
    };
    for segment in &segments {
        path.push_str("::");
        path.push_str(&rust_ident(segment));
    }
    path
}

/// Derive a generated-Rust item path strictly from a target-neutral [`LibraryItem`].
///
/// Only functions carry a generated call path today; type-like items return
/// `None` and keep declaration-local handling.
#[must_use]
pub fn rust_library_item_path(item: &LibraryItem, linked_crate: Option<&str>) -> Option<String> {
    if item.kind != LibraryItemKind::Function {
        return None;
    }
    let mut path = rust_library_module_path(&item.identity, linked_crate);
    path.push_str("::");
    path.push_str(&item.exported_name);
    Some(path)
}

/// Derive a generated-Rust namespace path from a neutral `reexports` entry.
///
/// Returns `None` when `target` is not a valid target-neutral
/// `<package>:<segment>/<segment>` identity.
#[must_use]
pub fn rust_library_reexport_path(
    target: &str,
    linked_library_crates: Option<&BTreeMap<String, String>>,
) -> Option<String> {
    let identity = parse_library_reexport_identity(target)?;
    let package = library_identity_package(&identity);
    let linked_crate = linked_library_crates
        .and_then(|map| map.get(package))
        .map(String::as_str);
    Some(rust_library_module_path(&identity, linked_crate))
}

/// Sanitize a Faber name for use as a Rust path segment.
fn rust_ident(name: &str) -> String {
    // Shared with package module path emission so call paths match `pub mod` trees.
    crate::modules::sanitize_rust_module_ident(name)
}

/// Expansion state of the transitive-import walk.
struct TransitiveLibraryWalk {
    /// Finished modules, dependencies-first.
    ordered: Vec<LibraryImportBinding>,
    /// Identities already appended to `ordered`.
    seen: BTreeSet<LibraryIdentityKey>,
    /// Identity and authored provider → first namespace binding used for it.
    seen_bindings: BTreeMap<(LibraryIdentityKey, String), String>,
    /// Identities on the active DFS path.
    visiting: BTreeSet<LibraryIdentityKey>,
    /// Active path labels, for the cycle diagnostic.
    stack: Vec<String>,
    /// Set the moment a cycle is reported; stops the walk early.
    cycle_detected: bool,
}

/// Expand direct imports to a dependencies-first, identity-deduplicated library closure.
///
/// Includes each direct module itself after its dependencies, preserving input/source traversal
/// order among otherwise independent modules. The first encountered binding represents each
/// provider/module identity; distinct namespace aliases for that identity are an error, even
/// through a different parent, except for the two built-in stdlib provider spellings.
/// Selective lookup keys are not aliases. Cycles are reported with
/// the active traversal labels.
///
/// Appends diagnostics to the caller's existing vector. Any error in that vector, including one
/// present before this call, makes the returned closure empty. Empty also represents no direct
/// imports, so callers must inspect diagnostics to distinguish success from refusal. Warnings
/// alone do not suppress a closure. Bindings/spans retain their originating module's context.
///
/// # Effects
///
/// Resolves and loads/parses reachable non-target library imports through the cache, including
/// default-name discovery. It does not typecheck them. Completed parses and any emitted
/// diagnostics remain available on failure; no partial closure is returned.
pub fn expand_library_imports(
    direct: &[LibraryImportBinding],
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    diagnostics: &mut Vec<Diagnostic>,
) -> Vec<LibraryImportBinding> {
    let mut walk = TransitiveLibraryWalk {
        ordered: Vec::new(),
        seen: BTreeSet::new(),
        seen_bindings: BTreeMap::new(),
        visiting: BTreeSet::new(),
        stack: Vec::new(),
        cycle_detected: false,
    };

    for import in direct {
        visit_transitive_library_import(
            import,
            library_resolver,
            library_cache,
            &mut walk,
            diagnostics,
        );
    }

    // A closure with a missing edge is unusable, even when an earlier caller supplied the
    // error: downstream surface construction must not treat incomplete reachability as success.
    if walk.cycle_detected || diagnostics.iter().any(Diagnostic::is_error) {
        Vec::new()
    } else {
        walk.ordered
    }
}

/// Remove and return the first error diagnostic, leaving any later ones in
/// place.
fn take_first_error(diagnostics: &mut Vec<Diagnostic>) -> Option<Diagnostic> {
    let index = diagnostics.iter().position(Diagnostic::is_error)?;
    Some(diagnostics.remove(index))
}

/// DFS step of `expand_library_imports`.
///
/// Post-order: a module is appended to `ordered` only after all of its own
/// library imports, which is what makes the result dependencies-first.
/// `visiting` carries the active path for cycle reporting; `seen` and
/// `seen_bindings` carry the finished set for dedup and alias-conflict
/// detection. Once a cycle is found the walk unwinds without doing more
/// work — the cycle diagnostic is the answer.
fn visit_transitive_library_import(
    import: &LibraryImportBinding,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    walk: &mut TransitiveLibraryWalk,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if walk.cycle_detected {
        return;
    }

    let identity = library_identity(&import.module);
    let key = library_identity_key(&identity);
    let module_label = library_module_label(import);

    if walk.visiting.contains(&key) {
        let mut cycle = walk.stack.clone();
        cycle.push(module_label);
        diagnostics.push(
            crate::package_diagnostic_error(format!(
                "library import cycle detected: {}",
                cycle.join(" -> ")
            ))
            .with_file(import.module.interface_path.display().to_string())
            .with_arg("issue", "library_import_cycle")
            .with_arg("cycle", cycle.join(" -> "))
            .with_span(import.import_span),
        );
        walk.cycle_detected = true;
        return;
    }

    if !import.selective {
        // `faber:` and `norma:` are two supported stdlib spellings. Keep their
        // consumer aliases distinct without relaxing conflicts for other providers.
        let provider = if import.module.package == "norma" {
            &import.module.import_provider
        } else {
            &import.module.package
        };
        let binding_key = (key.clone(), provider.clone());
        if let Some(existing) = walk.seen_bindings.get(&binding_key)
            && existing != &import.binding
        {
            diagnostics.push(
                    crate::package_diagnostic_error(format!(
                        "library module `{module_label}` is imported under conflicting aliases `{existing}` and `{}`",
                        import.binding
                    ))
                    .with_file(import.module.interface_path.display().to_string())
                    .with_arg("issue", "library_conflicting_aliases")
                    .with_arg("module", module_label.clone())
                    .with_arg("existing_alias", existing.clone())
                    .with_arg("alias", import.binding.clone())
                    .with_span(import.import_span),
                );
        }
        walk.seen_bindings
            .entry(binding_key)
            .or_insert_with(|| import.binding.clone());
    }

    if walk.seen.contains(&key) {
        return;
    }

    walk.visiting.insert(key.clone());
    walk.stack.push(module_label);

    let (inner_imports, _) =
        library_imports_for_module(&import.module, library_resolver, library_cache, diagnostics);
    for inner in &inner_imports {
        visit_transitive_library_import(inner, library_resolver, library_cache, walk, diagnostics);
        if walk.cycle_detected {
            walk.stack.pop();
            walk.visiting.remove(&key);
            return;
        }
    }

    walk.stack.pop();
    walk.visiting.remove(&key);
    walk.seen.insert(key.clone());
    walk.ordered.push(import.clone());
}

/// Select a library's own reader pack: nonempty trimmed file frontmatter, then the package's
/// declared reader id, then `None` for the driver's default `en` lookup at parse time.
///
/// A non-string frontmatter value is an error; empty text instead permits manifest selection.
/// The consumer's reader configuration is deliberately ignored so libraries and consumers can
/// use different reader languages without changing one another's parse.
fn resolve_library_interface_locale_pack(
    module: &ResolvedLibraryModule,
    frontmatter: Option<&radix_module::driver::FileFrontmatter>,
    locale_loader: Option<LocaleLoader>,
) -> Result<Option<radix_module::locale::LocalePack>, Diagnostic> {
    match frontmatter.and_then(radix_module::driver::FileFrontmatter::locale_result) {
        Some(Err(())) => Err(crate::package_diagnostic_error(
            "frontmatter 'locale' key must be a string",
        )
        .with_file(module.interface_path.display().to_string())
        .with_arg("issue", "frontmatter_locale_type")),
        Some(Ok(locale)) if !locale.trim().is_empty() => {
            load_library_locale_pack(locale_loader, &module.interface_path, Some(locale.trim()))
        }
        Some(Ok(_)) | None => match library_declared_reader_locale(&module.interface_path) {
            Some(locale) => {
                load_library_locale_pack(locale_loader, &module.interface_path, Some(&locale))
            }
            // The library declares no locale: the caller reads the interface
            // under the no-locale default (`en`).
            None => Ok(None),
        },
    }
}

/// Load a selected reader id through the product callback, unboxing its diagnostic.
///
/// A missing callback is an error: silently reading a declared language with another pack
/// would misinterpret keywords. A callback's `Ok(None)` still requests default-pack lookup.
fn load_library_locale_pack(
    locale_loader: Option<LocaleLoader>,
    interface_path: &Path,
    locale: Option<&str>,
) -> Result<Option<radix_module::locale::LocalePack>, Diagnostic> {
    let Some(loader) = locale_loader else {
        return Err(crate::package_diagnostic_error(format!(
            "library interface `{}` declares reader locale `{}` but no locale-pack loader is available",
            interface_path.display(),
            locale.unwrap_or_default()
        ))
        .with_file(interface_path.display().to_string()));
    };
    loader(interface_path, locale).map_err(|err| *err)
}

/// Load the reader an interface that declares no locale at all reads under: `en`.
///
/// The product callback owns the pack source an installed binary ships, so asking it with no
/// locale id resolves `en` from that set without a configured language-pack root; the bare
/// driver default only reaches a development checkout's `locale/` tree. A callback that supplies
/// no pack leaves the driver's default lookup in place, and without a callback there is no
/// product pack source, so that lookup also decides. Callback errors are reported rather than
/// replaced by another reader language.
fn default_library_interface_pack(
    module: &ResolvedLibraryModule,
    library_cache: &LibraryInterfaceCache,
) -> Result<radix_module::locale::LocalePack, Diagnostic> {
    if let Some(loader) = library_cache.locale_loader
        && let Some(pack) = loader(&module.interface_path, None).map_err(|err| *err)?
    {
        return Ok(pack);
    }
    radix_module::driver::default_code_pack(&library_cache.analysis_config)
        .map_err(|diagnostic| *diagnostic)
}

/// Best-effort package reader-id lookup for an interface path.
///
/// Discovery and manifest-read failures are swallowed here and become `None`, as do missing,
/// empty, or whitespace-only declarations. No product or consuming-package default is read;
/// the parse seam subsequently loads `en` when no declared pack is supplied.
fn library_declared_reader_locale(interface_path: &Path) -> Option<String> {
    let spec = crate::discovery::discover_package(interface_path).ok()?;
    let manifest_path = crate::frontmatter::manifest_path_for_spec(&spec)?;
    let manifest = crate::manifest::read_manifest(&manifest_path).ok()?;
    manifest
        .locale
        .locale
        .map(|locale| locale.trim().to_owned())
        .filter(|locale| !locale.is_empty())
}

/// Read UTF-8 source, peel frontmatter, resolve the reader, and retain a discovery parse.
///
/// All cached syntax spans are byte offsets in `peeled_body`, not the raw file. The resolved
/// pack is retained so later driver analysis reads the same surface, although it reparses the
/// body. Bodyless functions are permitted here and in analysis; this does not establish that
/// any target implementation exists. No semantic results are installed at this stage.
///
/// I/O, peeling, reader, and parse failures return diagnostics. Only the first parse error's
/// message is included in the package parse failure; the recovered program is not cached.
fn read_and_parse_library_interface(
    module: &ResolvedLibraryModule,
    library_cache: &LibraryInterfaceCache,
) -> Result<CachedLibraryInterface, Diagnostic> {
    let embedded = crate::stdlib_bundle::embedded_norma_module(&module.interface_path);
    let raw_source = match embedded {
        Some(unit) => unit.source.clone(),
        None => fs::read_to_string(&module.interface_path)
            .map_err(|err| Diagnostic::io_error(&module.interface_path, &err))?,
    };
    let display_name = module.interface_path.display().to_string();
    let peeled = peel_raw_source(&display_name, &raw_source)
        .map_err(|error| source_load_diagnostic(&display_name, &error))?;
    let locale_pack = resolve_library_interface_locale_pack(
        module,
        peeled.frontmatter.as_ref(),
        library_cache.locale_loader,
    )?;
    // With no declared locale the interface reads the no-locale default (`en`).
    // The resolved pack is cached so interface analysis reads the same surface.
    let mut locale_pack = match locale_pack {
        Some(pack) => pack,
        None => default_library_interface_pack(module, library_cache)?,
    };
    if embedded.is_some() {
        crate::stdlib_bundle::merge_norma_locale(&mut locale_pack).map_err(|err| {
            crate::package_diagnostic_error(radix_module::locale::format_locale_pack_load_error(
                &err,
            ))
            .with_file(module.interface_path.display().to_string())
        })?;
    }
    // Library interfaces may declare bodyless function signatures whose
    // bodies a linked target manifest supplies, so the parse here allows
    // them (the analysis config is set up to match).
    let tokens = radix_module::lexer::lex_with_locale_pack(peeled.body, &locale_pack);
    let parse = parser::parse_with_options(
        tokens,
        parser::ParseOptions {
            allow_bodyless_functions: true,
            ..parser::ParseOptions::default()
        },
    );
    if !parse.success() {
        let mut message = format!(
            "library interface `{}` failed to parse",
            module.interface_path.display()
        );
        if let Some(err) = parse.errors.first() {
            let diagnostic = Diagnostic::from_parse_error(&display_name, peeled.body, err);
            message.push_str(": ");
            message.push_str(&diagnostic.message);
        }
        return Err(crate::package_diagnostic_error(message)
            .with_file(module.interface_path.display().to_string()));
    }

    let Some(program) = parse.program else {
        return Err(crate::package_diagnostic_error(
            "successful library interface parse result missing program",
        )
        .with_file(module.interface_path.display().to_string()));
    };

    let mut route_aliases = module
        .interface_path
        .ancestors()
        .find_map(|ancestor| {
            let manifest_path = ancestor.join(crate::MANIFEST_FILE);
            manifest_path
                .is_file()
                .then(|| crate::manifest::read_manifest(&manifest_path).ok())
                .flatten()
        })
        .map(|manifest| crate::manifest::manifest_route_aliases(&manifest))
        .unwrap_or_default();
    if let Some(routes_res) = peeled
        .frontmatter
        .as_ref()
        .and_then(radix_module::driver::FileFrontmatter::routes_result)
    {
        match routes_res {
            Ok(file_routes) => route_aliases.extend(file_routes),
            Err(message) => {
                return Err(crate::package_diagnostic_error(message)
                    .with_file(module.interface_path.display().to_string())
                    .with_arg("issue", "frontmatter_routes_invalid"));
            }
        }
    }

    Ok(CachedLibraryInterface {
        source_path: module.interface_path.clone(),
        source_hash: handroll::sha256_hex(raw_source.as_bytes()),
        peeled_body: peeled.body.to_owned(),
        program,
        interner: parse.interner,
        analysis: None,
        file_interface: None,
        provider_unit: None,
        direct_imports: Vec::new(),
        expanded_imports: Vec::new(),
        locale_pack: Some(locale_pack),
        route_aliases,
    })
}

/// Borrow a module's discovery parse, reading and inserting it on a cache miss.
///
/// Never analyzes or checks source freshness. Identity excludes the path, so an existing entry
/// wins even if this request carries a different path. Read/parse failures do not insert an
/// entry; the impossible missing-after-insert case is a diagnostic rather than a panic.
fn load_cached_library_interface<'a>(
    module: &ResolvedLibraryModule,
    library_cache: &'a mut LibraryInterfaceCache,
) -> Result<&'a CachedLibraryInterface, Diagnostic> {
    let key = library_identity_key(&library_identity(module));
    if !library_cache.entries.contains_key(&key) {
        let cached = read_and_parse_library_interface(module, library_cache)?;
        library_cache.entries.insert(key.clone(), cached);
    }
    library_cache.entries.get(&key).ok_or_else(|| {
        crate::package_diagnostic_error("library interface cache missing entry after insert")
            .with_file(module.interface_path.display().to_string())
    })
}

/// Read a library's declared `regio` spelling through the shared discovery parse.
///
/// `Some(name)` overrides a default-named import's terminal-segment binding; `None` means no
/// region declaration, so that binding is unchanged. Explicit import names/aliases are not
/// changed by this query. The owned string is not checked for uniqueness or semantic validity.
/// A cache miss reads/parses the source but does not analyze it.
///
/// # Errors
///
/// Returns source I/O, frontmatter, locale/default-pack, or parse diagnostics.
pub fn library_module_region_name(
    module: &ResolvedLibraryModule,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<Option<String>, Diagnostic> {
    let cached = load_cached_library_interface(module, library_cache)?;
    Ok(radix_module::program::program_region_name(
        &cached.program,
        &cached.interner,
    ))
}

/// Clone the cached peeled library body for provider-analysis carriage in `analyze`.
///
/// A cache miss reads, peels, locale-resolves, and parses the source, propagating any diagnostic.
/// No driver analysis is requested here. The returned body's spans exclude frontmatter, and
/// its reader context must still be supplied by the provider-analysis route.
pub(crate) fn library_interface_source(
    module: &ResolvedLibraryModule,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<String, Diagnostic> {
    let cached = load_cached_library_interface(module, library_cache)?;
    Ok(cached.peeled_body.clone())
}

/// Clone the typed export interface of a library module, analyzing it on demand.
///
/// Successful analysis/extraction is cached together with its dependency closure. Public
/// re-exports are inserted as `alias.member` rows retaining the child's signatures; an empty
/// export map is valid when the module has no importable declarations. Returned data is owned,
/// so changing the clone does not change the cached interface. This interface is a portable
/// import contract, not HIR with arena-local ids that a consumer may merge without remapping.
///
/// # Errors
///
/// Returns a diagnostic for load, reader, parse, import-cycle/alias, semantic-analysis,
/// provenance, or interface-extraction failures in this module or its dependencies, including
/// analysis re-entry. Failed analysis may leave discovery parses and completed dependencies
/// cached; it does not install a partial interface for this module.
pub fn library_cached_file_interface(
    import: &LibraryImportBinding,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<FileInterface, Diagnostic> {
    let key = library_identity_key(&library_identity(&import.module));
    if let Some(interface) = library_cache
        .entries
        .get(&key)
        .and_then(|cached| cached.file_interface.clone())
    {
        return Ok(interface);
    }

    analyze_cached_library_interface(import, library_resolver, library_cache)?;
    library_cache
        .entries
        .get(&key)
        .and_then(|cached| cached.file_interface.clone())
        .ok_or_else(|| {
            crate::package_diagnostic_error(
                "library interface cache missing extracted file interface",
            )
            .with_file(import.module.interface_path.display().to_string())
        })
}

/// Return a shared [`CarriedProviderUnit`] backed by a library module's cached analysis.
///
/// Reuses the single `LibraryInterfaceCache` analysis (or admitted bundle unit) and lazily
/// populates `ProviderUnit.nested` via shared `Arc` handles without mutating
/// `cached.analysis.provider_units` (keeping serialized `+++ sexp hir` outputs compact).
pub(crate) fn library_cached_provider_unit(
    import: &LibraryImportBinding,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<radix_module::driver::CarriedProviderUnit, Diagnostic> {
    let key = library_identity_key(&library_identity(&import.module));
    if let Some(carried) = library_cache
        .entries
        .get(&key)
        .and_then(|cached| cached.provider_unit.clone())
    {
        return Ok(carried);
    }
    if !library_cache.resolving_provider.insert(key.clone()) {
        let module_label = library_module_label(import);
        return Err(crate::package_diagnostic_error(format!(
            "library provider resolution re-entered for `{module_label}` before the cached provider unit was stored"
        ))
        .with_file(import.module.interface_path.display().to_string())
        .with_arg("issue", "library_analysis_reentry")
        .with_arg("module", module_label));
    }
    let result = library_cached_provider_unit_body(import, library_resolver, library_cache, &key);
    library_cache.resolving_provider.remove(&key);
    result
}

fn library_cached_provider_unit_body(
    import: &LibraryImportBinding,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    key: &LibraryIdentityKey,
) -> Result<radix_module::driver::CarriedProviderUnit, Diagnostic> {
    let mut provider = {
        let analysis = library_cached_analysis(import, library_resolver, library_cache)?;
        crate::analyze::provider_unit_from_analyzed(analysis)
    };
    let direct_imports = library_cache
        .entries
        .get(key)
        .map(|cached| cached.direct_imports.clone())
        .unwrap_or_default();
    for (import_path, dependency) in &direct_imports {
        if provider.nested.get(import_path).is_some() {
            continue;
        }
        let carried = library_cached_provider_unit(dependency, library_resolver, library_cache)?;
        provider.nested.insert(import_path, carried);
    }
    let carried = radix_module::driver::CarriedProviderUnit::Unit(std::sync::Arc::new(
        std::sync::Mutex::new(provider),
    ));
    if let Some(cached) = library_cache.entries.get_mut(key) {
        cached.provider_unit = Some(carried.clone());
    }
    Ok(carried)
}

/// Borrow a library module's coherent driver analysis, computing it on demand.
///
/// Analysis uses the cache's target/device policy, the library's own reader pack, and finished
/// dependency interfaces in its import contract. The returned HIR, interner, type arena,
/// resolver, and semantic side tables belong together; their numeric ids are not identities in
/// the consuming module. This is analyzed HIR, not validated MIR or proof of backend support.
/// The shared reference borrows the cache; [`with_library_cached_analysis_mut`] permits mutation.
///
/// # Errors
///
/// Returns the same loading, dependency, semantic, provenance, re-entry, and extraction
/// diagnostics as [`library_cached_file_interface`], or a missing-result invariant diagnostic.
pub fn library_cached_analysis<'a>(
    import: &LibraryImportBinding,
    library_resolver: &LibraryResolver,
    library_cache: &'a mut LibraryInterfaceCache,
) -> Result<&'a AnalyzedModule, Diagnostic> {
    let key = library_identity_key(&library_identity(&import.module));
    if library_cache
        .entries
        .get(&key)
        .is_none_or(|cached| cached.analysis.is_none())
    {
        analyze_cached_library_interface(import, library_resolver, library_cache)?;
    }
    library_cache
        .entries
        .get(&key)
        .and_then(|cached| cached.analysis.as_ref())
        .ok_or_else(|| {
            crate::package_diagnostic_error("library interface cache missing analyzed unit")
                .with_file(import.module.interface_path.display().to_string())
        })
}

/// Coherent, read-only evidence for a cached provider analysis.
pub struct CachedProviderEvidence<'a> {
    /// The analyzed provider and its own identity.
    pub analysis: &'a AnalyzedModule,
    /// Reader actually used to parse and analyze the provider.
    pub locale_pack: &'a radix_module::locale::LocalePack,
    /// Exact source digest captured when the cache entry was parsed.
    pub source_hash: &'a str,
    /// Identity assigned to the analyzed provider.
    pub identity: &'a radix_module::file_interface::InterfaceLibraryIdentity,
}

/// Borrow provider evidence after checking that the source mapping and bytes remain unchanged.
///
/// # Errors
/// Returns analysis, source I/O, stale source or missing evidence diagnostics.
pub fn library_cached_provider_evidence<'a>(
    import: &LibraryImportBinding,
    resolver: &LibraryResolver,
    cache: &'a mut LibraryInterfaceCache,
) -> Result<CachedProviderEvidence<'a>, Diagnostic> {
    library_cached_analysis(import, resolver, cache)?;
    let path = &import.module.interface_path;
    let source = match crate::stdlib_bundle::embedded_norma_module(path) {
        Some(unit) => unit.source.clone(),
        None => fs::read_to_string(path).map_err(|err| Diagnostic::io_error(path, &err))?,
    };
    let key = library_identity_key(&library_identity(&import.module));
    let fail =
        |message| crate::package_diagnostic_error(message).with_file(path.display().to_string());
    let entry = cache
        .entries
        .get(&key)
        .ok_or_else(|| fail("library provider cache entry missing"))?;
    if entry.source_path != *path || entry.source_hash != handroll::sha256_hex(source.as_bytes()) {
        return Err(fail("library provider source changed since analysis"));
    }
    let analysis = entry
        .analysis
        .as_ref()
        .ok_or_else(|| fail("library provider analysis missing"))?;
    let identity = analysis
        .module_identity
        .as_ref()
        .ok_or_else(|| fail("library provider identity missing"))?;
    if identity.package.as_deref() != Some(import.module.package.as_str())
        || identity.module_path != import.module.module_path
    {
        return Err(fail(
            "library provider identity disagrees with resolved import",
        ));
    }
    Ok(CachedProviderEvidence {
        analysis,
        locale_pack: entry
            .locale_pack
            .as_ref()
            .ok_or_else(|| fail("library provider reader missing"))?,
        source_hash: &entry.source_hash,
        identity,
    })
}

/// Run `f` once with unique access to an analyzed library and the remaining cache.
///
/// Analyzes on demand, then temporarily removes this identity's entire entry so the callback
/// can query other entries without aliasing the mutable analysis. Reinserts the entry after
/// either `Ok` or `Err` from `f`; mutations are retained on both paths, not rolled back. The
/// cached discovery parse, typed file interface, and closure are not regenerated after mutation.
/// Callers must preserve analysis/arena coherence and any derived facts later consumers need.
///
/// The callback must not recursively request this same identity (directly or through another
/// module): its removed entry is not marked as mid-analysis and could be loaded again. Do not
/// replace the cache while the callback is active. Callback panics are not caught; unwinding
/// before reinsertion drops the removed entry, so this accessor is not panic-safe cache storage.
///
/// # Errors
///
/// Returns on-demand analysis failures or missing-entry/result diagnostics. A callback
/// `CodegenError` becomes a codegen diagnostic on the interface path with its message and
/// arguments preserved. No successful callback result is returned when it reports an error.
///
/// # Panics
///
/// Propagates a panic from `f` without reinserting this module's removed cache entry.
pub fn with_library_cached_analysis_mut<T>(
    import: &LibraryImportBinding,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    f: impl FnOnce(
        &mut AnalyzedModule,
        &mut LibraryInterfaceCache,
    ) -> Result<T, radix_module::codegen::CodegenError>,
) -> Result<T, Diagnostic> {
    with_library_cached_analysis_and_locale_mut(
        import,
        library_resolver,
        library_cache,
        |analysis, _, cache| f(analysis, cache),
    )
}

/// Like [`with_library_cached_analysis_mut`], also lending the cached library's
/// resolved reader [`radix_module::locale::LocalePack`] for locale-aware post-specialization gates.
pub(crate) fn with_library_cached_analysis_and_locale_mut<T>(
    import: &LibraryImportBinding,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    f: impl FnOnce(
        &mut AnalyzedModule,
        Option<&radix_module::locale::LocalePack>,
        &mut LibraryInterfaceCache,
    ) -> Result<T, radix_module::codegen::CodegenError>,
) -> Result<T, Diagnostic> {
    let key = library_identity_key(&library_identity(&import.module));
    if library_cache
        .entries
        .get(&key)
        .is_none_or(|cached| cached.analysis.is_none())
    {
        analyze_cached_library_interface(import, library_resolver, library_cache)?;
    }
    // Keep the extracted interface and parse alongside the mutable analysis, but outside the
    // map borrow: `f` may need other libraries while preparing this one for lowering/emission.
    let mut cached = library_cache.entries.remove(&key).ok_or_else(|| {
        crate::package_diagnostic_error("library interface cache missing entry after insert")
            .with_file(import.module.interface_path.display().to_string())
    })?;
    let locale_pack = cached.locale_pack.as_ref();
    let result = match cached.analysis.as_mut() {
        Some(analysis) => f(analysis, locale_pack, library_cache).map_err(|err| {
            Diagnostic::codegen_error(&err.message)
                .with_file(import.module.interface_path.display().to_string())
                .with_args(err.args)
        }),
        None => Err(crate::package_diagnostic_error(
            "library interface cache missing analyzed unit",
        )
        .with_file(import.module.interface_path.display().to_string())),
    };
    library_cache.entries.insert(key, cached);
    result
}

/// Ordered module segments for an inlined library module.
///
/// Scoped packages (`@<owner>/<pkg>`) receive a deterministic, injective sanitized package
/// prefix (`__pkg_...`) so two distinct packages exporting the same module name (e.g.
/// `@foo/util:math` and `@bar/util:math`) never collide in generated module trees.
/// Unscoped providers (`norma` and legacy flat checkouts) retain their raw `module_path`.
#[must_use]
pub fn library_module_segments_for_module(module: &ResolvedLibraryModule) -> Vec<String> {
    library_package_module_segments(&module.package, &module.module_path)
}

/// Ordered module segments for an inlined library [`LibraryIdentity`].
///
/// Matches [`library_module_segments_for_module`] using only target-neutral
/// provenance fields so downstream consumers never need the resolver struct.
#[must_use]
pub fn library_identity_module_segments(identity: &LibraryIdentity) -> Vec<String> {
    library_package_module_segments(library_identity_package(identity), &identity.module_path)
}

fn library_package_module_segments(package: &str, module_path: &[String]) -> Vec<String> {
    if let Some(prefix) = scoped_package_module_segment(package) {
        let mut segments = Vec::with_capacity(module_path.len() + 1);
        segments.push(prefix);
        segments.extend(module_path.iter().cloned());
        segments
    } else {
        module_path.to_vec()
    }
}

/// Clone the ordered Faber module segments for generated-Rust module-tree placement.
///
/// Scoped packages prepend a sanitized package segment via [`library_module_segments_for_module`].
/// Unscoped modules return `module_path` unchanged.
#[must_use]
pub fn library_module_segments(import: &LibraryImportBinding) -> Vec<String> {
    library_module_segments_for_module(&import.module)
}

/// Analyze one module with an identity-based re-entry guard.
///
/// Analysis expands imports and queries dependency interfaces before installing its own. A
/// recursive query for an unfinished identity would otherwise restart that work indefinitely;
/// it returns `library_analysis_reentry` instead. The guard is removed on ordinary success or
/// error, permitting retries against the retained parse; it is not restored during unwinding.
fn analyze_cached_library_interface(
    import: &LibraryImportBinding,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<(), Diagnostic> {
    let key = library_identity_key(&library_identity(&import.module));
    if !library_cache.analyzing.insert(key.clone()) {
        return Err(library_analysis_reentry_diagnostic(import));
    }
    let result =
        analyze_cached_library_interface_body(import, library_resolver, library_cache, &key);
    library_cache.analyzing.remove(&key);
    result
}

/// The diagnostic for the re-entry guard above, naming the module whose
/// analysis restarted before its file interface was stored.
fn library_analysis_reentry_diagnostic(import: &LibraryImportBinding) -> Diagnostic {
    let module_label = library_module_label(import);
    crate::package_diagnostic_error(format!(
        "library interface analysis re-entered for `{module_label}` before the cached file interface was stored"
    ))
    .with_file(import.module.interface_path.display().to_string())
    .with_arg("issue", "library_analysis_reentry")
    .with_arg("module", module_label)
}

/// Compute one cached analysis in dependency order under the live re-entry guard.
///
/// Expand and reject errors before querying recursive export surfaces; every dependency then
/// receives a finished typed interface before this module's contract is built. Direct imports
/// supply visible namespaces, seam/declaration facts, and default `regio` names; transitive
/// interfaces additionally supply nominal types needed by exported signatures. A matching
/// bundle unit or fresh `+++ sexp hir` section is reused; otherwise the driver reparses with the
/// saved reader and target policy.
///
/// Provenance and interface extraction must succeed before any of this module's three semantic
/// fields are installed. On failure, return the first error diagnostic (or an invariant error
/// if none was supplied); cached syntax and already completed dependencies are not rolled back.
fn analyze_cached_library_interface_body(
    import: &LibraryImportBinding,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    key: &LibraryIdentityKey,
) -> Result<(), Diagnostic> {
    #[cfg(test)]
    LIBRARY_ANALYSIS_LOG.with(|log| {
        log.borrow_mut().push((
            format!("{:?}", library_cache.analysis_config.target),
            format!("{key:?}"),
        ));
    });
    let mut diagnostics = Vec::new();
    let mut expanded = expand_library_imports(
        std::slice::from_ref(import),
        library_resolver,
        library_cache,
        &mut diagnostics,
    );
    if let Some(error) = take_first_error(&mut diagnostics) {
        return Err(error);
    }

    for dependency in &expanded {
        let dependency_key = library_identity_key(&library_identity(&dependency.module));
        if &dependency_key != key {
            library_cached_file_interface(dependency, library_resolver, library_cache)?;
        }
    }

    let (direct_imports, default_import_names, direct_import_paths) =
        library_imports_for_module_with_paths(
            &import.module,
            library_resolver,
            library_cache,
            &mut diagnostics,
        );
    if let Some(error) = take_first_error(&mut diagnostics) {
        return Err(error);
    }

    let (namespace_exports, mut file_interfaces) = library_import_interface_maps(
        &expanded,
        &direct_imports,
        key,
        library_resolver,
        library_cache,
    )?;

    let cached = load_cached_library_interface(&import.module, library_cache)?;
    let console_required =
        radix_module::semantic::deprecated_io::required(&cached.program, &cached.interner)
            .is_some();
    let analysis_source = cached.peeled_body.clone();
    let deprecated_console = console_required
        .then(|| {
            install_deprecated_console(
                &import.module.interface_path,
                &mut file_interfaces,
                library_resolver,
                library_cache,
            )
        })
        .transpose()?;

    let (session, namespace_seams, namespace_declarations, kernel_template_admissions) =
        library_analysis_session(import, &direct_imports, library_resolver, library_cache)?;
    let contract = ModuleImportContract {
        namespace_exports,
        file_interfaces,
        namespace_seams,
        namespace_declarations,
        default_import_names,
        self_test_import: None,
        is_test_section: false,
    };
    #[cfg(feature = "hir-fhir")]
    let reader = load_cached_library_interface(&import.module, library_cache)?
        .locale_pack
        .clone();
    #[cfg(feature = "hir-fhir")]
    let cached_unit = reader
        .as_ref()
        .filter(|_| library_cache.bundle_policy_neutral)
        .and_then(|reader| {
            if let Some(embedded) =
                crate::stdlib_bundle::embedded_norma_module(&import.module.interface_path)
            {
                return embedded.decode_hir().and_then(|artifact| {
                    let hash = handroll::sha256_hex(embedded.source.as_bytes());
                    if artifact.source_identity.content_hash != hash {
                        return None;
                    }
                    radix_module::hir::artifact::load_package_unit_artifact(artifact).ok()
                });
            }
            load_bundle_library_unit(&import.module, &contract, library_cache, reader)
        })
        .map(|unit| {
            radix_module::driver::admit_bundle_library_unit(
                &session,
                &import.module.interface_path.display().to_string(),
                &analysis_source,
                &AnalyzeRequest {
                    cli_program: None,
                    contract: contract.clone(),
                },
                &kernel_template_admissions,
                unit,
            )
        })
        .transpose()
        .map_err(|diagnostics| {
            diagnostics
                .into_iter()
                .find(Diagnostic::is_error)
                .unwrap_or_else(|| {
                    crate::package_diagnostic_error(
                        "library interface admission failed without diagnostics",
                    )
                    .with_file(import.module.interface_path.display().to_string())
                })
        })?;
    #[cfg(not(feature = "hir-fhir"))]
    let cached_unit: Option<AnalyzedModule> = None;
    let mut analysis = match cached_unit {
        Some(mut analysis) => {
            crate::analyze::phase_counts::record_library_interface_reused_portable();
            #[cfg(feature = "hir-fhir")]
            HIR_SECTION_CACHE_HITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let _provider_summary =
                radix_module::cap_provider_diagnostics(&mut analysis.diagnostics);
            analysis
        }
        None => {
            crate::analyze::phase_counts::record_library_interface_analyzed();
            match analyze_source_with_kernel_template_admissions(
                &session,
                &import.module.interface_path.display().to_string(),
                &analysis_source,
                AnalyzeRequest {
                    cli_program: None,
                    contract,
                },
                &kernel_template_admissions,
            ) {
                Ok(mut analysis) => {
                    // Cap dependency-internal non-error diagnostics (`CapLevel::Allow`) so library
                    // internals never spam or fail a consumer build.
                    let _provider_summary =
                        radix_module::cap_provider_diagnostics(&mut analysis.diagnostics);
                    analysis
                }
                Err(diagnostics) => {
                    return Err(diagnostics
                        .into_iter()
                        .find(Diagnostic::is_error)
                        .unwrap_or_else(|| {
                            crate::package_diagnostic_error(
                                "library interface analysis failed without diagnostics",
                            )
                            .with_file(import.module.interface_path.display().to_string())
                        }));
                }
            }
        }
    };
    attach_library_provenance(
        &mut analysis,
        &direct_imports,
        library_resolver,
        library_cache,
    )?;
    if let Some(console) = deprecated_console {
        carry_deprecated_console(&mut analysis, &console, library_resolver, library_cache)?;
        expanded.push(console);
    }
    extend_deprecated_console_closure(&mut expanded, library_cache);
    let direct_import_pairs: Vec<(String, LibraryImportBinding)> = direct_import_paths
        .into_iter()
        .zip(direct_imports)
        .collect();
    if let Some(cached) = library_cache.entries.get_mut(key) {
        cached.direct_imports = direct_import_pairs;
    }
    install_library_file_interface(
        import,
        key,
        analysis,
        expanded,
        library_resolver,
        library_cache,
    )
}

/// Validate the bundle and, for imported units, compare its marker against the
/// currently resolved import contracts. An unstamped unit is usable only when
/// it has no imports and its artifact source identity matches the document's
/// authored prefix and package-relative path.
///
/// An ancestor `faber-hir.toml` selects the indexed bundle, loaded once per root through
/// `library_cache`. Without one, the document's own `+++ sexp hir` section is checked the
/// same way against the nearest ancestor package manifest; an unstamped section is then
/// usable only when no imported-interface digest is needed and its artifact source
/// identity matches the document's exact authored prefix and package-relative path, since
/// no index supplies the per-module link and import lists.
#[cfg(feature = "hir-fhir")]
fn load_bundle_library_unit(
    module: &ResolvedLibraryModule,
    contract: &ModuleImportContract,
    library_cache: &mut LibraryInterfaceCache,
    reader: &radix_module::locale::LocalePack,
) -> Option<AnalyzedModule> {
    let path = module.interface_path.canonicalize().ok()?;
    for root in module.interface_path.ancestors().skip(1) {
        if !root.join(crate::fhir::BUNDLE_MANIFEST_FILE).is_file() {
            continue;
        }
        let package = library_cache.loaded_bundle(&root)?;
        let root = root.canonicalize().ok()?;
        let unit = package
            .modules
            .iter()
            .find(|unit| root.join(&unit.relative_path) == path)?;
        return load_hir_section_library_unit(&path, &root, contract, reader, Some(unit));
    }
    let root = module
        .interface_path
        .ancestors()
        .skip(1)
        .find(|root| root.join(crate::MANIFEST_FILE).is_file())?;
    let root = root.canonicalize().ok()?;
    load_hir_section_library_unit(&path, &root, contract, reader, None)
}

#[cfg(feature = "hir-fhir")]
fn relative_bundle_path<'a>(path: &'a Path, root: &Path) -> Option<&'a str> {
    let relative = path.strip_prefix(root).ok()?;
    if relative.as_os_str().is_empty()
        || !relative
            .components()
            .all(|part| matches!(part, std::path::Component::Normal(_)))
    {
        return None;
    }
    relative.to_str()
}

/// Decode the `+++ sexp hir` section of the document at `path` and check its policy against
/// the manifest bytes under `root` and its freshness against `contract` and source identity.
///
/// `indexed` is the bundle record for the document, whose decoded unit is reused; `None`
/// decodes the section itself. A stamped section must match the current freshness stamp. An
/// unstamped one needs no imported-interface digest, no recorded links when indexed, and a
/// matching artifact source identity against the document's authored prefix and relative path.
#[cfg(feature = "hir-fhir")]
fn load_hir_section_library_unit(
    path: &Path,
    root: &Path,
    contract: &ModuleImportContract,
    reader: &radix_module::locale::LocalePack,
    indexed: Option<&radix_module::hir::package::LoadedHirModule>,
) -> Option<AnalyzedModule> {
    let document = fs::read_to_string(path).ok()?;
    let split = radix_module::driver::split_frontmatter(&document).ok()?;
    let section = split.hir_section()?;
    let artifact = radix_hir_fhir::decode_sexp(section.content).ok()?;
    let manifest = fs::read(root.join(crate::MANIFEST_FILE)).ok()?;
    if artifact.portable_policy != crate::fhir::bundle_reader_policy(reader, &manifest)? {
        return None;
    }
    let unit = match indexed {
        Some(indexed) => indexed.unit.clone(),
        None => radix_module::hir::artifact::load_package_unit_sexp(section.content).ok()?,
    };
    let digests = radix_module::driver::portable_hir_imported_interface_digests(
        &unit.hir,
        &unit.interner,
        contract,
    )?;
    match section.digest {
        Some(stamp) => {
            let body = radix_module::driver::body_after_hir_splice(&document, &split);
            if stamp != radix_module::driver::portable_hir_freshness_stamp(&body, &digests) {
                return None;
            }
        }
        None if !digests.is_empty() => return None,
        None if indexed.is_some_and(|unit| {
            !unit.local_links.is_empty() || !unit.library_imports.is_empty()
        }) =>
        {
            return None;
        }
        None => {
            let expected_relative_path = match indexed {
                Some(unit) => unit.relative_path.as_str(),
                None => relative_bundle_path(path, root)?,
            };
            if !crate::fhir::unstamped_section_source_matches(
                &document,
                &section,
                &artifact.source_identity,
                expected_relative_path,
            ) {
                return None;
            }
        }
    }
    Some(unit)
}

/// Rebuild the import contract a library unit's `+++ sexp mir` freshness check needs,
/// returning the first failure diagnostic on error.
#[cfg(feature = "hir-fhir")]
pub(crate) fn library_mir_import_contract_result(
    import: &LibraryImportBinding,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<ModuleImportContract, Diagnostic> {
    let mut diagnostics = Vec::new();
    let expanded = expand_library_imports(
        std::slice::from_ref(import),
        library_resolver,
        library_cache,
        &mut diagnostics,
    );
    if let Some(error) = take_first_error(&mut diagnostics) {
        return Err(error);
    }
    let key = library_identity_key(&library_identity(&import.module));
    let (direct_imports, default_import_names) = library_imports_for_module(
        &import.module,
        library_resolver,
        library_cache,
        &mut diagnostics,
    );
    if let Some(error) = take_first_error(&mut diagnostics) {
        return Err(error);
    }
    let (namespace_exports, mut file_interfaces) = library_import_interface_maps(
        &expanded,
        &direct_imports,
        &key,
        library_resolver,
        library_cache,
    )?;
    // Mirror analyze_library_module: a unit that claims deprecated I/O installs
    // the console interface into the contract so freshness digests stay aligned
    // with the stamp written under that same contract.
    let cached = load_cached_library_interface(&import.module, library_cache)?;
    if radix_module::semantic::deprecated_io::required(&cached.program, &cached.interner).is_some()
    {
        install_deprecated_console(
            &import.module.interface_path,
            &mut file_interfaces,
            library_resolver,
            library_cache,
        )?;
    }
    let (_, namespace_seams, namespace_declarations, _) =
        library_analysis_session(import, &direct_imports, library_resolver, library_cache)?;
    Ok(ModuleImportContract {
        namespace_exports,
        file_interfaces,
        namespace_seams,
        namespace_declarations,
        default_import_names,
        self_test_import: None,
        is_test_section: false,
    })
}

/// Rebuild the import contract a library unit's `+++ sexp mir` freshness check needs.
///
/// Mirrors the contract analysis used when the unit was stamped; any failure to
/// resolve an import yields `None`, which the consumer treats as stale so
/// [`radix_module::driver::portable_mir_freshness_matches`] can refuse an incomplete list.
#[cfg(feature = "hir-fhir")]
pub(crate) fn library_mir_import_contract(
    import: &LibraryImportBinding,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Option<ModuleImportContract> {
    library_mir_import_contract_result(import, library_resolver, library_cache).ok()
}

/// Store the analysis results computed above.
///
/// Extracts the file interface under the package export identity, installs
/// publica re-exports as `alias.member` entries, and fills the three derived
/// fields of the cache entry in one pass.
fn install_library_file_interface(
    import: &LibraryImportBinding,
    key: &LibraryIdentityKey,
    mut analysis: AnalyzedModule,
    expanded: Vec<LibraryImportBinding>,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<(), Diagnostic> {
    let export_names = {
        let cached = load_cached_library_interface(&import.module, library_cache)?;
        program_export_surface(&cached.program, &cached.interner)
            .into_keys()
            .collect::<Vec<_>>()
    };
    let export_identity = crate::file_interface::ExportIdentityContext {
        provider: "package".to_owned(),
        package: Some(import.module.package.clone()),
        module_path: import.module.module_path.clone(),
    };
    analysis.module_identity = Some(radix_module::file_interface::InterfaceLibraryIdentity {
        provider: export_identity.provider.clone(),
        package: export_identity.package.clone(),
        module_path: export_identity.module_path.clone(),
    });
    let mut file_interface = crate::file_interface::extract_file_interface_with_identity(
        &analysis,
        &export_names,
        &import.module.interface_path.display().to_string(),
        Some(&export_identity),
    )?;
    crate::file_interface::attach_device_source_bodies(&mut file_interface, &analysis);
    // `publica` imports surface as nested namespace bindings on the consumer
    // (`parent.child.member()`); install the re-exported members on this
    // module's interface so consumers typecheck them with the child's
    // signature instead of falling back to `Ignotum`.
    for child in public_library_imports(import, library_resolver, library_cache)? {
        let child_interface =
            library_cached_file_interface(&child, library_resolver, library_cache)?;
        for (member, export) in &child_interface.exports {
            let mut reexport = export.clone();
            reexport.name = format!("{}.{}", child.binding, member);
            if let Some(sizes) = child_interface.assoc_size_requirements.get(member) {
                file_interface
                    .assoc_size_requirements
                    .insert(reexport.name.clone(), sizes.clone());
            }
            let supplies = analysis
                .interner
                .lookup(&child.binding)
                .zip(analysis.interner.lookup(member))
                .and_then(|(namespace, name)| {
                    analysis.resolver.namespace_file_struct_def(namespace, name)
                })
                .and_then(|owner| {
                    analysis
                        .resolver
                        .snapshot_assoc_size_supplies(owner, &analysis.interner)
                });
            if let Some(supplies) = supplies {
                file_interface
                    .assoc_size_supplies
                    .insert(reexport.name.clone(), supplies);
            }
            file_interface.insert(reexport);
        }
    }

    let cached = library_cache.entries.get_mut(key).ok_or_else(|| {
        crate::package_diagnostic_error("library interface cache missing entry after analysis")
            .with_file(import.module.interface_path.display().to_string())
    })?;
    cached.analysis = Some(analysis);
    cached.file_interface = Some(file_interface);
    cached.expanded_imports = expanded;
    Ok(())
}

/// Visible namespace tiers and typed interfaces, both keyed by the consumer binding spelling.
/// Only the interface map additionally carries transitive nominal dependencies.
type LibraryImportInterfaceMaps = (
    BTreeMap<String, BTreeMap<String, VisibilityTier>>,
    BTreeMap<String, FileInterface>,
);

/// Install the completed console interface and its nominal dependencies without
/// adding source bindings. The ordinary unfinished-library guard also covers
/// dependency backedges (e.g. console → fault → console); no partially analyzed
/// interface is used to break a cycle.
pub(crate) fn install_deprecated_console(
    consumer: &Path,
    file_interfaces: &mut BTreeMap<String, FileInterface>,
    resolver: &LibraryResolver,
    cache: &mut LibraryInterfaceCache,
) -> Result<LibraryImportBinding, Diagnostic> {
    use radix_module::semantic::deprecated_io::CONSOLE;
    let fail = |reason: String| {
        crate::package_diagnostic_error(reason)
            .with_file(consumer.display().to_string())
            .with_arg("specifier", CONSOLE)
            .with_arg("issue", "deprecated_io_console_dependency")
    };
    let module = resolver
        .resolve(CONSOLE)
        .map_err(|error| fail(format!("cannot resolve `{CONSOLE}`: {error:?}")))?
        .ok_or_else(|| fail("deprecated I/O requires the Norma console module".to_owned()))?;
    let import = LibraryImportBinding {
        binding: CONSOLE.to_owned(),
        selective: false,
        visibility: radix_module::syntax::Visibility::Private,
        import_span: Span::default(),
        module,
    };
    let interface = library_cached_file_interface(&import, resolver, cache)
        .map_err(|diagnostic| fail(diagnostic.message))?;
    crate::file_interface::validate_deprecated_console_interface(&interface)
        .map_err(|reason| fail(reason.to_owned()))?;
    let key = library_identity_key(&library_identity(&import.module));
    let closure = cache
        .entries
        .get(&key)
        .ok_or_else(|| fail("analyzed console provider was not cached".to_owned()))?
        .expanded_imports
        .clone();
    for dependency in closure {
        let module = &dependency.module;
        if module.interface_path == import.module.interface_path {
            continue;
        }
        let key = format!(
            "{CONSOLE}/{}:{}",
            module.package,
            module.module_path.join("/")
        );
        file_interfaces.insert(
            key,
            library_cached_file_interface(&dependency, resolver, cache)
                .map_err(|diagnostic| fail(diagnostic.message))?,
        );
    }
    file_interfaces.insert(CONSOLE.to_owned(), interface);
    Ok(import)
}

/// Add compatibility provider bodies required by a unit or any nested authored library.
pub(crate) fn extend_deprecated_console_closure(
    imports: &mut Vec<LibraryImportBinding>,
    cache: &LibraryInterfaceCache,
) {
    use radix_module::semantic::deprecated_io::CONSOLE;
    let console = imports
        .iter()
        .find(|import| import.binding == CONSOLE)
        .cloned()
        .or_else(|| {
            imports.iter().find_map(|import| {
                let key = library_identity_key(&library_identity(&import.module));
                cache
                    .entries
                    .get(&key)?
                    .expanded_imports
                    .iter()
                    .find(|dependency| dependency.binding == CONSOLE)
                    .cloned()
            })
        });
    let Some(console) = console else { return };
    let key = library_identity_key(&library_identity(&console.module));
    if let Some(cached) = cache.entries.get(&key) {
        for dependency in &cached.expanded_imports {
            if dependency.module.interface_path != console.module.interface_path
                && !imports
                    .iter()
                    .any(|row| row.module.interface_path == dependency.module.interface_path)
            {
                imports.push(dependency.clone());
            }
        }
    }
    if !imports.iter().any(|row| row.binding == CONSOLE) {
        imports.push(console);
    }
}

/// Carry the exact installed provider for source emitters and portable units.
pub(crate) fn carry_deprecated_console(
    analysis: &mut AnalyzedModule,
    import: &LibraryImportBinding,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<(), Diagnostic> {
    use radix_module::semantic::deprecated_io::CONSOLE;
    let path = &import.module.interface_path;
    let provider = library_cached_provider_unit(import, library_resolver, library_cache).map_err(
        |diagnostic| {
            crate::package_diagnostic_error(diagnostic.message)
                .with_file(path.display().to_string())
                .with_arg("specifier", CONSOLE)
                .with_arg("issue", "deprecated_io_console_dependency")
        },
    )?;
    analysis.provider_units.insert(CONSOLE, provider);
    Ok(())
}

/// The import-contract maps for one module's analysis: namespace export
/// surfaces and file interfaces, both keyed by binding name.
fn library_import_interface_maps(
    expanded: &[LibraryImportBinding],
    direct_imports: &[LibraryImportBinding],
    key: &LibraryIdentityKey,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<LibraryImportInterfaceMaps, Diagnostic> {
    let mut namespace_exports = BTreeMap::new();
    for dependency in direct_imports {
        namespace_exports.insert(
            dependency.binding.clone(),
            library_interface_export_surface(dependency, library_resolver, library_cache)?,
        );
    }
    let mut file_interfaces = BTreeMap::new();
    for dependency in direct_imports {
        file_interfaces.insert(
            dependency.binding.clone(),
            library_cached_file_interface(dependency, library_resolver, library_cache)?,
        );
    }
    // Transitive library leaves install under their producer-side bindings,
    // mirroring the file-mode and package-unit paths: a direct import's
    // public surface can name a nominal from a module this unit does not
    // import (`tensor.TensorError.ShapeFailure { shape.ShapeError inner }`),
    // and without that module's nominal registrations the payload fails
    // remap, so the variant loses its own fields and drops out of coverage.
    // A direct binding for the same name always wins; the extra namespaces
    // stay inert (no HIR import binding).
    for dependency in expanded {
        let dependency_key = library_identity_key(&library_identity(&dependency.module));
        if &dependency_key == key || file_interfaces.contains_key(&dependency.binding) {
            continue;
        }
        file_interfaces.insert(
            dependency.binding.clone(),
            library_cached_file_interface(dependency, library_resolver, library_cache)?,
        );
    }
    Ok((namespace_exports, file_interfaces))
}

/// Session, same-provider seam flags, declaration surfaces, and exported kernel-template
/// admission facts for the driver; the maps use direct-import binding spellings.
type LibraryAnalysisSession = (
    Session,
    BTreeMap<String, bool>,
    BTreeMap<String, BTreeMap<String, VisibilityTier>>,
    PackageKernelTemplateAdmissions,
);

/// Build the library's reader-specific driver session and direct-import semantic context.
///
/// Same-package access is determined by provider-name equality, not path or version. Kernel
/// template admissions derive from the module's syntax export surface, allowing consumers to
/// instantiate exported templates without requiring a same-module call.
fn library_analysis_session(
    import: &LibraryImportBinding,
    direct_imports: &[LibraryImportBinding],
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<LibraryAnalysisSession, Diagnostic> {
    // Library interface analysis follows the package target. Browser products
    // must not inherit Rust-only borrow qualification from Config::default().
    // The module's own reader locale (resolved at parse time) overrides any
    // consuming-package locale: a Latin consumer must analyze an en library
    // under the en pack, and vice versa.
    let mut analysis_config = library_cache.analysis_config.clone();
    let numeric_policy = crate::qualify::package_numeric_specialize_policy(analysis_config.target);
    analysis_config = analysis_config.with_cross_module_numeric_specialize_policy(numeric_policy);
    {
        let cached = load_cached_library_interface(&import.module, library_cache)?;
        if let Some(pack) = cached.locale_pack.as_ref() {
            analysis_config = analysis_config.with_locale_pack(pack.clone());
        } else {
            analysis_config.locale_pack = None;
        }
        analysis_config.route_aliases = cached.route_aliases.clone();
    }
    let session = Session::new(analysis_config);
    let mut namespace_seams = BTreeMap::new();
    let mut namespace_declarations = BTreeMap::new();
    for dependency in direct_imports {
        namespace_seams.insert(
            dependency.binding.clone(),
            dependency.module.package == import.module.package,
        );
        namespace_declarations.insert(
            dependency.binding.clone(),
            library_interface_declaration_surface(dependency, library_resolver, library_cache)?,
        );
    }
    // A library unit's own export surface is its kernel-template admission
    // fact, mirroring the package-analysis path in `analyze.rs`: an exported
    // `@ publica` size-generic `@ kernel` template is demand-admissible
    // because consumers instantiate it from their own units. Without this,
    // every linked-library kernel API with no same-unit caller orphans
    // (ADM001) the moment a consumer analyzes the library.
    // `@ interna`/`@ privata` and unexported templates stay fail-closed.
    let kernel_template_admissions = {
        let cached = load_cached_library_interface(&import.module, library_cache)?;
        PackageKernelTemplateAdmissions::from_export_surface(&program_export_surface(
            &cached.program,
            &cached.interner,
        ))
    };
    Ok((
        session,
        namespace_seams,
        namespace_declarations,
        kernel_template_admissions,
    ))
}

/// Resolve a cached library's non-target imports and their default-name overrides.
///
/// Returns source-ordered bindings plus the specifier-to-`regio` map passed to the driver's
/// later parse. Only inferred, unaliased named imports are overridden; syntax itself is not
/// rewritten here. Interface-only imports must be provider-qualified: local paths are reported
/// as unresolved. A load failure returns empty collections plus its diagnostic. Individual
/// failures append diagnostics while other imports continue, so callers must reject errors
/// before consuming a partial binding list.
fn library_imports_for_module(
    module: &ResolvedLibraryModule,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    diagnostics: &mut Vec<Diagnostic>,
) -> (Vec<LibraryImportBinding>, BTreeMap<String, String>) {
    let (imports, names, _) =
        library_imports_for_module_with_paths(module, library_resolver, library_cache, diagnostics);
    (imports, names)
}

fn library_imports_for_module_with_paths(
    module: &ResolvedLibraryModule,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    diagnostics: &mut Vec<Diagnostic>,
) -> (
    Vec<LibraryImportBinding>,
    BTreeMap<String, String>,
    Vec<String>,
) {
    let (mut imports, defaults, import_paths) =
        match load_cached_library_interface(module, library_cache) {
            Ok(cached) => {
                library_imports_from_cached(cached, module, library_resolver, diagnostics)
            }
            Err(diag) => {
                diagnostics.push(diag);
                return (Vec::new(), BTreeMap::new(), Vec::new());
            }
        };
    let mut names = BTreeMap::new();
    for (index, import_path) in defaults {
        match library_module_region_name(&imports[index].module, library_cache) {
            Ok(Some(region)) => {
                imports[index].binding.clone_from(&region);
                names.insert(import_path, region);
            }
            Ok(None) => {}
            Err(diag) => diagnostics.push(diag),
        }
    }
    (imports, names, import_paths)
}

/// Scan source-ordered top-level imports using the syntax's owning interner.
///
/// Target-qualified imports belong to target binding handling and are skipped. Successful
/// provider imports become namespace bindings or selective-import path keys. Returned indices
/// identify inferred names needing region lookup; local/unresolved imports and invalid alias
/// forms emit diagnostics instead. Nothing here typechecks an imported interface.
fn library_imports_from_cached(
    cached: &CachedLibraryInterface,
    from_module: &ResolvedLibraryModule,
    library_resolver: &LibraryResolver,
    diagnostics: &mut Vec<Diagnostic>,
) -> (Vec<LibraryImportBinding>, Vec<(usize, String)>, Vec<String>) {
    let interface_path = &from_module.interface_path;
    let mut imports = Vec::new();
    let mut defaults = Vec::new();
    let mut import_paths = Vec::new();
    for stmt in &cached.program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            continue;
        }
        let import_path = cached.interner.resolve(decl.path);
        match library_resolver.resolve_from_library(from_module, import_path) {
            Ok(Some(resolved)) => {
                if let Some(binding) = library_import_binding(&cached.interner, decl, resolved) {
                    if radix_module::program::import_takes_default_name(decl) {
                        defaults.push((imports.len(), import_path.to_owned()));
                    }
                    imports.push(binding);
                    import_paths.push(import_path.to_owned());
                } else {
                    diagnostics.push(library_import_kind_diagnostic(
                        interface_path,
                        decl,
                        import_path,
                    ));
                }
            }
            Ok(None) => {
                diagnostics.push(inner_library_import_unresolved_diagnostic(
                    interface_path,
                    decl,
                    import_path,
                ));
            }
            // Source context, not a bare span: a bare span renders its byte
            // offset as the location (`file:2589` for line 40), sending the
            // reader to a line that does not exist. Spans are peeled-body
            // relative — the cached program was lexed from `peeled_body` —
            // so the mapping source is the peeled body.
            Err(err) => diagnostics.push(
                library_resolve_diagnostic(interface_path, err).with_source_context(
                    &interface_path.display().to_string(),
                    &cached.peeled_body,
                    decl.span,
                ),
            ),
        }
    }

    (imports, defaults, import_paths)
}

/// Whether this import uses a special module-of-modules namespace representation.
///
/// Always returns `Ok(false)` without inspecting the import/cache or performing I/O. Ordinary
/// `.fab` imports use extracted file interfaces, including their public re-exports; this false
/// result does not mean they have no namespace binding or nested export names. Provenance and
/// contract construction retain the query to distinguish a special representation if supported.
///
/// # Errors
///
/// Currently infallible; the `Result` shares the import-surface helper call shape.
pub fn library_interface_has_module(
    _import: &LibraryImportBinding,
    _library_cache: &mut LibraryInterfaceCache,
) -> Result<bool, Diagnostic> {
    Ok(false)
}

/// Attach imported-library identities and item metadata to a consumer's analyzed registry.
///
/// Equivalent to [`attach_library_provenance_with_links`] without external crate mappings:
/// function/re-export paths use `crate` as their root. `analysis` must contain the analyzed HIR,
/// resolver, and interner for these import bindings. Imports must have an acyclic closure already
/// checked by [`expand_library_imports`]. This does not itself analyze the imported modules;
/// async facts are read from typed interfaces only when they are already cached.
///
/// Adds or replaces rows in `analysis.libraries` for matching HIR bindings, exported-name sets,
/// public re-export paths, and non-explicitly-private interface items. Prefers real local/imported
/// type definition ids, falling back to synthetic registry ids for items without them. Empty
/// imports leave the analysis/cache untouched. Failure can leave earlier registry writes intact.
///
/// # Errors
///
/// Returns diagnostics for interface loading, reader/parse/import failures, incomplete function
/// body scans, or exported names missing item rows when no HIR namespace binding is found. See
/// [`attach_library_provenance_with_links`] for the same checks with external path mappings.
pub fn attach_library_provenance(
    analysis: &mut radix_module::driver::AnalyzedModule,
    imports: &[LibraryImportBinding],
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<(), Diagnostic> {
    attach_library_provenance_with_links(analysis, imports, library_resolver, library_cache, None)
}

/// Attach target-neutral library provenance to an analyzed module.
///
/// Uses [`attach_library_provenance`]'s analysis/import coherence and acyclic-closure contract.
/// `_linked_library_crates` is ignored during canonical HIR construction: `reexports` carry
/// target-neutral `<package>:<segment>/<segment>` identities and all four legacy Rust-runtime
/// fields stay `None` / empty / `false`. Rust consumers derive crate-qualified paths downstream
/// via [`rust_library_item_path`] and [`rust_library_reexport_path`].
///
/// Performs syntax-level cache queries, not on-demand semantic analysis. Function failure facts
/// come from declared alternate exits or an `ad` body scan; async defaults false if no extracted
/// callable is cached. Registry insertions overwrite equal keys, do not clear unrelated rows,
/// and are not transactional on error.
///
/// # Errors
///
/// Returns load/frontmatter/reader/parse/import diagnostics, an AST-walk depth refusal while
/// deciding function failure shape, or a binding mismatch when an unbound import's export
/// surface cannot be covered by interface item rows. Synthetic-id collisions are not diagnosed.
pub fn attach_library_provenance_with_links(
    analysis: &mut radix_module::driver::AnalyzedModule,
    imports: &[LibraryImportBinding],
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    _linked_library_crates: Option<&BTreeMap<String, String>>,
) -> Result<(), Diagnostic> {
    if imports.is_empty() {
        return Ok(());
    }

    let (hir_items, hir_import_bindings) = library_hir_name_index(analysis);
    for import in imports {
        let identity = library_identity(&import.module);
        let interface_items = library_interface_items(import, library_cache)?;
        let exported_members =
            library_interface_export_surface(import, library_resolver, library_cache)?;
        let has_namespace_binding = library_interface_has_module(import, library_cache)?;

        let (binding_def_id, imported_type_def_ids) =
            library_import_binding_def_ids(analysis, import, &hir_items, &hir_import_bindings);

        if let Some(binding_def_id) = binding_def_id {
            analysis.libraries.bindings.insert(
                binding_def_id,
                LibraryBinding {
                    local_def_id: binding_def_id,
                    identity: identity.clone(),
                    rust_runtime_module: None,
                    rust_runtime_methods: BTreeMap::new(),
                },
            );
            analysis
                .libraries
                .exports
                .insert(binding_def_id, exported_members.keys().cloned().collect());
            for child_import in public_library_imports(import, library_resolver, library_cache)? {
                analysis.libraries.reexports.insert(
                    (binding_def_id, child_import.binding),
                    library_reexport_identity(&child_import.module),
                );
            }
        } else if has_namespace_binding {
            return Err(crate::package_diagnostic_error(format!(
                "library import `{}` did not produce binding `{}` in analyzed HIR",
                import.module.package, import.binding
            ))
            .with_span(import.import_span));
        } else if !exported_members.is_empty() {
            ensure_library_members_have_bindings(import, &exported_members, &interface_items)?;
        }

        for interface_item in interface_items {
            let def_id = lookup_library_item_def_id(
                &hir_items,
                &interface_item.exported_name,
                &interface_item.kind,
            )
            .or_else(|| {
                imported_type_def_ids
                    .get(&interface_item.exported_name)
                    .copied()
            })
            .unwrap_or_else(|| {
                synthetic_library_item_def_id(
                    &import.module,
                    &interface_item.exported_name,
                    &interface_item.kind,
                )
            });

            analysis.libraries.items.insert(
                def_id,
                LibraryItem {
                    def_id,
                    identity: identity.clone(),
                    exported_name: interface_item.exported_name,
                    kind: interface_item.kind,
                    is_failable: interface_item.is_failable,
                    is_async: interface_item.is_async,
                    rust_runtime_type: None,
                    elide_rust_decl: false,
                },
            );
        }
    }

    Ok(())
}

/// Where an import's names landed in the analyzed HIR: the binding's own definition id (a
/// namespace import or a same-named item), and its imported file-type definitions by spelling.
/// `None` means no matching binding/item name, while an empty type map means no type exports
/// were available through an HIR import binding. Name matching takes the first HIR occurrence.
fn library_import_binding_def_ids(
    analysis: &radix_module::driver::AnalyzedModule,
    import: &LibraryImportBinding,
    hir_items: &[(String, LibraryItemKind, DefId)],
    hir_import_bindings: &[(String, Symbol, DefId)],
) -> (Option<DefId>, BTreeMap<String, DefId>) {
    let binding_def_id = hir_import_bindings
        .iter()
        .find(|(name, _, _)| name.as_str() == import.binding)
        .map(|(_, _, def_id)| *def_id)
        .or_else(|| {
            hir_items
                .iter()
                .find(|(name, _, _)| name.as_str() == import.binding)
                .map(|(_, _, def_id)| *def_id)
        });
    let imported_type_def_ids = hir_import_bindings
        .iter()
        .find(|(name, _, _)| name.as_str() == import.binding)
        .map(|(_, binding, _)| {
            analysis
                .resolver
                .imported_file_type_exports(*binding)
                .into_iter()
                .map(|export| {
                    (
                        analysis.interner.resolve(export.member).to_owned(),
                        export.def_id,
                    )
                })
                .collect::<BTreeMap<_, _>>()
        })
        .unwrap_or_default();
    (binding_def_id, imported_type_def_ids)
}

/// Reject an unbound import whose surface names are not covered by syntax item rows.
/// This compares names only, not HIR definition existence or item kind; successful coverage
/// permits the caller to register fallback synthetic ids. Empty export surfaces are valid.
fn ensure_library_members_have_bindings(
    import: &LibraryImportBinding,
    exported_members: &BTreeMap<String, VisibilityTier>,
    interface_items: &[LibraryInterfaceItem],
) -> Result<(), Diagnostic> {
    for exported_member in exported_members.keys() {
        if interface_items
            .iter()
            .all(|item| item.exported_name != *exported_member)
        {
            return Err(crate::package_diagnostic_error(format!(
                "library import `{}` did not produce binding `{}` in analyzed HIR",
                import.module.package, import.binding
            ))
            .with_span(import.import_span));
        }
    }
    Ok(())
}

/// Flat name indexes of an analyzed unit: declared items by (name, kind)
/// and import bindings by name, for provenance lookups.
fn library_hir_name_index(
    analysis: &radix_module::driver::AnalyzedModule,
) -> (
    Vec<(String, LibraryItemKind, DefId)>,
    Vec<(String, Symbol, DefId)>,
) {
    let hir_items = analysis
        .hir
        .items
        .iter()
        .filter_map(|item| {
            hir_item_name_and_kind(item, &analysis.interner)
                .map(|(name, kind)| (name, kind, item.def_id))
        })
        .collect::<Vec<_>>();
    let hir_import_bindings = analysis
        .hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Import(import) => Some(import),
            _ => None,
        })
        .flat_map(|import| {
            import.items.iter().map(|item| {
                let binding = item.alias.unwrap_or(item.name);
                (
                    analysis.interner.resolve(binding).to_owned(),
                    binding,
                    item.def_id,
                )
            })
        })
        .collect::<Vec<_>>();
    (hir_items, hir_import_bindings)
}

/// Source-ordered public import bindings for nested `alias.member` surfaces and re-export paths.
/// Resolves all non-target imports and default names before filtering: an invalid non-public
/// import can therefore still fail the query. Returns the first error, never a partial list.
fn public_library_imports(
    import: &LibraryImportBinding,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<Vec<LibraryImportBinding>, Diagnostic> {
    let mut diagnostics = Vec::new();
    let imports = library_imports_for_module(
        &import.module,
        library_resolver,
        library_cache,
        &mut diagnostics,
    )
    .0
    .into_iter()
    .filter(|binding| binding.visibility == Visibility::Public)
    .collect::<Vec<_>>();
    if let Some(error) = take_first_error(&mut diagnostics) {
        return Err(error);
    }
    Ok(imports)
}

/// The HIR definition of `local_name` when the analyzed unit defines an
/// item of exactly this kind under that name.
fn lookup_library_item_def_id(
    hir_items: &[(String, LibraryItemKind, DefId)],
    local_name: &str,
    kind: &LibraryItemKind,
) -> Option<DefId> {
    hir_items
        .iter()
        .find(|(name, item_kind, _)| name == local_name && item_kind == kind)
        .map(|(_, _, def_id)| *def_id)
}

/// Select a provider class by spelling alone: `norma` is `Builtin`, all others are `Package`.
/// Locked and home-resolved Norma modules share this identity; install path/version do not
/// distinguish cache entries or provenance identities.
pub(crate) fn library_identity(module: &ResolvedLibraryModule) -> LibraryIdentity {
    let provider = if module.package == "norma" {
        LibraryProvider::Builtin(module.package.clone())
    } else {
        LibraryProvider::Package(module.package.clone())
    };
    LibraryIdentity {
        provider,
        module_path: module.module_path.clone(),
    }
}

/// Collect source-ordered declaration rows for provenance, excluding explicit private annotations.
///
/// Unlike the export-surface filter, this retains unmarked declarations. Re-exports are handled
/// separately rather than flattened into item rows. Async is copied only from an already-cached
/// extracted callable and otherwise remains false; this scan does not initiate analysis.
fn library_interface_items(
    import: &LibraryImportBinding,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<Vec<LibraryInterfaceItem>, Diagnostic> {
    let cached = load_cached_library_interface(&import.module, library_cache)?;

    let mut items = Vec::new();
    for stmt in &cached.program.statements {
        if has_private_visibility_annotation(stmt, &cached.interner) {
            continue;
        }
        if let Some(mut item) = library_interface_item(stmt, &cached.interner)? {
            item.is_async = cached
                .file_interface
                .as_ref()
                .and_then(|interface| interface.exports.get(&item.exported_name))
                .is_some_and(|export| {
                    matches!(
                        &export.kind,
                        radix_module::file_interface::FileExportKind::Function(callable) if callable.is_async
                    )
                });
            items.push(item);
        }
    }
    Ok(items)
}

/// Whether a function body contains a host-stream `ad` expression for provenance failure shape.
///
/// A bodyless declaration returns false; a declared alternate exit is handled separately by the
/// caller. Stops descending expressions once a stream is found, but reports any recorded walk
/// depth refusal instead of guessing false: an incomplete scan must not change the exported
/// call's failure convention. This is a syntax scan, not semantic effect analysis.
fn function_body_contains_ad(
    body: Option<&radix_module::syntax::BlockStmt>,
) -> Result<bool, Diagnostic> {
    /// Expression visitor retaining both positive evidence and any incomplete-walk refusal.
    struct AdFinder {
        /// An `ad` expression has been seen; further expression descent is unnecessary.
        found: bool,
        /// Depth the walker refused to enter, if it stopped short.
        depth_exceeded: Option<radix_module::syntax::DepthExceeded>,
    }
    impl Visitor for AdFinder {
        fn on_depth_exceeded(&mut self, exceeded: radix_module::syntax::DepthExceeded) {
            self.depth_exceeded = Some(exceeded);
        }

        fn visit_expr(&mut self, expr: &Expr) {
            if self.found {
                return;
            }
            if matches!(expr.kind, ExprKind::Route(_)) {
                self.found = true;
                return;
            }
            walk_expr(self, expr);
        }
    }
    let Some(body) = body else {
        return Ok(false);
    };
    let mut finder = AdFinder {
        found: false,
        depth_exceeded: None,
    };
    finder.visit_block(body);
    if let Some(exceeded) = finder.depth_exceeded {
        return Err(crate::package_diagnostic_error(format!(
            "function body exceeds the AST walk depth limit ({}): cannot decide whether it opens a host stream",
            exceeded.limit
        )));
    }
    Ok(finder.found)
}

/// Map a syntax declaration to a provenance row, using its owning interner.
///
/// The caller filters explicit private annotations. Variables with identifier bindings become
/// `Const` rows; other patterns and unrelated statements yield `None`. Unions share the `Enum`
/// kind. Function failure shape is declared-or-host-stream; async starts false until a cached
/// callable supplies it. Excessive AST-walk depth propagates a diagnostic rather than a row.
fn library_interface_item(
    stmt: &radix_module::syntax::Stmt,
    interner: &Interner,
) -> Result<Option<LibraryInterfaceItem>, Diagnostic> {
    let (name, kind, is_failable) = match &stmt.kind {
        StmtKind::Interface(interface) => (
            interner.resolve(interface.name.name),
            LibraryItemKind::Interface,
            false,
        ),
        StmtKind::Func(func) => (
            interner.resolve(func.name.name),
            LibraryItemKind::Function,
            // Declared ⇥ or host `ad` materialize (codegen-failable for fac/cape).
            func.err.is_some() || function_body_contains_ad(func.body.as_ref())?,
        ),
        StmtKind::TypeAlias(alias) => (
            interner.resolve(alias.name.name),
            LibraryItemKind::TypeAlias,
            false,
        ),
        StmtKind::Class(class) => (
            interner.resolve(class.name.name),
            LibraryItemKind::Struct,
            false,
        ),
        StmtKind::Enum(enm) => (
            interner.resolve(enm.name.name),
            LibraryItemKind::Enum,
            false,
        ),
        StmtKind::Union(union) => (
            interner.resolve(union.name.name),
            LibraryItemKind::Enum,
            false,
        ),
        StmtKind::Var(var) => {
            let radix_module::syntax::BindingPattern::Ident(ident) = &var.binding else {
                return Ok(None);
            };
            (interner.resolve(ident.name), LibraryItemKind::Const, false)
        }
        _ => return Ok(None),
    };
    Ok(Some(LibraryInterfaceItem {
        exported_name: name.to_owned(),
        kind,
        is_failable,
        is_async: false,
    }))
}

/// Name and library kind of one HIR item, for provenance lookup; schemas
/// and imports have no library row.
fn hir_item_name_and_kind(
    item: &radix_module::hir::HirItem,
    interner: &Interner,
) -> Option<(String, LibraryItemKind)> {
    match &item.kind {
        HirItemKind::Interface(interface) => Some((
            interner.resolve(interface.name).to_owned(),
            LibraryItemKind::Interface,
        )),
        HirItemKind::Function(func) => Some((
            interner.resolve(func.name).to_owned(),
            LibraryItemKind::Function,
        )),
        HirItemKind::TypeAlias(alias) => Some((
            interner.resolve(alias.name).to_owned(),
            LibraryItemKind::TypeAlias,
        )),
        HirItemKind::Struct(strukt) => Some((
            interner.resolve(strukt.name).to_owned(),
            LibraryItemKind::Struct,
        )),
        HirItemKind::Enum(enm) => {
            Some((interner.resolve(enm.name).to_owned(), LibraryItemKind::Enum))
        }
        HirItemKind::Constant(konst) => Some((
            interner.resolve(konst.name).to_owned(),
            LibraryItemKind::Const,
        )),
        HirItemKind::Schema(_) | HirItemKind::Import(_) | HirItemKind::Space(_) => None,
    }
}

#[cfg(test)]
#[path = "library_test.rs"]
mod tests;

#[cfg(test)]
#[path = "norma_dead_defaults_test.rs"]
mod norma_dead_defaults_test;

#[cfg(test)]
#[path = "library_transitive_nominal_test.rs"]
mod transitive_nominal_tests;

#[cfg(test)]
#[path = "library_air_import_boundary_test.rs"]
mod air_import_boundary_tests;

// Depth-limit rejection pins the failure-shape scan: an incomplete walk must not masquerade
// as a function with no host-stream operations.
#[cfg(test)]
#[path = "ad_finder_budget_test.rs"]
mod ad_finder_budget_test;

#[cfg(all(test, feature = "hir-fhir"))]
#[path = "library_bundle_test.rs"]
mod bundle_tests;
