//! FHIR package metadata and shared envelope checks.
//!
//! A package groups ordered module artifacts with entry, import, and dependency coordinates. Each
//! unit retains its own HIR, type, symbol, resolver, and presentation tables; numeric IDs are not
//! package-global. Compiler-side snapshot assembly and analyzed-module reconstruction live in
//! `radix-module/src/hir/package.rs`, not in this format layer. Source-graph discovery and package
//! persistence live in `radix-program/src/fhir.rs`. Consumers still apply their own HIR admission
//! and MIR lowering/linking checks after reconstruction.
//!
//! Bundle manifests contain package coordinates and per-module metadata. Validation checks
//! edition, ordering, entry membership, and local links without reading files or unit contents.

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Wire types
// ---------------------------------------------------------------------------

/// Version of the bundle index, independent of the unit HIR schema.
pub const BUNDLE_SCHEMA_VERSION: u32 = 1;

/// Index of a pre-cached source package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleManifest {
    /// Bundle index schema version.
    pub bundle_schema_version: u32,
    /// Package coordinates.
    pub identity: PackageIdentityWire,
    /// Package-relative entry path (the source root for entryless libraries).
    pub entry_path: String,
    /// Entry frontmatter as TOML text, if present.
    pub entry_frontmatter: Option<String>,
    /// Declared dependencies, sorted by name.
    pub dependencies: Vec<PackageDependencyWire>,
    /// Bundled modules, sorted by path.
    pub modules: Vec<BundleModule>,
}

/// Portable module metadata; the analyzed unit itself is stored in `path`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleModule {
    /// Authored path relative to the package root.
    pub path: String,
    /// Logical module namespace segments.
    pub module_segments: Vec<String>,
    /// Whether this is the selected entry module.
    pub is_entry: bool,
    /// Sorted, deduplicated public exports.
    pub export_names: Vec<String>,
    /// Bindings to modules in the bundle, sorted by binding.
    pub local_links: Vec<LocalLinkWire>,
    /// Provider-qualified library references, sorted by binding/package/module.
    pub library_imports: Vec<LibraryImportWire>,
    /// SHA-256 hex of the bytes preceding the embedded HIR marker.
    pub source_hash: String,
    /// Import-aware dual-document stamp, absent when freshness cannot be proven.
    #[serde(default)]
    pub freshness_stamp: Option<String>,
    /// Version of the embedded unit's portable HIR schema.
    pub unit_schema_version: u32,
}

/// Portable manifest coordinates, without build-host metadata.
///
/// `name` and `version` are preserved verbatim without syntax checks. `edition` must name a
/// supported canonical Faber edition (`balbus`, `hyginus`, ...) and is validated on package
/// decoding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackageIdentityWire {
    /// Declared package name, not a filesystem location.
    pub name: String,
    /// Declared package version text; not parsed or compared by this crate.
    pub version: String,
    /// Declared canonical language edition name, validated against [`radix_lexer::Edition`] on
    /// package decode; not an instruction to rerun analysis on load.
    pub edition: String,
}

/// Recorded dependency coordinates for acquisition and policy checks outside the codec.
///
/// Decoding requires strict name order and uniqueness, but does not fetch an artifact or verify its
/// version, lock identity, or checksum. An empty dependency list means no recorded dependencies,
/// not that all library imports were independently checked against a store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackageDependencyWire {
    /// Dependency name, also the uniqueness and ordering key within the envelope.
    pub name: String,
    /// Recorded version text, interpreted by the package/store layer.
    pub version: String,
    /// Opaque lock/source coordinate; the source-package writer uses `"unlocked"` if no lock row
    /// exists.
    pub lock_identity: String,
    /// Optional checksum text for a downstream consumer; `None` means no checksum was recorded.
    /// This crate neither interprets nor verifies a present checksum.
    pub checksum: Option<String>,
}

/// Source-independent library import coordinate, without a host interface path.
///
/// The format carries these strings unchanged; it does not resolve the library or require a
/// matching dependency row. Package adaptation and library acquisition own those checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryImportWire {
    /// Importing module's local binding, including any source alias.
    pub binding: String,
    /// Provider package name, not its installed directory.
    pub package: String,
    /// Provider-relative module-name segments in namespace order; an empty vector is preserved.
    pub module: Vec<String>,
}

/// Explicit package-internal binding-to-module link used for source-independent reconstruction.
///
/// Decoding checks binding order/uniqueness within the importing module and target-path membership
/// in the module table. It does not verify that the binding occurs in that unit's HIR or name an
/// individual export. Consumers need not rediscover local targets from source files.
/// Target membership permits self-links and cycles; it establishes no initialization or compilation
/// order. Link lists are metadata for reconstruction, not a flattened HIR call graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalLinkWire {
    /// Local import binding; strict string order is required within a module's link list.
    pub binding: String,
    /// Target module's exact `path` string, supplied as a canonical package-root-relative path.
    pub target: String,
}

/// Validate bundle identity, ordering, entry, dependency and link invariants.
///
/// This does not check unit schemas, paths, source hashes or unit contents.
///
/// # Errors
/// Returns the first unsupported schema, invalid identity, module table, dependency or local link.
pub fn validate_bundle_manifest(pkg: &BundleManifest) -> Result<(), FhirPackageError> {
    if pkg.bundle_schema_version != BUNDLE_SCHEMA_VERSION {
        return Err(FhirPackageError::UnsupportedPackageSchemaVersion {
            found: pkg.bundle_schema_version,
            expected: BUNDLE_SCHEMA_VERSION,
        });
    }
    validate_manifest_tables(pkg)
}

/// Validate a library bundle, permitting no flagged entry module.
///
/// The caller must independently establish that the bundle is a library.
///
/// # Errors
/// Returns the first unsupported schema, identity, module table, dependency or local link.
pub fn validate_library_bundle_manifest(pkg: &BundleManifest) -> Result<(), FhirPackageError> {
    if pkg.bundle_schema_version != BUNDLE_SCHEMA_VERSION {
        return Err(FhirPackageError::UnsupportedPackageSchemaVersion {
            found: pkg.bundle_schema_version,
            expected: BUNDLE_SCHEMA_VERSION,
        });
    }
    validate_identity(pkg)?;
    validate_module_table(pkg, true)?;
    validate_dependencies(pkg)?;
    validate_local_links(pkg)
}

pub(crate) fn validate_manifest_tables(pkg: &BundleManifest) -> Result<(), FhirPackageError> {
    validate_identity(pkg)?;
    validate_module_table(pkg, false)?;
    validate_dependencies(pkg)?;
    validate_local_links(pkg)
}

// ---------------------------------------------------------------------------
// FhirPackageError
// ---------------------------------------------------------------------------

/// Manifest and downstream dependency validation failures.
#[derive(Debug)]
pub enum FhirPackageError {
    /// Bundle schema version mismatch.
    ///
    /// `found` is the input version and `expected` is the supported bundle version.
    UnsupportedPackageSchemaVersion { found: u32, expected: u32 },
    /// Embedded-unit decode or integrity failure.
    ///
    /// `module` identifies the unit by its stored module path. `detail` is the original error's
    /// display text rather than an error source or structured unit error.
    MalformedUnit { module: String, detail: String },
    /// Adjacent equal module paths in an otherwise expected strict ordering; `path` is the
    /// duplicate.
    DuplicateModulePath { path: String },
    /// No unique flagged entry agrees with the declared path; `entry` is the requested path. Covers
    /// zero/multiple flags and a sole flag on another module as well as an absent path.
    MissingEntry { entry: String },
    /// Invalid local link, also available to downstream resolution checks. `from` is the importing
    /// module and `to` is the missing target, or the repeated binding for a duplicate local link.
    DanglingModuleRef { from: String, to: String },
    /// Unavailable dependency coordinate, also used here for adjacent duplicate dependency names.
    /// `name` and `version` identify the first duplicate row or the downstream missing artifact.
    MissingDependencyArtifact { name: String, version: String },
    /// A record list decreases by its ordering key; `what` identifies `"module table"`,
    /// `"dependencies"`, or `"local links"`. Equal adjacent keys use the duplicate-specific errors.
    Unsorted { what: &'static str },
    /// Package identity declared an empty or unrecognized Faber language edition.
    UnsupportedEdition {
        /// The edition spelling found in `PackageIdentityWire.edition`.
        found: String,
        /// Comma-separated canonical edition names accepted by this reader.
        accepted: String,
    },
}

impl std::fmt::Display for FhirPackageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedPackageSchemaVersion { found, expected } => write!(
                f,
                "unsupported FHIR package schema version {found} (expected {expected})"
            ),
            Self::MalformedUnit { module, detail } => {
                write!(f, "malformed unit `{module}` in FHIR package: {detail}")
            }
            Self::DuplicateModulePath { path } => {
                write!(f, "duplicate module path `{path}` in FHIR package")
            }
            Self::MissingEntry { entry } => {
                write!(f, "FHIR package entry `{entry}` is not in the module table")
            }
            Self::DanglingModuleRef { from, to } => write!(
                f,
                "FHIR package module `{from}` references missing module/export `{to}`"
            ),
            Self::MissingDependencyArtifact { name, version } => {
                write!(
                    f,
                    "FHIR package dependency `{name}@{version}` is not available"
                )
            }
            Self::Unsorted { what } => {
                write!(f, "FHIR package {what} is not in canonical sorted order")
            }
            Self::UnsupportedEdition { found, accepted } => write!(
                f,
                "FHIR package declares unsupported Faber edition `{found}` (supported editions: {accepted})"
            ),
        }
    }
}

impl std::error::Error for FhirPackageError {}

// ---------------------------------------------------------------------------
// Package-level validation
// ---------------------------------------------------------------------------

/// Validate package identity fields checked at the FHIR wire boundary.
///
/// Requires `identity.edition` to match a canonical lowercase [`radix_lexer::Edition`] spelling
/// (`balbus`, `hyginus`, ...) with no extra whitespace.
fn validate_identity(pkg: &BundleManifest) -> Result<(), FhirPackageError> {
    if radix_lexer::Edition::parse(&pkg.identity.edition).is_none() {
        return Err(FhirPackageError::UnsupportedEdition {
            found: pkg.identity.edition.clone(),
            accepted: radix_lexer::Edition::accepted_names(),
        });
    }
    Ok(())
}

/// Check strict module-path order and entry flags, allowing entryless bundle libraries.
///
/// Paths are string keys, not normalized here. Returns the first adjacent duplicate or
/// decreasing pair, or `MissingEntry` for inconsistent flags.
fn validate_module_table(
    pkg: &BundleManifest,
    allow_entryless: bool,
) -> Result<(), FhirPackageError> {
    for pair in pkg.modules.windows(2) {
        if pair[0].path >= pair[1].path {
            if pair[0].path == pair[1].path {
                return Err(FhirPackageError::DuplicateModulePath {
                    path: pair[0].path.clone(),
                });
            }
            return Err(FhirPackageError::Unsorted {
                what: "module table",
            });
        }
    }

    // A path match alone is insufficient: multiple flags would make entry selection ambiguous.
    // The short-circuit length check also keeps indexing safe for an empty table.
    let flagged: Vec<_> = pkg
        .modules
        .iter()
        .filter(|module| module.is_entry)
        .map(|module| module.path.as_str())
        .collect();
    if !(allow_entryless && flagged.is_empty())
        && (flagged.len() != 1 || flagged[0] != pkg.entry_path)
    {
        return Err(FhirPackageError::MissingEntry {
            entry: pkg.entry_path.clone(),
        });
    }
    Ok(())
}

/// Require strictly increasing dependency names; an empty list is valid.
///
/// Equality uses `MissingDependencyArtifact` with the first row's coordinates, even though no store
/// lookup occurs. Decreasing names return `Unsorted`; versions and checksums are not interpreted.
fn validate_dependencies(pkg: &BundleManifest) -> Result<(), FhirPackageError> {
    for pair in pkg.dependencies.windows(2) {
        if pair[0].name >= pair[1].name {
            if pair[0].name == pair[1].name {
                return Err(FhirPackageError::MissingDependencyArtifact {
                    name: pair[0].name.clone(),
                    version: pair[0].version.clone(),
                });
            }
            return Err(FhirPackageError::Unsorted {
                what: "dependencies",
            });
        }
    }
    Ok(())
}

/// Check strict per-module binding order and exact target-path membership in the module table.
///
/// Empty link lists are valid. Duplicate bindings use `DanglingModuleRef` with the binding in `to`;
/// missing targets put the target path there instead. Decreasing bindings use `Unsorted`. Does not
/// check HIR bindings, exports, library imports, or path normalization. The set records only module
/// paths: duplicate path detection is `validate_module_table`'s responsibility, and link cycles or
/// self-links are accepted. The two decoders run the module check first.
fn validate_local_links(pkg: &BundleManifest) -> Result<(), FhirPackageError> {
    // Link validation needs only membership: preserve producer path spelling and do not resolve
    // filesystem paths or merge any unit-local identity spaces.
    let paths = pkg
        .modules
        .iter()
        .map(|module| module.path.as_str())
        .collect::<std::collections::BTreeSet<_>>();
    for module in &pkg.modules {
        for pair in module.local_links.windows(2) {
            if pair[0].binding >= pair[1].binding {
                if pair[0].binding == pair[1].binding {
                    return Err(FhirPackageError::DanglingModuleRef {
                        from: module.path.clone(),
                        to: pair[0].binding.clone(),
                    });
                }
                return Err(FhirPackageError::Unsorted {
                    what: "local links",
                });
            }
        }
        for link in &module.local_links {
            if !paths.contains(link.target.as_str()) {
                return Err(FhirPackageError::DanglingModuleRef {
                    from: module.path.clone(),
                    to: link.target.clone(),
                });
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[path = "package_test.rs"]
mod tests;
