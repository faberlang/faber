//! FHIR package metadata, shared envelope checks, and the legacy postcard package codec.
//!
//! A package groups ordered module artifacts with entry, import, and dependency coordinates. Each
//! unit retains its own HIR, type, symbol, resolver, and presentation tables; numeric IDs are not
//! package-global. Compiler-side snapshot assembly and analyzed-module reconstruction live in
//! `radix-module/src/hir/package.rs`, not in this format layer. Source-graph discovery and package
//! persistence live in `radix-program/src/fhir.rs`. Consumers still apply their own HIR admission
//! and MIR lowering/linking checks after reconstruction.
//!
//! [`FhirPackage`] holds postcard unit bytes in memory. The live package codecs,
//! [`crate::encode_package_msgpack`] and [`crate::decode_package_msgpack`], translate those bytes
//! to and from nested named `MessagePack` values. [`encode_package`] and [`decode_package`] here
//! retain the separate, version-1 postcard envelope; neither decoder falls back to the other.
//! Package and unit schema versions are independent gates.
//!
//! Producers supply package-relative canonical paths and coherent module metadata. Decoding checks
//! unit integrity and matching source-hash strings, strict module/dependency/link order, one
//! flagged entry matching `entry_path`, and local-link target membership. It does not normalize
//! paths, parse frontmatter, verify source bytes, or acquire dependencies. Identity, module
//! segments, exports, and library-import coordinates are carried without semantic checks. Ordering
//! uses Rust string comparison on stored keys, not path collation or a topological dependency
//! order. Local cycles, self-links, and modules unreachable from the entry are not rejected here.
//!
//! Encoders preserve supplied order rather than repairing it. Decode failures return
//! [`FhirPackageError`] without a partial package. All operations are in memory: no source reads,
//! filesystem discovery, external processes, diagnostic emission, or frontend passes occur here.

use crate::artifact::{HirArtifact, SCHEMA_VERSION};
use crate::decode::decode as decode_unit;
use serde::{Deserialize, Serialize};

/// Version accepted by the live `MessagePack` package decoder, independent of [`SCHEMA_VERSION`].
///
/// Version 2 identifies the named-map envelope. Writers must stamp this value themselves;
/// serialization does not replace a caller-supplied version. The live decoder rejects other
/// envelope versions and classifies recognized legacy prefixes separately.
pub const PACKAGE_SCHEMA_VERSION: u32 = 2;

/// Version accepted by [`decode_package`], the legacy postcard envelope decoder.
///
/// This is not a unit artifact version. The live `MessagePack` decoder does not load this envelope
/// as a compatibility fallback.
pub const LEGACY_PACKAGE_SCHEMA_VERSION: u32 = 1;

/// Conventional package artifact extension, without the leading dot; codecs do not inspect names.
pub const FHIR_PACKAGE_EXTENSION: &str = "fhirpkg";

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

/// One module's portable metadata and serialized analyzed-HIR artifact.
///
/// The producer must keep path, segments, exports, imports, and unit data coherent. Decoding
/// validates the unit and the checks described on [`FhirPackage`], not every metadata relationship.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FhirPackageModule {
    /// Canonical package-root-relative path, such as `src/main.fab`; the module ordering key.
    /// Decoding compares strings but does not enforce relativity or normalize separators/segments.
    /// It also does not compare this key with the unit's `source_identity.relative_path`.
    pub path: String,
    /// Logical module-name segments, such as `["main"]`; not rederived from `path` on decode. An
    /// empty vector is preserved for the caller to interpret.
    pub module_segments: Vec<String>,
    /// Whether this is the entry module. Exactly one module must be flagged and match `entry_path`.
    /// This does not require an executable entry block in the embedded HIR.
    pub is_entry: bool,
    /// Public export names for package assembly without source access; empty means none recorded.
    /// Producers sort/deduplicate these names; decoding does not check order or agreement with HIR.
    pub export_names: Vec<String>,
    /// Explicit local imports, strictly sorted and unique by binding; empty means no recorded
    /// links.
    pub local_links: Vec<LocalLinkWire>,
    /// Library coordinates used by this module; empty means none recorded. The builder sorts these
    /// records, but decoding does not validate their order or resolution.
    pub library_imports: Vec<LibraryImportWire>,
    /// Producer's SHA-256 hex of the original source bytes, compared literally with the unit's
    /// `source_identity.content_hash`. Neither the hex syntax nor the original bytes are checked
    /// here.
    pub source_hash: String,
    /// Manifest copy of the unit schema version, checked separately for module-attributed errors.
    pub unit_schema_version: u32,
    /// Postcard-encoded [`HirArtifact`] with its own version, shape hash, and companion tables.
    /// The live `MessagePack` package wire embeds a named value instead, converting at codec
    /// boundaries. Empty bytes cannot decode as a unit; there is no absent-unit sentinel.
    pub unit: Vec<u8>,
}

/// Owned package envelope used by both package codecs.
///
/// Valid decoded packages have strictly increasing module paths and dependency names, one flagged
/// entry matching `entry_path`, and strictly increasing local bindings with existing module
/// targets. Each unit has passed its version, wire-shape, and referential-integrity gates, and its
/// content-hash string agrees with the module record. These checks do not reestablish semantic
/// analysis or prove that a backend can execute the package. Public construction alone establishes
/// none of these facts. Derived serde deserialization alone also bypasses the gates: load wire
/// bytes through the package codec entry points rather than treating `Deserialize` as validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FhirPackage {
    /// Envelope version: [`PACKAGE_SCHEMA_VERSION`] for live `MessagePack`, or
    /// [`LEGACY_PACKAGE_SCHEMA_VERSION`] for legacy postcard. First positional field in postcard;
    /// emitted first as a named key in `MessagePack`, whose decoder looks it up by name.
    pub package_schema_version: u32,
    /// Manifest coordinates, preserved without manifest validation.
    pub identity: PackageIdentityWire,
    /// Exact path of the single module flagged as the entry; no path normalization occurs here.
    pub entry_path: String,
    /// Entry frontmatter as TOML text for the caller to parse. `None` means no frontmatter was
    /// recorded; `Some("")` is distinct and preserved. This crate has no TOML parser.
    pub entry_frontmatter: Option<String>,
    /// Module records, strictly sorted by `path` and unique. Empty tables fail the entry check.
    pub modules: Vec<FhirPackageModule>,
    /// Dependency records, strictly sorted by `name` and unique; an empty list is permitted.
    pub dependencies: Vec<PackageDependencyWire>,
}

impl From<&FhirPackage> for BundleManifest {
    fn from(pkg: &FhirPackage) -> Self {
        Self {
            bundle_schema_version: BUNDLE_SCHEMA_VERSION,
            identity: pkg.identity.clone(),
            entry_path: pkg.entry_path.clone(),
            entry_frontmatter: pkg.entry_frontmatter.clone(),
            dependencies: pkg.dependencies.clone(),
            modules: pkg
                .modules
                .iter()
                .map(|module| BundleModule {
                    path: module.path.clone(),
                    module_segments: module.module_segments.clone(),
                    is_entry: module.is_entry,
                    export_names: module.export_names.clone(),
                    local_links: module.local_links.clone(),
                    library_imports: module.library_imports.clone(),
                    source_hash: module.source_hash.clone(),
                    freshness_stamp: None,
                    unit_schema_version: module.unit_schema_version,
                })
                .collect(),
        }
    }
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

/// Legacy-decoder module record with an owned, decoded unit in place of postcard bytes.
///
/// Produced by [`decode_package`] after unit validation; this is portable data, not a reconstructed
/// compiler module or an unforgeable validation token. The live `MessagePack` decoder instead
/// returns [`FhirPackage`] with postcard unit bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedFhirPackageModule {
    /// Module ordering key, copied from `FhirPackageModule::path` without normalization.
    pub path: String,
    /// Logical module-name segments, copied without checking their relation to `path`.
    pub module_segments: Vec<String>,
    /// Entry designation, checked against the enclosing package's `entry_path`.
    pub is_entry: bool,
    /// Recorded public exports; neither sorted nor semantically checked by the decoder.
    pub export_names: Vec<String>,
    /// Validated binding order/uniqueness and target membership, not resolved export identities.
    pub local_links: Vec<LocalLinkWire>,
    /// Recorded library coordinates, not acquired dependency artifacts.
    pub library_imports: Vec<LibraryImportWire>,
    /// Decoded artifact with its unit-local arenas and side tables; no compiler arena
    /// reconstruction.
    pub unit: HirArtifact,
}

/// Legacy postcard decoder's owned result after unit and package checks.
///
/// Ordering and metadata meanings match [`FhirPackage`]. Unit schema and source-hash manifest
/// copies are omitted after checking; each decoded unit retains its own header and source identity.
/// Callers can construct or mutate this value, so the type itself does not preserve a validation
/// proof.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedFhirPackage {
    /// Package coordinates, copied without manifest interpretation.
    pub identity: PackageIdentityWire,
    /// Path of the one module whose entry flag is set.
    pub entry_path: String,
    /// Unparsed entry frontmatter; `None` means absent, not a parse failure.
    pub entry_frontmatter: Option<String>,
    /// Validated modules in strict path order; successful decoding requires a nonempty list.
    pub modules: Vec<DecodedFhirPackageModule>,
    /// Strictly name-ordered dependency coordinates; empty is permitted and acquisition is
    /// external.
    pub dependencies: Vec<PackageDependencyWire>,
}

// ---------------------------------------------------------------------------
// FhirPackageError
// ---------------------------------------------------------------------------

/// Package codec, integrity, and downstream dependency failures.
///
/// Decoders return the first encountered failure rather than a partial package or diagnostics. Only
/// `Malformed` exposes an underlying error through `std::error::Error::source`; other detail
/// strings and module coordinates are carried directly. Dependency acquisition itself is not done
/// by this crate, though its callers share this error surface.
#[derive(Debug)]
pub enum FhirPackageError {
    /// A postcard serialization or decoding failure; the wrapped error is also the error source.
    /// The legacy envelope decoder uses this for malformed input, while package assembly can use
    /// it for unit serialization failures.
    Malformed(postcard::Error),
    /// `MessagePack` syntax/shape failure, or another codec error reduced to detail text.
    MalformedMsgpack(String),
    /// Input ended before the envelope could be consumed.
    TruncatedPackage,
    /// Envelope version mismatch.
    ///
    /// `found` is the input version and `expected` is the selected decoder's accepted version;
    /// oversized `MessagePack` values are reported as `u32::MAX`.
    UnsupportedPackageSchemaVersion { found: u32, expected: u32 },
    /// The live decoder recognized an integer prefix with following bytes as a legacy envelope. No
    /// fallback postcard decoding occurs; the package must be rebuilt for the live format.
    LegacyPostcardPackage {
        /// Version inferred from the rejected prefix, not proof of a fully decoded legacy envelope.
        found: u32,
        /// Live `MessagePack` package version accepted by this reader.
        expected: u32,
    },
    /// An embedded unit's manifest version or nested header version is unsupported.
    UnsupportedUnitSchemaVersion {
        /// Package-relative module path used to attribute the failure.
        module: String,
        /// Rejected version; oversized `MessagePack` values are represented by `u32::MAX`.
        found: u32,
        /// Unit schema version accepted by this reader.
        expected: u32,
    },
    /// A nested `MessagePack` unit has a different derived wire shape despite an accepted version.
    /// The legacy postcard decoder instead wraps unit shape errors in `MalformedUnit`.
    UnsupportedUnitWireShape {
        /// Module path whose nested unit failed the shape gate.
        module: String,
        /// Shape hash recorded in the nested unit.
        found: u64,
        /// Shape hash derived by this reader.
        expected: u64,
    },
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
    /// Module and unit disagree on the recorded source hash; no source bytes are read to check it.
    MismatchedContentHash {
        /// Module path whose two hash strings differ.
        module: String,
        /// Hash string declared by the module record.
        expected: String,
        /// Hash string in the embedded unit's source identity.
        actual: String,
    },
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
            Self::Malformed(inner) => write!(f, "malformed FHIR package: {inner}"),
            Self::MalformedMsgpack(detail) => {
                write!(f, "malformed MessagePack FHIR package: {detail}")
            }
            Self::TruncatedPackage => write!(f, "truncated FHIR package: unexpected end of data"),
            Self::UnsupportedPackageSchemaVersion { found, expected } => write!(
                f,
                "unsupported FHIR package schema version {found} (expected {expected})"
            ),
            Self::LegacyPostcardPackage { found, expected } => write!(
                f,
                "legacy postcard-encoded FHIR package (schema v{found}) is no longer readable; \
                 the live wire is MessagePack package schema v{expected} (ratcheted in FPF-5); \
                 rebuild the package"
            ),
            Self::UnsupportedUnitSchemaVersion {
                module,
                found,
                expected,
            } => write!(
                f,
                "unsupported unit schema version {found} in module `{module}` (expected {expected})"
            ),
            Self::UnsupportedUnitWireShape {
                module,
                found,
                expected,
            } => write!(
                f,
                "unit in module `{module}` has wire shape {found:#018x} but this build reads {expected:#018x} \
                 (a serialized type changed without a schema version bump); rebuild the package"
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
            Self::MismatchedContentHash {
                module,
                expected,
                actual,
            } => write!(
                f,
                "FHIR package module `{module}` source hash mismatch (expected {expected}, artifact has {actual})"
            ),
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

impl std::error::Error for FhirPackageError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Malformed(inner) => Some(inner),
            _ => None,
        }
    }
}

impl From<crate::msgpack::MsgpackError> for FhirPackageError {
    /// Preserve package errors and version/truncation categories at the loader boundary. Other
    /// codec failures lose their original structure and become `MalformedMsgpack` text.
    fn from(error: crate::msgpack::MsgpackError) -> Self {
        match error {
            crate::msgpack::MsgpackError::InvalidPackage(inner) => inner,
            crate::msgpack::MsgpackError::UnsupportedPackageSchemaVersion { found, expected } => {
                Self::UnsupportedPackageSchemaVersion { found, expected }
            }
            crate::msgpack::MsgpackError::Truncated => Self::TruncatedPackage,
            crate::msgpack::MsgpackError::Decode(detail)
            | crate::msgpack::MsgpackError::Encode(detail) => Self::MalformedMsgpack(detail),
            crate::msgpack::MsgpackError::Invalid(inner) => {
                Self::MalformedMsgpack(inner.to_string())
            }
            crate::msgpack::MsgpackError::UnsupportedSchemaVersion { found, expected } => {
                Self::MalformedMsgpack(format!(
                    "unsupported msgpack unit schema version {found} (expected {expected})"
                ))
            }
            crate::msgpack::MsgpackError::UnsupportedWireShape { found, expected } => {
                Self::MalformedMsgpack(format!(
                    "unsupported msgpack unit wire shape {found:#018x} (expected {expected:#018x})"
                ))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Codec
// ---------------------------------------------------------------------------

/// Serialize a package to legacy postcard envelope bytes without validating it.
///
/// The caller must stamp [`LEGACY_PACKAGE_SCHEMA_VERSION`] for [`decode_package`] to accept the
/// result. This function preserves supplied order and versions, including invalid ones; package
/// assembly owns canonicalization. The live package writer is [`crate::encode_package_msgpack`].
/// Serialization is deterministic for a fixed value and performs no I/O.
///
/// # Errors
///
/// Returns the underlying `postcard::Error` if serialization fails. Success alone proves neither
/// package validity nor decodability under the selected version.
pub fn encode_package(pkg: &FhirPackage) -> Result<Vec<u8>, postcard::Error> {
    postcard::to_allocvec(pkg)
}

/// Decode a legacy postcard envelope into owned module artifacts after integrity checks.
///
/// Accepts only [`LEGACY_PACKAGE_SCHEMA_VERSION`]. The live package decoder is
/// [`crate::decode_package_msgpack`], which does not fall back to this function. Checks run in
/// order:
///
/// 1. read the envelope's positional version prefix, then deserialize the envelope;
/// 2. for each module in supplied order, check its manifest unit version, call [`crate::decode()`]
///    for unit version/shape/integrity checks, then compare the source-hash strings;
/// 3. check module order and entry flags, dependency order/uniqueness, and local-link
///    order/targets.
///
/// The prefix check deliberately runs before full envelope decoding: a foreign positional layout
/// must produce a compatibility error rather than a misleading payload-field failure. Unlike the
/// standalone unit decoder, this legacy path delegates envelope consumption to
/// `postcard::from_bytes` and has no explicit check for a remaining byte slice.
///
/// Returns portable artifacts, not reconstructed analyzed compiler modules. No frontend phase,
/// dependency lookup, source read, or frontmatter parsing runs. Paths and other unchecked metadata
/// retain the producer obligations described on [`FhirPackage`].
///
/// # Errors
///
/// Returns [`FhirPackageError::TruncatedPackage`] or [`FhirPackageError::Malformed`] for envelope
/// decoding failures, or [`FhirPackageError::UnsupportedPackageSchemaVersion`] for a wrong prefix.
/// A manifest unit-version mismatch is [`FhirPackageError::UnsupportedUnitSchemaVersion`]; all
/// errors from the unit decoder, including its version/shape gates, become
/// [`FhirPackageError::MalformedUnit`] with module attribution. Hash disagreement and shared table
/// checks return their corresponding [`FhirPackageError`] variants. No partial package is returned.
pub fn decode_package(bytes: &[u8]) -> Result<DecodedFhirPackage, FhirPackageError> {
    let (schema_version, _rest) = postcard::take_from_bytes::<u32>(bytes).map_err(|e| {
        if matches!(e, postcard::Error::DeserializeUnexpectedEnd) {
            FhirPackageError::TruncatedPackage
        } else {
            FhirPackageError::Malformed(e)
        }
    })?;
    if schema_version != LEGACY_PACKAGE_SCHEMA_VERSION {
        return Err(FhirPackageError::UnsupportedPackageSchemaVersion {
            found: schema_version,
            expected: LEGACY_PACKAGE_SCHEMA_VERSION,
        });
    }

    let pkg: FhirPackage = postcard::from_bytes(bytes).map_err(|e| {
        if matches!(e, postcard::Error::DeserializeUnexpectedEnd) {
            FhirPackageError::TruncatedPackage
        } else {
            FhirPackageError::Malformed(e)
        }
    })?;

    let mut modules = Vec::with_capacity(pkg.modules.len());
    // Keep decoded units beside the envelope until all shared checks pass.
    for module in &pkg.modules {
        if module.unit_schema_version != SCHEMA_VERSION {
            return Err(FhirPackageError::UnsupportedUnitSchemaVersion {
                module: module.path.clone(),
                found: module.unit_schema_version,
                expected: SCHEMA_VERSION,
            });
        }
        let unit = decode_unit(&module.unit).map_err(|error| FhirPackageError::MalformedUnit {
            module: module.path.clone(),
            detail: error.to_string(),
        })?;
        if unit.source_identity.content_hash != module.source_hash {
            return Err(FhirPackageError::MismatchedContentHash {
                module: module.path.clone(),
                expected: module.source_hash.clone(),
                actual: unit.source_identity.content_hash.clone(),
            });
        }
        modules.push(DecodedFhirPackageModule {
            path: module.path.clone(),
            module_segments: module.module_segments.clone(),
            is_entry: module.is_entry,
            export_names: module.export_names.clone(),
            local_links: module.local_links.clone(),
            library_imports: module.library_imports.clone(),
            unit,
        });
    }

    validate_manifest_tables(&BundleManifest::from(&pkg))?;

    Ok(DecodedFhirPackage {
        identity: pkg.identity,
        entry_path: pkg.entry_path,
        entry_frontmatter: pkg.entry_frontmatter,
        modules,
        dependencies: pkg.dependencies,
    })
}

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
