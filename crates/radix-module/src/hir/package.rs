//! FHIR package assembly, source-independent loading, and device-body sidecar metadata.
//!
//! Assembly borrows coherent analyzed modules and combines their snapshots with caller-supplied
//! module paths, export/import tables, entry metadata, and dependency coordinates. It normalizes
//! ordering and process-local analysis stamps but does not validate the whole envelope.
//! Snapshotting locks carried provider units while copying them. The format crate `radix_hir_fhir`
//! owns schemas, codecs, and decode-time integrity gates; `radix_program` owns discovery,
//! dependency acquisition, and file writes.
//!
//! Loading accepts the live MessagePack package format, rejects retired postcard envelopes, and
//! reconstructs each unit through the single-unit artifact adapter without frontend re-entry.
//! Unit-local definition/node/type/symbol IDs remain local: module paths and portable import
//! identities, not numeric ID equality, connect units. No merged type arena or linked program is
//! produced here. Decoder checks establish entry consistency, table ordering/uniqueness, local
//! links, and embedded-unit integrity before a loaded package is returned.
//!
//! Device metadata records roles, launch visibility, constraints, effects, and optional canonical
//! MIR bytes. Collection creates empty body skeletons from HIR; attachment, compilation-mode
//! matching, and body-integrity checks are separate operations. The sidecar codec checks its own
//! byte header but not compiler/ABI compatibility or body validity. Its call graph covers recorded
//! direct same-module device calls, not a complete import-resolved graph. Failures return
//! structured package errors; these APIs report no diagnostics themselves and open no files or
//! processes. Consumers then select codegen, MIR lowering/linking, or sidecar persistence under
//! their own target and import gates.

use crate::driver::AnalyzedModule;
use crate::file_interface::{
    InterfaceBodyChannel, InterfaceCanonicalBody, InterfaceDeviceContract, InterfaceDeviceRole,
    InterfaceDeviceVisibility,
};
use crate::hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirStatementKind,
    HirTypeParamConstraint, NucleumRole,
};
use crate::semantic::format_faber_type;
use crate::semantic::passes::fragment_definition::{DeviceEffectKind, FragmentEffectTable};
use handroll::FxHashMap;
use radix_hir_fhir::{FhirPackageModule, SCHEMA_VERSION};
use radix_types::DeviceMode;
use serde::{Deserialize, Serialize};

/// Package wire records, schema constants, and codecs owned by `radix_hir_fhir`.
/// `encode_package`/`decode_package` are the legacy postcard codec; `load_package` uses
/// `MessagePack`.
pub use radix_hir_fhir::{
    DecodedFhirPackage, FhirPackage, FhirPackageError, LEGACY_PACKAGE_SCHEMA_VERSION, LibraryImportWire, LocalLinkWire,
    PACKAGE_SCHEMA_VERSION, PackageDependencyWire, PackageIdentityWire, decode_package, decode_package_msgpack,
    encode_package, encode_package_msgpack,
};

/// Compiler crate version used for exact device-body compatibility checks and cache identity.
///
/// This is not the FHIR schema version; body readers compare it as a string.
pub const NUCLEUM_COMPILER_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Device-body ABI generation used by compatibility checks and cache keys.
///
/// Currently matches `crate::mir::HOST_CALL_ABI_VERSION`. This constant keeps the metadata contract
/// explicit at the package boundary, independently of the envelope schema version.
pub const NUCLEUM_DEVICE_ABI_VERSION: u32 = 8;

/// One analyzed module plus caller-owned portable metadata for package assembly.
///
/// The analysis and all its arenas must come from one successful run. Paths must be canonical and
/// package-root-relative; imports use provider/package/module coordinates, not checkout paths.
/// Assembly trusts these inputs, sorts selected tables, and leaves envelope validation to decoding.
pub struct PackageUnitInput<'a> {
    /// Canonical path such as `src/main.fab`; also the unit's source-identity path.
    pub relative_path: String,
    /// Logical namespace segments in source order; copied without deriving them from the path.
    /// Empty means no namespace segments were supplied; assembly does not infer missing segments.
    pub module_segments: Vec<String>,
    /// Whether this is the sole entry module; callers must agree with the package entry path.
    pub is_entry: bool,
    /// Public export spellings; assembly sorts/deduplicates them. Empty means no public exports.
    pub export_names: Vec<String>,
    /// Captured local binding-to-module links; empty means none. Sorted by binding, not
    /// deduplicated.
    pub local_links: Vec<LocalLinkWire>,
    /// External binding/package/module references; empty means none. Assembly sorts these tuples.
    pub library_imports: Vec<LibraryImportWire>,
    /// Hex SHA-256 of original source bytes, copied into both envelope and unit source identity.
    /// Decode checks their equality; assembly does not read source or recompute the hash.
    pub content_hash: String,
    /// Analyzed HIR, presentation, arenas, and companion facts to snapshot without modifying them.
    pub analysis: &'a AnalyzedModule,
}

/// Assemble an in-memory FHIR envelope, discarding the separately collected device metadata.
///
/// Uses [`build_package_with_nucleum`], including its sorting, stamp normalization, and device
/// checks. `entry_path` must name the sole entry module; `entry_frontmatter` is optional TOML text
/// copied without parsing (`None` means absent). The caller supplies dependency coordinates; no
/// dependency is acquired here. Success is not whole-envelope validation: duplicate
/// paths/dependencies, bad links, and entry inconsistency are deferred to the format decoder.
/// Snapshotting locks carried provider units while copying them; no files are read or written.
///
/// # Errors
///
/// Returns `FhirPackageError::Malformed` on unit postcard encoding failure, or `MalformedUnit` for
/// signature-only importable device declarations or a cycle in the recorded device call graph.
///
/// # Panics
///
/// Can panic if analysis-held IDs or symbols do not belong to their supplied arenas. Assembly
/// assumes the coherent analyzed-module contract rather than checking ownership of each handle.
pub fn build_package(
    identity: PackageIdentityWire,
    entry_path: &str,
    entry_frontmatter: Option<String>,
    modules: Vec<PackageUnitInput<'_>>,
    dependencies: Vec<PackageDependencyWire>,
) -> Result<FhirPackage, FhirPackageError> {
    let (package, _) = build_package_with_nucleum(identity, entry_path, entry_frontmatter, modules, dependencies)?;
    Ok(package)
}

/// Assemble a FHIR envelope and device metadata from the same analyzed modules.
///
/// The input contract is the same as `build_package`. Modules sort by relative path, exports sort
/// and deduplicate, local links sort by binding, library imports sort by binding/package/module,
/// and dependencies sort by name. Equal-key entries other than exports are not deduplicated;
/// callers must supply unique identities where the decoder requires them. Normalization resets
/// each serialized analysis stamp to zero so a live-process counter cannot change package bytes.
///
/// Every collected device function gets a body skeleton carrying constraints, effect names, and
/// compiler/ABI identity, but no canonical MIR bytes. HIR-body presence and the recorded call graph
/// are checked; canonical-body attachment and verification remain separate. Launch-name queries
/// include only public items with role `Entry`, never fragments solely because they are public.
/// This function does not validate the envelope, encode its `MessagePack` form, or perform I/O.
///
/// # Errors
///
/// Returns `FhirPackageError::Malformed` for unit encoding failures and `MalformedUnit` for
/// signature-only importable devices or recorded call cycles. No partial envelope is returned.
///
/// # Panics
///
/// Can panic on incoherent analysis arenas or symbols, as with `build_package`.
pub fn build_package_with_nucleum(
    identity: PackageIdentityWire,
    entry_path: &str,
    entry_frontmatter: Option<String>,
    mut modules: Vec<PackageUnitInput<'_>>,
    mut dependencies: Vec<PackageDependencyWire>,
) -> Result<(FhirPackage, NucleumProgramMetadata), FhirPackageError> {
    modules.sort_by(|left, right| left.relative_path.cmp(&right.relative_path));
    let nucleum = nucleum_metadata_from_unit_inputs(&modules).map_err(NucleumPackageError::into_fhir)?;

    let mut wire_modules = Vec::with_capacity(modules.len());
    for input in modules {
        let mut artifact =
            crate::hir::serialize::from_analyzed(input.analysis, &input.content_hash, &input.relative_path);
        // A live-process run counter is not content identity. Persist zero so identical analyzed
        // inputs do not acquire different package hashes merely because analysis ran later.
        artifact.analysis_stamp = 0;
        let mut export_names = input.export_names;
        export_names.sort();
        export_names.dedup();
        let mut local_links = input.local_links;
        local_links.sort_by(|left, right| left.binding.cmp(&right.binding));
        let mut library_imports = input.library_imports;
        library_imports.sort_by(|left, right| {
            (&left.binding, &left.package, &left.module).cmp(&(&right.binding, &right.package, &right.module))
        });
        wire_modules.push(FhirPackageModule {
            path: input.relative_path,
            module_segments: input.module_segments,
            is_entry: input.is_entry,
            export_names,
            local_links,
            library_imports,
            source_hash: input.content_hash,
            unit_schema_version: SCHEMA_VERSION,
            unit: radix_hir_fhir::encode(&artifact).map_err(FhirPackageError::Malformed)?,
        });
    }

    dependencies.sort_by(|left, right| left.name.cmp(&right.name));

    Ok((
        FhirPackage {
            package_schema_version: PACKAGE_SCHEMA_VERSION,
            identity,
            entry_path: entry_path.to_owned(),
            entry_frontmatter,
            modules: wire_modules,
            dependencies,
        },
        nucleum,
    ))
}

/// Envelope metadata paired with one reconstructed analyzed module.
///
/// The unit's arenas remain independent of every other module's arenas. These records retain
/// portable links; loading does not link their HIR or remap numeric IDs into a shared namespace.
pub struct LoadedHirModule {
    /// Stored module path; producers are responsible for canonical package-relative spelling.
    pub relative_path: String,
    /// Logical namespace segments copied in stored order; empty means none were recorded.
    pub module_segments: Vec<String>,
    /// Entry flag checked against the package entry path by the decoder.
    pub is_entry: bool,
    /// Stored public export spellings; an empty vector describes no public exports.
    pub export_names: Vec<String>,
    /// Local import bindings and validated target paths; empty when there are no local links.
    pub local_links: Vec<LocalLinkWire>,
    /// External library references, not acquired or resolved by this loader; empty when absent.
    pub library_imports: Vec<LibraryImportWire>,
    /// Owned HIR, presentation, arenas, and carried facts; diagnostics are reconstructed empty.
    pub unit: AnalyzedModule,
}

/// Decoded package with independent reconstructed units and freshly collected device metadata.
///
/// Returned units are in stored path order and exactly one matches the entry path. Dependency
/// records are coordinates only, not proof that dependency artifacts are available. No canonical
/// MIR sidecar is read by `load_package`.
pub struct LoadedHirPackage {
    /// Package name, version, and edition copied from the envelope.
    pub identity: PackageIdentityWire,
    /// Stored path of the unique flagged entry module; producer owns canonical spelling.
    pub entry_path: String,
    /// Stored entry TOML text, unparsed here; `None` means no frontmatter was supplied.
    pub entry_frontmatter: Option<String>,
    /// Modules sorted uniquely by stored path; valid loaded packages have an entry module.
    pub modules: Vec<LoadedHirModule>,
    /// Sorted unique dependency coordinates; empty means no dependencies were recorded.
    pub dependencies: Vec<PackageDependencyWire>,
    /// Role, visibility, HIR-body presence, constraints, effects, and empty MIR skeletons collected
    /// from loaded HIR; compilation mode defaults to `Explicit`, not a restored sidecar mode.
    pub nucleum: NucleumProgramMetadata,
}

/// Load live `.fhirpkg` `MessagePack` bytes without acquiring dependencies or reopening source.
///
/// The format decoder checks package/unit schema versions, wire shapes, reference integrity,
/// source-hash consistency, entry flags, module/dependency ordering, and local link targets. Its
/// in-memory result contains postcard unit bytes; each is decoded and reconstructed through the
/// same adapter as the standalone loader. Device metadata is then recollected from loaded HIR;
/// canonical MIR sidecar bytes are neither read nor verified by this function. No lexer, parser,
/// name-resolution, HIR-lowering, or typechecking pass runs. Device effect summaries are recomputed
/// during metadata collection, without reporting that checker's diagnostics.
///
/// # Errors
///
/// Returns `FhirPackageError` for invalid package/unit data, including `LegacyPostcardPackage` for
/// retired postcard envelopes; there is no fallback codec. Unit reconstruction failures become
/// `MalformedUnit` with the module path. Device collection can also return `MalformedUnit` for
/// missing importable bodies or recorded cycles. Failure returns no partial package.
pub fn load_package(bytes: &[u8]) -> Result<LoadedHirPackage, FhirPackageError> {
    let pkg = decode_package_msgpack(bytes).map_err(FhirPackageError::from)?;
    let mut modules = Vec::with_capacity(pkg.modules.len());
    for module in pkg.modules {
        let artifact = radix_hir_fhir::decode(&module.unit).map_err(|error| FhirPackageError::MalformedUnit {
            module: module.path.clone(),
            detail: error.to_string(),
        })?;
        let unit = crate::hir::artifact::reconstruct_unit(artifact).map_err(|error| {
            FhirPackageError::MalformedUnit { module: module.path.clone(), detail: error.to_string() }
        })?;
        modules.push(LoadedHirModule {
            relative_path: module.path,
            module_segments: module.module_segments,
            is_entry: module.is_entry,
            export_names: module.export_names,
            local_links: module.local_links,
            library_imports: module.library_imports,
            unit,
        });
    }
    let nucleum = nucleum_metadata_from_loaded_modules(&modules).map_err(NucleumPackageError::into_fhir)?;
    Ok(LoadedHirPackage {
        identity: pkg.identity,
        entry_path: pkg.entry_path,
        entry_frontmatter: pkg.entry_frontmatter,
        modules,
        dependencies: pkg.dependencies,
        nucleum,
    })
}

// ---------------------------------------------------------------------------
// Device package metadata and separately attached canonical bodies
// ---------------------------------------------------------------------------

/// Structured refusal from device metadata collection or canonical-body checks.
///
/// Module strings are caller-supplied relative path keys; names are source spellings, not global
/// export identities. `issue` and `reason` expose stable catalog arguments independently of prose.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NucleumPackageError {
    /// A compiled body belongs to a different compilation policy.
    IncompatibleBodyMode {
        /// Source name of the rejected device function.
        name: String,
        /// Caller-supplied module path key.
        module: String,
        /// Compilation policy requested by the consumer.
        expected: DeviceMode,
        /// Compilation policy recorded on the nonempty body artifact.
        found: DeviceMode,
    },
    /// An importable device function has neither a HIR body nor nonempty MIR bytes.
    ///
    /// `name` is its source spelling; `module` is the caller-supplied module path key.
    SignatureOnlyImport { name: String, module: String },
    /// A recorded call cycle was found. `cycle` lists source names separated by arrows,
    /// repeating the first at the end; it omits module paths and need not be uniquely chosen.
    CyclicCallGraph { cycle: String },
    /// Canonical artifact or bytes are absent, even if HIR exists.
    /// `name` is the source spelling; `module` is the supplied module path key.
    MirBodyMissing { name: String, module: String },
    /// The recorded body hash does not match the serialized body bytes.
    BodyHashMismatch {
        /// Source name of the rejected device function.
        name: String,
        /// Caller-supplied module path key.
        module: String,
        /// Recorded digest from the artifact, including any algorithm prefix.
        expected: String,
        /// Digest recomputed over the supplied body bytes.
        found: String,
    },
    /// The artifact was produced by another compiler/ABI generation.
    IncompatibleBodyVersion {
        /// Source name of the rejected device function.
        name: String,
        /// Caller-supplied module path key.
        module: String,
        /// Producer version string, compared exactly with `NUCLEUM_COMPILER_VERSION`.
        compiler_version: String,
        /// Producer ABI generation, compared with `NUCLEUM_DEVICE_ABI_VERSION`.
        abi_version: u32,
    },
}

impl NucleumPackageError {
    /// Attribute device refusals to a malformed unit; graph-wide cycles use an empty module key.
    fn into_fhir(self) -> FhirPackageError {
        match self {
            Self::IncompatibleBodyMode { name, module, expected, found } => FhirPackageError::MalformedUnit {
                module,
                detail: format!(
                    "device body `{name}` was compiled in {} mode; requested {}",
                    found.as_str(),
                    expected.as_str()
                ),
            },
            Self::SignatureOnlyImport { name, module } => FhirPackageError::MalformedUnit {
                module,
                detail: format!("signature-only nucleum device function `{name}` cannot be imported"),
            },
            Self::CyclicCallGraph { cycle } => FhirPackageError::MalformedUnit {
                module: String::new(),
                detail: format!("nucleum device call cycle: {cycle}"),
            },
            Self::MirBodyMissing { name, module } => FhirPackageError::MalformedUnit {
                module,
                detail: format!("nucleum device function `{name}` is missing a canonical MIR body artifact"),
            },
            Self::BodyHashMismatch { name, module, expected, found } => FhirPackageError::MalformedUnit {
                module,
                detail: format!("nucleum device body `{name}` hash mismatch (recorded {expected}, computed {found})"),
            },
            Self::IncompatibleBodyVersion { name, module, compiler_version, abi_version } => {
                FhirPackageError::MalformedUnit {
                    module,
                    detail: format!(
                        "nucleum device body `{name}` was built by compiler {compiler_version} / ABI \
                         v{abi_version} (this compiler is {NUCLEUM_COMPILER_VERSION} / ABI \
                         v{NUCLEUM_DEVICE_ABI_VERSION})"
                    ),
                }
            }
        }
    }

    /// Stable diagnostic issue: `nucleum_fragment_cycle` for cycles, `nucleum_fragment_effect`
    /// otherwise.
    ///
    /// Returns catalog identity only; it does not create or report a diagnostic.
    #[must_use]
    pub fn issue(&self) -> &'static str {
        match self {
            Self::IncompatibleBodyMode { .. }
            | Self::SignatureOnlyImport { .. }
            | Self::MirBodyMissing { .. }
            | Self::BodyHashMismatch { .. }
            | Self::IncompatibleBodyVersion { .. } => "nucleum_fragment_effect",
            Self::CyclicCallGraph { .. } => "nucleum_fragment_cycle",
        }
    }

    /// Stable catalog reason distinguishing missing bodies, hash mismatches, stale versions, and
    /// cycles.
    #[must_use]
    pub fn reason(&self) -> &'static str {
        match self {
            Self::SignatureOnlyImport { .. } | Self::MirBodyMissing { .. } => "missing_body",
            Self::IncompatibleBodyMode { .. } => "incompatible_body_mode",
            Self::BodyHashMismatch { .. } => "body_hash_mismatch",
            Self::IncompatibleBodyVersion { .. } => "stale_body_version",
            Self::CyclicCallGraph { .. } => "cycle",
        }
    }
}

impl std::fmt::Display for NucleumPackageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::IncompatibleBodyMode { name, module, expected, found } => write!(
                f,
                "device body `{name}` in `{module}` was compiled in {} mode; requested {}",
                found.as_str(),
                expected.as_str()
            ),
            Self::SignatureOnlyImport { name, module } => {
                write!(
                    f,
                    "signature-only nucleum device function `{name}` in `{module}` cannot be imported"
                )
            }
            Self::CyclicCallGraph { cycle } => write!(f, "nucleum device call cycle: {cycle}"),
            Self::MirBodyMissing { name, module } => {
                write!(
                    f,
                    "nucleum device function `{name}` in `{module}` is missing a canonical MIR body"
                )
            }
            Self::BodyHashMismatch { name, module, expected, found } => write!(
                f,
                "nucleum device body `{name}` in `{module}` hash mismatch (recorded {expected}, computed {found})"
            ),
            Self::IncompatibleBodyVersion { name, module, compiler_version, abi_version } => write!(
                f,
                "nucleum device body `{name}` in `{module}` was built by compiler {compiler_version} / ABI \
                 v{abi_version} (this compiler is {NUCLEUM_COMPILER_VERSION} / ABI v{NUCLEUM_DEVICE_ABI_VERSION})"
            ),
        }
    }
}

impl std::error::Error for NucleumPackageError {}

/// Source launch visibility carried independently of device role and body availability.
///
/// Mirrors `InterfaceDeviceVisibility` as a self-contained serde record. A public item is only a
/// launch entry if its role is also `Entry`; visibility does not prove body readiness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NucleumVisibility {
    /// Carries `@ publica`; eligible for dispatch/reflection only when the role is `Entry`.
    Public,
    /// No `@ publica`; excluded from launch-name queries regardless of role.
    Private,
}

/// Canonical `@ publica` family used after locale-aware annotation lowering.
///
/// The package layer compares canonical families rather than authored keyword spellings; the
/// same visibility decision is used by MIR consumers.
const PUBLICA_FAMILY: &str = "publica";

/// Read canonical public visibility from annotations using their matching interner.
///
/// No matching annotation means private; this query does not inspect the device role.
fn nucleum_visibility(
    annotations: &[radix_hir::HirAnnotation],
    interner: &crate::lexer::Interner,
) -> NucleumVisibility {
    let public = annotations
        .iter()
        .any(|annotation| interner.resolve(annotation.family) == PUBLICA_FAMILY);
    if public {
        NucleumVisibility::Public
    } else {
        NucleumVisibility::Private
    }
}

/// One type or shape constraint on a device body artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceBodyConstraint {
    /// Generic or value parameter name from the exporting unit, not a consumer-local symbol.
    pub param: String,
    /// Descriptive type/shape constraint: formatted type, `any`, alternatives joined by `|`, or
    /// contract-definition labels joined by `&`. This string is not itself a checked type handle.
    pub binding: String,
}

/// One visible device effect recorded on a device body artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceEffectRecord {
    /// Collected effect category: `argument_read`, `argument_write`, `fragment_call`, or
    /// `device_intrinsic`. Deserialization does not constrain caller-supplied strings to this set.
    pub kind: String,
}

/// Serialized device-function MIR and the metadata collected alongside it.
///
/// HIR collection creates a skeleton with empty `mir` and `body_hash`. With `mir-core`, attachment
/// can fill these from a lowered function; empty skeletons are not usable imports. The
/// [`NucleumItemMetadata::canonical_template`] check verifies presence, byte digest, and exact
/// compiler/ABI identity. It does not deserialize MIR, validate it, or bind the descriptive
/// constraints/effects into that digest; callers still need the appropriate MIR consumer checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceBodyArtifact {
    /// Compilation authority under which the canonical MIR was produced.
    /// Collection starts skeletons at `Explicit`; attachment replaces this with the caller's mode.
    /// An empty skeleton's mode is not evidence that a body was compiled under that policy.
    pub device_mode: DeviceMode,
    /// Postcard-encoded function selected by its source `DefId` from the supplied lowered MIR.
    /// Empty means no body has been attached; these bytes are not a complete validated MIR program.
    pub mir: Vec<u8>,
    /// Generic type constraints followed by value-parameter types; empty if none were collected.
    pub type_constraints: Vec<DeviceBodyConstraint>,
    /// Non-type generic constraints in declaration order; empty if there are no size parameters.
    pub shape_constraints: Vec<DeviceBodyConstraint>,
    /// Effect category rows from the semantic summary; empty also when no summary was available.
    pub effect_summary: Vec<DeviceEffectRecord>,
    /// Producer version compared exactly at canonical-template access.
    pub compiler_version: String,
    /// Producer device-body ABI generation.
    pub abi_version: u32,
    /// `sha256:`-prefixed lowercase hex digest of `mir`, or empty for an unattached skeleton.
    pub body_hash: String,
}

/// One device function or method, identified by module key and unit-local definition number.
///
/// Collection includes both roles and visibilities. Public mutation/deserialization can create
/// incomplete records, so consumers must choose the required body and graph checks explicitly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NucleumItemMetadata {
    /// Bare function or method spelling; not qualified by an enclosing struct.
    pub name: String,
    /// Caller-supplied package-relative module key, also used for MIR attachment matching.
    pub relative_path: String,
    /// Raw `DefId` number meaningful only in this module's analyzed/lowered unit.
    pub def_id: u32,
    /// Entry or composition-fragment role, independent of source visibility.
    pub role: NucleumRole,
    /// Source `@ publica` presence; launch queries also require the entry role.
    pub visibility: NucleumVisibility,
    /// Whether the original HIR function had a body; does not certify attached MIR.
    pub has_hir_body: bool,
    /// `None` means no artifact. Collection uses `Some` with empty MIR bytes until attachment.
    pub body: Option<DeviceBodyArtifact>,
    /// Sorted unique bare names of recorded direct same-module device callees. Empty can mean
    /// no body or no recorded calls; the collector does not cover every HIR expression form.
    pub device_callees: Vec<String>,
}

impl NucleumItemMetadata {
    /// Whether role is `Entry` and visibility is public, without checking body readiness.
    ///
    /// Private entries and all fragments are excluded from dispatch/reflection-name queries.
    #[must_use]
    pub fn is_launch_entry(&self) -> bool {
        self.role == NucleumRole::Entry && self.visibility == NucleumVisibility::Public
    }

    /// Clone canonical MIR bytes after checking presence, digest, and exact compiler/ABI identity.
    ///
    /// Checks run in that order and do not mutate the artifact. Success is not MIR deserialization
    /// or validation, and does not check the outer program metadata version or HIR-body flag.
    ///
    /// # Errors
    ///
    /// Returns `NucleumPackageError::MirBodyMissing` for `None` or empty bytes, `BodyHashMismatch`
    /// for a differing byte digest, and `IncompatibleBodyVersion` for a different producer version
    /// or ABI generation. No signature-only fallback is returned.
    pub fn canonical_template(&self) -> Result<Vec<u8>, NucleumPackageError> {
        let Some(body) = &self.body else {
            return Err(NucleumPackageError::MirBodyMissing {
                name: self.name.clone(),
                module: self.relative_path.clone(),
            });
        };
        if body.mir.is_empty() {
            return Err(NucleumPackageError::MirBodyMissing {
                name: self.name.clone(),
                module: self.relative_path.clone(),
            });
        }
        let computed = content_hash(&body.mir);
        if body.body_hash != computed {
            return Err(NucleumPackageError::BodyHashMismatch {
                name: self.name.clone(),
                module: self.relative_path.clone(),
                expected: body.body_hash.clone(),
                found: computed,
            });
        }
        if body.compiler_version != NUCLEUM_COMPILER_VERSION || body.abi_version != NUCLEUM_DEVICE_ABI_VERSION {
            return Err(NucleumPackageError::IncompatibleBodyVersion {
                name: self.name.clone(),
                module: self.relative_path.clone(),
                compiler_version: body.compiler_version.clone(),
                abi_version: body.abi_version,
            });
        }
        Ok(body.mir.clone())
    }

    /// Build the portable import contract with role, visibility, and a canonical-or-missing body.
    ///
    /// An entry maps to kernel role and a fragment to fragment role. Body bytes are copied only
    /// after `canonical_template` succeeds; any of its failures becomes
    /// `InterfaceBodyChannel::Missing`, with its detailed error discarded. This preserves a
    /// fail-closed import surface but does not validate MIR contents. Call `canonical_template`
    /// separately when the error detail is required.
    #[must_use]
    pub fn device_contract(&self) -> InterfaceDeviceContract {
        let role = match self.role {
            NucleumRole::Entry => InterfaceDeviceRole::Kernel,
            NucleumRole::Fragment => InterfaceDeviceRole::Fragment,
        };
        let visibility = match self.visibility {
            NucleumVisibility::Public => InterfaceDeviceVisibility::Public,
            NucleumVisibility::Private => InterfaceDeviceVisibility::Private,
        };
        let body = match (self.canonical_template(), self.body.as_ref()) {
            (Ok(template), Some(body)) => {
                InterfaceBodyChannel::Canonical(InterfaceCanonicalBody::new(template, body.device_mode))
            }
            _ => InterfaceBodyChannel::Missing,
        };
        InterfaceDeviceContract { role, visibility, body }
    }
}

/// Serializable device role/body records, separate from the FHIR envelope.
///
/// Collection stamps this compiler/ABI version and sorts records; serde alone performs no body or
/// graph validation. Derived `Default` yields empty version text and ABI zero, unlike `new`, which
/// is the constructor for current-version metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NucleumProgramMetadata {
    /// Outer producer version; per-body checks use each artifact's own version, not this field.
    pub compiler_version: String,
    /// Outer ABI generation; not checked by serde decoding or `merge`.
    pub abi_version: u32,
    /// Device records, normally sorted by module path/name; empty when no device items exist.
    /// Caller mutation and serde can supply another order or duplicate records.
    pub items: Vec<NucleumItemMetadata>,
}

impl NucleumProgramMetadata {
    /// Construct empty metadata stamped with the current compiler and device-body ABI.
    ///
    /// Prefer this to derived `Default` when creating metadata to persist or merge.
    #[must_use]
    pub fn new() -> Self {
        Self {
            compiler_version: NUCLEUM_COMPILER_VERSION.to_owned(),
            abi_version: NUCLEUM_DEVICE_ABI_VERSION,
            items: Vec::new(),
        }
    }

    /// Copy bare names of public entry-role items in current item order.
    ///
    /// Private helpers and every fragment are excluded. No sorting, deduplication, or body check
    /// occurs; an empty vector means no item passed the role/visibility filter.
    #[must_use]
    pub fn dispatch_and_reflection_names(&self) -> Vec<String> {
        self.items
            .iter()
            .filter(|item| item.is_launch_entry())
            .map(|item| item.name.clone())
            .collect()
    }

    /// Copy names of non-launch items to omit from standalone target symbol tables.
    ///
    /// This selects private entries and all fragments as composition-only bodies. It does not
    /// itself compose code or prove that composition has occurred. Preserves item order and
    /// duplicates; returns empty when every item is a public entry or there are no device items.
    #[must_use]
    pub fn omitted_target_symbol_names(&self) -> Vec<String> {
        self.items
            .iter()
            .filter(|item| !item.is_launch_entry())
            .map(|item| item.name.clone())
            .collect()
    }

    /// Append another metadata set and sort by module path then bare name.
    ///
    /// Keeps this set's outer compiler/ABI fields, ignores the other's outer fields, and neither
    /// checks per-body versions nor deduplicates. Callers own identity coherence; validation
    /// methods must be called after merging when those guarantees are needed.
    pub fn merge(&mut self, other: Self) {
        self.items.extend(other.items);
        self.items
            .sort_by(|left, right| (&left.relative_path, &left.name).cmp(&(&right.relative_path, &right.name)));
    }

    /// Require some body representation for every fragment and every public device item.
    ///
    /// Despite the name, public entries are checked too. Private non-fragment helpers are skipped.
    /// A HIR-body flag or nonempty MIR bytes suffice; hashes, versions, and MIR contents are not
    /// checked. This is the collection-time presence gate, not the canonical-import gate.
    ///
    /// # Errors
    ///
    /// Returns the first `NucleumPackageError::SignatureOnlyImport` in item order if an importable
    /// item has neither a HIR body nor nonempty MIR bytes. Empty metadata succeeds.
    pub fn require_importable_fragment_bodies(&self) -> Result<(), NucleumPackageError> {
        for item in &self.items {
            if !is_importable_device_item(item) {
                continue;
            }
            let has_mir = item.body.as_ref().is_some_and(|body| !body.mir.is_empty());
            if item.has_hir_body || has_mir {
                continue;
            }
            return Err(NucleumPackageError::SignatureOnlyImport {
                name: item.name.clone(),
                module: item.relative_path.clone(),
            });
        }
        Ok(())
    }

    /// Require the requested compilation policy on every attached nonempty device body.
    ///
    /// Checks entries and fragments at either visibility. Missing artifacts and empty skeletons
    /// are skipped, so success alone proves neither body presence nor byte integrity. Empty
    /// metadata succeeds. Use the presence and canonical-template gates separately.
    ///
    /// # Errors
    ///
    /// Returns `NucleumPackageError::IncompatibleBodyMode` for the first nonempty body whose
    /// `device_mode` differs from `expected`, in current item order.
    pub fn require_compilation_mode(&self, expected: DeviceMode) -> Result<(), NucleumPackageError> {
        for item in &self.items {
            let Some(body) = item.body.as_ref().filter(|body| !body.mir.is_empty()) else {
                continue;
            };
            if body.device_mode != expected {
                return Err(NucleumPackageError::IncompatibleBodyMode {
                    name: item.name.clone(),
                    module: item.relative_path.clone(),
                    expected,
                    found: body.device_mode,
                });
            }
        }
        Ok(())
    }

    /// Require attached canonical MIR for every fragment.
    ///
    /// Returns the first `NucleumPackageError::MirBodyMissing` in item order for a fragment with no
    /// artifact or empty bytes. Metadata containing no fragments succeeds.
    ///
    /// # Errors
    ///
    /// Returns `NucleumPackageError::MirBodyMissing` for the first fragment without a nonempty
    /// canonical MIR body.
    pub fn require_canonical_mir(&self) -> Result<(), NucleumPackageError> {
        for item in &self.items {
            if item.role != NucleumRole::Fragment {
                continue;
            }
            if item.body.as_ref().is_some_and(|body| !body.mir.is_empty()) {
                continue;
            }
            return Err(NucleumPackageError::MirBodyMissing {
                name: item.name.clone(),
                module: item.relative_path.clone(),
            });
        }
        Ok(())
    }

    /// Check canonical byte identity for every fragment and every public device item.
    ///
    /// Runs `NucleumItemMetadata::canonical_template` in item order, skipping private non-fragment
    /// helpers. Success does not prove MIR validity or outer metadata version compatibility; an
    /// empty import surface succeeds. No failures degrade to signature-only imports.
    ///
    /// # Errors
    ///
    /// Returns the first `NucleumPackageError::MirBodyMissing`, `BodyHashMismatch`, or
    /// `IncompatibleBodyVersion` from a checked item's canonical-template gate.
    pub fn verify_importable_device_bodies(&self) -> Result<(), NucleumPackageError> {
        for item in &self.items {
            if !is_importable_device_item(item) {
                continue;
            }
            item.canonical_template()?;
        }
        Ok(())
    }

    /// Reject cycles in the recorded same-module device call graph across both roles.
    ///
    /// Nodes are module-path/bare-name pairs, so equal names in distinct modules remain distinct.
    /// Different functions or methods sharing a bare name within one module are merged by this key.
    /// Calls not collected into `device_callees` cannot be checked here; complete import-resolved
    /// acyclicity is not verified by this routine. Unknown callee names are treated as leaf nodes.
    ///
    /// # Errors
    ///
    /// Returns `NucleumPackageError::CyclicCallGraph` for the first cycle found by hash-map
    /// traversal; which cycle is chosen is not deterministic when several exist. Empty graphs
    /// succeed.
    pub fn require_acyclic(&self) -> Result<(), NucleumPackageError> {
        if let Some(cycle) = device_call_cycle(self) {
            return Err(NucleumPackageError::CyclicCallGraph { cycle });
        }
        Ok(())
    }

    /// Attach serialized functions from a matching lowered unit to existing artifact skeletons.
    ///
    /// `relative_path` must exactly match collection's module key, and `program` must retain the
    /// same unit-local source `DefId`s. Callers supply suitably lowered/validated MIR; this API
    /// accepts a bare program and performs no validation. All matching roles are considered. For
    /// each match with an existing artifact, `device_mode`, `mir`, and `body_hash` are replaced;
    /// constraints, effects, and compiler/ABI versions stay unchanged. `device_mode` is supplied
    /// by the caller, not recovered or verified from the MIR program.
    ///
    /// Unmatched definitions, serialization failures, and items with `body == None` are silently
    /// left unchanged, including any previously attached bytes. This is not an admission gate:
    /// callers must run the required presence/integrity check afterwards. No files are written.
    #[cfg(feature = "mir-core")]
    pub fn attach_canonical_mir(
        &mut self,
        program: &crate::mir::MirProgram,
        relative_path: &str,
        device_mode: DeviceMode,
    ) {
        for item in &mut self.items {
            if item.relative_path != relative_path {
                continue;
            }
            let Some(function) = program
                .functions
                .iter()
                .find(|function| function.source == Some(DefId(item.def_id)))
            else {
                continue;
            };
            let Ok(mir) = postcard::to_allocvec(function) else {
                continue;
            };
            let body_hash = content_hash(&mir);
            if let Some(body) = &mut item.body {
                body.device_mode = device_mode;
                body.mir = mir;
                body.body_hash = body_hash;
            }
        }
    }
}

/// Whether a kernel item is on the cross-package import surface.
///
/// `Fragment` items are importable at any visibility (they exist only to be
/// composed), and a public device function is a consumer-nameable export.
/// Private non-fragment device functions are module-internal helpers.
fn is_importable_device_item(item: &NucleumItemMetadata) -> bool {
    item.role == NucleumRole::Fragment || item.visibility == NucleumVisibility::Public
}

/// Hash body/toolchain identity with sorted capability and concrete type/shape binding lists.
///
/// Returns a `sha256:`-prefixed digest without modifying the artifact or input lists. List order
/// does not matter, but duplicates remain significant. Each sorted list is comma-joined without
/// escaping, so callers must supply unambiguous element spellings (comma-containing elements can
/// alias different lists). Empty lists are encoded as empty strings.
///
/// The key trusts `body_hash`; it neither hashes `mir` again nor checks versions or constraints.
/// Use it only after canonical-template verification with the intended concrete bindings.
/// This is not a collision-free list encoding for arbitrary caller strings.
#[must_use]
pub fn device_body_cache_key(
    artifact: &DeviceBodyArtifact,
    target_capabilities: &[&str],
    type_bindings: &[&str],
    shape_bindings: &[&str],
) -> String {
    let mut caps = target_capabilities.to_vec();
    caps.sort_unstable();
    let mut types = type_bindings.to_vec();
    types.sort_unstable();
    let mut shapes = shape_bindings.to_vec();
    shapes.sort_unstable();
    let mut canonical = Vec::new();
    push_field(&mut canonical, "device_mode", artifact.device_mode.as_str().as_bytes());
    push_field(&mut canonical, "compiler", artifact.compiler_version.as_bytes());
    push_field(&mut canonical, "abi", &artifact.abi_version.to_le_bytes());
    push_field(&mut canonical, "body", artifact.body_hash.as_bytes());
    push_field(&mut canonical, "caps", caps.join(",").as_bytes());
    push_field(&mut canonical, "types", types.join(",").as_bytes());
    push_field(&mut canonical, "shapes", shapes.join(",").as_bytes());
    content_hash(&canonical)
}

/// Sidecar magic and encoding revision, independent of the compiler and device-body ABI versions.
const NUCLEUM_METADATA_HEADER: &[u8] = b"FNMD\x01";

/// Encode device metadata with its sidecar header and a postcard payload.
///
/// Preserves item order and empty skeletons; no version, mode, body, or call-graph check runs.
/// The returned bytes are separate from the FHIR package envelope. Callers own sidecar placement
/// and persistence; this function performs no I/O.
///
/// # Errors
///
/// Returns `postcard::Error` if serialization fails; no partial byte vector is returned.
pub fn encode_nucleum_metadata(metadata: &NucleumProgramMetadata) -> Result<Vec<u8>, postcard::Error> {
    let mut bytes = NUCLEUM_METADATA_HEADER.to_vec();
    bytes.extend(postcard::to_allocvec(metadata)?);
    Ok(bytes)
}

/// Deserialize postcard sidecar bytes without validating versions, bodies, or the call graph.
///
/// A successfully decoded record may still contain empty or incompatible artifacts. Call the
/// required `NucleumProgramMetadata` validation methods before using it as import metadata.
/// This function does not load a FHIR envelope or access files.
///
/// # Errors
///
/// Returns `postcard::Error::DeserializeBadEncoding` when the sidecar header is absent or differs,
/// including empty input and unversioned postcard payloads. Otherwise returns the postcard
/// deserialization error for a malformed payload; semantic compatibility is not checked.
pub fn decode_nucleum_metadata(bytes: &[u8]) -> Result<NucleumProgramMetadata, postcard::Error> {
    let payload = bytes
        .strip_prefix(NUCLEUM_METADATA_HEADER)
        .ok_or(postcard::Error::DeserializeBadEncoding)?;
    postcard::from_bytes(payload)
}

/// Collect and merge device metadata from coherent analyzed package inputs.
///
/// Uses only each input's analysis and relative path. Output sorts by module path/name, with
/// current compiler/ABI identity and empty body skeletons; no source reads or MIR attachment occur.
/// An empty input slice returns current-version empty metadata.
///
/// # Errors
///
/// Returns `NucleumPackageError` on the first per-unit or merged body-presence/cycle refusal.
/// Complete canonical-body or import-resolved graph validation is not performed.
///
/// # Panics
///
/// Can panic if a visited type ID or symbol is invalid for an input's analysis arenas.
pub fn nucleum_metadata_from_unit_inputs(
    modules: &[PackageUnitInput<'_>],
) -> Result<NucleumProgramMetadata, NucleumPackageError> {
    merge_nucleum_units(
        modules
            .iter()
            .map(|input| (input.analysis, input.relative_path.as_str())),
    )
}

/// Recollect device metadata from loaded HIR rather than reading a canonical-MIR sidecar.
///
/// Uses each module's unit and relative path, sorts the merged result by path/name, and stamps
/// current versions. Empty input yields empty metadata; collected artifacts have no MIR bytes.
///
/// # Errors
///
/// Returns `NucleumPackageError` on the first per-unit or merged body-presence/cycle refusal.
///
/// # Panics
///
/// Can panic if callers supply manually assembled modules with incoherent type or symbol arenas.
pub fn nucleum_metadata_from_loaded_modules(
    modules: &[LoadedHirModule],
) -> Result<NucleumProgramMetadata, NucleumPackageError> {
    merge_nucleum_units(
        modules
            .iter()
            .map(|module| (&module.unit, module.relative_path.as_str())),
    )
}

/// Share metadata collection between build inputs and loaded modules.
///
/// Collection checks each module first; merging then checks the combined recorded graph and body
/// presence again. It neither resolves cross-module call edges nor verifies canonical body bytes.
fn merge_nucleum_units<'a>(
    units: impl Iterator<Item = (&'a AnalyzedModule, &'a str)>,
) -> Result<NucleumProgramMetadata, NucleumPackageError> {
    let mut metadata = NucleumProgramMetadata::new();
    for (analysis, relative_path) in units {
        metadata.merge(collect_nucleum_metadata(analysis, relative_path)?);
    }
    metadata.require_importable_fragment_bodies()?;
    metadata.require_acyclic()?;
    Ok(metadata)
}

/// Collect device functions and struct methods from one coherent analyzed module.
///
/// `relative_path` is the portable module key used later for merging and MIR attachment; it is
/// copied, not canonicalized or checked here. HIR, resolver, types, and interner must belong to the
/// same analysis. The device-effect checker runs to obtain summaries, but its diagnostics are
/// not reported here: the supplied module must already have passed semantic analysis.
///
/// Records sort by bare name and carry role, visibility, HIR-body presence, constraint/effect
/// metadata, and empty canonical-body skeletons. The local call scan records only direct `Path`
/// calls to device definitions in this unit and only in the HIR forms it traverses. It is not a
/// complete cross-module or all-expression call-graph check. No device declarations yields empty
/// current-version metadata. The analysis is borrowed without mutation; no I/O occurs.
///
/// # Errors
///
/// Returns `NucleumPackageError::SignatureOnlyImport` for an importable declaration lacking a
/// body, or `CyclicCallGraph` for a cycle among recorded local calls.
///
/// # Panics
///
/// Can panic if visited IDs or symbols are invalid for the analysis's companion arenas.
pub fn collect_nucleum_metadata(
    analysis: &AnalyzedModule,
    relative_path: &str,
) -> Result<NucleumProgramMetadata, NucleumPackageError> {
    let index = collect_nucleum_index(analysis);
    let effects = crate::semantic::passes::fragment_definition::check(
        &analysis.hir,
        &analysis.resolver,
        &analysis.types,
        &analysis.interner,
    )
    .summaries;
    let mut metadata = NucleumProgramMetadata::new();
    for item in &analysis.hir.items {
        match &item.kind {
            HirItemKind::Function(function) => {
                if let Some(record) = nucleum_item_from_function(
                    item.def_id,
                    function,
                    &item.annotations,
                    relative_path,
                    analysis,
                    &index,
                    &effects,
                ) {
                    metadata.items.push(record);
                }
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    if let Some(record) = nucleum_item_from_function(
                        method.def_id,
                        &method.func,
                        &method.annotations,
                        relative_path,
                        analysis,
                        &index,
                        &effects,
                    ) {
                        metadata.items.push(record);
                    }
                }
            }
            _ => {}
        }
    }
    metadata
        .items
        .sort_by(|left, right| left.name.cmp(&right.name));
    metadata.require_importable_fragment_bodies()?;
    metadata.require_acyclic()?;
    Ok(metadata)
}

/// Record a device function or return `None` for an ordinary callable.
/// Uses the exporting unit's identities and summary; no MIR bytes are available at this stage.
fn nucleum_item_from_function(
    def_id: DefId,
    function: &HirFunction,
    annotations: &[radix_hir::HirAnnotation],
    relative_path: &str,
    analysis: &AnalyzedModule,
    index: &NucleumIndex,
    effects: &FragmentEffectTable,
) -> Option<NucleumItemMetadata> {
    let role = function.nucleum_role()?;
    let name = analysis.interner.resolve(function.name).to_owned();
    let visibility = nucleum_visibility(annotations, &analysis.interner);
    let has_hir_body = function.body.is_some();
    // Keep both roles in the same body transport. Byte attachment happens only after MIR
    // lowering, while constraints and effects must come from this analyzed HIR context.
    let body = device_body_from_hir(
        function,
        analysis,
        effects
            .get(def_id)
            .map(|summary| summary.effects.as_slice()),
    );
    let device_callees = function
        .body
        .as_ref()
        .map(|block| collect_device_callees(block, index))
        .unwrap_or_default();
    Some(NucleumItemMetadata {
        name,
        relative_path: relative_path.to_owned(),
        def_id: def_id.0,
        role,
        visibility,
        has_hir_body,
        body: Some(body),
        device_callees,
    })
}

/// Build a body skeleton from declaration constraints and an optional semantic effect summary.
/// Missing summaries yield empty effect rows, not a proof of effect-freedom.
fn device_body_from_hir(
    function: &HirFunction,
    analysis: &AnalyzedModule,
    effects: Option<&[crate::semantic::passes::fragment_definition::DeviceEffect]>,
) -> DeviceBodyArtifact {
    let mut type_constraints = Vec::new();
    let mut shape_constraints = Vec::new();
    for param in &function.type_params {
        let name = analysis.interner.resolve(param.name).to_owned();
        let binding = match &param.constraint {
            HirTypeParamConstraint::Any => "any".to_owned(),
            HirTypeParamConstraint::OneOf(types) => types
                .iter()
                .map(|ty| format_constraint_type(*ty, analysis))
                .collect::<Vec<_>>()
                .join("|"),
            HirTypeParamConstraint::Float => "float".to_owned(),
            HirTypeParamConstraint::Signed => "signed".to_owned(),
            HirTypeParamConstraint::Unsigned => "unsigned".to_owned(),
            HirTypeParamConstraint::Bits => "bits".to_owned(),
            HirTypeParamConstraint::Word => "word".to_owned(),
            HirTypeParamConstraint::Page => "page".to_owned(),
            // Device bodies record the contract definitions a bound names.
            HirTypeParamConstraint::Implet(bounds) => bounds
                .iter()
                .map(|bound| format!("implet#{}", bound.contract.0))
                .collect::<Vec<_>>()
                .join("&"),
        };
        if param.is_typus() {
            type_constraints.push(DeviceBodyConstraint { param: name, binding });
        } else {
            shape_constraints.push(DeviceBodyConstraint { param: name, binding });
        }
    }
    for param in &function.params {
        type_constraints.push(DeviceBodyConstraint {
            param: analysis.interner.resolve(param.name).to_owned(),
            binding: format_constraint_type(param.ty, analysis),
        });
    }
    let effect_summary = effects
        .unwrap_or(&[])
        .iter()
        .map(|effect| DeviceEffectRecord { kind: effect_kind_name(effect.kind).to_owned() })
        .collect::<Vec<_>>();
    DeviceBodyArtifact {
        device_mode: DeviceMode::Explicit,
        // Pre-attach build state: the canonical MIR bytes and their hash are
        // supplied by `attach_canonical_mir`; the import gate rejects the
        // empty artifact instead of trusting a definition fingerprint.
        mir: Vec::new(),
        type_constraints,
        shape_constraints,
        effect_summary,
        compiler_version: NUCLEUM_COMPILER_VERSION.to_owned(),
        abi_version: NUCLEUM_DEVICE_ABI_VERSION,
        body_hash: String::new(),
    }
}

/// Format a descriptive constraint in the exporting arenas; unnamed definitions use `def<number>`.
fn format_constraint_type(ty: crate::semantic::TypeId, analysis: &AnalyzedModule) -> String {
    format_faber_type(ty, &analysis.types, &analysis.interner, &|def_id| {
        analysis.resolver.get_symbol(def_id).map_or_else(
            || format!("def{}", def_id.0),
            |symbol| analysis.interner.resolve(symbol.name).to_owned(),
        )
    })
}

/// Use stable effect-category spellings rather than localized diagnostic text.
fn effect_kind_name(kind: DeviceEffectKind) -> &'static str {
    match kind {
        DeviceEffectKind::ArgumentRead => "argument_read",
        DeviceEffectKind::ArgumentWrite => "argument_write",
        DeviceEffectKind::FragmentCall => "fragment_call",
        DeviceEffectKind::DeviceIntrinsic => "device_intrinsic",
    }
}

/// Per-unit definition lookup used only while collecting device call names.
struct NucleumIndex {
    /// Device roles only; membership determines whether a direct call contributes an edge.
    roles: FxHashMap<DefId, NucleumRole>,
    /// Bare names of all indexed callables, interpreted only within this source module.
    names: FxHashMap<DefId, String>,
}

/// Index free functions and struct methods by local definition ID before examining calls.
/// Names remain bare, so this does not create globally unique method identities.
fn collect_nucleum_index(analysis: &AnalyzedModule) -> NucleumIndex {
    let mut index = NucleumIndex { roles: FxHashMap::default(), names: FxHashMap::default() };
    for item in &analysis.hir.items {
        match &item.kind {
            HirItemKind::Function(function) => {
                index
                    .names
                    .insert(item.def_id, analysis.interner.resolve(function.name).to_owned());
                if let Some(role) = function.nucleum_role() {
                    index.roles.insert(item.def_id, role);
                }
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    index
                        .names
                        .insert(method.def_id, analysis.interner.resolve(method.func.name).to_owned());
                    if let Some(role) = method.func.nucleum_role() {
                        index.roles.insert(method.def_id, role);
                    }
                }
            }
            _ => {}
        }
    }
    index
}

/// Collect recorded direct callees, then sort/deduplicate their bare names for stable metadata.
fn collect_device_callees(block: &HirBlock, index: &NucleumIndex) -> Vec<String> {
    let mut names = Vec::new();
    walk_block_callees(block, index, &mut names);
    names.sort();
    names.dedup();
    names
}

/// Inspect supported statement expressions plus the block tail once; bindings themselves add no
/// edge.
fn walk_block_callees(block: &HirBlock, index: &NucleumIndex, names: &mut Vec<String>) {
    for stmt in &block.statements {
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                if let Some(init) = &local.init {
                    walk_expr_callees(init, index, names);
                }
            }
            HirStatementKind::Redde(Some(expr))
            | HirStatementKind::ReddeFilum(Some(expr))
            | HirStatementKind::ReduceNext(expr)
            | HirStatementKind::Expr(expr) => {
                walk_expr_callees(expr, index, names);
            }
            HirStatementKind::Custodi(custodi) => {
                for clause in &custodi.clauses {
                    walk_expr_callees(&clause.cond, index, names);
                    walk_block_callees(&clause.body, index, names);
                }
            }
            HirStatementKind::IncDec(inc) => walk_expr_callees(&inc.target, index, names),
            HirStatementKind::Redde(None)
            | HirStatementKind::ReddeFilum(None)
            | HirStatementKind::ReduceStop
            | HirStatementKind::Rumpe
            | HirStatementKind::Perge
            | HirStatementKind::Tacet => {}
        }
    }
    if let Some(expr) = &block.expr {
        walk_expr_callees(expr, index, names);
    }
}

/// Record direct `Path` calls and descend through the explicitly handled HIR forms.
/// The fallback skips all other forms, including their children; method calls visit receiver and
/// arguments but do not record a method-definition edge. This is not a general HIR visitor.
fn walk_expr_callees(expr: &HirExpression, index: &NucleumIndex, names: &mut Vec<String>) {
    match &expr.kind {
        HirExpressionKind::Call(callee, _, args, _) => {
            if let HirExpressionKind::Path(def_id) = &callee.kind {
                // Composition applies to both device roles, so edges cannot be restricted to
                // fragment callees alone.
                if index.roles.contains_key(def_id)
                    && let Some(name) = index.names.get(def_id)
                {
                    names.push(name.clone());
                }
            }
            walk_expr_callees(callee, index, names);
            for arg in args {
                walk_expr_callees(&arg.expr, index, names);
            }
        }
        HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
            walk_expr_callees(receiver, index, names);
            for arg in args {
                walk_expr_callees(&arg.expr, index, names);
            }
        }
        HirExpressionKind::CopyInto { target, value } => {
            walk_expr_callees(value, index, names);
            walk_expr_callees(target, index, names);
        }
        HirExpressionKind::Binary(_, lhs, rhs)
        | HirExpressionKind::Assign(lhs, rhs)
        | HirExpressionKind::Index(lhs, rhs) => {
            walk_expr_callees(lhs, index, names);
            walk_expr_callees(rhs, index, names);
        }
        HirExpressionKind::Unary(_, operand)
        | HirExpressionKind::Field(operand, _)
        | HirExpressionKind::OptionalChain(operand, _)
        | HirExpressionKind::NonNull(operand, _)
        | HirExpressionKind::Ref(_, operand)
        | HirExpressionKind::Deref(operand)
        | HirExpressionKind::Praefixum(operand)
        | HirExpressionKind::Cede(operand)
        | HirExpressionKind::Yield(operand)
        | HirExpressionKind::ReturnAwait(operand)
        | HirExpressionKind::Await(operand)
        | HirExpressionKind::Throw(operand)
        | HirExpressionKind::Panic(operand) => walk_expr_callees(operand, index, names),
        HirExpressionKind::Block(block) | HirExpressionKind::Loop(block) => walk_block_callees(block, index, names),
        HirExpressionKind::Si { cond, then_block, else_block, .. } => {
            walk_expr_callees(cond, index, names);
            walk_block_callees(then_block, index, names);
            if let Some(else_block) = else_block {
                walk_block_callees(else_block, index, names);
            }
        }
        HirExpressionKind::Dum(cond, block) => {
            walk_expr_callees(cond, index, names);
            walk_block_callees(block, index, names);
        }
        _ => {}
    }
}

/// One device function in the call graph: `(module path, name)`.
type DeviceNode<'a> = (&'a str, &'a str);

/// Detect a cycle in the recorded same-module graph across both device roles.
///
/// A recorded callee is a device function of the caller's own module
/// (`collect_nucleum_index` is built per unit), so its node is the caller's
/// module path plus the callee name. Bare names would merge same-named
/// functions of different modules into one node and report a false cycle.
fn device_call_cycle(metadata: &NucleumProgramMetadata) -> Option<String> {
    let mut graph: FxHashMap<DeviceNode<'_>, Vec<DeviceNode<'_>>> = FxHashMap::default();
    for item in &metadata.items {
        let module = item.relative_path.as_str();
        graph
            .entry((module, item.name.as_str()))
            .or_default()
            .extend(
                item.device_callees
                    .iter()
                    .map(|callee| (module, callee.as_str())),
            );
    }
    let mut visiting = handroll::FxHashSet::default();
    let mut visited = handroll::FxHashSet::default();
    let mut stack = Vec::new();
    let nodes = graph.keys().copied().collect::<Vec<_>>();
    for start in nodes {
        if let Some(cycle) = dfs_cycle(start, &graph, &mut visiting, &mut visited, &mut stack) {
            return Some(cycle);
        }
    }
    None
}

/// Track the active DFS stack separately from completed nodes so a back edge yields a cycle path.
/// Unknown targets have no outgoing edges; the returned text omits module qualifiers.
fn dfs_cycle<'a>(
    node: DeviceNode<'a>,
    graph: &FxHashMap<DeviceNode<'a>, Vec<DeviceNode<'a>>>,
    visiting: &mut handroll::FxHashSet<DeviceNode<'a>>,
    visited: &mut handroll::FxHashSet<DeviceNode<'a>>,
    stack: &mut Vec<DeviceNode<'a>>,
) -> Option<String> {
    if visited.contains(&node) {
        return None;
    }
    if !visiting.insert(node) {
        let start = stack.iter().position(|item| *item == node).unwrap_or(0);
        let mut cycle = stack[start..].to_vec();
        cycle.push(node);
        return Some(
            cycle
                .into_iter()
                .map(|(_, name)| name)
                .collect::<Vec<_>>()
                .join(" → "),
        );
    }
    stack.push(node);
    if let Some(edges) = graph.get(&node) {
        for next in edges {
            if let Some(cycle) = dfs_cycle(*next, graph, visiting, visited, stack) {
                return Some(cycle);
            }
        }
    }
    stack.pop();
    visiting.remove(&node);
    visited.insert(node);
    None
}

/// Frame each cache-key field with a name, NUL separator, and little-endian byte length.
/// Lengths above `u32::MAX` saturate in the prefix; the bytes themselves are not truncated.
fn push_field(canonical: &mut Vec<u8>, name: &str, value: &[u8]) {
    canonical.extend_from_slice(name.as_bytes());
    canonical.push(0);
    let len = u32::try_from(value.len()).unwrap_or(u32::MAX);
    canonical.extend_from_slice(&len.to_le_bytes());
    canonical.extend_from_slice(value);
}

/// Return the algorithm-prefixed digest shared by body identity checks and cache keys.
fn content_hash(bytes: &[u8]) -> String {
    format!("sha256:{}", handroll::sha256_hex(bytes))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[path = "package_test.rs"]
mod tests;

#[cfg(test)]
#[path = "package_inf_test.rs"]
mod inf_tests;
