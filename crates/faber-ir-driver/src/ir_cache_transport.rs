//! Private, isolated transport directory staging from a pinned IR cache generation.
//!
//! Exposes a verified [`PinnedGeneration`] through the v1 external emitter plugin directory
//! contract (`package.json` plus flat single-segment document files such as `module-0.fab`).
//!
//! Safety guarantees:
//! - **Pin lifetime:** [`PinnedTransportView`] owns both the private [`tempfile::TempDir`] and
//!   the [`PinnedGeneration`] guard. Field declaration order drops the staging directory first
//!   and releases `<store>/pins/<pin_id>.json` only afterwards, keeping the generation and its
//!   blobs pinned through plugin exit, errors, and unwinding.
//! - **Isolation:** Every staged document is read through [`PinnedGeneration::read_artifact`]
//!   (which verifies length and SHA-256) and written as a fresh independent file created with
//!   `create_new(true)`. Shared cache blobs are never hard-linked or symlinked into the staging
//!   directory, so a plugin that edits or truncates its own inputs cannot mutate cached blobs or
//!   affect concurrent readers.
//! - **Strict validation:** All source paths, flat document names, reserved names, duplicate
//!   destinations/identities/segments, entry metadata, artifact membership, and resolved local
//!   links are validated *before* creating the staging directory or writing any file.
//! - **Commit ordering:** `package.json` is validated against
//!   [`radix_hir_fhir::emitter_package::EmitterPackage`] and written last, only after every
//!   referenced document has been staged and containment-checked.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use radix::program::ir_cache::{
    BlobMissReason, BlobReadOutcome, GenerationId, GenerationStoreError, ModuleArtifactRecord,
    PackageLinkKind, PayloadDigest, PinnedGeneration, Sha256Hex, validate_normalized_source_path,
};

/// Filename of the v1 plugin transport manifest inside a staged directory.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const PACKAGE_MANIFEST_FILE_NAME: &str = "package.json";

/// Transport manifest format version expected by external emitter plugins.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const PACKAGE_TRANSPORT_VERSION: u32 = 1;

const WASM_BINARY_MAGIC: &[u8] = b"\0asm";

/// One resolved local import edge recorded in a staged module's `package.json` entry.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TransportImportSpec {
    /// Local binding name inside the importing module.
    pub(crate) binding: String,
    /// Package-relative POSIX source identity of the imported target module.
    pub(crate) source: String,
}

/// Coordinates of one expanded library provider binding recorded in `package.json`.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TransportProviderSpec {
    /// Binding name as seen by the importing module.
    pub(crate) binding: String,
    /// Whether this binding came from a selective import.
    pub(crate) selective: bool,
    /// Provider package name.
    pub(crate) provider: String,
    /// Provider module path segments.
    pub(crate) module: Vec<String>,
    /// Import visibility (`"public"` or `"private"`).
    pub(crate) visibility: String,
}

/// Specification for one flat per-module document staged from a [`PinnedGeneration`].
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StagedModuleSpec {
    /// Normalized package-relative POSIX source identity (e.g. `"src/main.fab"`).
    pub(crate) source: String,
    /// Canonical module path segments stored in `package.json`.
    pub(crate) segments: Vec<String>,
    /// Flat single-segment destination document name (e.g. `"module-0.fab"`).
    pub(crate) document: String,
    /// Exact artifact record in the pinned generation manifest backing this document.
    pub(crate) artifact: ModuleArtifactRecord,
    /// Resolved local import edges from this module.
    pub(crate) imports: Vec<TransportImportSpec>,
    /// Expanded external provider bindings for this module.
    pub(crate) providers: Vec<TransportProviderSpec>,
    /// Optional validated `TransportReuseKey` SHA-256 hex digest exposed when negotiated.
    pub(crate) module_digest: Option<String>,
}

/// Specification for an optional package-wide device document (e.g. `"device.fab"`).
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StagedDeviceSpec {
    /// Flat single-segment destination document name (e.g. `"device.fab"`).
    pub(crate) document: String,
    /// Exact artifact record in the pinned generation manifest backing this document.
    pub(crate) artifact: ModuleArtifactRecord,
}

/// Complete layout description for staging a pinned generation as a v1 plugin transport directory.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TransportPackageSpec {
    /// Original `faber.toml` manifest text, or `None` when the package is not manifest-backed.
    pub(crate) manifest: Option<String>,
    /// Package-relative source identity of the entry module, or `None` for entryless libraries.
    pub(crate) entry: Option<String>,
    /// Flat per-module documents to stage in manifest order.
    pub(crate) modules: Vec<StagedModuleSpec>,
    /// Optional package-wide device document to stage alongside host modules.
    pub(crate) device: Option<StagedDeviceSpec>,
}

/// Metadata describing one isolated document copy written into a [`PinnedTransportView`].
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StagedTransportFile {
    /// Package-relative source identity (`None` for a package-wide device document).
    pub(crate) source: Option<String>,
    /// Flat destination document filename directly inside the private staging directory.
    pub(crate) document: String,
    /// Full path to the isolated staged file.
    pub(crate) path: PathBuf,
    /// Exact byte length written to the staged file.
    pub(crate) byte_len: u64,
    /// Verified payload digest of the backing cache blob.
    pub(crate) payload_digest: PayloadDigest,
}

/// Errors produced when validating or staging a [`PinnedTransportView`].
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TransportStageError {
    /// A flat destination document name was empty, escaping, nested, or otherwise unsafe.
    InvalidDocumentName { name: String, detail: String },
    /// A destination document name collided with the reserved `package.json` manifest name.
    ReservedDocumentName { name: String },
    /// A module source identity failed strict package-relative normalization/safety validation.
    InvalidSourcePath { source: String, detail: String },
    /// A module's `segments` identity list was invalid (for example contained an empty segment).
    InvalidModuleIdentity { source: String, detail: String },
    /// Two module specs claimed the same package-relative source identity.
    DuplicateSource { source: String },
    /// Two staged documents collided on destination name (checked ASCII case-insensitively).
    DuplicateDocument { document: String },
    /// Two module specs claimed the same `segments` identity vector.
    DuplicateModuleSegments {
        source: String,
        segments: Vec<String>,
    },
    /// A single module listed duplicate local import bindings.
    DuplicateImportBinding { source: String, binding: String },
    /// A local import edge pointed to a source identity not present in the staged package.
    UnknownImportTarget {
        source: String,
        binding: String,
        target: String,
    },
    /// A provider binding record was malformed.
    InvalidProviderRecord { source: String, detail: String },
    /// The transport spec's entry module disagreed with the pinned generation manifest or modules.
    EntryMismatch {
        expected: Option<String>,
        found: Option<String>,
    },
    /// A module spec's `source` did not match its backing artifact record's `source_path`.
    SourceArtifactMismatch {
        source: String,
        artifact_source: String,
    },
    /// A module's local imports disagreed with the resolved local links in the pinned generation.
    LinkMismatch { source: String, detail: String },
    /// A requested artifact record was not present in the pinned generation manifest.
    ArtifactNotInGeneration {
        document: String,
        error: GenerationStoreError,
    },
    /// A referenced cache blob was absent, unsafe, truncated, or failed SHA-256 verification.
    MissingOrCorruptBlob {
        source: Option<String>,
        document: String,
        digest: PayloadDigest,
        reason: BlobMissReason,
    },
    /// A module payload contained a forbidden binary format (for example WebAssembly magic bytes).
    ForbiddenPayload {
        source: String,
        document: String,
        detail: String,
    },
    /// The assembled `package.json` failed serialization or `EmitterPackage` envelope validation.
    InvalidManifestEnvelope { detail: String },
    /// A staged path failed strict containment verification inside the private staging directory.
    ContainmentEscape { path: PathBuf, detail: String },
    /// Underlying generation store error.
    StoreError(GenerationStoreError),
    /// Filesystem I/O failure while creating or writing the private staging directory.
    Io {
        path: PathBuf,
        operation: &'static str,
        detail: String,
    },
}

impl TransportStageError {
    fn io(path: impl Into<PathBuf>, operation: &'static str, error: &std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            operation,
            detail: error.to_string(),
        }
    }
}

impl fmt::Display for TransportStageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDocumentName { name, detail } => {
                write!(f, "invalid flat transport document name `{name}`: {detail}")
            }
            Self::ReservedDocumentName { name } => {
                write!(f, "transport document name `{name}` is reserved")
            }
            Self::InvalidSourcePath { source, detail } => {
                write!(f, "invalid transport source path `{source}`: {detail}")
            }
            Self::InvalidModuleIdentity { source, detail } => {
                write!(
                    f,
                    "invalid module segment identity for `{source}`: {detail}"
                )
            }
            Self::DuplicateSource { source } => {
                write!(f, "duplicate transport module source `{source}`")
            }
            Self::DuplicateDocument { document } => {
                write!(f, "duplicate transport destination document `{document}`")
            }
            Self::DuplicateModuleSegments { source, segments } => {
                write!(
                    f,
                    "duplicate transport module segments {segments:?} for `{source}`"
                )
            }
            Self::DuplicateImportBinding { source, binding } => {
                write!(
                    f,
                    "duplicate local import binding `{binding}` in module `{source}`"
                )
            }
            Self::UnknownImportTarget {
                source,
                binding,
                target,
            } => {
                write!(
                    f,
                    "local import `{binding}` in `{source}` targets missing module `{target}`"
                )
            }
            Self::InvalidProviderRecord { source, detail } => {
                write!(f, "invalid provider record in `{source}`: {detail}")
            }
            Self::EntryMismatch { expected, found } => {
                write!(
                    f,
                    "transport entry mismatch: expected {expected:?}, found {found:?}"
                )
            }
            Self::SourceArtifactMismatch {
                source,
                artifact_source,
            } => {
                write!(
                    f,
                    "transport module source `{source}` does not match artifact source `{artifact_source}`"
                )
            }
            Self::LinkMismatch { source, detail } => {
                write!(f, "resolved link mismatch for `{source}`: {detail}")
            }
            Self::ArtifactNotInGeneration { document, error } => {
                write!(
                    f,
                    "artifact for transport document `{document}` is not in pinned generation: {error}"
                )
            }
            Self::MissingOrCorruptBlob {
                source,
                document,
                digest,
                reason,
            } => match source {
                Some(source) => write!(
                    f,
                    "blob `{}` for `{source}` (`{document}`) failed verification: {reason}",
                    digest.sha256
                ),
                None => write!(
                    f,
                    "blob `{}` for `{document}` failed verification: {reason}",
                    digest.sha256
                ),
            },
            Self::ForbiddenPayload {
                source,
                document,
                detail,
            } => write!(
                f,
                "forbidden cached payload for `{source}` (`{document}`): {detail}"
            ),
            Self::InvalidManifestEnvelope { detail } => {
                write!(f, "invalid staged package.json envelope: {detail}")
            }
            Self::ContainmentEscape { path, detail } => {
                write!(
                    f,
                    "staged transport path `{}` escaped private directory: {detail}",
                    path.display()
                )
            }
            Self::StoreError(error) => write!(f, "generation store error: {error}"),
            Self::Io {
                path,
                operation,
                detail,
            } => {
                write!(
                    f,
                    "transport staging I/O failure during {operation} on `{}`: {detail}",
                    path.display()
                )
            }
        }
    }
}

impl std::error::Error for TransportStageError {}

/// RAII handle owning a private staged plugin directory and its backing [`PinnedGeneration`].
///
/// Dropping this handle removes the private staging directory first and then releases the active
/// reader pin under `<store>/pins/<pin_id>.json`, ensuring the generation remains pinned until
/// staging cleanup completes (including on plugin failure or unwinding).
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug)]
pub(crate) struct PinnedTransportView {
    // Drop order invariant: `temp_dir` MUST be declared before `pinned` so the private staging
    // directory is removed while the generation pin is still held on disk.
    temp_dir: tempfile::TempDir,
    pinned: PinnedGeneration,
    manifest_path: PathBuf,
    staged_files: Vec<StagedTransportFile>,
    bytes_staged: u64,
}

#[cfg_attr(not(test), allow(dead_code))]
impl PinnedTransportView {
    /// Path to the private transport directory to pass to the emitter plugin.
    #[must_use]
    pub(crate) fn dir(&self) -> &Path {
        self.temp_dir.path()
    }

    /// Path to the staged `package.json` manifest inside the private transport directory.
    #[must_use]
    pub(crate) fn manifest_path(&self) -> PathBuf {
        self.manifest_path.clone()
    }

    /// Content-addressed identifier of the pinned generation backing this view.
    #[must_use]
    pub(crate) fn generation_id(&self) -> &GenerationId {
        self.pinned.generation_id()
    }

    /// Unique identifier of the active reader pin held by this view.
    #[must_use]
    pub(crate) fn pin_id(&self) -> &str {
        self.pinned.pin_id()
    }

    /// On-disk path of the active reader pin file under `<store>/pins/`.
    #[must_use]
    pub(crate) fn pin_path(&self) -> &Path {
        self.pinned.pin_path()
    }

    /// Verified isolated document copies staged in this view.
    #[must_use]
    pub(crate) fn staged_files(&self) -> &[StagedTransportFile] {
        &self.staged_files
    }

    /// Total document bytes copied into this view (excluding `package.json`).
    #[must_use]
    pub(crate) const fn bytes_staged(&self) -> u64 {
        self.bytes_staged
    }
}

/// Stage a verified [`PinnedGeneration`] into a private v1 plugin transport directory.
///
/// Validates all source paths, flat destination names, reserved names, duplicate identities,
/// entry metadata, artifact membership, and resolved local links before creating the temporary
/// directory or writing any files. Every artifact is read via [`PinnedGeneration::read_artifact`]
/// and written as an independent file copy; `package.json` is validated and written last.
///
/// If any step fails, both the private staging directory (if created) and `pinned` are dropped
/// cleanly before returning `Err`.
///
/// # Errors
///
/// Returns [`TransportStageError`] if validation, blob verification, envelope checking, or
/// filesystem staging fails.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn stage_pinned_transport_view(
    pinned: PinnedGeneration,
    spec: &TransportPackageSpec,
) -> Result<PinnedTransportView, TransportStageError> {
    // Phase 1: Validate every path, identity, link, and membership invariant before touching disk.
    validate_transport_spec(&pinned, spec)?;

    // Phase 2: Build and validate the package.json envelope in memory before staging files.
    let manifest_json = build_and_validate_manifest_json(spec)?;

    // Phase 3: Create the private staging directory (dropped before `pinned` on any error).
    let temp_dir = tempfile::tempdir()
        .map_err(|error| TransportStageError::io("<tempdir>", "create staging dir", &error))?;
    let canonical_dir = fs::canonicalize(temp_dir.path()).map_err(|error| {
        TransportStageError::io(temp_dir.path(), "canonicalize staging dir", &error)
    })?;

    // Phase 4: Copy verified blobs into independent files inside the private directory.
    let mut staged_files =
        Vec::with_capacity(spec.modules.len() + usize::from(spec.device.is_some()));
    let mut bytes_staged = 0u64;

    for module in &spec.modules {
        let staged = stage_single_document(
            &pinned,
            temp_dir.path(),
            &canonical_dir,
            Some(module.source.as_str()),
            &module.document,
            &module.artifact,
        )?;
        bytes_staged = bytes_staged.saturating_add(staged.byte_len);
        super::phase_counts::record_document_write(
            usize::try_from(staged.byte_len).unwrap_or(usize::MAX),
        );
        staged_files.push(staged);
    }

    if let Some(device) = &spec.device {
        let staged = stage_single_document(
            &pinned,
            temp_dir.path(),
            &canonical_dir,
            None,
            &device.document,
            &device.artifact,
        )?;
        bytes_staged = bytes_staged.saturating_add(staged.byte_len);
        super::phase_counts::record_document_write(
            usize::try_from(staged.byte_len).unwrap_or(usize::MAX),
        );
        staged_files.push(staged);
    }

    // Phase 5: Write package.json last so consumers never observe an incomplete transport view.
    let manifest_path = write_contained_file(
        temp_dir.path(),
        &canonical_dir,
        PACKAGE_MANIFEST_FILE_NAME,
        manifest_json.as_bytes(),
        "write package.json",
    )?;
    super::phase_counts::record_manifest_write(manifest_json.len());

    Ok(PinnedTransportView {
        temp_dir,
        pinned,
        manifest_path,
        staged_files,
        bytes_staged,
    })
}

fn validate_transport_spec(
    pinned: &PinnedGeneration,
    spec: &TransportPackageSpec,
) -> Result<(), TransportStageError> {
    let manifest = pinned.manifest();
    let expected_entry = manifest
        .entry
        .entry_module
        .as_ref()
        .map(|module| module.source_path.as_str());
    if spec.entry.as_deref() != expected_entry {
        return Err(TransportStageError::EntryMismatch {
            expected: expected_entry.map(str::to_owned),
            found: spec.entry.clone(),
        });
    }

    let mut seen_sources: BTreeSet<&str> = BTreeSet::new();
    let mut seen_documents: BTreeSet<String> = BTreeSet::new();
    let mut seen_segments: BTreeSet<&[String]> = BTreeSet::new();

    for module in &spec.modules {
        validate_package_relative_source(&module.source)?;
        validate_flat_document_name(&module.document)?;

        if module
            .segments
            .iter()
            .any(|segment| segment.is_empty() || segment.contains('\0'))
        {
            return Err(TransportStageError::InvalidModuleIdentity {
                source: module.source.clone(),
                detail: "module segments must be non-empty and free of NUL bytes".to_owned(),
            });
        }

        if module.source != module.artifact.module.source_path {
            return Err(TransportStageError::SourceArtifactMismatch {
                source: module.source.clone(),
                artifact_source: module.artifact.module.source_path.clone(),
            });
        }

        if !seen_sources.insert(module.source.as_str()) {
            return Err(TransportStageError::DuplicateSource {
                source: module.source.clone(),
            });
        }

        let normalized_doc = module.document.to_ascii_lowercase();
        if !seen_documents.insert(normalized_doc) {
            return Err(TransportStageError::DuplicateDocument {
                document: module.document.clone(),
            });
        }

        if !seen_segments.insert(module.segments.as_slice()) {
            return Err(TransportStageError::DuplicateModuleSegments {
                source: module.source.clone(),
                segments: module.segments.clone(),
            });
        }

        if !manifest.artifacts.contains(&module.artifact) {
            return Err(TransportStageError::ArtifactNotInGeneration {
                document: module.document.clone(),
                error: GenerationStoreError::ArtifactNotInGeneration {
                    generation_id: pinned.generation_id().clone(),
                    module: module.artifact.module.clone(),
                    tier: module.artifact.tier,
                },
            });
        }

        for provider in &module.providers {
            validate_provider_spec(&module.source, provider)?;
        }
        if let Some(digest) = &module.module_digest {
            Sha256Hex::parse("transport.module_digest", digest.as_str()).map_err(|error| {
                TransportStageError::InvalidManifestEnvelope {
                    detail: error.to_string(),
                }
            })?;
        }
    }

    if let Some(entry) = &spec.entry {
        validate_package_relative_source(entry)?;
        if !seen_sources.contains(entry.as_str()) {
            return Err(TransportStageError::EntryMismatch {
                expected: Some(entry.clone()),
                found: None,
            });
        }
    }

    for module in &spec.modules {
        validate_module_imports_and_links(pinned, module, &seen_sources)?;
    }

    if let Some(device) = &spec.device {
        validate_flat_document_name(&device.document)?;
        let normalized_doc = device.document.to_ascii_lowercase();
        if !seen_documents.insert(normalized_doc) {
            return Err(TransportStageError::DuplicateDocument {
                document: device.document.clone(),
            });
        }
        if !manifest.artifacts.contains(&device.artifact) {
            return Err(TransportStageError::ArtifactNotInGeneration {
                document: device.document.clone(),
                error: GenerationStoreError::ArtifactNotInGeneration {
                    generation_id: pinned.generation_id().clone(),
                    module: device.artifact.module.clone(),
                    tier: device.artifact.tier,
                },
            });
        }
    }

    Ok(())
}

fn validate_module_imports_and_links(
    pinned: &PinnedGeneration,
    module: &StagedModuleSpec,
    known_sources: &BTreeSet<&str>,
) -> Result<(), TransportStageError> {
    let mut actual_edges: BTreeMap<&str, &str> = BTreeMap::new();
    for import in &module.imports {
        if import.binding.is_empty() || import.binding.contains('\0') {
            return Err(TransportStageError::LinkMismatch {
                source: module.source.clone(),
                detail: "local import binding must be non-empty and free of NUL bytes".to_owned(),
            });
        }
        validate_package_relative_source(&import.source)?;
        if actual_edges
            .insert(import.binding.as_str(), import.source.as_str())
            .is_some()
        {
            return Err(TransportStageError::DuplicateImportBinding {
                source: module.source.clone(),
                binding: import.binding.clone(),
            });
        }
        if !known_sources.contains(import.source.as_str()) {
            return Err(TransportStageError::UnknownImportTarget {
                source: module.source.clone(),
                binding: import.binding.clone(),
                target: import.source.clone(),
            });
        }
    }

    let expected_edges: BTreeMap<&str, &str> = pinned
        .manifest()
        .links
        .iter()
        .filter(|link| {
            link.kind == PackageLinkKind::Local && link.from_module == module.artifact.module
        })
        .map(|link| {
            (
                link.binding.as_str(),
                link.target_module.source_path.as_str(),
            )
        })
        .collect();

    if actual_edges != expected_edges {
        return Err(TransportStageError::LinkMismatch {
            source: module.source.clone(),
            detail: format!(
                "staged local imports {actual_edges:?} do not match pinned generation links {expected_edges:?}"
            ),
        });
    }

    Ok(())
}

fn validate_provider_spec(
    source: &str,
    provider: &TransportProviderSpec,
) -> Result<(), TransportStageError> {
    if provider.binding.is_empty() || provider.binding.contains('\0') {
        return Err(TransportStageError::InvalidProviderRecord {
            source: source.to_owned(),
            detail: "provider binding must be non-empty and free of NUL bytes".to_owned(),
        });
    }
    if provider.provider.is_empty() || provider.provider.contains('\0') {
        return Err(TransportStageError::InvalidProviderRecord {
            source: source.to_owned(),
            detail: "provider package name must be non-empty and free of NUL bytes".to_owned(),
        });
    }
    if provider
        .module
        .iter()
        .any(|segment| segment.is_empty() || segment.contains('\0'))
    {
        return Err(TransportStageError::InvalidProviderRecord {
            source: source.to_owned(),
            detail: "provider module segments must be non-empty and free of NUL bytes".to_owned(),
        });
    }
    if !matches!(provider.visibility.as_str(), "public" | "private") {
        return Err(TransportStageError::InvalidProviderRecord {
            source: source.to_owned(),
            detail: format!(
                "provider visibility must be `public` or `private`, found `{}`",
                provider.visibility
            ),
        });
    }
    Ok(())
}

/// Validate a strict package-relative POSIX source identity.
fn validate_package_relative_source(source: &str) -> Result<(), TransportStageError> {
    validate_normalized_source_path("transport.source", source).map_err(|error| {
        TransportStageError::InvalidSourcePath {
            source: source.to_owned(),
            detail: error.to_string(),
        }
    })?;
    if source.contains(':') || source.chars().any(char::is_control) {
        return Err(TransportStageError::InvalidSourcePath {
            source: source.to_owned(),
            detail: "must not contain colons or control characters".to_owned(),
        });
    }
    for segment in source.split('/') {
        let mut components = Path::new(segment).components();
        if !matches!(
            (components.next(), components.next()),
            (Some(Component::Normal(_)), None)
        ) {
            return Err(TransportStageError::InvalidSourcePath {
                source: source.to_owned(),
                detail: format!("invalid path segment `{segment}`"),
            });
        }
    }
    Ok(())
}

/// Validate a flat single-segment transport document name accepted by Wasm and plugin readers.
///
/// Rejects empty strings, NUL/control bytes, forward/back slashes, colons, `.`, any `..`
/// substring (matching Wasm's `is_safe_document_name` check), multi-component paths, and the
/// reserved `package.json` manifest filename (ASCII case-insensitively).
fn validate_flat_document_name(name: &str) -> Result<(), TransportStageError> {
    if name.is_empty() {
        return Err(TransportStageError::InvalidDocumentName {
            name: name.to_owned(),
            detail: "must not be empty".to_owned(),
        });
    }
    if name.eq_ignore_ascii_case(PACKAGE_MANIFEST_FILE_NAME) {
        return Err(TransportStageError::ReservedDocumentName {
            name: name.to_owned(),
        });
    }
    if name.contains('\0') || name.chars().any(char::is_control) {
        return Err(TransportStageError::InvalidDocumentName {
            name: name.to_owned(),
            detail: "must not contain NUL or control characters".to_owned(),
        });
    }
    if name.contains('/') || name.contains('\\') || name.contains(':') {
        return Err(TransportStageError::InvalidDocumentName {
            name: name.to_owned(),
            detail: "must be a flat single-segment filename without separators or colons"
                .to_owned(),
        });
    }
    if name == "." || name.contains("..") {
        return Err(TransportStageError::InvalidDocumentName {
            name: name.to_owned(),
            detail: "must not be `.` or contain `..`".to_owned(),
        });
    }
    let mut components = Path::new(name).components();
    if !matches!(
        (components.next(), components.next()),
        (Some(Component::Normal(_)), None)
    ) {
        return Err(TransportStageError::InvalidDocumentName {
            name: name.to_owned(),
            detail: "must resolve to a single normal path component".to_owned(),
        });
    }
    Ok(())
}

fn build_and_validate_manifest_json(
    spec: &TransportPackageSpec,
) -> Result<String, TransportStageError> {
    let module_records: Vec<serde_json::Value> = spec
        .modules
        .iter()
        .map(|module| {
            let imports: Vec<serde_json::Value> = module
                .imports
                .iter()
                .map(|edge| {
                    serde_json::json!({
                        "binding": edge.binding,
                        "source": edge.source,
                    })
                })
                .collect();
            let providers: Vec<serde_json::Value> = module
                .providers
                .iter()
                .map(|provider| {
                    serde_json::json!({
                        "binding": provider.binding,
                        "selective": provider.selective,
                        "provider": provider.provider,
                        "module": provider.module,
                        "visibility": provider.visibility,
                    })
                })
                .collect();
            let mut record = serde_json::json!({
                "source": module.source,
                "segments": module.segments,
                "document": module.document,
                "imports": imports,
                "providers": providers,
            });
            if let Some(digest) = &module.module_digest {
                record["module_digest"] = serde_json::json!(digest);
            }
            record
        })
        .collect();

    let device = spec.device.as_ref().map(|device| device.document.as_str());
    let metadata = serde_json::json!({
        "version": PACKAGE_TRANSPORT_VERSION,
        "manifest": spec.manifest,
        "entry": spec.entry,
        "modules": module_records,
        "device": device,
    });

    let envelope: radix_hir_fhir::emitter_package::EmitterPackage =
        serde_json::from_value(metadata.clone()).map_err(|error| {
            TransportStageError::InvalidManifestEnvelope {
                detail: error.to_string(),
            }
        })?;
    envelope
        .validate()
        .map_err(|detail| TransportStageError::InvalidManifestEnvelope { detail })?;

    serde_json::to_string(&metadata).map_err(|error| TransportStageError::InvalidManifestEnvelope {
        detail: error.to_string(),
    })
}

fn stage_single_document(
    pinned: &PinnedGeneration,
    staging_dir: &Path,
    canonical_dir: &Path,
    source: Option<&str>,
    document: &str,
    artifact: &ModuleArtifactRecord,
) -> Result<StagedTransportFile, TransportStageError> {
    let bytes = match pinned.read_artifact(artifact) {
        Ok(BlobReadOutcome::Hit(bytes)) => bytes,
        Ok(BlobReadOutcome::Miss(reason)) => {
            return Err(TransportStageError::MissingOrCorruptBlob {
                source: source.map(str::to_owned),
                document: document.to_owned(),
                digest: artifact.payload_digest.clone(),
                reason,
            });
        }
        Err(error @ GenerationStoreError::ArtifactNotInGeneration { .. }) => {
            return Err(TransportStageError::ArtifactNotInGeneration {
                document: document.to_owned(),
                error,
            });
        }
        Err(error) => return Err(TransportStageError::StoreError(error)),
    };

    if let Some(source) = source
        && bytes.starts_with(WASM_BINARY_MAGIC)
    {
        return Err(TransportStageError::ForbiddenPayload {
            source: source.to_owned(),
            document: document.to_owned(),
            detail: "contains WebAssembly binary magic bytes; final plugin outputs are not stored in the IR cache".to_owned(),
        });
    }

    let path = write_contained_file(
        staging_dir,
        canonical_dir,
        document,
        &bytes,
        "write staged document",
    )?;
    let byte_len = bytes.len() as u64;

    Ok(StagedTransportFile {
        source: source.map(str::to_owned),
        document: document.to_owned(),
        path,
        byte_len,
        payload_digest: artifact.payload_digest.clone(),
    })
}

fn write_contained_file(
    staging_dir: &Path,
    canonical_dir: &Path,
    filename: &str,
    bytes: &[u8],
    operation: &'static str,
) -> Result<PathBuf, TransportStageError> {
    let destination = staging_dir.join(filename);
    if destination.parent() != Some(staging_dir) {
        return Err(TransportStageError::ContainmentEscape {
            path: destination,
            detail: "destination is not a direct child of the private staging directory".to_owned(),
        });
    }

    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&destination)
        .map_err(|error| TransportStageError::io(&destination, operation, &error))?;
    file.write_all(bytes)
        .map_err(|error| TransportStageError::io(&destination, operation, &error))?;
    file.flush()
        .map_err(|error| TransportStageError::io(&destination, "flush staged file", &error))?;
    drop(file);

    let meta = fs::symlink_metadata(&destination)
        .map_err(|error| TransportStageError::io(&destination, "lstat staged file", &error))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(TransportStageError::ContainmentEscape {
            path: destination,
            detail: "staged destination is not a regular non-symlink file".to_owned(),
        });
    }

    let expected_canonical = canonical_dir.join(filename);
    let actual_canonical = fs::canonicalize(&destination).map_err(|error| {
        TransportStageError::io(&destination, "canonicalize staged file", &error)
    })?;
    if !actual_canonical.starts_with(canonical_dir) || actual_canonical != expected_canonical {
        return Err(TransportStageError::ContainmentEscape {
            path: destination,
            detail: format!(
                "canonical path `{}` did not match expected `{}`",
                actual_canonical.display(),
                expected_canonical.display()
            ),
        });
    }

    Ok(destination)
}
