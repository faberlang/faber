//! Resolved-input and discovery fingerprinting for the local v1 IR cache store.
//!
//! Captures the complete set of inputs that decide which modules are compiled and where each
//! import resolves: package source membership and full SHA-256 content digests (never mtime or
//! size), effective `faber.toml` and `faber.lock` digests, non-code package data files, import
//! templates, ordered library search precedence and directory inventories, negative lookup slots
//! for shadowing detection, actual import targets and aliases, selected external library
//! snapshots, and the active Norma identity.
//!
//! Explicit-file source capture hashes the entry rather than scanning siblings;
//! fingerprint reads hash bytes and do not imply a source body parse.
//!
//! Generated files under `<package_root>/target/` are explicitly excluded from discovery so
//! cache writes and other build outputs under `target/` never invalidate the fingerprint.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use radix_module::syntax::{ImportKind, StmtKind};
use serde::{Deserialize, Serialize};

use super::{
    LogicalModuleId, PackageInstanceId, STORE_SCHEMA_VERSION, Sha256Hex, StoreContractError,
    hash_len_prefixed_str, normalize_source_path, validate_non_empty_field,
};
use crate::MANIFEST_FILE;
use crate::PackageFile;
use crate::discovery::PackageSpec;
use crate::import_graph::{ImportResolution, resolve_import};
use crate::library::{
    LibraryHomeKind, LibraryResolver, ResolvedLibraryModule, parse_scoped_provider,
};
use crate::lockfile::LOCK_FILE;
use crate::paths::normalize_path;
use crate::source_files::{
    MAX_PACKAGE_SOURCE_BYTES, MAX_PACKAGE_SOURCE_FILES, is_package_source_path,
};

const INPUT_FINGERPRINT_DOMAIN_V1: &[u8] = b"faber.ir-cache.input-fingerprint.v1\0";
const NORMA_IDENTITY_DOMAIN_V1: &[u8] = b"faber.ir-cache.norma-identity.v1\0";
const LOCKED_PROVIDER_ROOT_DOMAIN_V1: &[u8] = b"faber.ir-cache.locked-provider-root.v1\0";
const TARGET_DIR_NAME: &str = "target";
pub(super) const EXTERNAL_TEMPLATE_ROOT: &str = "<external>";
const LOCKED_ROOT_LABEL: &str = "locked";
const LIBRARY_HOME_EXPLICIT_LABEL: &str = "library_home:explicit";
const LIBRARY_HOME_MANAGED_LABEL: &str = "library_home:managed";
const NORMA_FALLBACK_HOME_LABEL: &str = "norma_fallback_home";
const IN_TREE_HOME_LABEL: &str = "in_tree_home";

/// Explicit present-or-absent file content digest.
///
/// Distinguishes a missing file from an empty file whose SHA-256 digest is well-defined.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum FileStateDigest {
    /// File existed and its full content hashed to `sha256`.
    Present {
        /// Lowercase SHA-256 hex digest over the exact file bytes.
        sha256: Sha256Hex,
    },
    /// File did not exist at capture time.
    Absent,
}

impl FileStateDigest {
    /// Hash the contents of `path`, or return [`Self::Absent`] if it does not exist.
    ///
    /// # Errors
    ///
    /// Returns [`InputFingerprintError::Io`] if `path` exists but cannot be read.
    pub fn from_path(path: &Path) -> Result<Self, InputFingerprintError> {
        if !path.exists() {
            return Ok(Self::Absent);
        }
        let bytes = fs::read(path).map_err(|error| InputFingerprintError::Io {
            path: normalize_display_path(path),
            detail: error.to_string(),
        })?;
        Ok(Self::Present {
            sha256: Sha256Hex::of_bytes(&bytes),
        })
    }

    fn validate(&self, field: &'static str) -> Result<(), StoreContractError> {
        match self {
            Self::Present { sha256 } => sha256.validate(field),
            Self::Absent => Ok(()),
        }
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        match self {
            Self::Present { sha256 } => {
                hasher.update(&[1]);
                hash_len_prefixed_str(hasher, sha256.as_str());
            }
            Self::Absent => hasher.update(&[0]),
        }
    }
}

/// Active Norma standard library identity participating in compilation.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NormaIdentity {
    /// Norma version string (for example `"0.1.0"` or compiler release tag).
    pub version: String,
    /// Origin discriminator (for example `"embedded"`, `"home:..."`, or `"in-tree:..."`).
    pub source_id: String,
    /// Canonical SHA-256 digest representing the Norma manifest and interface sources.
    pub digest: Sha256Hex,
}

impl NormaIdentity {
    /// Construct and validate a [`NormaIdentity`] from an explicit digest.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if `version`/`source_id` is empty or `digest` is malformed.
    pub fn new(
        version: impl Into<String>,
        source_id: impl Into<String>,
        digest: Sha256Hex,
    ) -> Result<Self, StoreContractError> {
        let identity = Self {
            version: version.into(),
            source_id: source_id.into(),
            digest,
        };
        identity.validate()?;
        Ok(identity)
    }

    /// Derive a [`NormaIdentity`] by hashing a Norma checkout directory's manifest and sources.
    ///
    /// # Errors
    ///
    /// Returns [`InputFingerprintError`] if the directory cannot be traversed or files cannot be
    /// read, or if `version`/`source_id` is empty.
    pub fn from_directory(
        version: impl Into<String>,
        source_id: impl Into<String>,
        root: &Path,
    ) -> Result<Self, InputFingerprintError> {
        let manifest = FileStateDigest::from_path(&root.join(MANIFEST_FILE))?;
        let src_dir = root.join("src");
        let scan_root = if src_dir.is_dir() {
            src_dir
        } else {
            root.to_path_buf()
        };
        let files = collect_dir_source_digests(root, &scan_root, false, false)?;
        let mut hasher = handroll::Sha256::new();
        hasher.update(NORMA_IDENTITY_DOMAIN_V1);
        manifest.hash_into(&mut hasher);
        hash_digest_map(&mut hasher, &files);
        let identity = Self {
            version: version.into(),
            source_id: source_id.into(),
            digest: Sha256Hex::from_hasher(hasher),
        };
        identity
            .validate()
            .map_err(InputFingerprintError::Contract)?;
        Ok(identity)
    }

    fn validate(&self) -> Result<(), StoreContractError> {
        validate_non_empty_field("norma.version", &self.version)?;
        validate_non_empty_field("norma.source_id", &self.source_id)?;
        self.digest.validate("norma.digest")
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.version);
        hash_len_prefixed_str(hasher, &self.source_id);
        hash_len_prefixed_str(hasher, self.digest.as_str());
    }
}

/// Snapshot of one manifest-declared `§name` import template mount.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemplateMountSnapshot {
    /// Package-relative forward-slash path of the template root, or `<external>` when outside the
    /// package root (where mount contents are still bound by `files`).
    pub root_path: String,
    /// Whether the template root directory existed at capture time.
    pub exists: bool,
    /// Sorted relative source paths and full SHA-256 content digests beneath the mount.
    pub files: BTreeMap<String, Sha256Hex>,
}

impl TemplateMountSnapshot {
    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.root_path);
        hasher.update(&[u8::from(self.exists)]);
        hash_digest_map(hasher, &self.files);
    }
}

/// Resolution policy kind recorded for a library home search root.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LibraryHomePolicy {
    /// Explicit `--library-home` or `[paths].library_home` checkout rules.
    Explicit,
    /// Managed cache (`~/.faber/libraries`) requiring scoped `@owner/pkg` layout.
    Managed,
}

impl LibraryHomePolicy {
    fn from_home_kind(kind: LibraryHomeKind) -> Self {
        match kind {
            LibraryHomeKind::Explicit => Self::Explicit,
            LibraryHomeKind::Managed => Self::Managed,
        }
    }

    const fn tag_byte(self) -> u8 {
        match self {
            Self::Explicit => 1,
            Self::Managed => 2,
        }
    }
}

/// Metadata snapshot of one locked provider entry in precedence rank 0.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LockedProviderRootSnapshot {
    /// Declared package name in the lock entry.
    pub name: String,
    /// Locked package version string.
    pub version: String,
    /// Canonical interface root key: package-relative path when inside the package root,
    /// `content:<sha256>` over manifest/lock/sources when external, or `absent` when missing.
    pub interface_root: String,
}

impl LockedProviderRootSnapshot {
    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.name);
        hash_len_prefixed_str(hasher, &self.version);
        hash_len_prefixed_str(hasher, &self.interface_root);
    }
}

/// One tier in the ordered library resolution precedence list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LibrarySearchRootSnapshot {
    /// Authoritative lockfile-pinned provider roots (highest precedence).
    Locked {
        /// Map of provider key to locked metadata.
        providers: BTreeMap<String, LockedProviderRootSnapshot>,
    },
    /// Primary configured library home directory.
    LibraryHome {
        /// Explicit checkout vs managed store resolution policy.
        policy: LibraryHomePolicy,
        /// Forward-slash normalized home directory path.
        root_path: String,
        /// Whether the directory existed at capture time.
        exists: bool,
        /// Sorted inventory of discovered provider directory names under this root.
        provider_inventory: BTreeSet<String>,
    },
    /// Secondary fallback directory searched only for `norma:*`.
    NormaFallbackHome {
        /// Forward-slash normalized home directory path.
        root_path: String,
        /// Whether the directory existed at capture time.
        exists: bool,
        /// Sorted inventory of discovered provider directory names under this root.
        provider_inventory: BTreeSet<String>,
    },
    /// Build-time in-tree `<repo>/native` Norma fallback directory.
    InTreeHome {
        /// Forward-slash normalized home directory path.
        root_path: String,
        /// Whether the directory existed at capture time.
        exists: bool,
        /// Sorted inventory of discovered provider directory names under this root.
        provider_inventory: BTreeSet<String>,
    },
}

impl LibrarySearchRootSnapshot {
    fn label(&self) -> String {
        self.canonical_label().to_owned()
    }

    const fn canonical_label(&self) -> &'static str {
        match self {
            Self::Locked { .. } => LOCKED_ROOT_LABEL,
            Self::LibraryHome {
                policy: LibraryHomePolicy::Explicit,
                ..
            } => LIBRARY_HOME_EXPLICIT_LABEL,
            Self::LibraryHome {
                policy: LibraryHomePolicy::Managed,
                ..
            } => LIBRARY_HOME_MANAGED_LABEL,
            Self::NormaFallbackHome { .. } => NORMA_FALLBACK_HOME_LABEL,
            Self::InTreeHome { .. } => IN_TREE_HOME_LABEL,
        }
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        match self {
            Self::Locked { providers } => {
                hasher.update(&[1]);
                hasher.update(&(providers.len() as u64).to_be_bytes());
                for (key, value) in providers {
                    hash_len_prefixed_str(hasher, key);
                    value.hash_into(hasher);
                }
            }
            Self::LibraryHome {
                policy,
                root_path,
                exists,
                provider_inventory,
            } => {
                hasher.update(&[2, policy.tag_byte(), u8::from(*exists)]);
                hash_len_prefixed_str(hasher, root_path);
                hash_str_set(hasher, provider_inventory);
            }
            Self::NormaFallbackHome {
                root_path,
                exists,
                provider_inventory,
            } => {
                hasher.update(&[3, u8::from(*exists)]);
                hash_len_prefixed_str(hasher, root_path);
                hash_str_set(hasher, provider_inventory);
            }
            Self::InTreeHome {
                root_path,
                exists,
                provider_inventory,
            } => {
                hasher.update(&[4, u8::from(*exists)]);
                hash_len_prefixed_str(hasher, root_path);
                hash_str_set(hasher, provider_inventory);
            }
        }
    }
}

/// Syntax kind of an import binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImportBindingKind {
    /// Named import (`importa ex "p" nomen` or `... ut alias`).
    Named,
    /// Wildcard namespace import (`importa ex "p" * ut alias`).
    Wildcard,
    /// Selective member import (`importa ex "p" { a, b }`).
    Selective,
}

impl ImportBindingKind {
    const fn tag_byte(self) -> u8 {
        match self {
            Self::Named => 1,
            Self::Wildcard => 2,
            Self::Selective => 3,
        }
    }
}

/// Explicit caller-supplied import observation used when `parsed_files` are not passed or to
/// supplement extracted imports.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ObservedImport {
    /// Importing file path (matching `spec.source_root` / `spec.entry` layout).
    pub from_file: PathBuf,
    /// Raw authored import specifier (for example `"./util"`, `"gradus:tensor"`, `"§gnu/argv"`).
    pub specifier: String,
    /// Visible local binding name or alias (empty for selective imports if not applicable).
    pub alias: String,
    /// Import declaration form.
    pub import_kind: ImportBindingKind,
}

/// Logical resolution target of an import edge, separate from target file content.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ImportTargetIdentity {
    /// Resolved to a package-local module inside the root package.
    Local {
        /// Canonical target module identity.
        module: LogicalModuleId,
    },
    /// Resolved through a manifest-declared `§name` template mount.
    Template {
        /// Template mount alias name.
        alias: String,
        /// Forward-slash normalized path relative to the template root.
        relative_path: String,
    },
    /// Resolved to an external library provider module.
    Library {
        /// Resolved provider package instance identity.
        package: PackageInstanceId,
        /// Canonical provider key (after `[dependencies]` alias expansion).
        provider: String,
        /// Ordered module path segments inside the provider.
        module_path: Vec<String>,
        /// Forward-slash normalized interface path relative to the provider root.
        interface_rel_path: String,
    },
    /// No module matched (or resolution returned an error).
    Unresolved {
        /// Stable failure category or reason label.
        reason: String,
    },
}

impl ImportTargetIdentity {
    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        match self {
            Self::Local { module } => {
                hasher.update(&[1]);
                module.hash_into(hasher);
            }
            Self::Template {
                alias,
                relative_path,
            } => {
                hasher.update(&[2]);
                hash_len_prefixed_str(hasher, alias);
                hash_len_prefixed_str(hasher, relative_path);
            }
            Self::Library {
                package,
                provider,
                module_path,
                interface_rel_path,
            } => {
                hasher.update(&[3]);
                package.hash_into(hasher);
                hash_len_prefixed_str(hasher, provider);
                hasher.update(&(module_path.len() as u64).to_be_bytes());
                for segment in module_path {
                    hash_len_prefixed_str(hasher, segment);
                }
                hash_len_prefixed_str(hasher, interface_rel_path);
            }
            Self::Unresolved { reason } => {
                hasher.update(&[4]);
                hash_len_prefixed_str(hasher, reason);
            }
        }
    }
}

/// One resolved import edge distinguishing logical identity, alias, and target content digest.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResolvedImportRecord {
    /// Importing module identity.
    pub from_module: LogicalModuleId,
    /// Raw authored import specifier string.
    pub specifier: String,
    /// Visible local binding name or alias.
    pub alias: String,
    /// Import declaration form.
    pub import_kind: ImportBindingKind,
    /// Logical resolved target identity (independent of target file content).
    pub target: ImportTargetIdentity,
    /// Full SHA-256 content digest of the resolved target file, when resolved to a file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_content_digest: Option<Sha256Hex>,
}

impl ResolvedImportRecord {
    fn group_key(&self) -> (&LogicalModuleId, &str, ImportBindingKind) {
        (&self.from_module, &self.specifier, self.import_kind)
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        self.from_module.hash_into(hasher);
        hash_len_prefixed_str(hasher, &self.specifier);
        hash_len_prefixed_str(hasher, &self.alias);
        hasher.update(&[self.import_kind.tag_byte()]);
        self.target.hash_into(hasher);
        match &self.target_content_digest {
            Some(digest) => {
                hasher.update(&[1]);
                hash_len_prefixed_str(hasher, digest.as_str());
            }
            None => hasher.update(&[0]),
        }
    }
}

/// Snapshot of one selected external library package resolved during import routing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelectedLibrarySnapshot {
    /// Resolved package instance identity.
    pub package: PackageInstanceId,
    /// Canonical provider key (after alias expansion).
    pub provider: String,
    /// Precedence rank in [`PackageInputFingerprint::search_roots`] where this provider won.
    pub resolution_rank: usize,
    /// Human-readable source root label that supplied this provider.
    pub resolution_source: String,
    /// Forward-slash normalized library root directory path.
    pub root_path: String,
    /// Library `faber.toml` digest (or explicit `Absent`).
    pub manifest: FileStateDigest,
    /// Library `faber.lock` digest (or explicit `Absent`).
    pub lock_file: FileStateDigest,
    /// Sorted relative source paths and full SHA-256 digests under the library source root.
    pub source_files: BTreeMap<String, Sha256Hex>,
}

impl SelectedLibrarySnapshot {
    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        self.package.hash_into(hasher);
        hash_len_prefixed_str(hasher, &self.provider);
        hasher.update(&(self.resolution_rank as u64).to_be_bytes());
        hash_len_prefixed_str(hasher, &self.resolution_source);
        hash_len_prefixed_str(hasher, &self.root_path);
        self.manifest.hash_into(hasher);
        self.lock_file.hash_into(hasher);
        hash_digest_map(hasher, &self.source_files);
    }
}

/// Negative lookup slot recorded when a higher-precedence candidate or provider was absent.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NegativeLookupRecord {
    /// A higher-precedence local/template file candidate did not exist at capture time.
    CandidateFile {
        /// Importing module identity.
        importer: LogicalModuleId,
        /// Authored import specifier.
        specifier: String,
        /// Normalized candidate path that was absent.
        candidate_path: String,
        /// Whether the candidate existed at capture time (always `false` for captured misses).
        present: bool,
    },
    /// A higher-precedence library directory slot did not provide this provider at capture time.
    ProviderSlot {
        /// Canonical provider key being looked up.
        provider: String,
        /// Human-readable label of the higher-precedence search root.
        search_root: String,
        /// Candidate path checked within that search root.
        candidate_path: String,
        /// Whether the candidate existed at capture time.
        present: bool,
    },
}

impl NegativeLookupRecord {
    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        match self {
            Self::CandidateFile {
                importer,
                specifier,
                candidate_path,
                present,
            } => {
                hasher.update(&[1]);
                importer.hash_into(hasher);
                hash_len_prefixed_str(hasher, specifier);
                hash_len_prefixed_str(hasher, candidate_path);
                hasher.update(&[u8::from(*present)]);
            }
            Self::ProviderSlot {
                provider,
                search_root,
                candidate_path,
                present,
            } => {
                hasher.update(&[2]);
                hash_len_prefixed_str(hasher, provider);
                hash_len_prefixed_str(hasher, search_root);
                hash_len_prefixed_str(hasher, candidate_path);
                hasher.update(&[u8::from(*present)]);
            }
        }
    }
}

/// Complete, deterministic fingerprint over a package's resolved inputs and discovery state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackageInputFingerprint {
    /// Store schema version (`STORE_SCHEMA_VERSION`).
    pub schema_version: u32,
    /// Root package instance identity.
    pub package: PackageInstanceId,
    /// Whether `.proba` test sources participated in discovery.
    pub include_proba: bool,
    /// Whether discovery was backed by `faber.toml`.
    pub manifest_backed: bool,
    /// Whether input was an explicit standalone source file.
    pub explicit_file_input: bool,
    /// Normalized source root relative to `package_root` (for example `"src"` or `"."`).
    pub source_root: String,
    /// Normalized entry path relative to `package_root` (or normalized lexical path if external).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_path: Option<String>,
    /// Sorted map of discovered source paths (relative to `package_root`) to full content SHA-256.
    pub source_files: BTreeMap<String, Sha256Hex>,
    /// `faber.toml` content digest, or explicit `Absent`.
    pub manifest_file: FileStateDigest,
    /// `faber.lock` content digest, or explicit `Absent`.
    pub lock_file: FileStateDigest,
    /// Non-code package files (such as configured `[locale] pack` or extra caller files).
    pub package_data_files: BTreeMap<String, FileStateDigest>,
    /// Manifest-declared `§name` import templates and their discovered source digests.
    pub templates: BTreeMap<String, TemplateMountSnapshot>,
    /// Ordered library search roots in exact resolution precedence order.
    pub search_roots: Vec<LibrarySearchRootSnapshot>,
    /// Declared dependency pins visible to the [`LibraryResolver`].
    pub declared_dependencies: BTreeMap<String, String>,
    /// Package-local `[dependencies]` aliases visible to the [`LibraryResolver`].
    pub dependency_aliases: BTreeMap<String, String>,
    /// Sorted resolved import edges distinguishing logical target, alias, and target content.
    pub resolved_imports: Vec<ResolvedImportRecord>,
    /// Selected external library package snapshots keyed by canonical provider key.
    pub selected_libraries: BTreeMap<String, SelectedLibrarySnapshot>,
    /// Negative lookup slots guarding against newly added shadowing files or providers.
    pub negative_lookups: BTreeMap<String, NegativeLookupRecord>,
    /// Active Norma standard library identity.
    pub norma_identity: NormaIdentity,
    /// Canonical domain-separated SHA-256 digest over all fields above.
    pub digest: Sha256Hex,
}

/// Inputs passed to [`PackageInputFingerprint::capture`] and [`PackageInputFingerprint::revalidate`].
#[derive(Clone)]
pub struct InputCaptureContext<'a> {
    /// Root package instance identity.
    pub package: &'a PackageInstanceId,
    /// Discovered package specification.
    pub spec: &'a PackageSpec,
    /// Active library resolver establishing search precedence, locks, and aliases.
    pub library_resolver: &'a LibraryResolver,
    /// Whether `.proba` test files participate in package source discovery.
    pub include_proba: bool,
    /// Active Norma standard library identity.
    pub norma_identity: NormaIdentity,
    /// Optional extra non-code package files (relative to `spec.package_root`).
    pub extra_package_files: &'a [String],
    /// Parsed package files from which top-level imports are extracted.
    pub parsed_files: &'a [PackageFile],
    /// Explicit observed imports merged with those extracted from `parsed_files`.
    pub observed_imports: &'a [ObservedImport],
}

/// Outcome of revalidating an existing [`PackageInputFingerprint`] against current disk state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum InputRevalidationOutcome {
    /// All discovered inputs, search precedence, negative lookups, and digests matched.
    Hit,
    /// One or more resolved inputs or discovery facts changed.
    Miss {
        /// Digest recorded in the previous fingerprint.
        expected_digest: Sha256Hex,
        /// Digest computed from current on-disk state.
        actual_digest: Sha256Hex,
        /// All detected mismatch reasons in deterministic order.
        reasons: Vec<InputMismatchReason>,
    },
}

/// Explicit typed mismatch reason emitted by [`PackageInputFingerprint::revalidate`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InputMismatchReason {
    /// Schema version changed.
    SchemaVersionChanged {
        /// Previously recorded schema version.
        expected: u32,
        /// Current schema version.
        found: u32,
    },
    /// Root package identity changed.
    PackageIdentityChanged {
        /// Previously recorded package instance.
        expected: PackageInstanceId,
        /// Current package instance.
        found: PackageInstanceId,
    },
    /// Discovery configuration field changed (`include_proba`, `source_root`, `entry_path`, etc.).
    DiscoveryModeChanged {
        /// Changed discovery field name.
        field: String,
        /// Previous value description.
        expected: String,
        /// Current value description.
        found: String,
    },
    /// A new source file appeared in package discovery.
    AddedSourceFile {
        /// Normalized package-relative path of the added file.
        path: String,
    },
    /// A previously discovered source file disappeared.
    RemovedSourceFile {
        /// Normalized package-relative path of the removed file.
        path: String,
    },
    /// A discovered source file's full content SHA-256 changed (independent of mtime/size).
    ModifiedSourceContent {
        /// Normalized package-relative path of the modified file.
        path: String,
        /// Previous SHA-256 digest.
        expected: Sha256Hex,
        /// Current SHA-256 digest.
        found: Sha256Hex,
    },
    /// `faber.toml` was added, removed, or modified.
    ManifestChanged {
        /// Previous manifest state/digest.
        expected: FileStateDigest,
        /// Current manifest state/digest.
        found: FileStateDigest,
    },
    /// `faber.lock` was added, removed, or modified.
    LockChanged {
        /// Previous lockfile state/digest.
        expected: FileStateDigest,
        /// Current lockfile state/digest.
        found: FileStateDigest,
    },
    /// A tracked non-code package file changed.
    PackageDataFileChanged {
        /// Relative package data file path.
        path: String,
        /// Previous file state/digest.
        expected: FileStateDigest,
        /// Current file state/digest.
        found: FileStateDigest,
    },
    /// A manifest import template mount or file inside it changed.
    TemplateChanged {
        /// Template alias name.
        name: String,
        /// Human-readable description of the difference.
        detail: String,
    },
    /// A higher-priority library provider appeared and shadowed a previous resolution.
    ShadowingProviderAdded {
        /// Canonical provider key.
        provider: String,
        /// Previous resolution source label.
        previous_source: String,
        /// New higher-priority shadowing source label.
        shadowing_source: String,
    },
    /// A newly added local/template file shadowed a previously absent higher-precedence candidate.
    ShadowingFileAdded {
        /// Importing module identity.
        importer: LogicalModuleId,
        /// Authored import specifier.
        specifier: String,
        /// Newly present higher-precedence candidate path.
        shadowed_path: String,
    },
    /// Ordered library search roots, inventories, dependencies, or aliases changed.
    SearchPrecedenceChanged {
        /// Human-readable description of the difference.
        detail: String,
    },
    /// An import edge was added, removed, or resolved to a different logical target.
    ImportResolutionChanged {
        /// Importing module identity.
        from_module: LogicalModuleId,
        /// Authored import specifier.
        specifier: String,
        /// Human-readable description of the difference.
        detail: String,
    },
    /// An import's local binding alias changed while keeping the same logical target.
    ImportAliasChanged {
        /// Importing module identity.
        from_module: LogicalModuleId,
        /// Authored import specifier.
        specifier: String,
        /// Previously recorded alias.
        expected_alias: String,
        /// Current alias.
        found_alias: String,
    },
    /// A selected external library's manifest, lock, or source files changed.
    LibraryChanged {
        /// Canonical provider key.
        provider: String,
        /// Human-readable description of the difference.
        detail: String,
    },
    /// Active Norma identity (version, source, or digest) changed.
    NormaChanged {
        /// Previously recorded Norma identity.
        expected: NormaIdentity,
        /// Current Norma identity.
        found: NormaIdentity,
    },
    /// Final canonical digest disagreed even without an earlier field diff.
    DigestMismatch {
        /// Stored expected digest.
        expected: Sha256Hex,
        /// Recomputed actual digest.
        found: Sha256Hex,
    },
}

/// Errors produced while capturing, validating, or reading input fingerprints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputFingerprintError {
    /// Store contract validation or canonical encoding error.
    Contract(StoreContractError),
    /// Filesystem read, traversal, or canonicalization error.
    Io {
        /// Path where the failure occurred.
        path: String,
        /// Human-readable error message.
        detail: String,
    },
    /// A symlink or entry resolved outside the allowed discovery root.
    DiscoveryEscape {
        /// Escaping entry path.
        path: String,
        /// Enclosing root path.
        root: String,
    },
    /// Discovery exceeded [`MAX_PACKAGE_SOURCE_FILES`] or [`MAX_PACKAGE_SOURCE_BYTES`].
    LimitExceeded {
        /// Limit name (`"file_count"` or `"total_bytes"`).
        limit: &'static str,
        /// Observed count/size.
        observed: u64,
        /// Maximum allowed value.
        maximum: u64,
    },
}

impl fmt::Display for InputFingerprintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Contract(err) => fmt::Display::fmt(err, f),
            Self::Io { path, detail } => {
                write!(f, "input fingerprint I/O error at `{path}`: {detail}")
            }
            Self::DiscoveryEscape { path, root } => {
                write!(
                    f,
                    "input discovery entry `{path}` resolves outside root `{root}`"
                )
            }
            Self::LimitExceeded {
                limit,
                observed,
                maximum,
            } => write!(
                f,
                "input discovery {limit} limit exceeded: observed {observed}, maximum {maximum}"
            ),
        }
    }
}

impl std::error::Error for InputFingerprintError {}

impl PackageInputFingerprint {
    /// Capture a deterministic [`PackageInputFingerprint`] from current on-disk state.
    ///
    /// Reads full source bytes (never relying on file size or mtime) and explicitly excludes
    /// `<package_root>/target/`.
    ///
    /// # Errors
    ///
    /// Returns [`InputFingerprintError`] on invalid identities/paths, discovery escapes, limit
    /// violations, or unreadable files.
    pub fn capture(ctx: &InputCaptureContext<'_>) -> Result<Self, InputFingerprintError> {
        ctx.package
            .validate()
            .map_err(InputFingerprintError::Contract)?;
        ctx.norma_identity
            .validate()
            .map_err(InputFingerprintError::Contract)?;

        let package_root = normalize_path(&ctx.spec.package_root);
        let source_root_path = normalize_path(&ctx.spec.source_root);
        let entry_abs = normalize_path(&ctx.spec.entry);

        let source_root = relative_to_root_or_normalized(&package_root, &source_root_path);
        let entry_path = if entry_abs == source_root_path && entry_abs.is_dir() {
            None
        } else {
            Some(relative_to_root_or_normalized(&package_root, &entry_abs))
        };

        let source_files = capture_source_files(ctx, &package_root, &source_root_path, &entry_abs)?;

        let manifest_path = package_root.join(MANIFEST_FILE);
        let manifest_file = FileStateDigest::from_path(&manifest_path)?;
        let lock_file = FileStateDigest::from_path(&package_root.join(LOCK_FILE))?;

        let package_data_files =
            capture_package_data_files(&package_root, &manifest_path, ctx.extra_package_files)?;

        let templates = capture_templates(&package_root, &ctx.spec.templates, ctx.include_proba)?;

        let search_roots = capture_search_roots(ctx.library_resolver);
        let declared_dependencies = ctx.library_resolver.declared_dependencies().clone();
        let dependency_aliases = ctx.library_resolver.dependency_aliases().clone();

        let all_imports = collect_observed_imports(ctx.parsed_files, ctx.observed_imports);
        let (resolved_imports, selected_libraries, negative_lookups) =
            capture_imports_and_libraries(
                ctx,
                &package_root,
                &source_files,
                &all_imports,
                &search_roots,
            )?;

        let search_roots = normalize_search_roots(&package_root, search_roots);

        let mut fingerprint = Self {
            schema_version: STORE_SCHEMA_VERSION,
            package: ctx.package.clone(),
            include_proba: ctx.include_proba,
            manifest_backed: ctx.spec.manifest_backed,
            explicit_file_input: ctx.spec.explicit_file_input,
            source_root,
            entry_path,
            source_files,
            manifest_file,
            lock_file,
            package_data_files,
            templates,
            search_roots,
            declared_dependencies,
            dependency_aliases,
            resolved_imports,
            selected_libraries,
            negative_lookups,
            norma_identity: ctx.norma_identity.clone(),
            digest: Sha256Hex::of_bytes(b""),
        };
        fingerprint.digest = fingerprint.compute_digest();
        fingerprint
            .validate()
            .map_err(InputFingerprintError::Contract)?;
        Ok(fingerprint)
    }

    /// Recompute the canonical domain-separated SHA-256 digest over all fingerprint fields.
    #[must_use]
    pub fn compute_digest(&self) -> Sha256Hex {
        let mut hasher = handroll::Sha256::new();
        hasher.update(INPUT_FINGERPRINT_DOMAIN_V1);
        hasher.update(&self.schema_version.to_be_bytes());
        self.package.hash_into(&mut hasher);
        hasher.update(&[
            u8::from(self.include_proba),
            u8::from(self.manifest_backed),
            u8::from(self.explicit_file_input),
        ]);
        hash_len_prefixed_str(&mut hasher, &self.source_root);
        hash_optional_str(&mut hasher, self.entry_path.as_deref());
        hash_digest_map(&mut hasher, &self.source_files);
        self.manifest_file.hash_into(&mut hasher);
        self.lock_file.hash_into(&mut hasher);
        hasher.update(&(self.package_data_files.len() as u64).to_be_bytes());
        for (path, state) in &self.package_data_files {
            hash_len_prefixed_str(&mut hasher, path);
            state.hash_into(&mut hasher);
        }
        hasher.update(&(self.templates.len() as u64).to_be_bytes());
        for (name, mount) in &self.templates {
            hash_len_prefixed_str(&mut hasher, name);
            mount.hash_into(&mut hasher);
        }
        hasher.update(&(self.search_roots.len() as u64).to_be_bytes());
        for root in &self.search_roots {
            root.hash_into(&mut hasher);
        }
        hash_str_map(&mut hasher, &self.declared_dependencies);
        hash_str_map(&mut hasher, &self.dependency_aliases);
        hasher.update(&(self.resolved_imports.len() as u64).to_be_bytes());
        for edge in &self.resolved_imports {
            edge.hash_into(&mut hasher);
        }
        hasher.update(&(self.selected_libraries.len() as u64).to_be_bytes());
        for (provider, lib) in &self.selected_libraries {
            hash_len_prefixed_str(&mut hasher, provider);
            lib.hash_into(&mut hasher);
        }
        hasher.update(&(self.negative_lookups.len() as u64).to_be_bytes());
        for (key, slot) in &self.negative_lookups {
            hash_len_prefixed_str(&mut hasher, key);
            slot.hash_into(&mut hasher);
        }
        self.norma_identity.hash_into(&mut hasher);
        Sha256Hex::from_hasher(hasher)
    }

    /// Validate schema version, identities, digests, and stored digest consistency.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] for the first violated contract invariant.
    pub fn validate(&self) -> Result<(), StoreContractError> {
        if self.schema_version != STORE_SCHEMA_VERSION {
            return Err(StoreContractError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: STORE_SCHEMA_VERSION,
            });
        }
        self.package.validate()?;
        self.manifest_file
            .validate("input_fingerprint.manifest_file")?;
        self.lock_file.validate("input_fingerprint.lock_file")?;
        for (path, digest) in &self.source_files {
            super::validate_normalized_source_path("input_fingerprint.source_files.path", path)?;
            digest.validate("input_fingerprint.source_files.sha256")?;
        }
        for (path, state) in &self.package_data_files {
            validate_non_empty_field("input_fingerprint.package_data_files.path", path)?;
            state.validate("input_fingerprint.package_data_files.state")?;
        }
        for (name, mount) in &self.templates {
            validate_non_empty_field("input_fingerprint.templates.name", name)?;
            for (path, digest) in &mount.files {
                super::validate_normalized_source_path("input_fingerprint.templates.file", path)?;
                digest.validate("input_fingerprint.templates.sha256")?;
            }
        }
        self.norma_identity.validate()?;
        self.digest.validate("input_fingerprint.digest")
    }

    /// Verify that [`Self::digest`] matches [`Self::compute_digest`].
    ///
    /// # Errors
    ///
    /// Returns [`InputFingerprintError::Contract`] if the digest is malformed or disagrees.
    pub fn verify_digest(&self) -> Result<(), InputFingerprintError> {
        let expected = self.compute_digest();
        if self.digest != expected {
            return Err(InputFingerprintError::Contract(
                StoreContractError::InvalidManifest {
                    detail: format!(
                        "input fingerprint digest mismatch: stored `{}`, expected `{expected}`",
                        self.digest
                    ),
                },
            ));
        }
        Ok(())
    }

    /// Revalidate this captured fingerprint against current on-disk state and report all reasons.
    ///
    /// # Errors
    ///
    /// Returns [`InputFingerprintError`] if current discovery or file reads fail.
    pub fn revalidate(
        &self,
        ctx: &InputCaptureContext<'_>,
    ) -> Result<InputRevalidationOutcome, InputFingerprintError> {
        let current = Self::capture(ctx)?;
        Ok(self.diff_against(&current))
    }

    /// Compare this fingerprint against a freshly captured fingerprint without extra I/O.
    #[must_use]
    pub fn diff_against(&self, current: &Self) -> InputRevalidationOutcome {
        let mut reasons = Vec::new();

        if self.schema_version != current.schema_version {
            reasons.push(InputMismatchReason::SchemaVersionChanged {
                expected: self.schema_version,
                found: current.schema_version,
            });
        }
        if self.package != current.package {
            reasons.push(InputMismatchReason::PackageIdentityChanged {
                expected: self.package.clone(),
                found: current.package.clone(),
            });
        }
        diff_discovery_flags(self, current, &mut reasons);
        diff_source_files(&self.source_files, &current.source_files, &mut reasons);
        if self.manifest_file != current.manifest_file {
            reasons.push(InputMismatchReason::ManifestChanged {
                expected: self.manifest_file.clone(),
                found: current.manifest_file.clone(),
            });
        }
        if self.lock_file != current.lock_file {
            reasons.push(InputMismatchReason::LockChanged {
                expected: self.lock_file.clone(),
                found: current.lock_file.clone(),
            });
        }
        diff_package_data_files(
            &self.package_data_files,
            &current.package_data_files,
            &mut reasons,
        );
        diff_templates(&self.templates, &current.templates, &mut reasons);
        diff_negative_lookups(
            &self.negative_lookups,
            &current.negative_lookups,
            &current.selected_libraries,
            &mut reasons,
        );
        diff_search_precedence(self, current, &mut reasons);
        diff_libraries(
            &self.selected_libraries,
            &current.selected_libraries,
            &mut reasons,
        );
        diff_imports(
            &self.resolved_imports,
            &current.resolved_imports,
            &mut reasons,
        );
        if self.norma_identity != current.norma_identity {
            reasons.push(InputMismatchReason::NormaChanged {
                expected: self.norma_identity.clone(),
                found: current.norma_identity.clone(),
            });
        }

        if reasons.is_empty() && self.digest == current.digest {
            return InputRevalidationOutcome::Hit;
        }
        if reasons.is_empty() {
            reasons.push(InputMismatchReason::DigestMismatch {
                expected: self.digest.clone(),
                found: current.digest.clone(),
            });
        }
        reasons.sort();
        reasons.dedup();
        InputRevalidationOutcome::Miss {
            expected_digest: self.digest.clone(),
            actual_digest: current.digest.clone(),
            reasons,
        }
    }

    /// Serialize this fingerprint to canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] if validation or serialization fails.
    pub fn to_canonical_json(&self) -> Result<String, StoreContractError> {
        self.validate()?;
        serde_json::to_string(self).map_err(|error| StoreContractError::InvalidEncoding {
            detail: error.to_string(),
        })
    }

    /// Deserialize and validate a canonical JSON [`PackageInputFingerprint`].
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError`] on missing/invalid/unsupported schema version, malformed
    /// JSON, unknown fields, or invalid identities/digests.
    pub fn from_canonical_json(input: &str) -> Result<Self, StoreContractError> {
        let value: serde_json::Value =
            serde_json::from_str(input).map_err(|error| StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })?;
        let object = value
            .as_object()
            .ok_or_else(|| StoreContractError::InvalidEncoding {
                detail: "input fingerprint root must be a JSON object".to_owned(),
            })?;
        let raw_version = object
            .get("schema_version")
            .ok_or(StoreContractError::MissingSchemaVersion)?;
        let version_u64 =
            raw_version
                .as_u64()
                .ok_or_else(|| StoreContractError::InvalidSchemaVersion {
                    detail: format!("expected unsigned integer, found {raw_version}"),
                })?;
        let found =
            u32::try_from(version_u64).map_err(|_| StoreContractError::InvalidSchemaVersion {
                detail: format!("schema_version {version_u64} exceeds u32::MAX"),
            })?;
        if found != STORE_SCHEMA_VERSION {
            return Err(StoreContractError::UnsupportedSchemaVersion {
                found,
                expected: STORE_SCHEMA_VERSION,
            });
        }
        let fingerprint: Self =
            serde_json::from_value(value).map_err(|error| StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })?;
        fingerprint.validate()?;
        Ok(fingerprint)
    }
}

fn capture_source_files(
    ctx: &InputCaptureContext<'_>,
    package_root: &Path,
    source_root: &Path,
    entry_abs: &Path,
) -> Result<BTreeMap<String, Sha256Hex>, InputFingerprintError> {
    let mut files = BTreeMap::new();
    if ctx.spec.explicit_file_input {
        if entry_abs.is_file() {
            let rel = normalized_rel_within_root(package_root, entry_abs)?;
            if !is_under_target_dir(&rel) {
                files.insert(rel, hash_file_bytes(entry_abs)?);
            }
        }
        return Ok(files);
    }

    if source_root.is_dir() {
        files = collect_dir_source_digests(package_root, source_root, ctx.include_proba, true)?;
    }

    // Declared entries may live inside the package root outside `src/` (for example `src/../main.fab`).
    if entry_abs.is_file()
        && is_package_source_path(entry_abs, ctx.include_proba)
        && let Ok(rel) = normalized_rel_within_root(package_root, entry_abs)
        && !is_under_target_dir(&rel)
        && !files.contains_key(&rel)
    {
        files.insert(rel, hash_file_bytes(entry_abs)?);
    }

    Ok(files)
}

fn collect_dir_source_digests(
    key_root: &Path,
    scan_root: &Path,
    include_proba: bool,
    exclude_package_target: bool,
) -> Result<BTreeMap<String, Sha256Hex>, InputFingerprintError> {
    let canonical_scan_root =
        fs::canonicalize(scan_root).map_err(|error| InputFingerprintError::Io {
            path: normalize_display_path(scan_root),
            detail: error.to_string(),
        })?;
    let target_dir = normalize_path(&key_root.join(TARGET_DIR_NAME));

    let mut pending = vec![normalize_path(scan_root)];
    let mut visited_dirs = BTreeSet::new();
    let mut files = BTreeMap::new();
    let mut total_bytes = 0_u64;

    while let Some(directory) = pending.pop() {
        let canonical_dir =
            fs::canonicalize(&directory).map_err(|error| InputFingerprintError::Io {
                path: normalize_display_path(&directory),
                detail: error.to_string(),
            })?;
        if !visited_dirs.insert(canonical_dir) {
            continue;
        }
        let entries = fs::read_dir(&directory).map_err(|error| InputFingerprintError::Io {
            path: normalize_display_path(&directory),
            detail: error.to_string(),
        })?;

        let mut sorted_paths = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|error| InputFingerprintError::Io {
                path: normalize_display_path(&directory),
                detail: error.to_string(),
            })?;
            sorted_paths.push(normalize_path(&entry.path()));
        }
        sorted_paths.sort();

        for path in sorted_paths {
            // Skip `<package_root>/target` completely before canonicalizing or descending so
            // generated artifacts and dangling build links inside `target/` never affect discovery.
            if exclude_package_target && path == target_dir {
                continue;
            }
            let canonical_path =
                fs::canonicalize(&path).map_err(|error| InputFingerprintError::Io {
                    path: normalize_display_path(&path),
                    detail: error.to_string(),
                })?;
            if !canonical_path.starts_with(&canonical_scan_root) {
                return Err(InputFingerprintError::DiscoveryEscape {
                    path: normalize_display_path(&path),
                    root: normalize_display_path(&canonical_scan_root),
                });
            }
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            if !is_package_source_path(&path, include_proba) {
                continue;
            }
            if files.len() >= MAX_PACKAGE_SOURCE_FILES {
                return Err(InputFingerprintError::LimitExceeded {
                    limit: "file_count",
                    observed: (files.len() + 1) as u64,
                    maximum: MAX_PACKAGE_SOURCE_FILES as u64,
                });
            }
            #[cfg(test)]
            crate::read_observer::record(crate::read_observer::Kind::Fingerprint, &path);
            let bytes = fs::read(&path).map_err(|error| InputFingerprintError::Io {
                path: normalize_display_path(&path),
                detail: error.to_string(),
            })?;
            let new_total = total_bytes.checked_add(bytes.len() as u64).ok_or(
                InputFingerprintError::LimitExceeded {
                    limit: "total_bytes",
                    observed: u64::MAX,
                    maximum: MAX_PACKAGE_SOURCE_BYTES,
                },
            )?;
            if new_total > MAX_PACKAGE_SOURCE_BYTES {
                return Err(InputFingerprintError::LimitExceeded {
                    limit: "total_bytes",
                    observed: new_total,
                    maximum: MAX_PACKAGE_SOURCE_BYTES,
                });
            }
            total_bytes = new_total;

            let rel = normalized_rel_within_root(key_root, &path)?;
            if exclude_package_target && is_under_target_dir(&rel) {
                continue;
            }
            files.insert(rel, Sha256Hex::of_bytes(&bytes));
        }
    }

    Ok(files)
}

fn capture_package_data_files(
    package_root: &Path,
    manifest_path: &Path,
    extra_package_files: &[String],
) -> Result<BTreeMap<String, FileStateDigest>, InputFingerprintError> {
    let mut data_files = BTreeMap::new();
    if manifest_path.is_file()
        && let Ok(manifest) = crate::manifest::read_manifest(manifest_path)
        && let Some(pack_rel) = manifest.locale.pack
        && !pack_rel.trim().is_empty()
    {
        let normalized =
            normalize_source_path(&pack_rel).unwrap_or_else(|_| pack_rel.replace('\\', "/"));
        if !is_under_target_dir(&normalized) {
            let abs = normalize_path(&package_root.join(&pack_rel));
            data_files.insert(normalized, FileStateDigest::from_path(&abs)?);
        }
    }

    for extra in extra_package_files {
        let normalized = normalize_source_path(extra).map_err(InputFingerprintError::Contract)?;
        if is_under_target_dir(&normalized) {
            continue;
        }
        let abs = normalize_path(&package_root.join(&normalized));
        data_files.insert(normalized, FileStateDigest::from_path(&abs)?);
    }

    Ok(data_files)
}

fn capture_templates(
    package_root: &Path,
    templates: &BTreeMap<String, PathBuf>,
    include_proba: bool,
) -> Result<BTreeMap<String, TemplateMountSnapshot>, InputFingerprintError> {
    let mut out = BTreeMap::new();
    for (name, root) in templates {
        let norm_root = normalize_path(root);
        let exists = norm_root.is_dir();
        let files = if exists {
            let exclude_target = norm_root.starts_with(package_root);
            collect_dir_source_digests(&norm_root, &norm_root, include_proba, exclude_target)?
        } else {
            BTreeMap::new()
        };
        let root_path = if norm_root.starts_with(package_root) {
            relative_to_root_or_normalized(package_root, &norm_root)
        } else {
            EXTERNAL_TEMPLATE_ROOT.to_owned()
        };
        out.insert(
            name.clone(),
            TemplateMountSnapshot {
                root_path,
                exists,
                files,
            },
        );
    }
    Ok(out)
}

pub(super) fn capture_search_roots(resolver: &LibraryResolver) -> Vec<LibrarySearchRootSnapshot> {
    let mut roots = Vec::new();
    let locked = resolver.locked_packages();
    if !locked.is_empty() {
        let providers = locked
            .iter()
            .map(|(key, pkg)| {
                (
                    key.clone(),
                    LockedProviderRootSnapshot {
                        name: pkg.name.clone(),
                        version: pkg.version.clone(),
                        interface_root: normalize_display_path(&pkg.interface_root),
                    },
                )
            })
            .collect();
        roots.push(LibrarySearchRootSnapshot::Locked { providers });
    }

    if let Some(home) = resolver.library_home() {
        let policy = LibraryHomePolicy::from_home_kind(resolver.home_kind());
        let exists = home.is_dir();
        let provider_inventory = if exists {
            scan_library_home_inventory(home, policy)
        } else {
            BTreeSet::new()
        };
        roots.push(LibrarySearchRootSnapshot::LibraryHome {
            policy,
            root_path: normalize_display_path(home),
            exists,
            provider_inventory,
        });
    }

    if let Some(home) = resolver.norma_fallback_home() {
        let exists = home.is_dir();
        let provider_inventory = if exists {
            scan_library_home_inventory(home, LibraryHomePolicy::Explicit)
        } else {
            BTreeSet::new()
        };
        roots.push(LibrarySearchRootSnapshot::NormaFallbackHome {
            root_path: normalize_display_path(home),
            exists,
            provider_inventory,
        });
    }

    if let Some(home) = resolver.effective_in_tree_home() {
        let exists = home.is_dir();
        let provider_inventory = if home.join("norma").is_dir() {
            BTreeSet::from(["norma".to_owned()])
        } else {
            BTreeSet::new()
        };
        roots.push(LibrarySearchRootSnapshot::InTreeHome {
            root_path: normalize_display_path(&home),
            exists,
            provider_inventory,
        });
    }

    roots
}

fn normalize_search_roots(
    package_root: &Path,
    roots: Vec<LibrarySearchRootSnapshot>,
) -> Vec<LibrarySearchRootSnapshot> {
    roots
        .into_iter()
        .map(|root| match root {
            LibrarySearchRootSnapshot::Locked { providers } => {
                let normalized = providers
                    .into_iter()
                    .map(|(key, mut pkg)| {
                        pkg.interface_root = normalize_locked_interface_root(
                            package_root,
                            Path::new(&pkg.interface_root),
                        );
                        (key, pkg)
                    })
                    .collect();
                LibrarySearchRootSnapshot::Locked {
                    providers: normalized,
                }
            }
            LibrarySearchRootSnapshot::LibraryHome {
                policy,
                exists,
                provider_inventory,
                ..
            } => LibrarySearchRootSnapshot::LibraryHome {
                policy,
                root_path: canonical_library_home_label(policy).to_owned(),
                exists,
                provider_inventory,
            },
            LibrarySearchRootSnapshot::NormaFallbackHome {
                exists,
                provider_inventory,
                ..
            } => LibrarySearchRootSnapshot::NormaFallbackHome {
                root_path: NORMA_FALLBACK_HOME_LABEL.to_owned(),
                exists,
                provider_inventory,
            },
            LibrarySearchRootSnapshot::InTreeHome {
                exists,
                provider_inventory,
                ..
            } => LibrarySearchRootSnapshot::InTreeHome {
                root_path: IN_TREE_HOME_LABEL.to_owned(),
                exists,
                provider_inventory,
            },
        })
        .collect()
}

const fn canonical_library_home_label(policy: LibraryHomePolicy) -> &'static str {
    match policy {
        LibraryHomePolicy::Explicit => LIBRARY_HOME_EXPLICIT_LABEL,
        LibraryHomePolicy::Managed => LIBRARY_HOME_MANAGED_LABEL,
    }
}

fn hash_locked_root_content(
    manifest: &FileStateDigest,
    lock_file: &FileStateDigest,
    source_files: &BTreeMap<String, Sha256Hex>,
) -> String {
    let mut hasher = handroll::Sha256::new();
    hasher.update(LOCKED_PROVIDER_ROOT_DOMAIN_V1);
    manifest.hash_into(&mut hasher);
    lock_file.hash_into(&mut hasher);
    hash_digest_map(&mut hasher, source_files);
    format!("content:{}", Sha256Hex::from_hasher(hasher))
}

fn normalize_locked_interface_root(package_root: &Path, raw_root: &Path) -> String {
    let root_path = normalize_path(raw_root);
    if root_path.starts_with(package_root) {
        return relative_to_root_or_normalized(package_root, &root_path);
    }
    if !root_path.is_dir() {
        return "absent".to_owned();
    }
    let manifest_root = root_path
        .parent()
        .filter(|parent| parent.join(MANIFEST_FILE).is_file())
        .unwrap_or(root_path.as_path());
    let Ok(manifest) = FileStateDigest::from_path(&manifest_root.join(MANIFEST_FILE)) else {
        return format!("unhashed:{}", normalize_display_path(&root_path));
    };
    let Ok(lock_file) = FileStateDigest::from_path(&manifest_root.join(LOCK_FILE)) else {
        return format!("unhashed:{}", normalize_display_path(&root_path));
    };
    let Ok(files) = collect_dir_source_digests(&root_path, &root_path, false, true) else {
        return format!("unhashed:{}", normalize_display_path(&root_path));
    };
    hash_locked_root_content(&manifest, &lock_file, &files)
}

fn scan_library_home_inventory(home: &Path, policy: LibraryHomePolicy) -> BTreeSet<String> {
    let mut inventory = BTreeSet::new();
    let Ok(entries) = fs::read_dir(home) else {
        return inventory;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if name.starts_with('.') || name == TARGET_DIR_NAME {
            continue;
        }
        if name.starts_with('@') {
            if let Ok(scoped_entries) = fs::read_dir(&path) {
                for pkg in scoped_entries.flatten() {
                    if !pkg.path().is_dir() {
                        continue;
                    }
                    if let Some(pkg_name) = pkg.file_name().to_str() {
                        inventory.insert(format!("{name}/{pkg_name}"));
                    }
                }
            }
            continue;
        }
        inventory.insert(name.clone());
        if policy == LibraryHomePolicy::Explicit
            && let Ok(sub_entries) = fs::read_dir(&path)
        {
            for sub in sub_entries.flatten() {
                if !sub.path().is_dir() {
                    continue;
                }
                let sub_file_name = sub.file_name();
                let Some(sub_name) = sub_file_name.to_str() else {
                    continue;
                };
                if sub_name.starts_with('.') || sub_name == TARGET_DIR_NAME || sub_name == "src" {
                    continue;
                }
                inventory.insert(format!("{name}/{sub_name}"));
            }
        }
    }
    inventory
}

fn collect_observed_imports(
    parsed_files: &[PackageFile],
    explicit: &[ObservedImport],
) -> Vec<ObservedImport> {
    let mut out = Vec::new();
    for file in parsed_files {
        for stmt in &file.program.statements {
            let StmtKind::Import(decl) = &stmt.kind else {
                continue;
            };
            if decl.target.is_some() {
                continue;
            }
            let specifier = file.interner.resolve(decl.path).to_owned();
            let (import_kind, alias) = match &decl.kind {
                ImportKind::Named { name, alias, .. } => {
                    let visible = alias.as_ref().unwrap_or(name);
                    (
                        ImportBindingKind::Named,
                        file.interner.resolve(visible.name).to_owned(),
                    )
                }
                ImportKind::Wildcard { alias } => (
                    ImportBindingKind::Wildcard,
                    file.interner.resolve(alias.name).to_owned(),
                ),
                ImportKind::Selective { .. } => (ImportBindingKind::Selective, String::new()),
            };
            out.push(ObservedImport {
                from_file: file.path.clone(),
                specifier,
                alias,
                import_kind,
            });
        }
    }
    out.extend(explicit.iter().cloned());
    out.sort();
    out.dedup();
    out
}

fn capture_imports_and_libraries(
    ctx: &InputCaptureContext<'_>,
    package_root: &Path,
    source_files: &BTreeMap<String, Sha256Hex>,
    observed: &[ObservedImport],
    search_roots: &[LibrarySearchRootSnapshot],
) -> Result<
    (
        Vec<ResolvedImportRecord>,
        BTreeMap<String, SelectedLibrarySnapshot>,
        BTreeMap<String, NegativeLookupRecord>,
    ),
    InputFingerprintError,
> {
    let mut resolved_imports = Vec::new();
    let mut selected_libraries: BTreeMap<String, SelectedLibrarySnapshot> = BTreeMap::new();
    let mut negative_lookups = BTreeMap::new();
    let mut pending_library_scans: VecDeque<(String, PathBuf, Vec<String>)> = VecDeque::new();
    let mut queued_library_providers: BTreeSet<String> = BTreeSet::new();

    for import in observed {
        let from_norm = normalize_path(&import.from_file);
        let from_rel = relative_to_root_or_normalized(package_root, &from_norm);
        let from_module =
            LogicalModuleId::new(ctx.package.clone(), normalize_rel_or_keep(&from_rel))
                .map_err(InputFingerprintError::Contract)?;

        let resolution = resolve_import(
            ctx.spec,
            ctx.library_resolver,
            &from_norm,
            &import.specifier,
        );

        let (target, target_content_digest) = match resolution {
            ImportResolution::Local(path) => {
                let norm_target = normalize_path(&path);
                let rel = relative_to_root_or_normalized(package_root, &norm_target);
                let digest = if let Some(cached) = source_files.get(&rel) {
                    Some(cached.clone())
                } else if norm_target.is_file() {
                    Some(hash_file_bytes(&norm_target)?)
                } else {
                    None
                };
                record_local_shadow_candidates(
                    ctx.spec,
                    package_root,
                    &from_norm,
                    &from_module,
                    &import.specifier,
                    Some(&norm_target),
                    &mut negative_lookups,
                );
                let target_module =
                    LogicalModuleId::new(ctx.package.clone(), normalize_rel_or_keep(&rel))
                        .map_err(InputFingerprintError::Contract)?;
                (
                    ImportTargetIdentity::Local {
                        module: target_module,
                    },
                    digest,
                )
            }
            ImportResolution::Template { alias, path } => {
                let norm_target = normalize_path(&path);
                let template_root = ctx.spec.templates.get(&alias).map(|p| normalize_path(p));
                let rel = match template_root.as_deref() {
                    Some(root) => relative_to_root_or_normalized(root, &norm_target),
                    None => normalize_display_path(&norm_target),
                };
                let digest = if norm_target.is_file() {
                    Some(hash_file_bytes(&norm_target)?)
                } else {
                    None
                };
                record_local_shadow_candidates(
                    ctx.spec,
                    package_root,
                    &from_norm,
                    &from_module,
                    &import.specifier,
                    Some(&norm_target),
                    &mut negative_lookups,
                );
                (
                    ImportTargetIdentity::Template {
                        alias,
                        relative_path: rel,
                    },
                    digest,
                )
            }
            ImportResolution::Library(module) => {
                let (snapshot, lib_root) = capture_selected_library(
                    package_root,
                    ctx.library_resolver,
                    &module,
                    search_roots,
                    &ctx.norma_identity,
                    &mut negative_lookups,
                )?;
                let interface_abs = normalize_path(&module.interface_path);
                let interface_rel_path = relative_to_root_or_normalized(&lib_root, &interface_abs);
                let digest = if interface_abs.is_file() {
                    Some(hash_file_bytes(&interface_abs)?)
                } else {
                    None
                };
                let pkg = snapshot.package.clone();
                let provider = snapshot.provider.clone();
                enqueue_library_scan(
                    &snapshot,
                    lib_root,
                    &ctx.norma_identity,
                    &mut queued_library_providers,
                    &mut pending_library_scans,
                );
                selected_libraries
                    .entry(provider.clone())
                    .or_insert(snapshot);
                (
                    ImportTargetIdentity::Library {
                        package: pkg,
                        provider,
                        module_path: module.module_path,
                        interface_rel_path,
                    },
                    digest,
                )
            }
            ImportResolution::Unsupported => {
                record_local_shadow_candidates(
                    ctx.spec,
                    package_root,
                    &from_norm,
                    &from_module,
                    &import.specifier,
                    None,
                    &mut negative_lookups,
                );
                (
                    ImportTargetIdentity::Unresolved {
                        reason: "unsupported".to_owned(),
                    },
                    None,
                )
            }
            ImportResolution::Error(diag) => {
                let reason = diag.issue().unwrap_or("error").to_owned();
                if let Some((raw_provider, _)) = import.specifier.split_once(':') {
                    let canonical = resolve_canonical_provider(ctx.library_resolver, raw_provider);
                    record_all_library_absent_slots(
                        &canonical,
                        search_roots,
                        &mut negative_lookups,
                    );
                }
                (ImportTargetIdentity::Unresolved { reason }, None)
            }
        };

        resolved_imports.push(ResolvedImportRecord {
            from_module,
            specifier: import.specifier.clone(),
            alias: import.alias.clone(),
            import_kind: import.import_kind,
            target,
            target_content_digest,
        });
    }

    // Transitively snapshot external libraries referenced by already-selected libraries so
    // editing a nested dependency invalidates the fingerprint on both cold capture and warm
    // revalidation without relying on the frontend parser.
    while let Some((provider, root_path, lib_sources)) = pending_library_scans.pop_front() {
        for rel_path in lib_sources {
            let file_abs = normalize_path(&root_path.join(&rel_path));
            #[cfg(test)]
            crate::read_observer::record(crate::read_observer::Kind::Fingerprint, &file_abs);
            let bytes = fs::read(&file_abs).map_err(|error| InputFingerprintError::Io {
                path: normalize_display_path(&file_abs),
                detail: error.to_string(),
            })?;
            let from_module = ResolvedLibraryModule::new(provider.clone(), Vec::new(), file_abs);
            for specifier in scan_library_specifiers_in_bytes(&bytes) {
                let Ok(Some(resolved)) = ctx
                    .library_resolver
                    .resolve_from_library(&from_module, &specifier)
                else {
                    continue;
                };
                if selected_libraries.contains_key(&resolved.package) {
                    continue;
                }
                let (snapshot, lib_root) = capture_selected_library(
                    package_root,
                    ctx.library_resolver,
                    &resolved,
                    search_roots,
                    &ctx.norma_identity,
                    &mut negative_lookups,
                )?;
                enqueue_library_scan(
                    &snapshot,
                    lib_root,
                    &ctx.norma_identity,
                    &mut queued_library_providers,
                    &mut pending_library_scans,
                );
                selected_libraries
                    .entry(snapshot.provider.clone())
                    .or_insert(snapshot);
            }
        }
    }

    resolved_imports.sort();
    resolved_imports.dedup();
    Ok((resolved_imports, selected_libraries, negative_lookups))
}

fn is_embedded_norma_snapshot(
    snapshot: &SelectedLibrarySnapshot,
    norma_identity: &NormaIdentity,
) -> bool {
    snapshot.provider == "norma"
        && norma_identity.source_id.starts_with("embedded:")
        && snapshot.source_files.len() == 1
        && snapshot.source_files.contains_key("embedded-norma")
}

fn enqueue_library_scan(
    snapshot: &SelectedLibrarySnapshot,
    host_root: PathBuf,
    norma_identity: &NormaIdentity,
    queued: &mut BTreeSet<String>,
    pending: &mut VecDeque<(String, PathBuf, Vec<String>)>,
) {
    if is_embedded_norma_snapshot(snapshot, norma_identity) {
        return;
    }
    if queued.insert(snapshot.provider.clone()) {
        pending.push_back((
            snapshot.provider.clone(),
            host_root,
            snapshot.source_files.keys().cloned().collect(),
        ));
    }
}

/// Locale-independent scan for double-quoted library import specifiers (`"provider:module"`).
///
/// WHY: Warm exact-hit revalidation and pre-prepare snapshotting run without parsing every
/// external library with its locale pack. Candidate strings are validated against library
/// specifier grammar and confirmed via [`LibraryResolver::resolve_from_library`].
#[must_use]
pub fn scan_library_specifiers_in_bytes(bytes: &[u8]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut idx = 0;
    let mut at_line_start = true;
    while idx < bytes.len() {
        let b = bytes[idx];
        if b == b'\n' {
            at_line_start = true;
            idx += 1;
            continue;
        }
        if at_line_start && (b == b' ' || b == b'\t' || b == b'\r') {
            idx += 1;
            continue;
        }
        if at_line_start && b == b'#' {
            while idx < bytes.len() && bytes[idx] != b'\n' {
                idx += 1;
            }
            continue;
        }
        at_line_start = false;
        if b == b'"' {
            idx += 1;
            let start = idx;
            let mut has_escape = false;
            let mut valid_ascii = true;
            while idx < bytes.len() && bytes[idx] != b'"' {
                let ch = bytes[idx];
                if ch == b'\\' {
                    has_escape = true;
                    idx += 2;
                    continue;
                }
                if ch == b'\n' || ch == b'\r' || !ch.is_ascii() {
                    valid_ascii = false;
                }
                idx += 1;
            }
            if !has_escape
                && valid_ascii
                && idx < bytes.len()
                && let Ok(candidate) = std::str::from_utf8(&bytes[start..idx])
                && looks_like_library_specifier(candidate)
            {
                out.insert(candidate.to_owned());
            }
            if idx < bytes.len() {
                idx += 1;
            }
            continue;
        }
        idx += 1;
    }
    out
}

fn looks_like_library_specifier(candidate: &str) -> bool {
    let Some((provider, module_path)) = candidate.split_once(':') else {
        return false;
    };
    if provider.is_empty() || module_path.is_empty() || module_path.contains(':') {
        return false;
    }
    let provider_valid = if provider.starts_with('@') {
        parse_scoped_provider(provider).is_some()
    } else {
        provider
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    };
    if !provider_valid {
        return false;
    }
    module_path.split('/').all(|segment| {
        !segment.is_empty()
            && segment != "."
            && segment != ".."
            && segment
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    })
}

fn record_local_shadow_candidates(
    spec: &PackageSpec,
    package_root: &Path,
    from_file: &Path,
    from_module: &LogicalModuleId,
    specifier: &str,
    chosen: Option<&Path>,
    negative_lookups: &mut BTreeMap<String, NegativeLookupRecord>,
) {
    let (base, external_template) = if let Some(after) = specifier.strip_prefix('§') {
        let (name, rest) = match after.find('/') {
            Some(idx) => (&after[..idx], &after[idx + 1..]),
            None => (after, ""),
        };
        let Some(template_base) = spec.templates.get(name) else {
            return;
        };
        let norm_tpl = normalize_path(template_base);
        let ext = if norm_tpl.starts_with(package_root) {
            None
        } else {
            Some((name, norm_tpl.clone()))
        };
        let joined = if rest.is_empty() {
            norm_tpl
        } else {
            norm_tpl.join(rest)
        };
        (joined, ext)
    } else if specifier.starts_with('.') {
        let parent = if from_file == normalize_path(&spec.entry) {
            spec.entry_import_dir
                .as_deref()
                .or_else(|| from_file.parent())
        } else {
            from_file.parent()
        };
        let Some(parent) = parent else {
            return;
        };
        (parent.join(specifier), None)
    } else if specifier.contains(':') || specifier.starts_with('@') || specifier.contains("://") {
        return;
    } else {
        (spec.source_root.join(specifier), None)
    };

    if base.extension().is_some() {
        return;
    }
    let candidates = [
        normalize_path(&base.with_extension("fab")),
        normalize_path(&base.join("main.fab")),
        normalize_path(&base.join("mod.fab")),
    ];
    for candidate in candidates {
        if chosen == Some(candidate.as_path()) {
            break;
        }
        let candidate_path = if let Some((alias, tpl_root)) = &external_template {
            format!(
                "§{alias}/{}",
                relative_to_root_or_normalized(tpl_root, &candidate)
            )
        } else {
            relative_to_root_or_normalized(package_root, &candidate)
        };
        let key = format!(
            "candidate:{}:{specifier}:{candidate_path}",
            from_module.source_path
        );
        negative_lookups.insert(
            key,
            NegativeLookupRecord::CandidateFile {
                importer: from_module.clone(),
                specifier: specifier.to_owned(),
                candidate_path,
                present: candidate.exists(),
            },
        );
    }
}

pub(super) fn resolve_canonical_provider(resolver: &LibraryResolver, raw_provider: &str) -> String {
    let canonical_raw = if raw_provider == "faber" {
        "norma"
    } else {
        raw_provider
    };
    if canonical_raw != "norma" && !canonical_raw.starts_with('@') {
        resolver
            .dependency_aliases()
            .get(canonical_raw)
            .cloned()
            .unwrap_or_else(|| canonical_raw.to_owned())
    } else {
        canonical_raw.to_owned()
    }
}

fn capture_selected_library(
    package_root: &Path,
    resolver: &LibraryResolver,
    module: &ResolvedLibraryModule,
    search_roots: &[LibrarySearchRootSnapshot],
    norma_identity: &NormaIdentity,
    negative_lookups: &mut BTreeMap<String, NegativeLookupRecord>,
) -> Result<(SelectedLibrarySnapshot, PathBuf), InputFingerprintError> {
    let provider = module.package.clone();
    let locked = resolver.locked_packages();
    if let Some((lock_key, pkg)) = locked
        .get_key_value(&provider)
        .or_else(|| locked.get_key_value(&module.import_provider))
    {
        let root_path = normalize_path(&pkg.interface_root);
        let manifest_root = root_path
            .parent()
            .filter(|parent| parent.join(MANIFEST_FILE).is_file())
            .unwrap_or(root_path.as_path());
        let manifest = FileStateDigest::from_path(&manifest_root.join(MANIFEST_FILE))?;
        let lock_file = FileStateDigest::from_path(&manifest_root.join(LOCK_FILE))?;
        let source_files = if root_path.is_dir() {
            collect_dir_source_digests(&root_path, &root_path, false, true)?
        } else {
            BTreeMap::new()
        };
        let normalized_root_path = if root_path.starts_with(package_root) {
            relative_to_root_or_normalized(package_root, &root_path)
        } else if root_path.is_dir() {
            hash_locked_root_content(&manifest, &lock_file, &source_files)
        } else {
            "absent".to_owned()
        };
        let package = PackageInstanceId::new(
            pkg.name.clone(),
            pkg.version.clone(),
            format!("locked:{lock_key}"),
        )
        .map_err(InputFingerprintError::Contract)?;
        return Ok((
            SelectedLibrarySnapshot {
                package,
                provider,
                resolution_rank: 0,
                resolution_source: format!("locked:{lock_key}"),
                root_path: normalized_root_path,
                manifest,
                lock_file,
                source_files,
            },
            root_path,
        ));
    }

    let (resolution_rank, resolution_source, search_home, provider_repo) =
        locate_library_resolution_with_home(&provider, search_roots, negative_lookups);
    let root_path = provider_repo.unwrap_or_else(|| {
        normalize_path(&module.interface_path)
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    });
    let manifest_path = root_path.join(MANIFEST_FILE);
    let manifest = FileStateDigest::from_path(&manifest_path)?;
    let lock_file = FileStateDigest::from_path(&root_path.join(LOCK_FILE))?;

    let (pkg_name, pkg_version, src_dir) = if manifest_path.is_file()
        && let Ok(parsed) = crate::manifest::read_manifest(&manifest_path)
    {
        (
            parsed.package.name,
            parsed.package.version,
            root_path.join(&parsed.paths.source),
        )
    } else if root_path.join("src").is_dir() {
        (provider.clone(), "0.0.0".to_owned(), root_path.join("src"))
    } else {
        (provider.clone(), "0.0.0".to_owned(), root_path.clone())
    };

    let is_embedded_norma = provider == "norma"
        && norma_identity.source_id.starts_with("embedded:")
        && resolver
            .norma_fallback_home()
            .is_some_and(|fallback| root_path.starts_with(normalize_path(fallback)));
    let source_files = if is_embedded_norma {
        // The embedded Norma tree carries precompiled module payloads whose aggregate size
        // exceeds MAX_PACKAGE_SOURCE_BYTES; bind it to the content-addressed embedded identity
        // (while the resolved interface file itself is still hashed per import edge).
        BTreeMap::from([("embedded-norma".to_owned(), norma_identity.digest.clone())])
    } else if src_dir.is_dir() {
        collect_dir_source_digests(&root_path, &src_dir, false, true)?
    } else {
        BTreeMap::new()
    };

    let normalized_root_path = match search_home {
        Some(home) => relative_to_root_or_normalized(&home, &root_path),
        None => normalize_display_path(&root_path),
    };
    let package = PackageInstanceId::new(pkg_name, pkg_version, resolution_source.clone())
        .map_err(InputFingerprintError::Contract)?;
    Ok((
        SelectedLibrarySnapshot {
            package,
            provider,
            resolution_rank,
            resolution_source,
            root_path: normalized_root_path,
            manifest,
            lock_file,
            source_files,
        },
        root_path,
    ))
}

pub(super) fn locate_library_resolution_source(
    provider: &str,
    search_roots: &[LibrarySearchRootSnapshot],
    negative_lookups: &mut BTreeMap<String, NegativeLookupRecord>,
) -> (usize, String, Option<PathBuf>) {
    let (rank, label, _home, candidate) =
        locate_library_resolution_with_home(provider, search_roots, negative_lookups);
    (rank, label, candidate)
}

fn locate_library_resolution_with_home(
    provider: &str,
    search_roots: &[LibrarySearchRootSnapshot],
    negative_lookups: &mut BTreeMap<String, NegativeLookupRecord>,
) -> (usize, String, Option<PathBuf>, Option<PathBuf>) {
    for (rank, root) in search_roots.iter().enumerate() {
        let (home_path, policy) = match root {
            LibrarySearchRootSnapshot::Locked { .. } => continue,
            LibrarySearchRootSnapshot::LibraryHome {
                policy, root_path, ..
            } => (Path::new(root_path), *policy),
            LibrarySearchRootSnapshot::NormaFallbackHome { root_path, .. }
            | LibrarySearchRootSnapshot::InTreeHome { root_path, .. } => {
                if provider != "norma" {
                    continue;
                }
                (Path::new(root_path), LibraryHomePolicy::Explicit)
            }
        };

        let search_root = root.label();
        let candidates = provider_candidate_paths(home_path, provider, policy);
        for candidate in candidates {
            if candidate.is_dir() && candidate_matches_provider(&candidate, provider, policy) {
                return (
                    rank,
                    search_root,
                    Some(normalize_path(home_path)),
                    Some(normalize_path(&candidate)),
                );
            }
            let candidate_rel = relative_to_root_or_normalized(home_path, &candidate);
            let key = format!("provider:{provider}:rank{rank}:{search_root}:{candidate_rel}");
            negative_lookups.insert(
                key,
                NegativeLookupRecord::ProviderSlot {
                    provider: provider.to_owned(),
                    search_root: search_root.clone(),
                    candidate_path: candidate_rel,
                    present: false,
                },
            );
        }
    }
    (search_roots.len(), "unknown".to_owned(), None, None)
}

pub(super) fn record_all_library_absent_slots(
    provider: &str,
    search_roots: &[LibrarySearchRootSnapshot],
    negative_lookups: &mut BTreeMap<String, NegativeLookupRecord>,
) {
    for (rank, root) in search_roots.iter().enumerate() {
        let (home_path, policy) = match root {
            LibrarySearchRootSnapshot::Locked { .. } => continue,
            LibrarySearchRootSnapshot::LibraryHome {
                policy, root_path, ..
            } => (Path::new(root_path), *policy),
            LibrarySearchRootSnapshot::NormaFallbackHome { root_path, .. }
            | LibrarySearchRootSnapshot::InTreeHome { root_path, .. } => {
                if provider != "norma" {
                    continue;
                }
                (Path::new(root_path), LibraryHomePolicy::Explicit)
            }
        };
        let search_root = root.label();
        for candidate in provider_candidate_paths(home_path, provider, policy) {
            let present =
                candidate.is_dir() && candidate_matches_provider(&candidate, provider, policy);
            if present {
                continue;
            }
            let candidate_rel = relative_to_root_or_normalized(home_path, &candidate);
            let key = format!("provider:{provider}:rank{rank}:{search_root}:{candidate_rel}");
            negative_lookups.insert(
                key,
                NegativeLookupRecord::ProviderSlot {
                    provider: provider.to_owned(),
                    search_root: search_root.clone(),
                    candidate_path: candidate_rel,
                    present: false,
                },
            );
        }
    }
}

fn provider_candidate_paths(
    home: &Path,
    provider: &str,
    policy: LibraryHomePolicy,
) -> Vec<PathBuf> {
    if let Some((owner, pkg)) = parse_scoped_provider(provider) {
        if policy == LibraryHomePolicy::Managed {
            vec![home.join(format!("@{owner}")).join(pkg)]
        } else {
            vec![
                home.join(format!("@{owner}")).join(pkg),
                home.join(owner).join(pkg),
                home.join(pkg),
            ]
        }
    } else {
        vec![home.join(provider)]
    }
}

fn candidate_matches_provider(candidate: &Path, provider: &str, policy: LibraryHomePolicy) -> bool {
    if let Some((owner, pkg)) = parse_scoped_provider(provider)
        && policy == LibraryHomePolicy::Explicit
        && candidate.file_name().and_then(|n| n.to_str()) == Some(pkg)
        && candidate
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            != Some(owner)
        && candidate
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            != Some(format!("@{owner}").as_str())
    {
        let manifest_path = candidate.join(MANIFEST_FILE);
        let Ok(manifest) = crate::manifest::read_manifest(&manifest_path) else {
            return false;
        };
        return manifest.package.name == pkg
            || manifest
                .library
                .as_ref()
                .is_some_and(|lib| lib.provider == pkg || lib.provider == provider);
    }
    true
}

fn diff_discovery_flags(
    expected: &PackageInputFingerprint,
    current: &PackageInputFingerprint,
    reasons: &mut Vec<InputMismatchReason>,
) {
    if expected.include_proba != current.include_proba {
        reasons.push(InputMismatchReason::DiscoveryModeChanged {
            field: "include_proba".to_owned(),
            expected: expected.include_proba.to_string(),
            found: current.include_proba.to_string(),
        });
    }
    if expected.manifest_backed != current.manifest_backed {
        reasons.push(InputMismatchReason::DiscoveryModeChanged {
            field: "manifest_backed".to_owned(),
            expected: expected.manifest_backed.to_string(),
            found: current.manifest_backed.to_string(),
        });
    }
    if expected.explicit_file_input != current.explicit_file_input {
        reasons.push(InputMismatchReason::DiscoveryModeChanged {
            field: "explicit_file_input".to_owned(),
            expected: expected.explicit_file_input.to_string(),
            found: current.explicit_file_input.to_string(),
        });
    }
    if expected.source_root != current.source_root {
        reasons.push(InputMismatchReason::DiscoveryModeChanged {
            field: "source_root".to_owned(),
            expected: expected.source_root.clone(),
            found: current.source_root.clone(),
        });
    }
    if expected.entry_path != current.entry_path {
        reasons.push(InputMismatchReason::DiscoveryModeChanged {
            field: "entry_path".to_owned(),
            expected: expected
                .entry_path
                .clone()
                .unwrap_or_else(|| "<none>".to_owned()),
            found: current
                .entry_path
                .clone()
                .unwrap_or_else(|| "<none>".to_owned()),
        });
    }
}

fn diff_source_files(
    expected: &BTreeMap<String, Sha256Hex>,
    current: &BTreeMap<String, Sha256Hex>,
    reasons: &mut Vec<InputMismatchReason>,
) {
    for (path, old_digest) in expected {
        match current.get(path) {
            None => reasons.push(InputMismatchReason::RemovedSourceFile { path: path.clone() }),
            Some(new_digest) if new_digest != old_digest => {
                reasons.push(InputMismatchReason::ModifiedSourceContent {
                    path: path.clone(),
                    expected: old_digest.clone(),
                    found: new_digest.clone(),
                });
            }
            Some(_) => {}
        }
    }
    for path in current.keys() {
        if !expected.contains_key(path) {
            reasons.push(InputMismatchReason::AddedSourceFile { path: path.clone() });
        }
    }
}

fn diff_package_data_files(
    expected: &BTreeMap<String, FileStateDigest>,
    current: &BTreeMap<String, FileStateDigest>,
    reasons: &mut Vec<InputMismatchReason>,
) {
    let keys: BTreeSet<&String> = expected.keys().chain(current.keys()).collect();
    for path in keys {
        let old = expected.get(path).unwrap_or(&FileStateDigest::Absent);
        let new = current.get(path).unwrap_or(&FileStateDigest::Absent);
        if old != new {
            reasons.push(InputMismatchReason::PackageDataFileChanged {
                path: path.clone(),
                expected: old.clone(),
                found: new.clone(),
            });
        }
    }
}

fn diff_templates(
    expected: &BTreeMap<String, TemplateMountSnapshot>,
    current: &BTreeMap<String, TemplateMountSnapshot>,
    reasons: &mut Vec<InputMismatchReason>,
) {
    let keys: BTreeSet<&String> = expected.keys().chain(current.keys()).collect();
    for name in keys {
        match (expected.get(name), current.get(name)) {
            (Some(_), None) => reasons.push(InputMismatchReason::TemplateChanged {
                name: name.clone(),
                detail: "template mount removed".to_owned(),
            }),
            (None, Some(_)) => reasons.push(InputMismatchReason::TemplateChanged {
                name: name.clone(),
                detail: "template mount added".to_owned(),
            }),
            (Some(old), Some(new)) if old != new => {
                reasons.push(InputMismatchReason::TemplateChanged {
                    name: name.clone(),
                    detail: format!(
                        "template root or contents changed (`{}` -> `{}`)",
                        old.root_path, new.root_path
                    ),
                });
            }
            _ => {}
        }
    }
}

fn diff_negative_lookups(
    expected: &BTreeMap<String, NegativeLookupRecord>,
    current: &BTreeMap<String, NegativeLookupRecord>,
    current_libs: &BTreeMap<String, SelectedLibrarySnapshot>,
    reasons: &mut Vec<InputMismatchReason>,
) {
    for (key, old_slot) in expected {
        if current.contains_key(key) {
            continue;
        }
        match old_slot {
            NegativeLookupRecord::CandidateFile {
                importer,
                specifier,
                candidate_path,
                present: false,
            } => {
                reasons.push(InputMismatchReason::ShadowingFileAdded {
                    importer: importer.clone(),
                    specifier: specifier.clone(),
                    shadowed_path: candidate_path.clone(),
                });
            }
            NegativeLookupRecord::ProviderSlot {
                provider,
                search_root,
                ..
            } => {
                if let Some(lib) = current_libs.get(provider)
                    && &lib.resolution_source == search_root
                {
                    reasons.push(InputMismatchReason::ShadowingProviderAdded {
                        provider: provider.clone(),
                        previous_source: "lower-precedence root".to_owned(),
                        shadowing_source: search_root.clone(),
                    });
                }
            }
            NegativeLookupRecord::CandidateFile { .. } => {}
        }
    }
}

fn diff_search_precedence(
    expected: &PackageInputFingerprint,
    current: &PackageInputFingerprint,
    reasons: &mut Vec<InputMismatchReason>,
) {
    if expected.search_roots != current.search_roots {
        reasons.push(InputMismatchReason::SearchPrecedenceChanged {
            detail: "library search roots or provider directory inventory changed".to_owned(),
        });
    }
    if expected.declared_dependencies != current.declared_dependencies {
        reasons.push(InputMismatchReason::SearchPrecedenceChanged {
            detail: "declared dependencies changed".to_owned(),
        });
    }
    if expected.dependency_aliases != current.dependency_aliases {
        reasons.push(InputMismatchReason::SearchPrecedenceChanged {
            detail: "dependency aliases changed".to_owned(),
        });
    }
}

fn diff_libraries(
    expected: &BTreeMap<String, SelectedLibrarySnapshot>,
    current: &BTreeMap<String, SelectedLibrarySnapshot>,
    reasons: &mut Vec<InputMismatchReason>,
) {
    let keys: BTreeSet<&String> = expected.keys().chain(current.keys()).collect();
    for provider in keys {
        match (expected.get(provider), current.get(provider)) {
            (Some(old), None) => reasons.push(InputMismatchReason::LibraryChanged {
                provider: provider.clone(),
                detail: format!(
                    "library no longer selected (was `{}`)",
                    old.resolution_source
                ),
            }),
            (None, Some(new)) => reasons.push(InputMismatchReason::LibraryChanged {
                provider: provider.clone(),
                detail: format!("library newly selected from `{}`", new.resolution_source),
            }),
            (Some(old), Some(new)) => {
                if new.resolution_rank < old.resolution_rank
                    || (new.resolution_source != old.resolution_source
                        && new.root_path != old.root_path)
                {
                    reasons.push(InputMismatchReason::ShadowingProviderAdded {
                        provider: provider.clone(),
                        previous_source: old.resolution_source.clone(),
                        shadowing_source: new.resolution_source.clone(),
                    });
                } else if old != new {
                    reasons.push(InputMismatchReason::LibraryChanged {
                        provider: provider.clone(),
                        detail: "library manifest, lock, or source content changed".to_owned(),
                    });
                }
            }
            (None, None) => {}
        }
    }
}

fn diff_imports(
    expected: &[ResolvedImportRecord],
    current: &[ResolvedImportRecord],
    reasons: &mut Vec<InputMismatchReason>,
) {
    let mut old_by_group: BTreeMap<
        (&LogicalModuleId, &str, ImportBindingKind),
        Vec<&ResolvedImportRecord>,
    > = BTreeMap::new();
    for edge in expected {
        old_by_group.entry(edge.group_key()).or_default().push(edge);
    }
    let mut new_by_group: BTreeMap<
        (&LogicalModuleId, &str, ImportBindingKind),
        Vec<&ResolvedImportRecord>,
    > = BTreeMap::new();
    for edge in current {
        new_by_group.entry(edge.group_key()).or_default().push(edge);
    }

    let keys: BTreeSet<(&LogicalModuleId, &str, ImportBindingKind)> = old_by_group
        .keys()
        .chain(new_by_group.keys())
        .copied()
        .collect();

    for key in keys {
        let (from_module, specifier, _) = key;
        match (old_by_group.get(&key), new_by_group.get(&key)) {
            (Some(_), None) => reasons.push(InputMismatchReason::ImportResolutionChanged {
                from_module: from_module.clone(),
                specifier: specifier.to_owned(),
                detail: "import removed".to_owned(),
            }),
            (None, Some(_)) => reasons.push(InputMismatchReason::ImportResolutionChanged {
                from_module: from_module.clone(),
                specifier: specifier.to_owned(),
                detail: "import added".to_owned(),
            }),
            (Some(old_edges), Some(new_edges)) => {
                if old_edges.len() == 1 && new_edges.len() == 1 {
                    let old = old_edges[0];
                    let new = new_edges[0];
                    if old.target != new.target {
                        reasons.push(InputMismatchReason::ImportResolutionChanged {
                            from_module: from_module.clone(),
                            specifier: specifier.to_owned(),
                            detail: "import target changed".to_owned(),
                        });
                    }
                    if old.alias != new.alias {
                        reasons.push(InputMismatchReason::ImportAliasChanged {
                            from_module: from_module.clone(),
                            specifier: specifier.to_owned(),
                            expected_alias: old.alias.clone(),
                            found_alias: new.alias.clone(),
                        });
                    }
                } else {
                    let old_targets: BTreeSet<&ImportTargetIdentity> =
                        old_edges.iter().map(|e| &e.target).collect();
                    let new_targets: BTreeSet<&ImportTargetIdentity> =
                        new_edges.iter().map(|e| &e.target).collect();
                    if old_targets != new_targets {
                        reasons.push(InputMismatchReason::ImportResolutionChanged {
                            from_module: from_module.clone(),
                            specifier: specifier.to_owned(),
                            detail: "import target set changed".to_owned(),
                        });
                    }
                    let old_aliases: BTreeSet<&str> =
                        old_edges.iter().map(|e| e.alias.as_str()).collect();
                    let new_aliases: BTreeSet<&str> =
                        new_edges.iter().map(|e| e.alias.as_str()).collect();
                    if old_aliases != new_aliases {
                        reasons.push(InputMismatchReason::ImportAliasChanged {
                            from_module: from_module.clone(),
                            specifier: specifier.to_owned(),
                            expected_alias: old_aliases.into_iter().collect::<Vec<_>>().join(","),
                            found_alias: new_aliases.into_iter().collect::<Vec<_>>().join(","),
                        });
                    }
                }
            }
            (None, None) => {}
        }
    }
}

fn hash_file_bytes(path: &Path) -> Result<Sha256Hex, InputFingerprintError> {
    #[cfg(test)]
    crate::read_observer::record(crate::read_observer::Kind::Fingerprint, path);
    let bytes = fs::read(path).map_err(|error| InputFingerprintError::Io {
        path: normalize_display_path(path),
        detail: error.to_string(),
    })?;
    Ok(Sha256Hex::of_bytes(&bytes))
}

fn normalized_rel_within_root(root: &Path, path: &Path) -> Result<String, InputFingerprintError> {
    let norm_root = normalize_path(root);
    let norm_path = normalize_path(path);
    let rel =
        norm_path
            .strip_prefix(&norm_root)
            .map_err(|_| InputFingerprintError::DiscoveryEscape {
                path: normalize_display_path(&norm_path),
                root: normalize_display_path(&norm_root),
            })?;
    let raw = rel.to_string_lossy().replace('\\', "/");
    normalize_source_path(&raw).map_err(InputFingerprintError::Contract)
}

pub(super) fn relative_to_root_or_normalized(root: &Path, path: &Path) -> String {
    let norm_root = normalize_path(root);
    let norm_path = normalize_path(path);
    if norm_path == norm_root {
        return ".".to_owned();
    }
    if let Ok(rel) = norm_path.strip_prefix(&norm_root) {
        let raw = rel.to_string_lossy().replace('\\', "/");
        if let Ok(normalized) = normalize_source_path(&raw) {
            return normalized;
        }
    }
    normalize_display_path(&norm_path)
}

pub(super) fn normalize_rel_or_keep(raw: &str) -> String {
    normalize_source_path(raw).unwrap_or_else(|_| raw.to_owned())
}

pub(super) fn normalize_display_path(path: &Path) -> String {
    normalize_path(path).to_string_lossy().replace('\\', "/")
}

fn is_under_target_dir(rel_path: &str) -> bool {
    rel_path == TARGET_DIR_NAME || rel_path.starts_with("target/")
}

pub(super) fn hash_optional_str(hasher: &mut handroll::Sha256, value: Option<&str>) {
    match value {
        Some(text) => {
            hasher.update(&[1]);
            hash_len_prefixed_str(hasher, text);
        }
        None => hasher.update(&[0]),
    }
}

pub(super) fn hash_str_map(hasher: &mut handroll::Sha256, map: &BTreeMap<String, String>) {
    hasher.update(&(map.len() as u64).to_be_bytes());
    for (key, value) in map {
        hash_len_prefixed_str(hasher, key);
        hash_len_prefixed_str(hasher, value);
    }
}

fn hash_digest_map(hasher: &mut handroll::Sha256, map: &BTreeMap<String, Sha256Hex>) {
    hasher.update(&(map.len() as u64).to_be_bytes());
    for (key, digest) in map {
        hash_len_prefixed_str(hasher, key);
        hash_len_prefixed_str(hasher, digest.as_str());
    }
}

pub(super) fn hash_str_set(hasher: &mut handroll::Sha256, set: &BTreeSet<String>) {
    hasher.update(&(set.len() as u64).to_be_bytes());
    for item in set {
        hash_len_prefixed_str(hasher, item);
    }
}

#[cfg(test)]
#[path = "input_fingerprint_test.rs"]
mod input_fingerprint_test;
