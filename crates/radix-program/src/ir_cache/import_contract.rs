//! Versioned resolved import contract snapshots for the local v1 IR cache store.
//!
//! Captures everything an importing [`LogicalModuleId`] receives from package and library
//! resolution beyond its direct [`radix_module::file_interface::FileInterface`] maps:
//!
//! - Exact resolved target identities (`PackageInstanceId` + normalized resolved [`LogicalModuleId`]
//!   or template/library coordinates), never bare raw import strings.
//! - Direct namespace bindings, re-export visibility, aliases, selective member imports, default
//!   `regio` import names, exported visibility surfaces, and full declaration inventories
//!   (including private local names).
//! - Installed `file_interfaces` slot ownership, including inert non-binding keys used when a
//!   local module and a transitive library closure entry collide on the same binding spelling.
//! - Implicit edges: deprecated-I/O `norma:console` (plus its dependency slots) and `::test`
//!   section self-imports.
//! - Template mounts and higher-precedence library negative-lookup probe slots for shadowing
//!   detection.
//! - Fail-closed [`ImportContractEligibility::Unsupported`] classification whenever resolution
//!   touches an unsupported seam, missing target, or ambiguous/conflicting binding.
//!
//! All maps and sets use `BTreeMap`/`BTreeSet` for deterministic canonical JSON serialization and
//! domain-separated SHA-256 digests (`faber.ir-cache.import-contract.v1\0`). These summaries stay
//! internal to the IR cache and never alter public `.fab` section markers.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};

use radix_module::driver::ModuleImportContract;
use radix_module::lexer::Interner;
use radix_module::semantic::deprecated_io;
use radix_module::semantic::passes::visibility_annotation::VisibilityTier;
use radix_module::syntax::{ImportDecl, ImportKind, StmtKind, Visibility};
use serde::{Deserialize, Serialize};

use super::input_fingerprint::{
    LibrarySearchRootSnapshot, NegativeLookupRecord, capture_search_roots, hash_optional_str,
    hash_str_map, hash_str_set, locate_library_resolution_source, normalize_display_path,
    normalize_rel_or_keep, record_all_library_absent_slots, relative_to_root_or_normalized,
    resolve_canonical_provider,
};
use super::{
    LogicalModuleId, PackageInstanceId, Sha256Hex, StoreContractError, hash_len_prefixed_str,
    normalize_source_path, validate_non_empty_field, validate_normalized_source_path,
};
use crate::discovery::PackageSpec;
use crate::import_graph::{ImportResolution, library_import_binding, resolve_import};
use crate::library::{
    LibraryInterfaceCache, LibraryResolver, ResolvedLibraryModule, expand_library_imports,
    library_interface_declaration_surface, library_interface_export_surface,
};
use crate::paths::normalize_path;
use crate::{LibraryImportBinding, MANIFEST_FILE, PackageFile};

/// Schema version of the persisted [`ResolvedImportContract`] snapshot format.
pub const IMPORT_CONTRACT_SCHEMA_VERSION: u32 = 1;

const IMPORT_CONTRACT_DOMAIN_V1: &[u8] = b"faber.ir-cache.import-contract.v1\0";

/// Typed error returned when capturing, decoding, or validating a [`ResolvedImportContract`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportContractError {
    /// Serialized contract omitted the required `schema_version` field.
    MissingSchemaVersion,
    /// Serialized contract carried a malformed `schema_version` value.
    InvalidSchemaVersion {
        /// Human-readable description of the malformed version.
        detail: String,
    },
    /// Serialized contract carried an unsupported schema version.
    UnsupportedSchemaVersion {
        /// Schema version found in the input.
        found: u32,
        /// Schema version expected by this reader ([`IMPORT_CONTRACT_SCHEMA_VERSION`]).
        expected: u32,
    },
    /// Stored canonical digest did not match the digest recomputed over contract fields.
    DigestMismatch {
        /// Digest recorded in the contract.
        expected: Sha256Hex,
        /// Digest recomputed from the contract payload.
        found: Sha256Hex,
    },
    /// Underlying store identity, path, or JSON encoding validation failed.
    Contract(StoreContractError),
    /// A contract-level structural invariant failed.
    InvalidRecord {
        /// Human-readable reason the contract record was rejected.
        detail: String,
    },
    /// Two direct imports claimed the same binding key with conflicting target identities.
    AmbiguousEdge {
        /// Conflicting local binding key.
        binding: String,
        /// Canonical label of the first target identity.
        first_target: String,
        /// Canonical label of the second target identity.
        second_target: String,
    },
    /// A referenced import target could not be found.
    MissingTarget {
        /// Local binding or contract key.
        binding: String,
        /// Authored or synthesized import specifier.
        specifier: String,
        /// Human-readable reason the target was missing.
        detail: String,
    },
    /// Strict capture encountered an unsupported resolution seam.
    UnsupportedSeam {
        /// Typed reason capture failed closed.
        reason: UnsupportedSeamReason,
    },
}

impl fmt::Display for ImportContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSchemaVersion => {
                f.write_str("import contract snapshot is missing required `schema_version`")
            }
            Self::InvalidSchemaVersion { detail } => {
                write!(f, "invalid import contract `schema_version`: {detail}")
            }
            Self::UnsupportedSchemaVersion { found, expected } => write!(
                f,
                "unsupported import contract schema version {found} (expected {expected})"
            ),
            Self::DigestMismatch { expected, found } => write!(
                f,
                "import contract digest mismatch: expected `{expected}`, found `{found}`"
            ),
            Self::Contract(err) => write!(f, "{err}"),
            Self::InvalidRecord { detail } => write!(f, "invalid import contract record: {detail}"),
            Self::AmbiguousEdge {
                binding,
                first_target,
                second_target,
            } => write!(
                f,
                "ambiguous import binding `{binding}` resolves to conflicting targets `{first_target}` and `{second_target}`"
            ),
            Self::MissingTarget {
                binding,
                specifier,
                detail,
            } => write!(
                f,
                "missing import target for binding `{binding}` (`{specifier}`): {detail}"
            ),
            Self::UnsupportedSeam { reason } => {
                write!(f, "unsupported import contract seam: {reason:?}")
            }
        }
    }
}

impl std::error::Error for ImportContractError {}

impl From<StoreContractError> for ImportContractError {
    fn from(value: StoreContractError) -> Self {
        Self::Contract(value)
    }
}

/// Serializable visibility tier mirroring semantic `VisibilityTier`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContractVisibilityTier {
    /// `@ publica` export or default member visibility.
    Public,
    /// `@ interna` package-internal export or member visibility.
    Internal,
    /// `@ privata` module-private or owner-private visibility.
    Private,
}

impl ContractVisibilityTier {
    /// Convert from semantic [`VisibilityTier`].
    #[must_use]
    pub const fn from_semantic(tier: VisibilityTier) -> Self {
        match tier {
            VisibilityTier::Public => Self::Public,
            VisibilityTier::Internal => Self::Internal,
            VisibilityTier::Private => Self::Private,
        }
    }

    /// Convert back to semantic [`VisibilityTier`].
    #[must_use]
    pub const fn to_semantic(self) -> VisibilityTier {
        match self {
            Self::Public => VisibilityTier::Public,
            Self::Internal => VisibilityTier::Internal,
            Self::Private => VisibilityTier::Private,
        }
    }

    const fn tag_byte(self) -> u8 {
        match self {
            Self::Public => 1,
            Self::Internal => 2,
            Self::Private => 3,
        }
    }
}

/// Authored import re-export posture mirroring syntax [`Visibility`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImportReexportVisibility {
    /// Ordinary private import (not re-exported).
    Private,
    /// Re-exported import (`@ publica` / `@ public`).
    Public,
}

impl ImportReexportVisibility {
    /// Convert from syntax [`Visibility`].
    #[must_use]
    pub const fn from_syntax(visibility: Visibility) -> Self {
        match visibility {
            Visibility::Private => Self::Private,
            Visibility::Public => Self::Public,
        }
    }

    const fn tag_byte(self) -> u8 {
        match self {
            Self::Private => 1,
            Self::Public => 2,
        }
    }
}

/// Access seam between the importing module and a resolved namespace binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContractAccessSeam {
    /// Same-package access (`true` in `ModuleImportContract::namespace_seams`).
    SamePackage,
    /// Cross-package library access (`false` in `ModuleImportContract::namespace_seams`).
    CrossPackage,
}

impl ContractAccessSeam {
    /// Convert to the boolean representation carried in `ModuleImportContract::namespace_seams`.
    #[must_use]
    pub const fn is_same_package(self) -> bool {
        matches!(self, Self::SamePackage)
    }

    const fn tag_byte(self) -> u8 {
        match self {
            Self::SamePackage => 1,
            Self::CrossPackage => 2,
        }
    }
}

/// One member entry inside a selective import statement.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelectiveBindingRecord {
    /// Exported member name spelled in the source import list.
    pub exported_name: String,
    /// Visible local binding name (alias if supplied, otherwise `exported_name`).
    pub local_binding: String,
    /// Whether an explicit alias was spelled for this member.
    pub aliased: bool,
}

impl SelectiveBindingRecord {
    fn validate(&self) -> Result<(), StoreContractError> {
        validate_non_empty_field("selective.exported_name", &self.exported_name)?;
        validate_non_empty_field("selective.local_binding", &self.local_binding)
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.exported_name);
        hash_len_prefixed_str(hasher, &self.local_binding);
        hasher.update(&[u8::from(self.aliased)]);
    }
}

/// Authored binding shape of a resolved import edge.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ImportBindingForm {
    /// Named module binding (`importa ex "p" nomen` or `... ut alias`).
    Named {
        /// Parsed module/binding name prior to explicit aliasing.
        parsed_name: String,
        /// Explicit local alias when supplied.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        alias: Option<String>,
        /// Whether `parsed_name` was inferred from the import path rather than written.
        inferred: bool,
        /// Target `regio` default import name when recorded for this import path.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        default_import_name: Option<String>,
    },
    /// Wildcard namespace binding (`importa ex "p" * ut alias`).
    Wildcard {
        /// Required local namespace alias.
        alias: String,
    },
    /// Selective member import (`importa ex "p" { a, b ut c }`).
    Selective {
        /// Ordered member bindings imported from the target.
        members: Vec<SelectiveBindingRecord>,
    },
    /// Synthesized implicit binding (`norma:console` or closure dependency).
    Implicit {
        /// Synthesized binding role label.
        label: String,
    },
}

impl ImportBindingForm {
    fn validate(&self) -> Result<(), StoreContractError> {
        match self {
            Self::Named {
                parsed_name,
                alias,
                default_import_name,
                ..
            } => {
                validate_non_empty_field("binding_form.parsed_name", parsed_name)?;
                if let Some(alias) = alias {
                    validate_non_empty_field("binding_form.alias", alias)?;
                }
                if let Some(default_name) = default_import_name {
                    validate_non_empty_field("binding_form.default_import_name", default_name)?;
                }
                Ok(())
            }
            Self::Wildcard { alias } => validate_non_empty_field("binding_form.alias", alias),
            Self::Selective { members } => {
                if members.is_empty() {
                    return Err(StoreContractError::InvalidIdentity {
                        field: "binding_form.members",
                        detail: "selective import must declare at least one member".to_owned(),
                    });
                }
                for member in members {
                    member.validate()?;
                }
                Ok(())
            }
            Self::Implicit { label } => validate_non_empty_field("binding_form.label", label),
        }
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        match self {
            Self::Named {
                parsed_name,
                alias,
                inferred,
                default_import_name,
            } => {
                hasher.update(&[1, u8::from(*inferred)]);
                hash_len_prefixed_str(hasher, parsed_name);
                hash_optional_str(hasher, alias.as_deref());
                hash_optional_str(hasher, default_import_name.as_deref());
            }
            Self::Wildcard { alias } => {
                hasher.update(&[2]);
                hash_len_prefixed_str(hasher, alias);
            }
            Self::Selective { members } => {
                hasher.update(&[3]);
                hasher.update(&(members.len() as u64).to_be_bytes());
                for member in members {
                    member.hash_into(hasher);
                }
            }
            Self::Implicit { label } => {
                hasher.update(&[4]);
                hash_len_prefixed_str(hasher, label);
            }
        }
    }
}

/// Exact resolved identity of an import target, never a bare raw import specifier.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ContractTargetIdentity {
    /// Package-local module within the root package (including self-imports and test companions).
    LocalModule {
        /// Exact resolved local module identity.
        module: LogicalModuleId,
    },
    /// Module resolved through a manifest-declared `§alias` template mount.
    TemplateModule {
        /// Template mount alias name.
        alias: String,
        /// Forward-slash normalized template root directory path.
        template_root: String,
        /// Forward-slash normalized module path relative to `template_root`.
        relative_path: String,
        /// Canonical scoped module identity (root package when inside package root, else template-scoped).
        module: LogicalModuleId,
    },
    /// External library provider module resolved from a ranked library search tier.
    LibraryModule {
        /// Resolved provider package instance identity (includes `source_id` distinguishing origin).
        package: PackageInstanceId,
        /// Canonical provider key (after `[dependencies]` alias expansion).
        provider: String,
        /// Provider spelling written at the import site (before alias expansion).
        import_provider: String,
        /// Ordered module path segments inside the provider.
        module_path: Vec<String>,
        /// Forward-slash normalized interface file path relative to the provider root.
        interface_rel_path: String,
        /// Canonical resolved [`LogicalModuleId`] matching `(package, interface_rel_path)`.
        module: LogicalModuleId,
        /// Precedence rank in the active library search order where this provider won.
        resolution_rank: usize,
        /// Human-readable label of the search tier that supplied this provider.
        resolution_source: String,
    },
}

impl ContractTargetIdentity {
    /// Borrow the exact resolved [`LogicalModuleId`] of this target.
    #[must_use]
    pub const fn logical_module(&self) -> &LogicalModuleId {
        match self {
            Self::LocalModule { module }
            | Self::TemplateModule { module, .. }
            | Self::LibraryModule { module, .. } => module,
        }
    }

    /// Borrow the owning [`PackageInstanceId`] of this target.
    #[must_use]
    pub const fn package(&self) -> &PackageInstanceId {
        match self {
            Self::LocalModule { module } | Self::TemplateModule { module, .. } => &module.package,
            Self::LibraryModule { package, .. } => package,
        }
    }

    /// Human-readable diagnostic label including package instance and normalized path.
    #[must_use]
    pub fn canonical_label(&self) -> String {
        match self {
            Self::LocalModule { module } => format!("local:{}", module.canonical_label()),
            Self::TemplateModule {
                alias,
                relative_path,
                module,
                ..
            } => format!(
                "template:§{alias}/{relative_path}({})",
                module.canonical_label()
            ),
            Self::LibraryModule {
                provider,
                module_path,
                resolution_source,
                module,
                ..
            } => format!(
                "library:{provider}:{}@{resolution_source}({})",
                module_path.join("/"),
                module.canonical_label()
            ),
        }
    }

    fn validate(&self) -> Result<(), StoreContractError> {
        match self {
            Self::LocalModule { module } => module.validate("target.local.source_path"),
            Self::TemplateModule {
                alias,
                template_root,
                relative_path,
                module,
            } => {
                validate_non_empty_field("target.template.alias", alias)?;
                validate_non_empty_field("target.template.template_root", template_root)?;
                validate_normalized_source_path("target.template.relative_path", relative_path)?;
                module.validate("target.template.source_path")
            }
            Self::LibraryModule {
                package,
                provider,
                import_provider,
                module_path,
                interface_rel_path,
                module,
                resolution_source,
                ..
            } => {
                package.validate()?;
                validate_non_empty_field("target.library.provider", provider)?;
                validate_non_empty_field("target.library.import_provider", import_provider)?;
                if module_path.is_empty() {
                    return Err(StoreContractError::InvalidIdentity {
                        field: "target.library.module_path",
                        detail: "library module_path must not be empty".to_owned(),
                    });
                }
                for segment in module_path {
                    validate_non_empty_field("target.library.module_path.segment", segment)?;
                }
                validate_normalized_source_path(
                    "target.library.interface_rel_path",
                    interface_rel_path,
                )?;
                module.validate("target.library.module.source_path")?;
                validate_non_empty_field("target.library.resolution_source", resolution_source)?;
                if &module.package != package || module.source_path != *interface_rel_path {
                    return Err(StoreContractError::InvalidManifest {
                        detail:
                            "library target module id must match package and interface_rel_path"
                                .to_owned(),
                    });
                }
                Ok(())
            }
        }
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        match self {
            Self::LocalModule { module } => {
                hasher.update(&[1]);
                module.hash_into(hasher);
            }
            Self::TemplateModule {
                alias,
                template_root,
                relative_path,
                module,
            } => {
                hasher.update(&[2]);
                hash_len_prefixed_str(hasher, alias);
                hash_len_prefixed_str(hasher, template_root);
                hash_len_prefixed_str(hasher, relative_path);
                module.hash_into(hasher);
            }
            Self::LibraryModule {
                package,
                provider,
                import_provider,
                module_path,
                interface_rel_path,
                module,
                resolution_rank,
                resolution_source,
            } => {
                hasher.update(&[3]);
                package.hash_into(hasher);
                hash_len_prefixed_str(hasher, provider);
                hash_len_prefixed_str(hasher, import_provider);
                hasher.update(&(module_path.len() as u64).to_be_bytes());
                for segment in module_path {
                    hash_len_prefixed_str(hasher, segment);
                }
                hash_len_prefixed_str(hasher, interface_rel_path);
                module.hash_into(hasher);
                hasher.update(&(*resolution_rank as u64).to_be_bytes());
                hash_len_prefixed_str(hasher, resolution_source);
            }
        }
    }
}

/// Origin explaining how an edge entered the importing module's contract.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ContractEdgeOrigin {
    /// Authored top-level `importa ex ...` declaration in the importing module.
    DirectImport,
    /// Library closure dependency expanded from a direct or transitive library import.
    ExpandedLibraryClosure,
    /// Transitive local nominal dependency reached through an imported local module.
    TransitiveLocalNominal {
        /// Direct or intermediate local module through which this nominal dependency was reached.
        via_module: LogicalModuleId,
        /// Producer-side binding spelling in `via_module`.
        producer_binding: String,
    },
    /// Implicit `norma:console` edge (or one of its dependency slots) triggered by deprecated I/O.
    ImplicitConsole,
    /// Implicit `./<stem>` self-import edge synthesized for a `+++ faber test` unit.
    TestSelfImport,
}

impl ContractEdgeOrigin {
    fn validate(&self) -> Result<(), StoreContractError> {
        match self {
            Self::DirectImport
            | Self::ExpandedLibraryClosure
            | Self::ImplicitConsole
            | Self::TestSelfImport => Ok(()),
            Self::TransitiveLocalNominal {
                via_module,
                producer_binding,
            } => {
                via_module.validate("origin.via_module.source_path")?;
                validate_non_empty_field("origin.producer_binding", producer_binding)
            }
        }
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        match self {
            Self::DirectImport => hasher.update(&[1]),
            Self::ExpandedLibraryClosure => hasher.update(&[2]),
            Self::TransitiveLocalNominal {
                via_module,
                producer_binding,
            } => {
                hasher.update(&[3]);
                via_module.hash_into(hasher);
                hash_len_prefixed_str(hasher, producer_binding);
            }
            Self::ImplicitConsole => hasher.update(&[4]),
            Self::TestSelfImport => hasher.update(&[5]),
        }
    }
}

/// Complete resolved namespace binding record projected from `ModuleImportContract`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResolvedNamespaceBinding {
    /// Contract table key (local binding name, alias, or specifier for selective lookup).
    pub contract_key: String,
    /// How this binding entered the importer's contract.
    pub origin: ContractEdgeOrigin,
    /// Authored or synthesized import specifier.
    pub specifier: String,
    /// Binding declaration shape.
    pub binding_form: ImportBindingForm,
    /// Re-export posture of the binding.
    pub visibility: ImportReexportVisibility,
    /// Same-package or cross-package access seam.
    pub access_seam: ContractAccessSeam,
    /// Exact resolved target identity.
    pub target: ContractTargetIdentity,
    /// Exported member visibility surface (`namespace_exports[contract_key]`).
    pub exported_surface: BTreeMap<String, ContractVisibilityTier>,
    /// Full declaration inventory including private local names (`namespace_declarations[contract_key]`).
    pub declaration_inventory: BTreeMap<String, ContractVisibilityTier>,
}

impl ResolvedNamespaceBinding {
    fn validate(&self, map_key: &str) -> Result<(), StoreContractError> {
        validate_non_empty_field("namespace_binding.contract_key", &self.contract_key)?;
        if self.contract_key != map_key {
            return Err(StoreContractError::InvalidManifest {
                detail: format!(
                    "namespace binding key `{map_key}` does not match record contract_key `{}`",
                    self.contract_key
                ),
            });
        }
        self.origin.validate()?;
        validate_non_empty_field("namespace_binding.specifier", &self.specifier)?;
        self.binding_form.validate()?;
        self.target.validate()?;
        for name in self.exported_surface.keys() {
            validate_non_empty_field("namespace_binding.exported_surface.key", name)?;
        }
        for name in self.declaration_inventory.keys() {
            validate_non_empty_field("namespace_binding.declaration_inventory.key", name)?;
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.contract_key);
        self.origin.hash_into(hasher);
        hash_len_prefixed_str(hasher, &self.specifier);
        self.binding_form.hash_into(hasher);
        hasher.update(&[self.visibility.tag_byte(), self.access_seam.tag_byte()]);
        self.target.hash_into(hasher);
        hash_visibility_map(hasher, &self.exported_surface);
        hash_visibility_map(hasher, &self.declaration_inventory);
    }
}

/// Complete record for a selective member import (`importa ex "p" { a, b ut c }`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelectiveImportRecord {
    /// Authored or synthesized import specifier (also used as the lookup key).
    pub specifier: String,
    /// How this selective import entered the contract (`DirectImport` or `TestSelfImport`).
    pub origin: ContractEdgeOrigin,
    /// Re-export posture of the selective import.
    pub visibility: ImportReexportVisibility,
    /// Same-package or cross-package access seam.
    pub access_seam: ContractAccessSeam,
    /// Exact resolved target identity.
    pub target: ContractTargetIdentity,
    /// Ordered imported member bindings.
    pub members: Vec<SelectiveBindingRecord>,
    /// Exported member visibility surface on the target.
    pub exported_surface: BTreeMap<String, ContractVisibilityTier>,
    /// Full declaration inventory on the target.
    pub declaration_inventory: BTreeMap<String, ContractVisibilityTier>,
}

impl SelectiveImportRecord {
    fn validate(&self) -> Result<(), StoreContractError> {
        validate_non_empty_field("selective_import.specifier", &self.specifier)?;
        self.origin.validate()?;
        self.target.validate()?;
        if self.members.is_empty() {
            return Err(StoreContractError::InvalidIdentity {
                field: "selective_import.members",
                detail: "selective import must declare at least one member".to_owned(),
            });
        }
        for member in &self.members {
            member.validate()?;
        }
        for name in self.exported_surface.keys() {
            validate_non_empty_field("selective_import.exported_surface.key", name)?;
        }
        for name in self.declaration_inventory.keys() {
            validate_non_empty_field("selective_import.declaration_inventory.key", name)?;
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.specifier);
        self.origin.hash_into(hasher);
        hasher.update(&[self.visibility.tag_byte(), self.access_seam.tag_byte()]);
        self.target.hash_into(hasher);
        hasher.update(&(self.members.len() as u64).to_be_bytes());
        for member in &self.members {
            member.hash_into(hasher);
        }
        hash_visibility_map(hasher, &self.exported_surface);
        hash_visibility_map(hasher, &self.declaration_inventory);
    }
}

/// Ownership entry for one key installed into `ModuleImportContract::file_interfaces`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileInterfaceSlot {
    /// Exact key in `ModuleImportContract::file_interfaces`.
    pub slot_key: String,
    /// Origin explaining why this interface slot was installed.
    pub origin: ContractEdgeOrigin,
    /// Same-package or cross-package access seam.
    pub access_seam: ContractAccessSeam,
    /// Exact resolved target identity supplying the interface.
    pub target: ContractTargetIdentity,
    /// `true` when parked under an inert path-shaped key to avoid colliding with an owned binding.
    pub parked_nonbinding: bool,
}

impl FileInterfaceSlot {
    fn validate(&self, map_key: &str) -> Result<(), StoreContractError> {
        validate_non_empty_field("file_interface_slot.slot_key", &self.slot_key)?;
        if self.slot_key != map_key {
            return Err(StoreContractError::InvalidManifest {
                detail: format!(
                    "file interface slot key `{map_key}` does not match record slot_key `{}`",
                    self.slot_key
                ),
            });
        }
        self.origin.validate()?;
        self.target.validate()
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.slot_key);
        self.origin.hash_into(hasher);
        hasher.update(&[
            self.access_seam.tag_byte(),
            u8::from(self.parked_nonbinding),
        ]);
        self.target.hash_into(hasher);
    }
}

/// Implicit `norma:console` contract injected when deprecated I/O is used.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImplicitConsoleContract {
    /// Canonical console specifier (`"norma:console"`).
    pub specifier: String,
    /// Exact resolved library target identity for `norma:console`.
    pub target: ContractTargetIdentity,
    /// Sorted inert dependency slot keys installed alongside `norma:console`.
    pub dependency_slot_keys: BTreeSet<String>,
}

impl ImplicitConsoleContract {
    fn validate(&self) -> Result<(), StoreContractError> {
        validate_non_empty_field("implicit_console.specifier", &self.specifier)?;
        self.target.validate()?;
        for key in &self.dependency_slot_keys {
            validate_non_empty_field("implicit_console.dependency_slot_keys", key)?;
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.specifier);
        self.target.hash_into(hasher);
        hash_str_set(hasher, &self.dependency_slot_keys);
    }
}

/// Implicit self-import contract for a `+++ faber test` section unit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TestSelfImportContract {
    /// Sibling import specifier (`./<stem>`).
    pub specifier: String,
    /// Exact resolved target identity of the companion program section, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub companion_target: Option<ContractTargetIdentity>,
    /// Sorted public export names exposed by the companion program section.
    pub exported_names: BTreeSet<String>,
}

impl TestSelfImportContract {
    fn validate(&self) -> Result<(), StoreContractError> {
        validate_non_empty_field("test_self_import.specifier", &self.specifier)?;
        if let Some(target) = &self.companion_target {
            target.validate()?;
        }
        for name in &self.exported_names {
            validate_non_empty_field("test_self_import.exported_names", name)?;
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.specifier);
        match &self.companion_target {
            Some(target) => {
                hasher.update(&[1]);
                target.hash_into(hasher);
            }
            None => hasher.update(&[0]),
        }
        hash_str_set(hasher, &self.exported_names);
    }
}

/// Snapshot of a manifest-declared `§alias` template mount referenced by this contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemplateMountBinding {
    /// Template alias name without `§`.
    pub alias: String,
    /// Forward-slash normalized root directory path.
    pub root_path: String,
    /// Package instance identity scoped to this template mount.
    pub package: PackageInstanceId,
}

impl TemplateMountBinding {
    fn validate(&self, map_key: &str) -> Result<(), StoreContractError> {
        validate_non_empty_field("template_mount.alias", &self.alias)?;
        if self.alias != map_key {
            return Err(StoreContractError::InvalidManifest {
                detail: format!(
                    "template mount key `{map_key}` does not match alias `{}`",
                    self.alias
                ),
            });
        }
        validate_non_empty_field("template_mount.root_path", &self.root_path)?;
        self.package.validate()
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.alias);
        hash_len_prefixed_str(hasher, &self.root_path);
        self.package.hash_into(hasher);
    }
}

/// Higher-precedence library directory slot observed absent during resolution.
///
/// If a shadowing provider appears in one of these slots on re-resolution, verification rejects
/// the cached contract even if the shadowing provider declares the same package name and version.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShadowProbeSlot {
    /// Canonical provider key probed at this slot.
    pub provider: String,
    /// Human-readable label of the higher-precedence search root.
    pub search_root: String,
    /// Normalized candidate path checked within that search root.
    pub candidate_path: String,
    /// Whether the candidate existed at capture time.
    pub present: bool,
}

impl ShadowProbeSlot {
    fn validate(&self) -> Result<(), StoreContractError> {
        validate_non_empty_field("shadow_probe.provider", &self.provider)?;
        validate_non_empty_field("shadow_probe.search_root", &self.search_root)?;
        validate_non_empty_field("shadow_probe.candidate_path", &self.candidate_path)
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        hash_len_prefixed_str(hasher, &self.provider);
        hash_len_prefixed_str(hasher, &self.search_root);
        hash_len_prefixed_str(hasher, &self.candidate_path);
        hasher.update(&[u8::from(self.present)]);
    }
}

/// Stable fail-closed reason explaining why a module's import contract is unsupported.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum UnsupportedSeamReason {
    /// Target-native import (e.g. `import python "math" m`) sits outside Faber's import graph.
    TargetNativeImport {
        /// Target word spelled on the import declaration.
        target: String,
        /// Verbatim target module specifier.
        specifier: String,
    },
    /// File frontmatter declares custom `[routes]` aliases affecting resolution outside imports.
    CustomFrontmatterRoutes {
        /// Number of declared frontmatter route entries (or `1` if invalid/unparsed).
        count: usize,
    },
    /// An import could not be resolved by `import_graph::resolve_import` or library loading.
    UnresolvedImport {
        /// Authored or synthesized import specifier.
        specifier: String,
        /// Stable failure category or reason text.
        reason: String,
    },
    /// A resolved import path does not exist in loaded files or on disk.
    MissingTargetFile {
        /// Authored or synthesized import specifier.
        specifier: String,
        /// Normalized path that was missing.
        path: String,
    },
    /// A resolved library module could not form a valid [`LibraryImportBinding`].
    MissingLibraryIdentity {
        /// Binding name or specifier.
        binding: String,
        /// Authored import specifier.
        specifier: String,
    },
    /// Two direct imports in the same module claim the same key with conflicting targets.
    AmbiguousBinding {
        /// Conflicting local binding key (or specifier for selective imports).
        binding: String,
        /// Canonical label of the first target identity.
        first_target: String,
        /// Canonical label of the second target identity.
        second_target: String,
    },
    /// A `§alias` template import referenced an undeclared template root.
    TemplateRootMissing {
        /// Missing template alias name.
        alias: String,
        /// Authored import specifier.
        specifier: String,
    },
    /// A resolved library module could not be mapped to a known search root tier.
    ExternalLibraryRootUnknown {
        /// Canonical provider key.
        provider: String,
        /// Authored or synthesized import specifier.
        specifier: String,
    },
}

impl UnsupportedSeamReason {
    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        match self {
            Self::TargetNativeImport { target, specifier } => {
                hasher.update(&[1]);
                hash_len_prefixed_str(hasher, target);
                hash_len_prefixed_str(hasher, specifier);
            }
            Self::CustomFrontmatterRoutes { count } => {
                hasher.update(&[2]);
                hasher.update(&(*count as u64).to_be_bytes());
            }
            Self::UnresolvedImport { specifier, reason } => {
                hasher.update(&[3]);
                hash_len_prefixed_str(hasher, specifier);
                hash_len_prefixed_str(hasher, reason);
            }
            Self::MissingTargetFile { specifier, path } => {
                hasher.update(&[4]);
                hash_len_prefixed_str(hasher, specifier);
                hash_len_prefixed_str(hasher, path);
            }
            Self::MissingLibraryIdentity { binding, specifier } => {
                hasher.update(&[5]);
                hash_len_prefixed_str(hasher, binding);
                hash_len_prefixed_str(hasher, specifier);
            }
            Self::AmbiguousBinding {
                binding,
                first_target,
                second_target,
            } => {
                hasher.update(&[6]);
                hash_len_prefixed_str(hasher, binding);
                hash_len_prefixed_str(hasher, first_target);
                hash_len_prefixed_str(hasher, second_target);
            }
            Self::TemplateRootMissing { alias, specifier } => {
                hasher.update(&[7]);
                hash_len_prefixed_str(hasher, alias);
                hash_len_prefixed_str(hasher, specifier);
            }
            Self::ExternalLibraryRootUnknown {
                provider,
                specifier,
            } => {
                hasher.update(&[8]);
                hash_len_prefixed_str(hasher, provider);
                hash_len_prefixed_str(hasher, specifier);
            }
        }
    }
}

/// Fail-closed eligibility status for reusing a module's [`ResolvedImportContract`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum ImportContractEligibility {
    /// Complete import contract captured cleanly and eligible for verification/reuse.
    Eligible,
    /// One or more resolution seams are unsupported; callers must miss conservatively.
    Unsupported {
        /// Sorted, deduplicated reasons explaining why capture failed closed.
        reasons: Vec<UnsupportedSeamReason>,
    },
}

impl ImportContractEligibility {
    /// Whether this contract is eligible for safe verification and reuse.
    #[must_use]
    pub const fn is_eligible(&self) -> bool {
        matches!(self, Self::Eligible)
    }

    fn from_reasons(mut reasons: Vec<UnsupportedSeamReason>) -> Self {
        if reasons.is_empty() {
            return Self::Eligible;
        }
        reasons.sort();
        reasons.dedup();
        Self::Unsupported { reasons }
    }

    fn validate(&self) -> Result<(), StoreContractError> {
        if let Self::Unsupported { reasons } = self {
            if reasons.is_empty() {
                return Err(StoreContractError::InvalidManifest {
                    detail: "unsupported import contract eligibility must list at least one reason"
                        .to_owned(),
                });
            }
            for pair in reasons.windows(2) {
                if pair[0] >= pair[1] {
                    return Err(StoreContractError::InvalidManifest {
                        detail: "unsupported seam reasons must be strictly sorted and deduplicated"
                            .to_owned(),
                    });
                }
            }
        }
        Ok(())
    }

    fn hash_into(&self, hasher: &mut handroll::Sha256) {
        match self {
            Self::Eligible => hasher.update(&[1]),
            Self::Unsupported { reasons } => {
                hasher.update(&[2]);
                hasher.update(&(reasons.len() as u64).to_be_bytes());
                for reason in reasons {
                    reason.hash_into(hasher);
                }
            }
        }
    }
}

/// Complete, versioned, deterministic snapshot of one module's resolved import contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResolvedImportContract {
    /// Snapshot schema version ([`IMPORT_CONTRACT_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Exact identity of the importing logical module.
    pub importer: LogicalModuleId,
    /// Fail-closed eligibility status.
    pub eligibility: ImportContractEligibility,
    /// Whether this unit represents a `+++ faber test` section.
    pub is_test_section: bool,
    /// Resolved namespace bindings keyed by contract table key.
    pub namespace_bindings: BTreeMap<String, ResolvedNamespaceBinding>,
    /// Strictly sorted selective member imports.
    pub selective_imports: Vec<SelectiveImportRecord>,
    /// Exact `ModuleImportContract::file_interfaces` slot ownership map.
    pub file_interface_slots: BTreeMap<String, FileInterfaceSlot>,
    /// Declared `regio` default import name overrides (`import_path -> regio_name`).
    pub default_import_names: BTreeMap<String, String>,
    /// Sorted set of bindings marked `@ publica` (re-exported).
    pub reexported_bindings: BTreeSet<String>,
    /// Referenced manifest-declared `§alias` template mounts.
    pub template_mounts: BTreeMap<String, TemplateMountBinding>,
    /// Implicit `norma:console` edge when deprecated I/O is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub implicit_console: Option<ImplicitConsoleContract>,
    /// Implicit `./<stem>` self-import edge when this unit is a co-located test section.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_self_import: Option<TestSelfImportContract>,
    /// Higher-precedence library negative-lookup probe slots guarding against shadowing.
    pub shadow_probe_slots: BTreeMap<String, ShadowProbeSlot>,
    /// Domain-separated SHA-256 digest over all contract fields above.
    pub digest: Sha256Hex,
}

/// Inputs passed to [`ResolvedImportContract::capture`] and
/// [`ResolvedImportContract::verify_against_fresh`].
pub struct ImportContractCaptureContext<'a> {
    /// Root package instance identity.
    pub package: &'a PackageInstanceId,
    /// Discovered package specification.
    pub spec: &'a PackageSpec,
    /// Parsed importing module file.
    pub file: &'a PackageFile,
    /// All loaded package files indexed by normalized path.
    pub files_by_path: &'a BTreeMap<PathBuf, &'a PackageFile>,
    /// Precomputed local export visibility surfaces indexed by normalized path.
    pub export_surfaces_by_path: &'a BTreeMap<PathBuf, BTreeMap<String, VisibilityTier>>,
    /// Precomputed local declaration visibility inventories indexed by normalized path.
    pub declaration_surfaces_by_path: &'a BTreeMap<PathBuf, BTreeMap<String, VisibilityTier>>,
    /// Active library resolver establishing search precedence, locks, and aliases.
    pub library_resolver: &'a LibraryResolver,
    /// Mutable library interface cache used to inspect library export/declaration surfaces.
    pub library_cache: &'a mut LibraryInterfaceCache,
}

/// Explicit typed reason emitted when contract verification fails.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ImportContractMismatchReason {
    /// Persisted and fresh contracts used different schema versions.
    SchemaVersionChanged {
        /// Expected schema version.
        expected: u32,
        /// Observed schema version.
        found: u32,
    },
    /// Persisted and fresh contracts describe different importing modules.
    ImporterChanged {
        /// Expected importer identity.
        expected: LogicalModuleId,
        /// Observed importer identity.
        found: LogicalModuleId,
    },
    /// Either the persisted or fresh contract failed closed as unsupported.
    UnsupportedSeam {
        /// Which side reported unsupported seams (`"persisted"` or `"fresh"`).
        source: String,
        /// Sorted unsupported seam reasons.
        reasons: Vec<UnsupportedSeamReason>,
    },
    /// Persisted or fresh contract failed internal digest verification.
    InvalidDigest {
        /// Which side had an invalid digest (`"persisted"` or `"fresh"`).
        source: String,
        /// Digest recorded on the invalid contract.
        expected: Sha256Hex,
        /// Digest recomputed from its payload.
        found: Sha256Hex,
    },
    /// A binding resolved to conflicting targets inside the same unit.
    AmbiguousEdge {
        /// Conflicting binding key.
        binding: String,
        /// First target canonical label.
        expected_target: String,
        /// Second target canonical label.
        found_target: String,
    },
    /// A target referenced by a binding or edge was missing.
    MissingTarget {
        /// Local binding or contract key.
        binding: String,
        /// Authored or synthesized import specifier.
        specifier: String,
        /// Human-readable reason the target was missing.
        detail: String,
    },
    /// A binding resolved to a different exact target identity.
    TargetIdentityMismatch {
        /// Binding key.
        binding: String,
        /// Expected target canonical label.
        expected: String,
        /// Observed target canonical label.
        found: String,
    },
    /// A library provider resolved from a different precedence source (shadowing detected).
    ShadowedLibraryDetected {
        /// Canonical provider key.
        provider: String,
        /// Previously recorded resolution source label.
        previous_source: String,
        /// New resolution source label.
        shadowing_source: String,
    },
    /// A binding's same-package/cross-package access seam changed.
    AccessSeamMismatch {
        /// Binding key.
        binding: String,
        /// Expected access seam.
        expected: ContractAccessSeam,
        /// Observed access seam.
        found: ContractAccessSeam,
    },
    /// A binding's re-export visibility changed.
    VisibilityMismatch {
        /// Binding key.
        binding: String,
        /// Expected re-export visibility.
        expected: ImportReexportVisibility,
        /// Observed re-export visibility.
        found: ImportReexportVisibility,
    },
    /// A binding's authored form or alias metadata changed.
    BindingFormMismatch {
        /// Binding key.
        binding: String,
        /// Description of the difference.
        detail: String,
    },
    /// A binding's exported visibility surface changed.
    ExportSurfaceMismatch {
        /// Binding key.
        binding: String,
        /// Description of the difference.
        detail: String,
    },
    /// A binding's full declaration inventory changed.
    DeclarationInventoryMismatch {
        /// Binding key.
        binding: String,
        /// Description of the difference.
        detail: String,
    },
    /// Selective imports differed between persisted and fresh resolution.
    SelectiveImportMismatch {
        /// Description of the difference.
        detail: String,
    },
    /// Installed `file_interfaces` slot ownership differed.
    FileInterfaceSlotMismatch {
        /// Slot key in `ModuleImportContract::file_interfaces`.
        slot_key: String,
        /// Description of the difference.
        detail: String,
    },
    /// Default `regio` import name overrides differed.
    DefaultImportNamesMismatch {
        /// Expected map.
        expected: BTreeMap<String, String>,
        /// Observed map.
        found: BTreeMap<String, String>,
    },
    /// Set of re-exported bindings differed.
    ReexportsMismatch {
        /// Expected re-exported binding set.
        expected: BTreeSet<String>,
        /// Observed re-exported binding set.
        found: BTreeSet<String>,
    },
    /// Referenced template mount differed.
    TemplateMountMismatch {
        /// Template alias name.
        alias: String,
        /// Description of the difference.
        detail: String,
    },
    /// Implicit `norma:console` contract differed.
    ImplicitConsoleMismatch {
        /// Description of the difference.
        detail: String,
    },
    /// Implicit test self-import contract differed.
    TestSelfImportMismatch {
        /// Description of the difference.
        detail: String,
    },
    /// Unit test-section flag differed.
    TestSectionFlagMismatch {
        /// Expected `is_test_section` value.
        expected: bool,
        /// Observed `is_test_section` value.
        found: bool,
    },
    /// A recorded higher-precedence library negative-lookup probe changed state.
    ShadowProbeChanged {
        /// Probe key.
        key: String,
        /// Description of the change.
        detail: String,
    },
    /// Final canonical digest differed even with no earlier structural diff.
    DigestMismatch {
        /// Expected digest.
        expected: Sha256Hex,
        /// Observed digest.
        found: Sha256Hex,
    },
}

/// Outcome of verifying a persisted [`ResolvedImportContract`] against fresh resolution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ImportContractVerification {
    /// Both contracts are eligible, digest-valid, and semantically identical.
    Match,
    /// Verification failed closed or detected one or more deterministic mismatches.
    Mismatch {
        /// Digest recorded in the persisted contract.
        expected_digest: Sha256Hex,
        /// Digest computed from the fresh contract.
        actual_digest: Sha256Hex,
        /// Sorted, deduplicated mismatch reasons.
        reasons: Vec<ImportContractMismatchReason>,
    },
}

impl ResolvedImportContract {
    /// Capture a complete [`ResolvedImportContract`] for `ctx.file`.
    ///
    /// Unsupported seams, missing targets, and ambiguous direct bindings are recorded inside
    /// `eligibility` as [`ImportContractEligibility::Unsupported`] so callers fail closed
    /// without losing diagnostic context.
    ///
    /// # Errors
    ///
    /// Returns [`ImportContractError`] if the package/importer identity or normalized paths are
    /// invalid.
    pub fn capture(
        ctx: &mut ImportContractCaptureContext<'_>,
    ) -> Result<Self, ImportContractError> {
        let package_root = normalize_path(&ctx.spec.package_root);
        let file_norm = normalize_path(&ctx.file.path);
        let importer_rel = relative_to_root_or_normalized(&package_root, &file_norm);
        let importer =
            LogicalModuleId::new(ctx.package.clone(), normalize_rel_or_keep(&importer_rel))?;

        let search_roots = capture_search_roots(ctx.library_resolver);
        let is_test_section = crate::test_sections::is_test_section_unit_path(&ctx.file.path);
        let companion_program_path = is_test_section
            .then(|| crate::test_sections::program_path_of_test_unit(&ctx.file.path))
            .flatten()
            .filter(|program_path| ctx.files_by_path.contains_key(program_path));
        let self_import_spec = companion_program_path
            .as_ref()
            .and_then(|program_path| crate::test_sections::self_import_path(program_path));

        let mut builder = ContractBuilder::new(
            ctx.package.clone(),
            package_root,
            search_roots,
            is_test_section,
            self_import_spec.clone(),
        );

        record_frontmatter_route_seam(ctx.file, &mut builder.unsupported);

        let test_self_import = build_test_self_import(
            ctx.package,
            &builder.package_root,
            companion_program_path.as_deref(),
            self_import_spec.as_deref(),
            ctx.export_surfaces_by_path,
        )?;

        capture_direct_imports(ctx, &mut builder)?;
        capture_expanded_library_closure(ctx, &mut builder)?;
        let implicit_console = capture_implicit_console(ctx, &mut builder)?;

        builder.selective_imports.sort();
        builder.selective_imports.dedup();
        let eligibility = ImportContractEligibility::from_reasons(builder.unsupported);

        let mut contract = Self {
            schema_version: IMPORT_CONTRACT_SCHEMA_VERSION,
            importer,
            eligibility,
            is_test_section,
            namespace_bindings: builder.namespace_bindings,
            selective_imports: builder.selective_imports,
            file_interface_slots: builder.file_interface_slots,
            default_import_names: ctx.file.default_import_names.clone(),
            reexported_bindings: builder.reexported_bindings,
            template_mounts: builder.template_mounts,
            implicit_console,
            test_self_import,
            shadow_probe_slots: builder.shadow_probe_slots,
            digest: Sha256Hex::of_bytes(b""),
        };
        contract.digest = contract.compute_digest();
        Ok(contract)
    }

    /// Capture a [`ResolvedImportContract`] and fail immediately on any unsupported seam,
    /// missing target, or ambiguous binding.
    ///
    /// # Errors
    ///
    /// Returns [`ImportContractError::AmbiguousEdge`], [`ImportContractError::MissingTarget`],
    /// [`ImportContractError::UnsupportedSeam`], or identity/path validation errors.
    pub fn capture_strict(
        ctx: &mut ImportContractCaptureContext<'_>,
    ) -> Result<Self, ImportContractError> {
        let contract = Self::capture(ctx)?;
        if let ImportContractEligibility::Unsupported { reasons } = &contract.eligibility {
            if let Some(first) = reasons.first() {
                return Err(match first {
                    UnsupportedSeamReason::AmbiguousBinding {
                        binding,
                        first_target,
                        second_target,
                    } => ImportContractError::AmbiguousEdge {
                        binding: binding.clone(),
                        first_target: first_target.clone(),
                        second_target: second_target.clone(),
                    },
                    UnsupportedSeamReason::MissingTargetFile { specifier, path } => {
                        ImportContractError::MissingTarget {
                            binding: specifier.clone(),
                            specifier: specifier.clone(),
                            detail: format!("target path `{path}` was missing"),
                        }
                    }
                    other => ImportContractError::UnsupportedSeam {
                        reason: other.clone(),
                    },
                });
            }
        }
        Ok(contract)
    }

    /// Compute the deterministic domain-separated SHA-256 digest over this contract's fields.
    #[must_use]
    pub fn compute_digest(&self) -> Sha256Hex {
        let mut hasher = handroll::Sha256::new();
        hasher.update(IMPORT_CONTRACT_DOMAIN_V1);
        hasher.update(&self.schema_version.to_be_bytes());
        self.importer.hash_into(&mut hasher);
        self.eligibility.hash_into(&mut hasher);
        hasher.update(&[u8::from(self.is_test_section)]);

        hasher.update(&(self.namespace_bindings.len() as u64).to_be_bytes());
        for (key, binding) in &self.namespace_bindings {
            hash_len_prefixed_str(&mut hasher, key);
            binding.hash_into(&mut hasher);
        }

        hasher.update(&(self.selective_imports.len() as u64).to_be_bytes());
        for record in &self.selective_imports {
            record.hash_into(&mut hasher);
        }

        hasher.update(&(self.file_interface_slots.len() as u64).to_be_bytes());
        for (key, slot) in &self.file_interface_slots {
            hash_len_prefixed_str(&mut hasher, key);
            slot.hash_into(&mut hasher);
        }

        hash_str_map(&mut hasher, &self.default_import_names);
        hash_str_set(&mut hasher, &self.reexported_bindings);

        hasher.update(&(self.template_mounts.len() as u64).to_be_bytes());
        for (key, mount) in &self.template_mounts {
            hash_len_prefixed_str(&mut hasher, key);
            mount.hash_into(&mut hasher);
        }

        match &self.implicit_console {
            Some(console) => {
                hasher.update(&[1]);
                console.hash_into(&mut hasher);
            }
            None => hasher.update(&[0]),
        }

        match &self.test_self_import {
            Some(self_import) => {
                hasher.update(&[1]);
                self_import.hash_into(&mut hasher);
            }
            None => hasher.update(&[0]),
        }

        hasher.update(&(self.shadow_probe_slots.len() as u64).to_be_bytes());
        for (key, slot) in &self.shadow_probe_slots {
            hash_len_prefixed_str(&mut hasher, key);
            slot.hash_into(&mut hasher);
        }

        Sha256Hex::from_hasher(hasher)
    }

    /// Verify that the stored `digest` matches [`Self::compute_digest`].
    ///
    /// # Errors
    ///
    /// Returns [`ImportContractError::DigestMismatch`] when the digests disagree.
    pub fn verify_digest(&self) -> Result<(), ImportContractError> {
        let computed = self.compute_digest();
        if self.digest == computed {
            Ok(())
        } else {
            Err(ImportContractError::DigestMismatch {
                expected: self.digest.clone(),
                found: computed,
            })
        }
    }

    /// Validate schema version, identities, ordering, re-export consistency, and digest.
    ///
    /// # Errors
    ///
    /// Returns [`ImportContractError`] on the first violated invariant.
    pub fn validate(&self) -> Result<(), ImportContractError> {
        if self.schema_version != IMPORT_CONTRACT_SCHEMA_VERSION {
            return Err(ImportContractError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: IMPORT_CONTRACT_SCHEMA_VERSION,
            });
        }
        self.importer.validate("import_contract.importer")?;
        self.eligibility.validate()?;
        for (key, binding) in &self.namespace_bindings {
            binding.validate(key)?;
        }
        for (idx, record) in self.selective_imports.iter().enumerate() {
            record.validate()?;
            if idx > 0 && self.selective_imports[idx - 1] >= *record {
                return Err(ImportContractError::InvalidRecord {
                    detail: "selective_imports must be strictly sorted and deduplicated".to_owned(),
                });
            }
        }
        for (key, slot) in &self.file_interface_slots {
            slot.validate(key)?;
        }
        for (key, value) in &self.default_import_names {
            validate_non_empty_field("default_import_names.key", key)?;
            validate_non_empty_field("default_import_names.value", value)?;
        }
        for binding in &self.reexported_bindings {
            validate_non_empty_field("reexported_bindings", binding)?;
        }
        for (alias, mount) in &self.template_mounts {
            mount.validate(alias)?;
        }
        if let Some(console) = &self.implicit_console {
            console.validate()?;
        }
        if let Some(self_import) = &self.test_self_import {
            self_import.validate()?;
        }
        for (key, slot) in &self.shadow_probe_slots {
            validate_non_empty_field("shadow_probe_slots.key", key)?;
            slot.validate()?;
        }
        self.digest.validate("import_contract.digest")?;
        self.verify_digest()
    }

    /// Serialize this contract snapshot to canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns [`ImportContractError`] if validation or JSON encoding fails.
    pub fn to_canonical_json(&self) -> Result<String, ImportContractError> {
        self.validate()?;
        serde_json::to_string(self).map_err(|error| {
            ImportContractError::Contract(StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })
        })
    }

    /// Deserialize and validate a canonical JSON [`ResolvedImportContract`].
    ///
    /// Explicitly rejects missing, malformed, or unsupported `schema_version` values before
    /// decoding the remainder of the record.
    ///
    /// # Errors
    ///
    /// Returns [`ImportContractError`] on schema mismatch, unknown fields, malformed JSON,
    /// invariant violations, or digest mismatch.
    pub fn from_canonical_json(input: &str) -> Result<Self, ImportContractError> {
        let value: serde_json::Value = serde_json::from_str(input).map_err(|error| {
            ImportContractError::Contract(StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })
        })?;
        let object = value.as_object().ok_or_else(|| {
            ImportContractError::Contract(StoreContractError::InvalidEncoding {
                detail: "import contract root must be a JSON object".to_owned(),
            })
        })?;
        let raw_version = object
            .get("schema_version")
            .ok_or(ImportContractError::MissingSchemaVersion)?;
        let version_u64 =
            raw_version
                .as_u64()
                .ok_or_else(|| ImportContractError::InvalidSchemaVersion {
                    detail: format!("expected unsigned integer, found {raw_version}"),
                })?;
        let found =
            u32::try_from(version_u64).map_err(|_| ImportContractError::InvalidSchemaVersion {
                detail: format!("schema_version {version_u64} exceeds u32::MAX"),
            })?;
        if found != IMPORT_CONTRACT_SCHEMA_VERSION {
            return Err(ImportContractError::UnsupportedSchemaVersion {
                found,
                expected: IMPORT_CONTRACT_SCHEMA_VERSION,
            });
        }
        let contract: Self = serde_json::from_value(value).map_err(|error| {
            ImportContractError::Contract(StoreContractError::InvalidEncoding {
                detail: error.to_string(),
            })
        })?;
        contract.validate()?;
        Ok(contract)
    }

    /// Compare this persisted contract against a freshly captured contract.
    ///
    /// Fails closed whenever either contract has [`ImportContractEligibility::Unsupported`], an
    /// invalid internal digest, an ambiguous binding, a missing target, a shadowed library, or
    /// any semantic/surface difference.
    #[must_use]
    pub fn verify_against(&self, fresh: &Self) -> ImportContractVerification {
        let mut reasons = Vec::new();
        if self.schema_version != fresh.schema_version {
            reasons.push(ImportContractMismatchReason::SchemaVersionChanged {
                expected: self.schema_version,
                found: fresh.schema_version,
            });
        }
        if self.importer != fresh.importer {
            reasons.push(ImportContractMismatchReason::ImporterChanged {
                expected: self.importer.clone(),
                found: fresh.importer.clone(),
            });
        }
        if let Err(ImportContractError::DigestMismatch { expected, found }) = self.verify_digest() {
            reasons.push(ImportContractMismatchReason::InvalidDigest {
                source: "persisted".to_owned(),
                expected,
                found,
            });
        }
        if let Err(ImportContractError::DigestMismatch { expected, found }) = fresh.verify_digest()
        {
            reasons.push(ImportContractMismatchReason::InvalidDigest {
                source: "fresh".to_owned(),
                expected,
                found,
            });
        }
        record_unsupported_eligibility("persisted", &self.eligibility, &mut reasons);
        record_unsupported_eligibility("fresh", &fresh.eligibility, &mut reasons);

        if self.is_test_section != fresh.is_test_section {
            reasons.push(ImportContractMismatchReason::TestSectionFlagMismatch {
                expected: self.is_test_section,
                found: fresh.is_test_section,
            });
        }
        diff_namespace_bindings(
            &self.namespace_bindings,
            &fresh.namespace_bindings,
            &mut reasons,
        );
        if self.selective_imports != fresh.selective_imports {
            reasons.push(ImportContractMismatchReason::SelectiveImportMismatch {
                detail: format!(
                    "expected {} selective import(s), found {}",
                    self.selective_imports.len(),
                    fresh.selective_imports.len()
                ),
            });
        }
        diff_file_interface_slots(
            &self.file_interface_slots,
            &fresh.file_interface_slots,
            &mut reasons,
        );
        if self.default_import_names != fresh.default_import_names {
            reasons.push(ImportContractMismatchReason::DefaultImportNamesMismatch {
                expected: self.default_import_names.clone(),
                found: fresh.default_import_names.clone(),
            });
        }
        if self.reexported_bindings != fresh.reexported_bindings {
            reasons.push(ImportContractMismatchReason::ReexportsMismatch {
                expected: self.reexported_bindings.clone(),
                found: fresh.reexported_bindings.clone(),
            });
        }
        diff_template_mounts(&self.template_mounts, &fresh.template_mounts, &mut reasons);
        if self.implicit_console != fresh.implicit_console {
            reasons.push(ImportContractMismatchReason::ImplicitConsoleMismatch {
                detail: "implicit norma:console edge or dependency slots changed".to_owned(),
            });
        }
        if self.test_self_import != fresh.test_self_import {
            reasons.push(ImportContractMismatchReason::TestSelfImportMismatch {
                detail: "test self-import specifier, companion target, or exports changed"
                    .to_owned(),
            });
        }
        diff_shadow_probes(
            &self.shadow_probe_slots,
            &fresh.shadow_probe_slots,
            &mut reasons,
        );

        if reasons.is_empty() && self.digest == fresh.digest {
            return ImportContractVerification::Match;
        }
        if reasons.is_empty() {
            reasons.push(ImportContractMismatchReason::DigestMismatch {
                expected: self.digest.clone(),
                found: fresh.digest.clone(),
            });
        }
        reasons.sort();
        reasons.dedup();
        ImportContractVerification::Mismatch {
            expected_digest: self.digest.clone(),
            actual_digest: fresh.digest.clone(),
            reasons,
        }
    }

    /// Reconstruct a fresh contract from `ctx` and compare `self` against it.
    ///
    /// # Errors
    ///
    /// Returns [`ImportContractError`] only if the capture context contains invalid package or
    /// importer identities; resolution errors and unsupported seams yield
    /// [`ImportContractVerification::Mismatch`].
    pub fn verify_against_fresh(
        &self,
        ctx: &mut ImportContractCaptureContext<'_>,
    ) -> Result<ImportContractVerification, ImportContractError> {
        let fresh = Self::capture(ctx)?;
        Ok(self.verify_against(&fresh))
    }

    /// Verify that this persisted snapshot faithfully projects a live [`ModuleImportContract`].
    ///
    /// # Errors
    ///
    /// Returns sorted, deduplicated [`ImportContractMismatchReason`] values on mismatch or when
    /// this snapshot is fail-closed [`ImportContractEligibility::Unsupported`].
    pub fn verify_against_module_contract(
        &self,
        contract: &ModuleImportContract,
    ) -> Result<(), Vec<ImportContractMismatchReason>> {
        let mut reasons = Vec::new();
        record_unsupported_eligibility("persisted", &self.eligibility, &mut reasons);

        if self.is_test_section != contract.is_test_section {
            reasons.push(ImportContractMismatchReason::TestSectionFlagMismatch {
                expected: self.is_test_section,
                found: contract.is_test_section,
            });
        }
        if self.default_import_names != contract.default_import_names {
            reasons.push(ImportContractMismatchReason::DefaultImportNamesMismatch {
                expected: self.default_import_names.clone(),
                found: contract.default_import_names.clone(),
            });
        }
        let expected_self = self
            .test_self_import
            .as_ref()
            .map(|entry| entry.specifier.as_str());
        if expected_self != contract.self_test_import.as_deref() {
            reasons.push(ImportContractMismatchReason::TestSelfImportMismatch {
                detail: format!(
                    "expected self_test_import {expected_self:?}, found {:?}",
                    contract.self_test_import
                ),
            });
        }

        let persisted_exports: BTreeMap<&str, BTreeMap<String, ContractVisibilityTier>> = self
            .namespace_bindings
            .iter()
            .map(|(k, v)| (k.as_str(), v.exported_surface.clone()))
            .collect();
        let live_exports: BTreeMap<&str, BTreeMap<String, ContractVisibilityTier>> = contract
            .namespace_exports
            .iter()
            .map(|(k, v)| {
                (
                    k.as_str(),
                    v.iter()
                        .map(|(m, t)| (m.clone(), ContractVisibilityTier::from_semantic(*t)))
                        .collect(),
                )
            })
            .collect();
        compare_surface_maps(&persisted_exports, &live_exports, true, &mut reasons);

        let persisted_decls: BTreeMap<&str, BTreeMap<String, ContractVisibilityTier>> = self
            .namespace_bindings
            .iter()
            .map(|(k, v)| (k.as_str(), v.declaration_inventory.clone()))
            .collect();
        let live_decls: BTreeMap<&str, BTreeMap<String, ContractVisibilityTier>> = contract
            .namespace_declarations
            .iter()
            .map(|(k, v)| {
                (
                    k.as_str(),
                    v.iter()
                        .map(|(m, t)| (m.clone(), ContractVisibilityTier::from_semantic(*t)))
                        .collect(),
                )
            })
            .collect();
        compare_surface_maps(&persisted_decls, &live_decls, false, &mut reasons);

        let seam_keys: BTreeSet<&str> = self
            .namespace_bindings
            .keys()
            .map(String::as_str)
            .chain(contract.namespace_seams.keys().map(String::as_str))
            .collect();
        for key in seam_keys {
            match (
                self.namespace_bindings.get(key).map(|b| b.access_seam),
                contract.namespace_seams.get(key).copied(),
            ) {
                (Some(expected), Some(found_bool)) => {
                    let found = if found_bool {
                        ContractAccessSeam::SamePackage
                    } else {
                        ContractAccessSeam::CrossPackage
                    };
                    if expected != found {
                        reasons.push(ImportContractMismatchReason::AccessSeamMismatch {
                            binding: key.to_owned(),
                            expected,
                            found,
                        });
                    }
                }
                (Some(_), None) => {
                    reasons.push(ImportContractMismatchReason::MissingTarget {
                        binding: key.to_owned(),
                        specifier: key.to_owned(),
                        detail: "binding missing from live ModuleImportContract::namespace_seams"
                            .to_owned(),
                    });
                }
                (None, Some(_)) => {
                    reasons.push(ImportContractMismatchReason::FileInterfaceSlotMismatch {
                        slot_key: key.to_owned(),
                        detail: "unexpected binding present in live ModuleImportContract::namespace_seams"
                            .to_owned(),
                    });
                }
                (None, None) => {}
            }
        }

        let live_slots: BTreeSet<&str> = contract
            .file_interfaces
            .keys()
            .map(String::as_str)
            .collect();
        let persisted_slots: BTreeSet<&str> = self
            .file_interface_slots
            .keys()
            .map(String::as_str)
            .collect();
        for slot in persisted_slots.difference(&live_slots) {
            reasons.push(ImportContractMismatchReason::FileInterfaceSlotMismatch {
                slot_key: (*slot).to_owned(),
                detail: "slot present in persisted contract but absent from live file_interfaces"
                    .to_owned(),
            });
        }
        for slot in live_slots.difference(&persisted_slots) {
            reasons.push(ImportContractMismatchReason::FileInterfaceSlotMismatch {
                slot_key: (*slot).to_owned(),
                detail: "slot present in live file_interfaces but absent from persisted contract"
                    .to_owned(),
            });
        }

        if reasons.is_empty() {
            Ok(())
        } else {
            reasons.sort();
            reasons.dedup();
            Err(reasons)
        }
    }
}

struct ContractBuilder {
    package: PackageInstanceId,
    package_root: PathBuf,
    search_roots: Vec<LibrarySearchRootSnapshot>,
    is_test_section: bool,
    self_import_spec: Option<String>,
    namespace_bindings: BTreeMap<String, ResolvedNamespaceBinding>,
    selective_imports: Vec<SelectiveImportRecord>,
    selective_targets: BTreeMap<String, ContractTargetIdentity>,
    file_interface_slots: BTreeMap<String, FileInterfaceSlot>,
    direct_bindings: BTreeSet<String>,
    provisional_local_bindings: BTreeMap<String, PathBuf>,
    binding_library_identities: BTreeMap<String, LibraryIdentityKey>,
    installed_library_identities: BTreeSet<LibraryIdentityKey>,
    visited_transitive_local: BTreeSet<PathBuf>,
    reexported_bindings: BTreeSet<String>,
    template_mounts: BTreeMap<String, TemplateMountBinding>,
    shadow_probe_slots: BTreeMap<String, ShadowProbeSlot>,
    unsupported: Vec<UnsupportedSeamReason>,
}

type LibraryIdentityKey = (String, Vec<String>);

impl ContractBuilder {
    fn new(
        package: PackageInstanceId,
        package_root: PathBuf,
        search_roots: Vec<LibrarySearchRootSnapshot>,
        is_test_section: bool,
        self_import_spec: Option<String>,
    ) -> Self {
        Self {
            package,
            package_root,
            search_roots,
            is_test_section,
            self_import_spec,
            namespace_bindings: BTreeMap::new(),
            selective_imports: Vec::new(),
            selective_targets: BTreeMap::new(),
            file_interface_slots: BTreeMap::new(),
            direct_bindings: BTreeSet::new(),
            provisional_local_bindings: BTreeMap::new(),
            binding_library_identities: BTreeMap::new(),
            installed_library_identities: BTreeSet::new(),
            visited_transitive_local: BTreeSet::new(),
            reexported_bindings: BTreeSet::new(),
            template_mounts: BTreeMap::new(),
            shadow_probe_slots: BTreeMap::new(),
            unsupported: Vec::new(),
        }
    }

    fn record_shadow_probes(&mut self, negatives: BTreeMap<String, NegativeLookupRecord>) {
        for (key, record) in negatives {
            if let NegativeLookupRecord::ProviderSlot {
                provider,
                search_root,
                candidate_path,
                present,
            } = record
            {
                self.shadow_probe_slots.insert(
                    key,
                    ShadowProbeSlot {
                        provider,
                        search_root,
                        candidate_path,
                        present,
                    },
                );
            }
        }
    }

    fn local_module_identity(&self, target: &Path) -> Result<LogicalModuleId, StoreContractError> {
        let norm_target = normalize_path(target);
        let rel = relative_to_root_or_normalized(&self.package_root, &norm_target);
        LogicalModuleId::new(self.package.clone(), normalize_rel_or_keep(&rel))
    }

    fn resolve_template_target(
        &mut self,
        spec: &PackageSpec,
        alias: &str,
        target_path: &Path,
        specifier: &str,
    ) -> Result<Option<ContractTargetIdentity>, StoreContractError> {
        let Some(template_root_raw) = spec.templates.get(alias) else {
            self.unsupported
                .push(UnsupportedSeamReason::TemplateRootMissing {
                    alias: alias.to_owned(),
                    specifier: specifier.to_owned(),
                });
            return Ok(None);
        };
        let norm_root = normalize_path(template_root_raw);
        let norm_target = normalize_path(target_path);
        let root_str = normalize_display_path(&norm_root);
        let rel_path =
            normalize_rel_or_keep(&relative_to_root_or_normalized(&norm_root, &norm_target));

        let (mount_pkg, module) = if norm_target.starts_with(&self.package_root) {
            let local_mod = self.local_module_identity(&norm_target)?;
            (self.package.clone(), local_mod)
        } else {
            let pkg = PackageInstanceId::new(
                format!("template:{alias}"),
                "0.0.0",
                format!("template:{root_str}"),
            )?;
            let mod_id = LogicalModuleId::new(pkg.clone(), rel_path.clone())?;
            (pkg, mod_id)
        };

        self.template_mounts.insert(
            alias.to_owned(),
            TemplateMountBinding {
                alias: alias.to_owned(),
                root_path: root_str.clone(),
                package: mount_pkg,
            },
        );
        Ok(Some(ContractTargetIdentity::TemplateModule {
            alias: alias.to_owned(),
            template_root: root_str,
            relative_path: rel_path,
            module,
        }))
    }

    fn resolve_library_target(
        &mut self,
        resolver: &LibraryResolver,
        module: &ResolvedLibraryModule,
        specifier: &str,
    ) -> Result<Option<ContractTargetIdentity>, StoreContractError> {
        let provider = module.package.clone();
        let locked = resolver.locked_packages();
        let mut negatives = BTreeMap::new();

        let (package, root_path, resolution_rank, resolution_source) =
            if let Some((lock_key, pkg)) = locked
                .get_key_value(&provider)
                .or_else(|| locked.get_key_value(&module.import_provider))
            {
                let root = normalize_path(&pkg.interface_root);
                let pkg_id = PackageInstanceId::new(
                    pkg.name.clone(),
                    pkg.version.clone(),
                    format!("locked:{lock_key}"),
                )?;
                (pkg_id, root, 0, format!("locked:{lock_key}"))
            } else {
                let (rank, source_label, found_root) =
                    locate_library_resolution_source(&provider, &self.search_roots, &mut negatives);
                let Some(root) = found_root else {
                    self.record_shadow_probes(negatives);
                    self.unsupported
                        .push(UnsupportedSeamReason::ExternalLibraryRootUnknown {
                            provider,
                            specifier: specifier.to_owned(),
                        });
                    return Ok(None);
                };
                let manifest_path = root.join(MANIFEST_FILE);
                let (pkg_name, pkg_version) = if manifest_path.is_file()
                    && let Ok(parsed) = crate::manifest::read_manifest(&manifest_path)
                {
                    (parsed.package.name, parsed.package.version)
                } else {
                    (provider.clone(), "0.0.0".to_owned())
                };
                let pkg_id = PackageInstanceId::new(pkg_name, pkg_version, source_label.clone())?;
                (pkg_id, root, rank, source_label)
            };
        self.record_shadow_probes(negatives);

        let interface_abs = normalize_path(&module.interface_path);
        let rel_raw = relative_to_root_or_normalized(&root_path, &interface_abs);
        let interface_rel_path = normalize_source_path(&rel_raw)
            .unwrap_or_else(|_| format!("{}.fab", module.module_path.join("/")));
        let module_id = LogicalModuleId::new(package.clone(), interface_rel_path.clone())?;

        Ok(Some(ContractTargetIdentity::LibraryModule {
            package,
            provider,
            import_provider: module.import_provider.clone(),
            module_path: module.module_path.clone(),
            interface_rel_path,
            module: module_id,
            resolution_rank,
            resolution_source,
        }))
    }

    fn record_direct_namespace_binding(&mut self, binding: ResolvedNamespaceBinding) {
        if let Some(existing) = self.namespace_bindings.get(&binding.contract_key)
            && existing.target != binding.target
        {
            self.unsupported
                .push(UnsupportedSeamReason::AmbiguousBinding {
                    binding: binding.contract_key.clone(),
                    first_target: existing.target.canonical_label(),
                    second_target: binding.target.canonical_label(),
                });
            return;
        }
        if binding.visibility == ImportReexportVisibility::Public {
            self.reexported_bindings
                .insert(binding.contract_key.clone());
        }
        self.direct_bindings.insert(binding.contract_key.clone());
        self.namespace_bindings
            .insert(binding.contract_key.clone(), binding);
    }

    fn record_direct_selective(&mut self, record: SelectiveImportRecord) {
        if let Some(existing_target) = self.selective_targets.get(&record.specifier)
            && existing_target != &record.target
        {
            self.unsupported
                .push(UnsupportedSeamReason::AmbiguousBinding {
                    binding: record.specifier.clone(),
                    first_target: existing_target.canonical_label(),
                    second_target: record.target.canonical_label(),
                });
            return;
        }
        self.selective_targets
            .insert(record.specifier.clone(), record.target.clone());
        if record.visibility == ImportReexportVisibility::Public {
            self.reexported_bindings.insert(record.specifier.clone());
        }
        self.selective_imports.push(record);
    }

    fn displace_library_slot_for_owner(&mut self, binding: &str) {
        let Some(identity) = self.binding_library_identities.remove(binding) else {
            return;
        };
        let Some(mut slot) = self.file_interface_slots.remove(binding) else {
            return;
        };
        let inert_key = format!("{}/{}", identity.0, identity.1.join("/"));
        if !self.file_interface_slots.contains_key(&inert_key) {
            slot.slot_key.clone_from(&inert_key);
            slot.parked_nonbinding = true;
            self.file_interface_slots.insert(inert_key, slot);
        }
    }

    fn park_local_under_nonbinding_key(
        &mut self,
        path: &Path,
        origin: ContractEdgeOrigin,
        target: ContractTargetIdentity,
    ) {
        let key = normalize_display_path(path);
        self.file_interface_slots
            .entry(key.clone())
            .or_insert(FileInterfaceSlot {
                slot_key: key,
                origin,
                access_seam: ContractAccessSeam::SamePackage,
                target,
                parked_nonbinding: true,
            });
    }

    fn install_direct_local_slot(
        &mut self,
        binding: &str,
        origin: ContractEdgeOrigin,
        target: ContractTargetIdentity,
    ) {
        self.provisional_local_bindings.remove(binding);
        self.displace_library_slot_for_owner(binding);
        self.direct_bindings.insert(binding.to_owned());
        self.file_interface_slots.insert(
            binding.to_owned(),
            FileInterfaceSlot {
                slot_key: binding.to_owned(),
                origin,
                access_seam: ContractAccessSeam::SamePackage,
                target,
                parked_nonbinding: false,
            },
        );
    }

    fn install_direct_library_slot(
        &mut self,
        binding: &str,
        identity: LibraryIdentityKey,
        origin: ContractEdgeOrigin,
        target: ContractTargetIdentity,
    ) {
        if let Some(prev_path) = self.provisional_local_bindings.remove(binding) {
            if let Some(prev_slot) = self.file_interface_slots.remove(binding) {
                self.park_local_under_nonbinding_key(
                    &prev_path,
                    prev_slot.origin,
                    prev_slot.target,
                );
            }
        } else {
            self.displace_library_slot_for_owner(binding);
        }
        self.direct_bindings.insert(binding.to_owned());
        self.installed_library_identities.insert(identity.clone());
        self.binding_library_identities
            .insert(binding.to_owned(), identity);
        self.file_interface_slots.insert(
            binding.to_owned(),
            FileInterfaceSlot {
                slot_key: binding.to_owned(),
                origin,
                access_seam: ContractAccessSeam::CrossPackage,
                target,
                parked_nonbinding: false,
            },
        );
    }

    fn install_closure_library_slot(
        &mut self,
        binding: &str,
        module: &ResolvedLibraryModule,
        target: ContractTargetIdentity,
        origin: ContractEdgeOrigin,
    ) {
        let identity = library_id_key(module);
        if let Some(installed) = self.binding_library_identities.get(binding)
            && installed == &identity
        {
            return;
        }
        if !self.installed_library_identities.insert(identity.clone()) {
            return;
        }
        let (slot_key, parked_nonbinding) = if self.file_interface_slots.contains_key(binding) {
            (
                format!("{}/{}", module.package, module.module_path.join("/")),
                true,
            )
        } else {
            self.binding_library_identities
                .insert(binding.to_owned(), identity);
            (binding.to_owned(), false)
        };
        self.file_interface_slots.insert(
            slot_key.clone(),
            FileInterfaceSlot {
                slot_key,
                origin,
                access_seam: ContractAccessSeam::CrossPackage,
                target,
                parked_nonbinding,
            },
        );
    }
}

fn library_id_key(module: &ResolvedLibraryModule) -> LibraryIdentityKey {
    (module.package.clone(), module.module_path.clone())
}

fn record_frontmatter_route_seam(file: &PackageFile, unsupported: &mut Vec<UnsupportedSeamReason>) {
    if let Some(routes_res) = file
        .frontmatter
        .as_ref()
        .and_then(radix_module::driver::FileFrontmatter::routes_result)
    {
        let count = match routes_res {
            Ok(map) => map.len(),
            Err(_) => 1,
        };
        unsupported.push(UnsupportedSeamReason::CustomFrontmatterRoutes { count });
    }
}

fn build_test_self_import(
    package: &PackageInstanceId,
    package_root: &Path,
    companion_program_path: Option<&Path>,
    self_import_spec: Option<&str>,
    export_surfaces_by_path: &BTreeMap<PathBuf, BTreeMap<String, VisibilityTier>>,
) -> Result<Option<TestSelfImportContract>, StoreContractError> {
    let Some(specifier) = self_import_spec else {
        return Ok(None);
    };
    let companion_target = match companion_program_path {
        Some(path) => {
            let norm = normalize_path(path);
            let rel = relative_to_root_or_normalized(package_root, &norm);
            let mod_id = LogicalModuleId::new(package.clone(), normalize_rel_or_keep(&rel))?;
            Some(ContractTargetIdentity::LocalModule { module: mod_id })
        }
        None => None,
    };
    let exported_names = companion_program_path
        .and_then(|path| export_surfaces_by_path.get(path))
        .map(|surface| surface.keys().cloned().collect())
        .unwrap_or_default();
    Ok(Some(TestSelfImportContract {
        specifier: specifier.to_owned(),
        companion_target,
        exported_names,
    }))
}

fn capture_direct_imports(
    ctx: &mut ImportContractCaptureContext<'_>,
    builder: &mut ContractBuilder,
) -> Result<(), ImportContractError> {
    for stmt in &ctx.file.program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        let specifier = ctx.file.interner.resolve(decl.path).to_owned();
        if let Some(target_ident) = &decl.target {
            builder
                .unsupported
                .push(UnsupportedSeamReason::TargetNativeImport {
                    target: ctx.file.interner.resolve(target_ident.name).to_owned(),
                    specifier,
                });
            continue;
        }

        let contract_key = import_contract_key(&ctx.file.interner, decl);
        let binding_form = build_binding_form(
            &ctx.file.interner,
            decl,
            ctx.file.default_import_names.get(&specifier),
        );
        let visibility = ImportReexportVisibility::from_syntax(decl.visibility);
        let is_self_import = builder.is_test_section
            && builder.self_import_spec.as_deref() == Some(specifier.as_str())
            && matches!(decl.kind, ImportKind::Selective { .. });
        let origin = if is_self_import {
            ContractEdgeOrigin::TestSelfImport
        } else {
            ContractEdgeOrigin::DirectImport
        };

        let resolution = resolve_import(ctx.spec, ctx.library_resolver, &ctx.file.path, &specifier);
        match resolution {
            ImportResolution::Local(target_path) => {
                if !target_path.exists() && !ctx.files_by_path.contains_key(&target_path) {
                    builder
                        .unsupported
                        .push(UnsupportedSeamReason::MissingTargetFile {
                            specifier,
                            path: normalize_display_path(&target_path),
                        });
                    continue;
                }
                let mod_id = builder.local_module_identity(&target_path)?;
                let target = ContractTargetIdentity::LocalModule {
                    module: mod_id.clone(),
                };
                let exported_surface =
                    surface_from_map(ctx.export_surfaces_by_path.get(&target_path));
                let declaration_inventory =
                    surface_from_map(ctx.declaration_surfaces_by_path.get(&target_path));
                record_resolved_direct_edge(
                    builder,
                    decl,
                    contract_key,
                    origin,
                    specifier,
                    binding_form,
                    visibility,
                    ContractAccessSeam::SamePackage,
                    target,
                    exported_surface,
                    declaration_inventory,
                );
                capture_transitive_local_slots(ctx, builder, &target_path, &mod_id)?;
            }
            ImportResolution::Template { alias, path } => {
                if !path.exists() && !ctx.files_by_path.contains_key(&path) {
                    builder
                        .unsupported
                        .push(UnsupportedSeamReason::MissingTargetFile {
                            specifier,
                            path: normalize_display_path(&path),
                        });
                    continue;
                }
                let Some(target) =
                    builder.resolve_template_target(ctx.spec, &alias, &path, &specifier)?
                else {
                    continue;
                };
                let via_module = target.logical_module().clone();
                let exported_surface = surface_from_map(ctx.export_surfaces_by_path.get(&path));
                let declaration_inventory =
                    surface_from_map(ctx.declaration_surfaces_by_path.get(&path));
                record_resolved_direct_edge(
                    builder,
                    decl,
                    contract_key,
                    origin,
                    specifier,
                    binding_form,
                    visibility,
                    ContractAccessSeam::SamePackage,
                    target,
                    exported_surface,
                    declaration_inventory,
                );
                capture_transitive_local_slots(ctx, builder, &path, &via_module)?;
            }
            ImportResolution::Library(module) => {
                let Some(import_binding) =
                    library_import_binding(&ctx.file.interner, decl, module.clone())
                else {
                    builder
                        .unsupported
                        .push(UnsupportedSeamReason::MissingLibraryIdentity {
                            binding: contract_key,
                            specifier,
                        });
                    continue;
                };
                let Some(target) =
                    builder.resolve_library_target(ctx.library_resolver, &module, &specifier)?
                else {
                    continue;
                };
                let exported_surface = match library_interface_export_surface(
                    &import_binding,
                    ctx.library_resolver,
                    ctx.library_cache,
                ) {
                    Ok(map) => convert_visibility_map(&map),
                    Err(diag) => {
                        builder
                            .unsupported
                            .push(UnsupportedSeamReason::UnresolvedImport {
                                specifier,
                                reason: diag.issue().unwrap_or("library_export_error").to_owned(),
                            });
                        continue;
                    }
                };
                let declaration_inventory = match library_interface_declaration_surface(
                    &import_binding,
                    ctx.library_resolver,
                    ctx.library_cache,
                ) {
                    Ok(map) => convert_visibility_map(&map),
                    Err(diag) => {
                        builder
                            .unsupported
                            .push(UnsupportedSeamReason::UnresolvedImport {
                                specifier,
                                reason: diag
                                    .issue()
                                    .unwrap_or("library_declaration_error")
                                    .to_owned(),
                            });
                        continue;
                    }
                };
                let identity = library_id_key(&module);
                if matches!(decl.kind, ImportKind::Selective { .. }) {
                    if let ImportBindingForm::Selective { members } = binding_form.clone() {
                        builder.record_direct_selective(SelectiveImportRecord {
                            specifier: specifier.clone(),
                            origin: origin.clone(),
                            visibility,
                            access_seam: ContractAccessSeam::CrossPackage,
                            target: target.clone(),
                            members,
                            exported_surface: exported_surface.clone(),
                            declaration_inventory: declaration_inventory.clone(),
                        });
                    }
                }
                builder.install_direct_library_slot(
                    &contract_key,
                    identity,
                    origin.clone(),
                    target.clone(),
                );
                builder.record_direct_namespace_binding(ResolvedNamespaceBinding {
                    contract_key,
                    origin,
                    specifier,
                    binding_form,
                    visibility,
                    access_seam: ContractAccessSeam::CrossPackage,
                    target,
                    exported_surface,
                    declaration_inventory,
                });
            }
            ImportResolution::Unsupported => {
                record_absent_library_probes_for_specifier(
                    ctx.library_resolver,
                    &specifier,
                    builder,
                );
                builder
                    .unsupported
                    .push(UnsupportedSeamReason::UnresolvedImport {
                        specifier,
                        reason: "unsupported".to_owned(),
                    });
            }
            ImportResolution::Error(diag) => {
                record_absent_library_probes_for_specifier(
                    ctx.library_resolver,
                    &specifier,
                    builder,
                );
                builder
                    .unsupported
                    .push(UnsupportedSeamReason::UnresolvedImport {
                        specifier,
                        reason: diag.issue().unwrap_or("error").to_owned(),
                    });
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_resolved_direct_edge(
    builder: &mut ContractBuilder,
    decl: &ImportDecl,
    contract_key: String,
    origin: ContractEdgeOrigin,
    specifier: String,
    binding_form: ImportBindingForm,
    visibility: ImportReexportVisibility,
    access_seam: ContractAccessSeam,
    target: ContractTargetIdentity,
    exported_surface: BTreeMap<String, ContractVisibilityTier>,
    declaration_inventory: BTreeMap<String, ContractVisibilityTier>,
) {
    if matches!(decl.kind, ImportKind::Selective { .. })
        && let ImportBindingForm::Selective { members } = binding_form.clone()
    {
        builder.record_direct_selective(SelectiveImportRecord {
            specifier: specifier.clone(),
            origin: origin.clone(),
            visibility,
            access_seam,
            target: target.clone(),
            members,
            exported_surface: exported_surface.clone(),
            declaration_inventory: declaration_inventory.clone(),
        });
    }
    builder.install_direct_local_slot(&contract_key, origin.clone(), target.clone());
    builder.record_direct_namespace_binding(ResolvedNamespaceBinding {
        contract_key,
        origin,
        specifier,
        binding_form,
        visibility,
        access_seam,
        target,
        exported_surface,
        declaration_inventory,
    });
}

fn capture_transitive_local_slots(
    ctx: &mut ImportContractCaptureContext<'_>,
    builder: &mut ContractBuilder,
    target_path: &Path,
    via_module: &LogicalModuleId,
) -> Result<(), ImportContractError> {
    let Some(target_file) = ctx.files_by_path.get(target_path).copied() else {
        return Ok(());
    };
    for stmt in &target_file.program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            continue;
        }
        let binding = import_contract_key(&target_file.interner, decl);
        let import_path = target_file.interner.resolve(decl.path).to_owned();
        let (inner, inner_target) = match resolve_import(
            ctx.spec,
            ctx.library_resolver,
            &target_file.path,
            &import_path,
        ) {
            ImportResolution::Local(inner) => {
                if !builder.visited_transitive_local.insert(inner.clone()) {
                    continue;
                }
                let norm_inner = normalize_path(&inner);
                let target = if norm_inner.starts_with(&builder.package_root) {
                    let inner_mod = builder.local_module_identity(&inner)?;
                    ContractTargetIdentity::LocalModule { module: inner_mod }
                } else if let Some((alias, _)) = ctx
                    .spec
                    .templates
                    .iter()
                    .find(|(_, root)| norm_inner.starts_with(normalize_path(root)))
                {
                    let Some(tpl_target) =
                        builder.resolve_template_target(ctx.spec, alias, &inner, &import_path)?
                    else {
                        continue;
                    };
                    tpl_target
                } else {
                    let inner_mod = builder.local_module_identity(&inner)?;
                    ContractTargetIdentity::LocalModule { module: inner_mod }
                };
                (inner, target)
            }
            ImportResolution::Template { alias, path: inner } => {
                if !builder.visited_transitive_local.insert(inner.clone()) {
                    continue;
                }
                let Some(tpl_target) =
                    builder.resolve_template_target(ctx.spec, &alias, &inner, &import_path)?
                else {
                    continue;
                };
                (inner, tpl_target)
            }
            ImportResolution::Library(module) => {
                if let Some(target) =
                    builder.resolve_library_target(ctx.library_resolver, &module, &import_path)?
                {
                    builder.install_closure_library_slot(
                        &binding,
                        &module,
                        target,
                        ContractEdgeOrigin::ExpandedLibraryClosure,
                    );
                }
                continue;
            }
            ImportResolution::Unsupported | ImportResolution::Error(_) => continue,
        };
        let next_via_module = inner_target.logical_module().clone();
        let origin = ContractEdgeOrigin::TransitiveLocalNominal {
            via_module: via_module.clone(),
            producer_binding: binding.clone(),
        };
        if builder.direct_bindings.contains(&binding) {
            let same_target = builder
                .file_interface_slots
                .get(&binding)
                .is_some_and(|existing| existing.target == inner_target);
            if !same_target {
                builder.park_local_under_nonbinding_key(&inner, origin, inner_target);
            }
        } else if builder.binding_library_identities.contains_key(&binding) {
            builder.displace_library_slot_for_owner(&binding);
            builder.file_interface_slots.insert(
                binding.clone(),
                FileInterfaceSlot {
                    slot_key: binding.clone(),
                    origin,
                    access_seam: ContractAccessSeam::SamePackage,
                    target: inner_target,
                    parked_nonbinding: false,
                },
            );
            builder
                .provisional_local_bindings
                .insert(binding, inner.clone());
        } else if !builder.file_interface_slots.contains_key(&binding) {
            builder.file_interface_slots.insert(
                binding.clone(),
                FileInterfaceSlot {
                    slot_key: binding.clone(),
                    origin,
                    access_seam: ContractAccessSeam::SamePackage,
                    target: inner_target,
                    parked_nonbinding: false,
                },
            );
            builder
                .provisional_local_bindings
                .insert(binding, inner.clone());
        }
        capture_transitive_local_slots(ctx, builder, &inner, &next_via_module)?;
    }
    for import in &target_file.expanded_library_imports {
        let specifier = format!(
            "{}:{}",
            import.module.package,
            import.module.module_path.join("/")
        );
        if let Some(target) =
            builder.resolve_library_target(ctx.library_resolver, &import.module, &specifier)?
        {
            builder.install_closure_library_slot(
                &import.binding,
                &import.module,
                target,
                ContractEdgeOrigin::ExpandedLibraryClosure,
            );
        }
    }
    Ok(())
}

fn capture_expanded_library_closure(
    ctx: &mut ImportContractCaptureContext<'_>,
    builder: &mut ContractBuilder,
) -> Result<(), ImportContractError> {
    for import in &ctx.file.expanded_library_imports {
        let specifier = format!(
            "{}:{}",
            import.module.package,
            import.module.module_path.join("/")
        );
        let Some(target) =
            builder.resolve_library_target(ctx.library_resolver, &import.module, &specifier)?
        else {
            continue;
        };
        builder.install_closure_library_slot(
            &import.binding,
            &import.module,
            target.clone(),
            ContractEdgeOrigin::ExpandedLibraryClosure,
        );
        if builder.direct_bindings.contains(&import.binding) {
            continue;
        }
        let exported_surface =
            match library_interface_export_surface(import, ctx.library_resolver, ctx.library_cache)
            {
                Ok(map) => convert_visibility_map(&map),
                Err(diag) => {
                    builder
                        .unsupported
                        .push(UnsupportedSeamReason::UnresolvedImport {
                            specifier,
                            reason: diag.issue().unwrap_or("closure_export_error").to_owned(),
                        });
                    continue;
                }
            };
        let declaration_inventory = match library_interface_declaration_surface(
            import,
            ctx.library_resolver,
            ctx.library_cache,
        ) {
            Ok(map) => convert_visibility_map(&map),
            Err(diag) => {
                builder
                    .unsupported
                    .push(UnsupportedSeamReason::UnresolvedImport {
                        specifier,
                        reason: diag
                            .issue()
                            .unwrap_or("closure_declaration_error")
                            .to_owned(),
                    });
                continue;
            }
        };
        builder
            .namespace_bindings
            .entry(import.binding.clone())
            .or_insert(ResolvedNamespaceBinding {
                contract_key: import.binding.clone(),
                origin: ContractEdgeOrigin::ExpandedLibraryClosure,
                specifier,
                binding_form: ImportBindingForm::Implicit {
                    label: "expanded_library_closure".to_owned(),
                },
                visibility: ImportReexportVisibility::from_syntax(import.visibility),
                access_seam: ContractAccessSeam::CrossPackage,
                target,
                exported_surface,
                declaration_inventory,
            });
    }
    Ok(())
}

fn capture_implicit_console(
    ctx: &mut ImportContractCaptureContext<'_>,
    builder: &mut ContractBuilder,
) -> Result<Option<ImplicitConsoleContract>, ImportContractError> {
    if deprecated_io::required(&ctx.file.program, &ctx.file.interner).is_none() {
        return Ok(None);
    }
    let console_spec = deprecated_io::CONSOLE;
    let module = match ctx.library_resolver.resolve(console_spec) {
        Ok(Some(module)) => module,
        Ok(None) => {
            record_absent_library_probes_for_specifier(ctx.library_resolver, console_spec, builder);
            builder
                .unsupported
                .push(UnsupportedSeamReason::MissingTargetFile {
                    specifier: console_spec.to_owned(),
                    path: console_spec.to_owned(),
                });
            return Ok(None);
        }
        Err(err) => {
            record_absent_library_probes_for_specifier(ctx.library_resolver, console_spec, builder);
            builder
                .unsupported
                .push(UnsupportedSeamReason::UnresolvedImport {
                    specifier: console_spec.to_owned(),
                    reason: format!("{err:?}"),
                });
            return Ok(None);
        }
    };
    let Some(target) =
        builder.resolve_library_target(ctx.library_resolver, &module, console_spec)?
    else {
        return Ok(None);
    };
    let console_binding = LibraryImportBinding {
        binding: console_spec.to_owned(),
        selective: false,
        visibility: Visibility::Private,
        import_span: radix_module::lexer::Span::default(),
        module: module.clone(),
    };
    let mut closure_diags = Vec::new();
    let closure = expand_library_imports(
        &[console_binding],
        ctx.library_resolver,
        ctx.library_cache,
        &mut closure_diags,
    );
    let mut dependency_slot_keys = BTreeSet::new();
    for dep in closure {
        if dep.module.interface_path == module.interface_path {
            continue;
        }
        let dep_spec = format!(
            "{}:{}",
            dep.module.package,
            dep.module.module_path.join("/")
        );
        let Some(dep_target) =
            builder.resolve_library_target(ctx.library_resolver, &dep.module, &dep_spec)?
        else {
            continue;
        };
        let slot_key = format!(
            "{console_spec}/{}:{}",
            dep.module.package,
            dep.module.module_path.join("/")
        );
        dependency_slot_keys.insert(slot_key.clone());
        builder.file_interface_slots.insert(
            slot_key.clone(),
            FileInterfaceSlot {
                slot_key,
                origin: ContractEdgeOrigin::ImplicitConsole,
                access_seam: ContractAccessSeam::CrossPackage,
                target: dep_target,
                parked_nonbinding: true,
            },
        );
    }
    builder.file_interface_slots.insert(
        console_spec.to_owned(),
        FileInterfaceSlot {
            slot_key: console_spec.to_owned(),
            origin: ContractEdgeOrigin::ImplicitConsole,
            access_seam: ContractAccessSeam::CrossPackage,
            target: target.clone(),
            parked_nonbinding: false,
        },
    );
    Ok(Some(ImplicitConsoleContract {
        specifier: console_spec.to_owned(),
        target,
        dependency_slot_keys,
    }))
}

fn record_absent_library_probes_for_specifier(
    resolver: &LibraryResolver,
    specifier: &str,
    builder: &mut ContractBuilder,
) {
    if let Some((raw_provider, _)) = specifier.split_once(':') {
        let canonical = resolve_canonical_provider(resolver, raw_provider);
        let mut negatives = BTreeMap::new();
        record_all_library_absent_slots(&canonical, &builder.search_roots, &mut negatives);
        builder.record_shadow_probes(negatives);
    }
}

fn import_contract_key(interner: &Interner, decl: &ImportDecl) -> String {
    match &decl.kind {
        ImportKind::Named { name, alias, .. } => interner
            .resolve(alias.as_ref().unwrap_or(name).name)
            .to_owned(),
        ImportKind::Wildcard { alias } => interner.resolve(alias.name).to_owned(),
        ImportKind::Selective { .. } => interner.resolve(decl.path).to_owned(),
    }
}

fn build_binding_form(
    interner: &Interner,
    decl: &ImportDecl,
    default_import_name: Option<&String>,
) -> ImportBindingForm {
    match &decl.kind {
        ImportKind::Named {
            name,
            alias,
            inferred,
        } => ImportBindingForm::Named {
            parsed_name: interner.resolve(name.name).to_owned(),
            alias: alias
                .as_ref()
                .map(|ident| interner.resolve(ident.name).to_owned()),
            inferred: *inferred,
            default_import_name: default_import_name.cloned(),
        },
        ImportKind::Wildcard { alias } => ImportBindingForm::Wildcard {
            alias: interner.resolve(alias.name).to_owned(),
        },
        ImportKind::Selective { members } => ImportBindingForm::Selective {
            members: members
                .iter()
                .map(|member| {
                    let exported_name = interner.resolve(member.name.name).to_owned();
                    let local_binding = member.alias.as_ref().map_or_else(
                        || exported_name.clone(),
                        |a| interner.resolve(a.name).to_owned(),
                    );
                    SelectiveBindingRecord {
                        exported_name,
                        local_binding,
                        aliased: member.alias.is_some(),
                    }
                })
                .collect(),
        },
    }
}

fn surface_from_map(
    surface: Option<&BTreeMap<String, VisibilityTier>>,
) -> BTreeMap<String, ContractVisibilityTier> {
    surface.map(convert_visibility_map).unwrap_or_default()
}

fn convert_visibility_map(
    map: &BTreeMap<String, VisibilityTier>,
) -> BTreeMap<String, ContractVisibilityTier> {
    map.iter()
        .map(|(name, tier)| (name.clone(), ContractVisibilityTier::from_semantic(*tier)))
        .collect()
}

fn hash_visibility_map(
    hasher: &mut handroll::Sha256,
    map: &BTreeMap<String, ContractVisibilityTier>,
) {
    hasher.update(&(map.len() as u64).to_be_bytes());
    for (name, tier) in map {
        hash_len_prefixed_str(hasher, name);
        hasher.update(&[tier.tag_byte()]);
    }
}

fn record_unsupported_eligibility(
    source: &str,
    eligibility: &ImportContractEligibility,
    reasons: &mut Vec<ImportContractMismatchReason>,
) {
    if let ImportContractEligibility::Unsupported {
        reasons: unsupported,
    } = eligibility
    {
        reasons.push(ImportContractMismatchReason::UnsupportedSeam {
            source: source.to_owned(),
            reasons: unsupported.clone(),
        });
        for reason in unsupported {
            match reason {
                UnsupportedSeamReason::AmbiguousBinding {
                    binding,
                    first_target,
                    second_target,
                } => reasons.push(ImportContractMismatchReason::AmbiguousEdge {
                    binding: binding.clone(),
                    expected_target: first_target.clone(),
                    found_target: second_target.clone(),
                }),
                UnsupportedSeamReason::MissingTargetFile { specifier, path } => {
                    reasons.push(ImportContractMismatchReason::MissingTarget {
                        binding: specifier.clone(),
                        specifier: specifier.clone(),
                        detail: format!("target path `{path}` was missing"),
                    });
                }
                _ => {}
            }
        }
    }
}

fn diff_namespace_bindings(
    expected: &BTreeMap<String, ResolvedNamespaceBinding>,
    current: &BTreeMap<String, ResolvedNamespaceBinding>,
    reasons: &mut Vec<ImportContractMismatchReason>,
) {
    let keys: BTreeSet<&String> = expected.keys().chain(current.keys()).collect();
    for key in keys {
        match (expected.get(key), current.get(key)) {
            (Some(old), None) => reasons.push(ImportContractMismatchReason::MissingTarget {
                binding: key.clone(),
                specifier: old.specifier.clone(),
                detail: "binding present in persisted contract but missing from fresh resolution"
                    .to_owned(),
            }),
            (None, Some(new)) => {
                reasons.push(ImportContractMismatchReason::TargetIdentityMismatch {
                    binding: key.clone(),
                    expected: "<absent>".to_owned(),
                    found: new.target.canonical_label(),
                })
            }
            (Some(old), Some(new)) => {
                if old.target != new.target {
                    if let (
                        ContractTargetIdentity::LibraryModule {
                            provider: old_provider,
                            resolution_source: old_source,
                            ..
                        },
                        ContractTargetIdentity::LibraryModule {
                            provider: new_provider,
                            resolution_source: new_source,
                            ..
                        },
                    ) = (&old.target, &new.target)
                        && old_provider == new_provider
                        && old_source != new_source
                    {
                        reasons.push(ImportContractMismatchReason::ShadowedLibraryDetected {
                            provider: old_provider.clone(),
                            previous_source: old_source.clone(),
                            shadowing_source: new_source.clone(),
                        });
                    }
                    reasons.push(ImportContractMismatchReason::TargetIdentityMismatch {
                        binding: key.clone(),
                        expected: old.target.canonical_label(),
                        found: new.target.canonical_label(),
                    });
                }
                if old.access_seam != new.access_seam {
                    reasons.push(ImportContractMismatchReason::AccessSeamMismatch {
                        binding: key.clone(),
                        expected: old.access_seam,
                        found: new.access_seam,
                    });
                }
                if old.visibility != new.visibility {
                    reasons.push(ImportContractMismatchReason::VisibilityMismatch {
                        binding: key.clone(),
                        expected: old.visibility,
                        found: new.visibility,
                    });
                }
                if old.binding_form != new.binding_form {
                    reasons.push(ImportContractMismatchReason::BindingFormMismatch {
                        binding: key.clone(),
                        detail: "binding form, alias, or default import name changed".to_owned(),
                    });
                }
                if old.exported_surface != new.exported_surface {
                    reasons.push(ImportContractMismatchReason::ExportSurfaceMismatch {
                        binding: key.clone(),
                        detail: "exported visibility surface changed".to_owned(),
                    });
                }
                if old.declaration_inventory != new.declaration_inventory {
                    reasons.push(ImportContractMismatchReason::DeclarationInventoryMismatch {
                        binding: key.clone(),
                        detail: "declaration inventory changed".to_owned(),
                    });
                }
            }
            (None, None) => {}
        }
    }
}

fn diff_file_interface_slots(
    expected: &BTreeMap<String, FileInterfaceSlot>,
    current: &BTreeMap<String, FileInterfaceSlot>,
    reasons: &mut Vec<ImportContractMismatchReason>,
) {
    let keys: BTreeSet<&String> = expected.keys().chain(current.keys()).collect();
    for key in keys {
        match (expected.get(key), current.get(key)) {
            (Some(_), None) => {
                reasons.push(ImportContractMismatchReason::FileInterfaceSlotMismatch {
                    slot_key: key.clone(),
                    detail: "slot removed in fresh resolution".to_owned(),
                });
            }
            (None, Some(_)) => {
                reasons.push(ImportContractMismatchReason::FileInterfaceSlotMismatch {
                    slot_key: key.clone(),
                    detail: "slot added in fresh resolution".to_owned(),
                });
            }
            (Some(old), Some(new)) if old != new => {
                reasons.push(ImportContractMismatchReason::FileInterfaceSlotMismatch {
                    slot_key: key.clone(),
                    detail: format!(
                        "slot changed ({} -> {})",
                        old.target.canonical_label(),
                        new.target.canonical_label()
                    ),
                });
            }
            _ => {}
        }
    }
}

fn diff_template_mounts(
    expected: &BTreeMap<String, TemplateMountBinding>,
    current: &BTreeMap<String, TemplateMountBinding>,
    reasons: &mut Vec<ImportContractMismatchReason>,
) {
    let keys: BTreeSet<&String> = expected.keys().chain(current.keys()).collect();
    for alias in keys {
        match (expected.get(alias), current.get(alias)) {
            (Some(_), None) => reasons.push(ImportContractMismatchReason::TemplateMountMismatch {
                alias: alias.clone(),
                detail: "template mount removed".to_owned(),
            }),
            (None, Some(_)) => reasons.push(ImportContractMismatchReason::TemplateMountMismatch {
                alias: alias.clone(),
                detail: "template mount added".to_owned(),
            }),
            (Some(old), Some(new)) if old != new => {
                reasons.push(ImportContractMismatchReason::TemplateMountMismatch {
                    alias: alias.clone(),
                    detail: format!(
                        "template root changed (`{}` -> `{}`)",
                        old.root_path, new.root_path
                    ),
                });
            }
            _ => {}
        }
    }
}

fn diff_shadow_probes(
    expected: &BTreeMap<String, ShadowProbeSlot>,
    current: &BTreeMap<String, ShadowProbeSlot>,
    reasons: &mut Vec<ImportContractMismatchReason>,
) {
    let keys: BTreeSet<&String> = expected.keys().chain(current.keys()).collect();
    for key in keys {
        match (expected.get(key), current.get(key)) {
            (Some(old), None) => reasons.push(ImportContractMismatchReason::ShadowProbeChanged {
                key: key.clone(),
                detail: format!(
                    "higher-precedence slot `{}` is no longer absent",
                    old.candidate_path
                ),
            }),
            (None, Some(new)) => reasons.push(ImportContractMismatchReason::ShadowProbeChanged {
                key: key.clone(),
                detail: format!("new probe slot recorded at `{}`", new.candidate_path),
            }),
            (Some(old), Some(new)) if old != new => {
                reasons.push(ImportContractMismatchReason::ShadowProbeChanged {
                    key: key.clone(),
                    detail: format!(
                        "probe slot `{}` changed presence ({} -> {})",
                        old.candidate_path, old.present, new.present
                    ),
                });
            }
            _ => {}
        }
    }
}

fn compare_surface_maps(
    persisted: &BTreeMap<&str, BTreeMap<String, ContractVisibilityTier>>,
    live: &BTreeMap<&str, BTreeMap<String, ContractVisibilityTier>>,
    is_export_surface: bool,
    reasons: &mut Vec<ImportContractMismatchReason>,
) {
    let keys: BTreeSet<&str> = persisted.keys().chain(live.keys()).copied().collect();
    for key in keys {
        if persisted.get(key) != live.get(key) {
            if is_export_surface {
                reasons.push(ImportContractMismatchReason::ExportSurfaceMismatch {
                    binding: key.to_owned(),
                    detail: "exported surface differs from live ModuleImportContract".to_owned(),
                });
            } else {
                reasons.push(ImportContractMismatchReason::DeclarationInventoryMismatch {
                    binding: key.to_owned(),
                    detail: "declaration inventory differs from live ModuleImportContract"
                        .to_owned(),
                });
            }
        }
    }
}

#[cfg(test)]
#[path = "import_contract_test.rs"]
mod import_contract_test;
