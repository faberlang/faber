//! Bridge between internal IR cache relocation records (`#340`) and package-scoped
//! `radix-hir-fhir` integrity validation (`#341`).
//!
//! Resolves an [`ImportedReferenceTable`] against a selected [`ProviderExportMap`], fails closed
//! on any missing, swapped, ambiguous, colliding, stale, or unidentifiable target, translates
//! every verified `DefId` binding into a [`radix_hir_fhir::ExternalDefinitionMap`], and validates
//! the consumer artifact or S-expression envelope without relaxing standalone validation.
//!
//! Numeric IDs from distinct providers are never merged into one integer namespace: the returned
//! [`ValidatedExternalDefs::resolution`] preserves `(provider_package, provider_module, id_space,
//! provider_local_id)` per consumer-local reference.

use std::collections::BTreeMap;
use std::fmt;

use radix_hir_fhir::{
    ExternalDefExpectation, ExternalDefKind, ExternalDefinitionMap, HirArtifact, HirArtifactError,
    decode_sexp_with_external_defs, validate_hir_artifact_with_external_defs,
};
use radix_types::DefId;

use super::identity::LogicalModuleId;
use super::relocation::{
    ConsumerRefId, ImportedReferenceTable, LocalIdSpace, ProviderExportEntry, ProviderExportMap,
    ReferenceBindingMode, RelocationDeclKind, RelocationError, RelocationMissReason,
    RelocationResolution, ResolvedReference, resolve_relocations,
};

/// Typed fail-closed error returned when bridging relocation records into package-scoped HIR
/// integrity validation.
#[derive(Debug)]
pub enum ExternalDefValidationError {
    /// The relocation table itself failed structural, version, or integrity-digest validation.
    Relocation(RelocationError),
    /// One or more imported references failed relocation resolution (missing, swapped, ambiguous,
    /// colliding, stale, kind-mismatched, or unidentifiable synthetic target).
    IncompleteRelocation {
        /// Fail-closed miss reasons keyed by consumer-local reference coordinate.
        misses: BTreeMap<ConsumerRefId, RelocationMissReason>,
    },
    /// An exact-snapshot `DefId` matched the snapshot digest and local ID set, but had no
    /// [`ProviderExportEntry`] from which to establish its expected declaration kind.
    MissingExactSnapshotExport {
        /// Consumer-local `DefId` reference being validated.
        consumer_ref: ConsumerRefId,
        /// Owning provider logical module.
        provider_module: LogicalModuleId,
        /// Provider-local numeric `DefId` inside the pinned snapshot.
        provider_local_id: u32,
    },
    /// An exact-snapshot `DefId` matched multiple [`ProviderExportEntry`] rows in one snapshot.
    AmbiguousExactSnapshotExport {
        /// Consumer-local `DefId` reference being validated.
        consumer_ref: ConsumerRefId,
        /// Owning provider logical module.
        provider_module: LogicalModuleId,
        /// Provider-local numeric `DefId` inside the pinned snapshot.
        provider_local_id: u32,
        /// Number of conflicting export rows observed.
        match_count: usize,
    },
    /// Constructing or validating the [`ExternalDefinitionMap`] failed.
    InvalidExternalDefMap(HirArtifactError),
    /// Package-scoped validation of the consumer [`HirArtifact`] or S-expression document failed.
    ArtifactValidation(HirArtifactError),
}

impl fmt::Display for ExternalDefValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Relocation(err) => write!(f, "relocation validation error: {err}"),
            Self::IncompleteRelocation { misses } => write!(
                f,
                "incomplete relocation resolution: {} unresolved reference(s)",
                misses.len()
            ),
            Self::MissingExactSnapshotExport {
                consumer_ref,
                provider_module,
                provider_local_id,
            } => write!(
                f,
                "exact-snapshot reference `{}` -> `{}` def_id:{provider_local_id} has no export entry to verify its declaration kind",
                consumer_ref.canonical_label(),
                provider_module.canonical_label(),
            ),
            Self::AmbiguousExactSnapshotExport {
                consumer_ref,
                provider_module,
                provider_local_id,
                match_count,
            } => write!(
                f,
                "exact-snapshot reference `{}` -> `{}` def_id:{provider_local_id} matched {match_count} conflicting export entries",
                consumer_ref.canonical_label(),
                provider_module.canonical_label(),
            ),
            Self::InvalidExternalDefMap(err) => {
                write!(f, "invalid external definition map: {err}")
            }
            Self::ArtifactValidation(err) => {
                write!(f, "package-scoped HIR validation failed: {err}")
            }
        }
    }
}

impl std::error::Error for ExternalDefValidationError {}

impl From<RelocationError> for ExternalDefValidationError {
    fn from(value: RelocationError) -> Self {
        Self::Relocation(value)
    }
}

/// Verified relocation resolution paired with the derived [`ExternalDefinitionMap`] for a single
/// consumer module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedExternalDefs {
    /// Complete per-reference remap preserving `(provider_package, provider_module, id_space,
    /// provider_local_id)` without flattening distinct provider arenas.
    pub resolution: RelocationResolution,
    /// Consumer-local `DefId -> ExternalDefExpectation` table accepted by package-scoped
    /// `radix-hir-fhir` validation.
    pub external_defs: ExternalDefinitionMap,
}

impl ValidatedExternalDefs {
    /// Look up the verified provider target for a consumer-local reference.
    #[must_use]
    pub fn resolved_target(&self, consumer_ref: ConsumerRefId) -> Option<&ResolvedReference> {
        self.resolution.get(consumer_ref)
    }

    /// Validate an in-memory consumer [`HirArtifact`] against [`Self::external_defs`].
    ///
    /// # Errors
    ///
    /// Returns [`ExternalDefValidationError::ArtifactValidation`] if package-scoped integrity
    /// validation fails.
    pub fn validate_artifact(
        &self,
        artifact: &HirArtifact,
    ) -> Result<(), ExternalDefValidationError> {
        validate_hir_artifact_with_external_defs(artifact, &self.external_defs)
            .map_err(ExternalDefValidationError::ArtifactValidation)
    }

    /// Decode and validate a consumer S-expression envelope against [`Self::external_defs`].
    ///
    /// # Errors
    ///
    /// Returns [`ExternalDefValidationError::ArtifactValidation`] if decoding or package-scoped
    /// integrity validation fails.
    pub fn decode_and_validate_sexp(
        &self,
        text: &str,
    ) -> Result<HirArtifact, ExternalDefValidationError> {
        decode_sexp_with_external_defs(text, &self.external_defs)
            .map_err(ExternalDefValidationError::ArtifactValidation)
    }
}

/// Resolve all recorded imports in `table` against `providers` and build a verified
/// [`ExternalDefinitionMap`] for package-scoped HIR integrity validation.
///
/// Fails closed on any relocation miss, missing exact-snapshot export metadata, ambiguous
/// exact-snapshot export row, or invalid external-definition entry.
///
/// # Errors
///
/// Returns [`ExternalDefValidationError`] when resolution is incomplete or any verified entry
/// cannot be represented safely in [`ExternalDefinitionMap`].
pub fn build_external_definition_map(
    table: &ImportedReferenceTable,
    providers: &ProviderExportMap,
) -> Result<ValidatedExternalDefs, ExternalDefValidationError> {
    let resolution = resolve_relocations(table, providers)?;
    if !resolution.is_complete() {
        return Err(ExternalDefValidationError::IncompleteRelocation {
            misses: resolution.misses,
        });
    }

    let mut external_defs = ExternalDefinitionMap::new();
    for record in &table.records {
        if record.id_space != LocalIdSpace::DefId {
            continue;
        }
        let consumer_ref = record.consumer_ref();
        let (kind, provider_label, target_label) = match &record.binding {
            ReferenceBindingMode::Relocatable(descriptor) => (
                map_decl_kind(descriptor.declaration_kind),
                descriptor.provider_module.canonical_label(),
                descriptor.canonical_label(),
            ),
            ReferenceBindingMode::ExactSnapshot {
                provider_package,
                provider_module,
                provider_local_id,
                ..
            } => {
                let Some(provider) = providers.get(provider_package, provider_module) else {
                    let mut misses = BTreeMap::new();
                    misses.insert(
                        consumer_ref,
                        RelocationMissReason::MissingProvider {
                            provider_package: provider_package.clone(),
                            provider_module: provider_module.clone(),
                        },
                    );
                    return Err(ExternalDefValidationError::IncompleteRelocation { misses });
                };
                let matching: Vec<&ProviderExportEntry> = provider
                    .exports
                    .iter()
                    .filter(|entry| {
                        entry.id_space == LocalIdSpace::DefId
                            && entry.local_id == *provider_local_id
                    })
                    .collect();
                let entry = match matching.as_slice() {
                    [] => {
                        return Err(ExternalDefValidationError::MissingExactSnapshotExport {
                            consumer_ref,
                            provider_module: provider_module.clone(),
                            provider_local_id: *provider_local_id,
                        });
                    }
                    [single] => *single,
                    many => {
                        return Err(ExternalDefValidationError::AmbiguousExactSnapshotExport {
                            consumer_ref,
                            provider_module: provider_module.clone(),
                            provider_local_id: *provider_local_id,
                            match_count: many.len(),
                        });
                    }
                };
                (
                    map_decl_kind(entry.declaration_kind),
                    provider_module.canonical_label(),
                    format_export_target_label(provider_module, entry),
                )
            }
        };

        external_defs
            .insert(
                DefId(record.consumer_local_id),
                ExternalDefExpectation {
                    kind,
                    provider: provider_label,
                    target: target_label,
                },
            )
            .map_err(ExternalDefValidationError::InvalidExternalDefMap)?;
    }

    external_defs
        .validate()
        .map_err(ExternalDefValidationError::InvalidExternalDefMap)?;
    Ok(ValidatedExternalDefs {
        resolution,
        external_defs,
    })
}

/// Resolve `table` against `providers` and validate an in-memory consumer [`HirArtifact`] under
/// package-scoped rules without relaxing standalone validation.
///
/// # Errors
///
/// Returns [`ExternalDefValidationError`] on any relocation failure, invalid external definition
/// entry, kind mismatch, local-declaration collision, or dangling unrecorded reference.
pub fn validate_package_hir_artifact(
    artifact: &HirArtifact,
    table: &ImportedReferenceTable,
    providers: &ProviderExportMap,
) -> Result<ValidatedExternalDefs, ExternalDefValidationError> {
    let validated = build_external_definition_map(table, providers)?;
    validated.validate_artifact(artifact)?;
    Ok(validated)
}

/// Resolve `table` against `providers`, then decode and validate a consumer S-expression envelope
/// under package-scoped rules without relaxing standalone [`radix_hir_fhir::decode_sexp`].
///
/// # Errors
///
/// Returns [`ExternalDefValidationError`] on any relocation failure, header mismatch, decode
/// failure, kind mismatch, local-declaration collision, or dangling unrecorded reference.
pub fn decode_package_hir_sexp(
    text: &str,
    table: &ImportedReferenceTable,
    providers: &ProviderExportMap,
) -> Result<(HirArtifact, ValidatedExternalDefs), ExternalDefValidationError> {
    let validated = build_external_definition_map(table, providers)?;
    let artifact = validated.decode_and_validate_sexp(text)?;
    Ok((artifact, validated))
}

const fn map_decl_kind(kind: RelocationDeclKind) -> ExternalDefKind {
    match kind {
        RelocationDeclKind::Function => ExternalDefKind::Function,
        RelocationDeclKind::Method => ExternalDefKind::Method,
        RelocationDeclKind::Struct => ExternalDefKind::Struct,
        RelocationDeclKind::Enum => ExternalDefKind::Enum,
        RelocationDeclKind::Variant => ExternalDefKind::Variant,
        RelocationDeclKind::Interface => ExternalDefKind::Interface,
        RelocationDeclKind::Space => ExternalDefKind::Space,
        RelocationDeclKind::Axis => ExternalDefKind::Axis,
        RelocationDeclKind::TypeAlias => ExternalDefKind::TypeAlias,
        RelocationDeclKind::Const => ExternalDefKind::Const,
        RelocationDeclKind::Field => ExternalDefKind::Field,
        RelocationDeclKind::Route => ExternalDefKind::Route,
        RelocationDeclKind::Synthetic => ExternalDefKind::Synthetic,
    }
}

fn format_export_target_label(
    provider_module: &LogicalModuleId,
    entry: &ProviderExportEntry,
) -> String {
    let qualified = if entry.owner_path.is_empty() {
        entry.canonical_name.clone()
    } else {
        format!("{}::{}", entry.owner_path.join("::"), entry.canonical_name)
    };
    match &entry.disambiguator {
        Some(disambig) => format!(
            "{}::{}:{}[{disambig}]",
            provider_module.canonical_label(),
            entry.declaration_kind.as_str(),
            qualified
        ),
        None => format!(
            "{}::{}:{}",
            provider_module.canonical_label(),
            entry.declaration_kind.as_str(),
            qualified
        ),
    }
}

#[cfg(test)]
#[path = "hir_validation_test.rs"]
mod hir_validation_test;
