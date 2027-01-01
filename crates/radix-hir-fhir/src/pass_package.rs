//! Authoritative package-generation validation boundary for multi-module HIR pass outputs.
//!
//! Validates an entire proposed package generation (`EmitterPackage` plus per-module candidate
//! [`HirArtifact`] values or `+++ sexp hir` documents) against an immutable checked previous
//! package (`&EmitterPackage`, `&[HirArtifact]`) before any downstream consumer observes any unit.
//!
//! Key invariants enforced atomically across the whole generation:
//! - Both the input package and candidate package envelopes must pass [`EmitterPackage::validate`],
//!   and every unit is validated with C1 ([`crate::pass_result::validate_pass_result`]) and
//!   package-scoped [`ExternalDefinitionMap`] rules before any unit escapes.
//! - Candidate units are matched to the input package by stable module identity
//!   (`effective_unit_id`, `source`, `segments`), rejecting missing, duplicate, added, or
//!   re-identified units regardless of module array order.
//! - Entry module selection (`entry`), module kinds, segments, local dependency graph
//!   (`imports`), provider ownership (`providers`), public interfaces / export signatures,
//!   `source_identity.relative_path`, and package metadata (`manifest`, `device`, `test_focus`)
//!   are preserved across the generation.
//! - Module-local `DefId` / `HirId` namespaces remain strictly per-module (colliding local IDs
//!   across distinct modules are normal and accepted), while cross-module references must match
//!   their owning module's exported definition and remain reachable in the package import graph.
//! - Digests (`source_identity.content_hash` and `EmitterModule::module_digest` when present) are
//!   verified unchanged on identity modules and recomputed deterministically by the host on
//!   validly transformed modules.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::error::Error;
use std::fmt;

use handroll::Sha256;
use radix_hir::HirItemKind;

use crate::artifact::{FileExportSnapshot, HirArtifact, SCHEMA_VERSION};
use crate::emitter_package::{
    EmitterImport, EmitterModule, EmitterPackage, EmitterProvider, is_lower_sha256_hex, safe_path,
};
use crate::error::HirArtifactError;
use crate::loaded::LoadedUnit;
use crate::pass_result::{
    AdmittedPassDelta, PassResultError, PassResultErrorKind, PassResultInput, PassStageContext,
    validate_pass_result,
};
use crate::shape::wire_shape_hash;
use crate::validate::{
    ExternalDefExpectation, ExternalDefKind, ExternalDefinitionMap, validate_hir_artifact,
    validate_hir_artifact_with_external_defs,
};

const PACKAGE_MODULE_DIGEST_DOMAIN_V1: &[u8] = b"faber.hir.pass_package.module_digest.v1\0";

/// Proposed candidate package generation submitted by an in-process or external package pass.
pub struct PassPackageCandidate<'a> {
    /// Proposed package envelope metadata.
    pub package: EmitterPackage,
    /// Candidate module units aligned one-to-one with `package.modules`.
    pub units: Vec<PassResultInput<'a>>,
}

impl<'a> PassPackageCandidate<'a> {
    /// Construct a candidate package from an [`EmitterPackage`] and per-module [`PassResultInput`]s.
    #[must_use]
    pub fn new(package: EmitterPackage, units: Vec<PassResultInput<'a>>) -> Self {
        Self { package, units }
    }

    /// Construct an in-process candidate package from owned [`HirArtifact`] units.
    #[must_use]
    pub fn from_artifacts(package: EmitterPackage, artifacts: Vec<HirArtifact>) -> Self {
        let units = artifacts
            .into_iter()
            .map(PassResultInput::Artifact)
            .collect();
        Self { package, units }
    }

    /// Construct a wire candidate package from raw `+++ sexp hir` / S-expression documents.
    #[must_use]
    pub fn from_sexp_documents(package: EmitterPackage, documents: Vec<&'a str>) -> Self {
        let units = documents.into_iter().map(PassResultInput::Sexp).collect();
        Self { package, units }
    }
}

/// Package-wide admitted semantic delta summary across one validated generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackagePassDelta {
    /// Every unit in the package remained semantically identical to the input generation.
    Identity,
    /// One or more modules carried admitted C1 semantic edits; lists their stable `unit_id`s.
    Transformed {
        /// Ordered `effective_unit_id()` values of modules whose HIR changed.
        edited_modules: Vec<String>,
    },
}

/// One validated module unit in a [`ValidatedPassPackage`].
pub struct ValidatedPassPackageUnit {
    /// Stable module unit identity (`EmitterModule::effective_unit_id()`).
    pub unit_id: String,
    /// Package-relative module source path (`EmitterModule::source`).
    pub source: String,
    /// Validated [`HirArtifact`] with original `relative_path` and host-computed `content_hash`.
    pub artifact: HirArtifact,
    /// Reconstructed [`LoadedUnit`] ready for downstream emission.
    pub loaded: LoadedUnit,
    /// Admitted semantic delta for this module.
    pub delta: AdmittedPassDelta,
}

impl fmt::Debug for ValidatedPassPackageUnit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ValidatedPassPackageUnit")
            .field("unit_id", &self.unit_id)
            .field("source", &self.source)
            .field("source_identity", &self.artifact.source_identity)
            .field("delta", &self.delta)
            .finish_non_exhaustive()
    }
}

/// Atomically validated package generation paired with reconstructed [`LoadedUnit`]s.
pub struct ValidatedPassPackage {
    /// Normalized package envelope in canonical input-package order with fresh host digests.
    pub package: EmitterPackage,
    /// Validated per-module outputs aligned one-to-one with `package.modules`.
    pub units: Vec<ValidatedPassPackageUnit>,
    /// Package-wide delta summary.
    pub delta: PackagePassDelta,
}

impl ValidatedPassPackage {
    /// Look up one validated unit by its stable `effective_unit_id()`.
    #[must_use]
    pub fn unit(&self, unit_id: &str) -> Option<&ValidatedPassPackageUnit> {
        self.units.iter().find(|unit| unit.unit_id == unit_id)
    }

    /// Iterate over validated [`HirArtifact`] values in package module order.
    pub fn artifacts(&self) -> impl Iterator<Item = &HirArtifact> {
        self.units.iter().map(|unit| &unit.artifact)
    }

    /// Iterate over reconstructed [`LoadedUnit`] values in package module order.
    pub fn loaded_units(&self) -> impl Iterator<Item = &LoadedUnit> {
        self.units.iter().map(|unit| &unit.loaded)
    }
}

impl fmt::Debug for ValidatedPassPackage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ValidatedPassPackage")
            .field("entry", &self.package.entry)
            .field("module_count", &self.units.len())
            .field("delta", &self.delta)
            .finish_non_exhaustive()
    }
}

/// Machine-readable classification of package-generation pass validation failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassPackageErrorKind {
    /// Package envelope failed structural [`EmitterPackage::validate`] rules.
    InvalidPackageEnvelope,
    /// Candidate package omitted document/unit outputs or provided mismatched unit counts/framing.
    IncompleteOutput,
    /// Candidate package dropped a module present in the input package.
    MissingUnit,
    /// Candidate package introduced an unknown module not present in the input package.
    AddedUnit,
    /// Candidate package duplicated a module identity, source, segments, or document path.
    DuplicateUnit,
    /// Candidate package mutated a module's `source`, `segments`, `kind`, `owner`, or `unit_id`.
    MutatedModuleIdentity,
    /// Candidate package changed the entry module selection (`entry`).
    MutatedEntrySelection,
    /// Candidate package added, removed, renamed, or redirected local `imports` edges.
    MutatedDependencyGraph,
    /// Candidate package altered external `providers` ownership or visibility metadata.
    MutatedProviderOwnership,
    /// Candidate package altered `manifest`, `device`, or `test_focus` envelope metadata.
    MutatedPackageMetadata,
    /// Stale, forged, or missing `source_identity.content_hash` or `module_digest`.
    DigestViolation,
    /// Forged, missing, duplicate, redirected, or wrong-kind external reference.
    ExternalReferenceViolation,
    /// Changed public interface, export signature, or non-function declaration.
    PublicInterfaceViolation,
    /// Mutated or invalidated dependent analysis/cross-module side table.
    StaleDependentMetadata,
    /// Underlying C1 unit validation or reconstruction failed for another reason.
    UnitValidationFailed,
}

/// Structured package-generation validation failure naming the offending module and stage context.
#[derive(Debug)]
pub struct PassPackageError {
    /// High-level failure category.
    pub kind: PassPackageErrorKind,
    /// Specific tag naming the violated invariant or delta rule.
    pub delta_kind: &'static str,
    /// Stable module identity (`effective_unit_id`) of the offending module, when known.
    pub module_id: Option<String>,
    /// Original `source_identity.relative_path` of the offending module, when known.
    pub source_path: Option<String>,
    /// Optional pipeline stage context.
    pub stage: Option<PassStageContext>,
    /// Human-readable explanation naming the offending module and defect.
    pub detail: String,
    /// Underlying C1 unit pass-result error, when a unit gate failed.
    pub pass_result_error: Option<PassResultError>,
    /// Underlying artifact decode/integrity error, when an artifact gate failed directly.
    pub artifact_error: Option<HirArtifactError>,
}

impl PassPackageError {
    fn new(
        kind: PassPackageErrorKind,
        delta_kind: &'static str,
        module_id: Option<&str>,
        source_path: Option<&str>,
        stage: Option<&PassStageContext>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            delta_kind,
            module_id: module_id.map(str::to_owned),
            source_path: source_path.map(str::to_owned),
            stage: stage.cloned(),
            detail: detail.into(),
            pass_result_error: None,
            artifact_error: None,
        }
    }

    fn from_pass_result(
        module_id: &str,
        stage: Option<&PassStageContext>,
        err: PassResultError,
    ) -> Self {
        let kind = classify_pass_result_error(&err);
        let delta_kind = err.delta_kind;
        let source_path = (!err.source_path.is_empty()).then(|| err.source_path.clone());
        let detail = format!("module `{module_id}` failed validation: {err}");
        Self {
            kind,
            delta_kind,
            module_id: Some(module_id.to_owned()),
            source_path,
            stage: stage.cloned(),
            detail,
            pass_result_error: Some(err),
            artifact_error: None,
        }
    }

    fn from_artifact_error(
        kind: PassPackageErrorKind,
        delta_kind: &'static str,
        module_id: &str,
        source_path: Option<&str>,
        stage: Option<&PassStageContext>,
        err: HirArtifactError,
    ) -> Self {
        let detail = format!("module `{module_id}` failed integrity check: {err}");
        Self {
            kind,
            delta_kind,
            module_id: Some(module_id.to_owned()),
            source_path: source_path.map(str::to_owned),
            stage: stage.cloned(),
            detail,
            pass_result_error: None,
            artifact_error: Some(err),
        }
    }
}

impl fmt::Display for PassPackageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(module_id) = &self.module_id {
            write!(f, "module `{module_id}`")?;
            if let Some(path) = &self.source_path
                && path != module_id
            {
                write!(f, " ({path})")?;
            }
            write!(f, ": ")?;
        } else if let Some(path) = &self.source_path {
            write!(f, "{path}: ")?;
        }
        if let Some(stage) = &self.stage {
            write!(f, "[")?;
            let mut wrote = false;
            if let Some(idx) = stage.stage_index {
                write!(f, "stage {idx}")?;
                wrote = true;
            }
            if let Some(pass) = &stage.requested_pass {
                if wrote {
                    write!(f, " ")?;
                }
                write!(f, "pass `{pass}`")?;
                wrote = true;
            }
            if let Some(provider) = &stage.provider {
                if wrote {
                    write!(f, " via ")?;
                }
                write!(f, "{provider}")?;
            }
            write!(f, "] ")?;
        }
        write!(
            f,
            "package pass rejected ({}): {}",
            self.delta_kind, self.detail
        )
    }
}

impl Error for PassPackageError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        if let Some(err) = &self.pass_result_error {
            return Some(err);
        }
        self.artifact_error
            .as_ref()
            .map(|err| err as &(dyn Error + 'static))
    }
}

fn classify_pass_result_error(err: &PassResultError) -> PassPackageErrorKind {
    match err.kind {
        PassResultErrorKind::InvalidDocumentFraming => PassPackageErrorKind::IncompleteOutput,
        PassResultErrorKind::SourceIdentityViolation if err.delta_kind == "forged_content_hash" => {
            PassPackageErrorKind::DigestViolation
        }
        PassResultErrorKind::ArtifactIntegrity => match &err.artifact_error {
            Some(
                HirArtifactError::MalformedSnapshot {
                    kind: "external definitions",
                    ..
                }
                | HirArtifactError::DanglingIndex { kind: "DefId", .. },
            ) => PassPackageErrorKind::ExternalReferenceViolation,
            _ => PassPackageErrorKind::UnitValidationFailed,
        },
        PassResultErrorKind::DependentFactInvalidated => {
            PassPackageErrorKind::StaleDependentMetadata
        }
        PassResultErrorKind::RetainedFactMutation => match err.delta_kind {
            "mutated_resolver"
            | "mutated_libraries"
            | "mutated_providers"
            | "mutated_analysis_stamp"
            | "mutated_function_facts"
            | "mutated_local_constant_facts"
            | "mutated_shape_obligations"
            | "mutated_kernel_requirements"
            | "mutated_kernel_eligibility"
            | "mutated_tensor_edge_policies"
            | "mutated_resolved_generic_calls"
            | "mutated_provenance" => PassPackageErrorKind::StaleDependentMetadata,
            _ => PassPackageErrorKind::UnitValidationFailed,
        },
        PassResultErrorKind::UnsupportedSemanticDelta => match err.delta_kind {
            "changed_function_signature"
            | "mutated_non_function_item"
            | "added_or_removed_item"
            | "mutated_item_annotations"
            | "added_or_removed_function_body" => PassPackageErrorKind::PublicInterfaceViolation,
            _ => PassPackageErrorKind::UnitValidationFailed,
        },
        PassResultErrorKind::IncompatibleSchemaOrShape
        | PassResultErrorKind::SourceIdentityViolation
        | PassResultErrorKind::SpanViolation
        | PassResultErrorKind::IntegerLiteralOutOfRange
        | PassResultErrorKind::IncompatibleReturnType => PassPackageErrorKind::UnitValidationFailed,
    }
}

/// Validate an entire proposed package generation (`EmitterPackage` + per-module candidate units)
/// against an immutable checked input package (`&EmitterPackage`, `&[HirArtifact]`).
///
/// Validation is atomic and all-or-nothing: every envelope invariant, stable module identity,
/// dependency edge, provider ownership, public interface, cross-module external definition, digest,
/// C1 unit delta, and [`LoadedUnit`] reconstruction must succeed before [`ValidatedPassPackage`] is
/// returned.
///
/// # Errors
///
/// Returns [`PassPackageError`] naming the offending module and preserving `stage` context on any
/// structural, identity, dependency, interface, external-reference, digest, or C1 unit failure.
#[allow(clippy::result_large_err)]
pub fn validate_pass_package(
    previous_package: &EmitterPackage,
    previous_units: &[HirArtifact],
    candidate: PassPackageCandidate<'_>,
    external_defs: Option<&BTreeMap<String, ExternalDefinitionMap>>,
    stage: Option<&PassStageContext>,
) -> Result<ValidatedPassPackage, PassPackageError> {
    // 1. Verify the input package itself is coherent before trusting it as a baseline.
    validate_input_package(previous_package, previous_units, external_defs, stage)?;

    // 2. Match candidate modules to input modules by stable identity and reject missing, added,
    //    duplicate, or incomplete units before inspecting any unit payloads.
    let prev_to_cand = match_candidate_modules(previous_package, &candidate, stage)?;

    // 3. Validate candidate envelope invariants and check preserved package/module metadata.
    validate_candidate_envelope_and_metadata(
        previous_package,
        &candidate.package,
        &prev_to_cand,
        stage,
    )?;

    // 4. Run C1 per-unit validation (with per-module ExternalDefinitionMap) and digest checks,
    //    accumulating validated units without mutating the caller's input package.
    let mut candidate_slots: Vec<Option<PassResultInput<'_>>> =
        candidate.units.into_iter().map(Some).collect();

    let mut out_modules = Vec::with_capacity(previous_package.modules.len());
    let mut validated_units = Vec::with_capacity(previous_package.modules.len());
    let mut validated_artifacts = Vec::with_capacity(previous_package.modules.len());
    let mut edited_modules = Vec::new();

    for (prev_idx, prev_mod) in previous_package.modules.iter().enumerate() {
        let unit_id = prev_mod.effective_unit_id();
        let cand_idx = prev_to_cand[prev_idx];
        let cand_mod = &candidate.package.modules[cand_idx];
        let Some(cand_input) = candidate_slots[cand_idx].take() else {
            return Err(PassPackageError::new(
                PassPackageErrorKind::DuplicateUnit,
                "duplicate_unit_slot",
                Some(unit_id),
                Some(&previous_units[prev_idx].source_identity.relative_path),
                stage,
                format!("module `{unit_id}` matched multiple candidate slots"),
            ));
        };

        let unit_ext_defs = external_defs.and_then(|map| map.get(unit_id));
        let validated =
            validate_pass_result(&previous_units[prev_idx], cand_input, unit_ext_defs, stage)
                .map_err(|err| PassPackageError::from_pass_result(unit_id, stage, err))?;

        let mut out_mod = prev_mod.clone();
        out_mod.document.clone_from(&cand_mod.document);
        out_mod.module_digest = reconcile_module_digest(
            prev_mod,
            cand_mod,
            &validated.artifact,
            &validated.delta,
            stage,
        )?;

        if !matches!(validated.delta, AdmittedPassDelta::Identity) {
            edited_modules.push(unit_id.to_owned());
        }

        validated_artifacts.push(validated.artifact.clone());
        validated_units.push(ValidatedPassPackageUnit {
            unit_id: unit_id.to_owned(),
            source: prev_mod.source.clone(),
            artifact: validated.artifact,
            loaded: validated.loaded,
            delta: validated.delta,
        });
        out_modules.push(out_mod);
    }

    let out_package = EmitterPackage {
        version: previous_package.version,
        manifest: previous_package.manifest.clone(),
        entry: previous_package.entry.clone(),
        modules: out_modules,
        device: previous_package.device.clone(),
        test_focus: previous_package.test_focus.clone(),
    };
    out_package.validate().map_err(|err| {
        PassPackageError::new(
            PassPackageErrorKind::InvalidPackageEnvelope,
            "invalid_normalized_package",
            None,
            None,
            stage,
            err,
        )
    })?;

    // 5. Prove cross-module export and external-reference coherence across the whole generation
    //    before any unit is returned.
    validate_cross_module_coherence(&out_package, &validated_artifacts, external_defs, stage)?;

    let delta = if edited_modules.is_empty() {
        PackagePassDelta::Identity
    } else {
        PackagePassDelta::Transformed { edited_modules }
    };

    Ok(ValidatedPassPackage {
        package: out_package,
        units: validated_units,
        delta,
    })
}

/// Validate a proposed candidate package whose units are owned [`HirArtifact`] values.
///
/// # Errors
///
/// Returns [`PassPackageError`] on any envelope, identity, dependency, interface,
/// external-reference, digest, or unit-level validation failure.
#[allow(clippy::result_large_err)]
pub fn validate_pass_package_artifacts(
    previous_package: &EmitterPackage,
    previous_units: &[HirArtifact],
    candidate_package: EmitterPackage,
    candidate_artifacts: Vec<HirArtifact>,
    external_defs: Option<&BTreeMap<String, ExternalDefinitionMap>>,
    stage: Option<&PassStageContext>,
) -> Result<ValidatedPassPackage, PassPackageError> {
    let candidate = PassPackageCandidate::from_artifacts(candidate_package, candidate_artifacts);
    validate_pass_package(
        previous_package,
        previous_units,
        candidate,
        external_defs,
        stage,
    )
}

/// Validate a proposed candidate package whose units are raw `+++ sexp hir` / S-expression
/// documents aligned with `candidate_package.modules`.
///
/// # Errors
///
/// Returns [`PassPackageError`] on any envelope, identity, dependency, interface,
/// external-reference, digest, framing, decode, or unit-level validation failure.
#[allow(clippy::result_large_err)]
pub fn validate_pass_package_documents(
    previous_package: &EmitterPackage,
    previous_units: &[HirArtifact],
    candidate_package: EmitterPackage,
    candidate_documents: Vec<&str>,
    external_defs: Option<&BTreeMap<String, ExternalDefinitionMap>>,
    stage: Option<&PassStageContext>,
) -> Result<ValidatedPassPackage, PassPackageError> {
    let candidate =
        PassPackageCandidate::from_sexp_documents(candidate_package, candidate_documents);
    validate_pass_package(
        previous_package,
        previous_units,
        candidate,
        external_defs,
        stage,
    )
}

/// Validate a proposed candidate package by loading each module's `document` path via
/// `read_document` after validating the candidate envelope and stable module identities.
///
/// # Errors
///
/// Returns [`PassPackageError`] if envelope/identity validation fails, if `read_document` fails
/// for any module, or if package/unit validation rejects the generation.
#[allow(clippy::result_large_err)]
pub fn validate_pass_package_with_loader(
    previous_package: &EmitterPackage,
    previous_units: &[HirArtifact],
    candidate_package: EmitterPackage,
    mut read_document: impl FnMut(&str) -> Result<String, String>,
    external_defs: Option<&BTreeMap<String, ExternalDefinitionMap>>,
    stage: Option<&PassStageContext>,
) -> Result<ValidatedPassPackage, PassPackageError> {
    validate_input_package(previous_package, previous_units, external_defs, stage)?;
    candidate_package.validate().map_err(|detail| {
        PassPackageError::new(
            PassPackageErrorKind::InvalidPackageEnvelope,
            "invalid_candidate_envelope",
            None,
            None,
            stage,
            detail,
        )
    })?;

    let mut documents = Vec::with_capacity(candidate_package.modules.len());
    for module in &candidate_package.modules {
        let unit_id = module.effective_unit_id();
        let doc = read_document(&module.document).map_err(|detail| {
            PassPackageError::new(
                PassPackageErrorKind::IncompleteOutput,
                "missing_module_document",
                Some(unit_id),
                Some(&module.source),
                stage,
                format!(
                    "failed to load candidate document `{}` for module `{unit_id}`: {detail}",
                    module.document
                ),
            )
        })?;
        documents.push(doc);
    }

    let doc_refs: Vec<&str> = documents.iter().map(String::as_str).collect();
    let candidate = PassPackageCandidate::from_sexp_documents(candidate_package, doc_refs);
    validate_pass_package(
        previous_package,
        previous_units,
        candidate,
        external_defs,
        stage,
    )
}

#[allow(clippy::result_large_err)]
fn validate_input_package(
    previous_package: &EmitterPackage,
    previous_units: &[HirArtifact],
    external_defs: Option<&BTreeMap<String, ExternalDefinitionMap>>,
    stage: Option<&PassStageContext>,
) -> Result<(), PassPackageError> {
    previous_package.validate().map_err(|detail| {
        PassPackageError::new(
            PassPackageErrorKind::InvalidPackageEnvelope,
            "invalid_input_package",
            None,
            None,
            stage,
            format!("input package envelope is invalid: {detail}"),
        )
    })?;

    if previous_package.modules.len() != previous_units.len() {
        return Err(PassPackageError::new(
            PassPackageErrorKind::IncompleteOutput,
            "input_unit_count_mismatch",
            None,
            None,
            stage,
            format!(
                "input package declares {} module(s) but supplied {} unit(s)",
                previous_package.modules.len(),
                previous_units.len()
            ),
        ));
    }

    if let Some(ext_map) = external_defs {
        for (module_key, ext) in ext_map {
            if previous_package.module_by_unit_id(module_key).is_none() {
                return Err(PassPackageError::new(
                    PassPackageErrorKind::ExternalReferenceViolation,
                    "unknown_external_def_module",
                    Some(module_key),
                    None,
                    stage,
                    format!(
                        "external definition table names unknown module `{module_key}` not present in package"
                    ),
                ));
            }
            ext.validate().map_err(|err| {
                PassPackageError::from_artifact_error(
                    PassPackageErrorKind::ExternalReferenceViolation,
                    "invalid_external_def_map",
                    module_key,
                    None,
                    stage,
                    err,
                )
            })?;
        }
    }

    let expected_shape = wire_shape_hash();
    for (prev_mod, prev_unit) in previous_package.modules.iter().zip(previous_units) {
        let unit_id = prev_mod.effective_unit_id();
        let rel_path = prev_unit.source_identity.relative_path.as_str();
        if prev_unit.schema_version != SCHEMA_VERSION {
            return Err(PassPackageError::from_artifact_error(
                PassPackageErrorKind::UnitValidationFailed,
                "schema_version",
                unit_id,
                Some(rel_path),
                stage,
                HirArtifactError::UnsupportedSchemaVersion {
                    found: prev_unit.schema_version,
                    expected: SCHEMA_VERSION,
                },
            ));
        }
        if prev_unit.shape_hash != expected_shape {
            return Err(PassPackageError::from_artifact_error(
                PassPackageErrorKind::UnitValidationFailed,
                "wire_shape_hash",
                unit_id,
                Some(rel_path),
                stage,
                HirArtifactError::UnsupportedWireShape {
                    found: prev_unit.shape_hash,
                    expected: expected_shape,
                },
            ));
        }

        let unit_ext_defs = external_defs.and_then(|map| map.get(unit_id));
        let integrity = match unit_ext_defs {
            Some(defs) => validate_hir_artifact_with_external_defs(prev_unit, defs),
            None => validate_hir_artifact(prev_unit),
        };
        if let Err(err) = integrity {
            let kind = match &err {
                HirArtifactError::MalformedSnapshot {
                    kind: "external definitions",
                    ..
                }
                | HirArtifactError::DanglingIndex { kind: "DefId", .. } => {
                    PassPackageErrorKind::ExternalReferenceViolation
                }
                _ => PassPackageErrorKind::UnitValidationFailed,
            };
            return Err(PassPackageError::from_artifact_error(
                kind,
                "input_unit_integrity",
                unit_id,
                Some(rel_path),
                stage,
                err,
            ));
        }
    }

    validate_cross_module_coherence(previous_package, previous_units, external_defs, stage)
}

#[allow(clippy::result_large_err)]
fn match_candidate_modules(
    previous_package: &EmitterPackage,
    candidate: &PassPackageCandidate<'_>,
    stage: Option<&PassStageContext>,
) -> Result<Vec<usize>, PassPackageError> {
    if candidate.package.version != 1 {
        return Err(PassPackageError::new(
            PassPackageErrorKind::InvalidPackageEnvelope,
            "unsupported_package_version",
            None,
            None,
            stage,
            format!(
                "unsupported candidate emitter package version {}",
                candidate.package.version
            ),
        ));
    }

    if candidate.units.len() < candidate.package.modules.len() {
        let missing_mod = &candidate.package.modules[candidate.units.len()];
        let unit_id = missing_mod.effective_unit_id();
        return Err(PassPackageError::new(
            PassPackageErrorKind::IncompleteOutput,
            "missing_candidate_unit_output",
            Some(unit_id),
            Some(&missing_mod.source),
            stage,
            format!(
                "module `{unit_id}` is missing its candidate unit output (declared {} module(s), supplied {} unit(s))",
                candidate.package.modules.len(),
                candidate.units.len()
            ),
        ));
    }
    if candidate.units.len() > candidate.package.modules.len() {
        return Err(PassPackageError::new(
            PassPackageErrorKind::IncompleteOutput,
            "extra_candidate_unit_output",
            None,
            None,
            stage,
            format!(
                "candidate package supplied {} unit(s) for only {} declared module(s)",
                candidate.units.len(),
                candidate.package.modules.len()
            ),
        ));
    }

    let mut prev_by_unit_id = HashMap::with_capacity(previous_package.modules.len());
    let mut prev_by_source = HashMap::with_capacity(previous_package.modules.len());
    let mut prev_by_segments = HashMap::with_capacity(previous_package.modules.len());
    for (idx, module) in previous_package.modules.iter().enumerate() {
        prev_by_unit_id.insert(module.effective_unit_id(), idx);
        prev_by_source.insert(module.source.as_str(), idx);
        prev_by_segments.insert(module.segments.as_slice(), idx);
    }

    let mut seen_unit_ids = HashSet::with_capacity(candidate.package.modules.len());
    let mut seen_sources = HashSet::with_capacity(candidate.package.modules.len());
    let mut seen_segments = HashSet::with_capacity(candidate.package.modules.len());
    let mut seen_documents = HashSet::with_capacity(candidate.package.modules.len());
    let mut prev_to_cand: Vec<Option<usize>> = vec![None; previous_package.modules.len()];

    for (cand_idx, cand_mod) in candidate.package.modules.iter().enumerate() {
        let cand_unit_id = cand_mod.effective_unit_id();
        if !safe_path(&cand_mod.source) || !safe_path(&cand_mod.document) {
            return Err(PassPackageError::new(
                PassPackageErrorKind::InvalidPackageEnvelope,
                "invalid_module_path",
                Some(cand_unit_id),
                Some(&cand_mod.source),
                stage,
                format!("module `{cand_unit_id}` has invalid source or document path"),
            ));
        }
        if let Some(uid) = &cand_mod.unit_id
            && !safe_path(uid)
        {
            return Err(PassPackageError::new(
                PassPackageErrorKind::InvalidPackageEnvelope,
                "invalid_unit_id",
                Some(cand_unit_id),
                Some(&cand_mod.source),
                stage,
                format!("module `{cand_unit_id}` has invalid unit_id `{uid}`"),
            ));
        }
        if cand_mod.segments.iter().any(String::is_empty) {
            return Err(PassPackageError::new(
                PassPackageErrorKind::InvalidPackageEnvelope,
                "invalid_module_segments",
                Some(cand_unit_id),
                Some(&cand_mod.source),
                stage,
                format!("module `{cand_unit_id}` has empty segment in identity"),
            ));
        }
        if let Some(digest) = &cand_mod.module_digest
            && !is_lower_sha256_hex(digest)
        {
            return Err(PassPackageError::new(
                PassPackageErrorKind::DigestViolation,
                "invalid_module_digest",
                Some(cand_unit_id),
                Some(&cand_mod.source),
                stage,
                format!(
                    "module `{cand_unit_id}` has invalid lowercase SHA-256 module_digest `{digest}`"
                ),
            ));
        }
        if !seen_unit_ids.insert(cand_unit_id) {
            return Err(PassPackageError::new(
                PassPackageErrorKind::DuplicateUnit,
                "duplicate_unit_id",
                Some(cand_unit_id),
                Some(&cand_mod.source),
                stage,
                format!("duplicate candidate module identity `{cand_unit_id}`"),
            ));
        }
        if !seen_sources.insert(cand_mod.source.as_str()) {
            return Err(PassPackageError::new(
                PassPackageErrorKind::DuplicateUnit,
                "duplicate_module_source",
                Some(cand_unit_id),
                Some(&cand_mod.source),
                stage,
                format!(
                    "duplicate candidate module source `{}` on `{cand_unit_id}`",
                    cand_mod.source
                ),
            ));
        }
        if !seen_segments.insert(cand_mod.segments.as_slice()) {
            return Err(PassPackageError::new(
                PassPackageErrorKind::DuplicateUnit,
                "duplicate_module_segments",
                Some(cand_unit_id),
                Some(&cand_mod.source),
                stage,
                format!("duplicate candidate module segments on `{cand_unit_id}`"),
            ));
        }
        if !seen_documents.insert(cand_mod.document.as_str()) {
            return Err(PassPackageError::new(
                PassPackageErrorKind::DuplicateUnit,
                "duplicate_module_document",
                Some(cand_unit_id),
                Some(&cand_mod.source),
                stage,
                format!(
                    "duplicate candidate module document `{}` on `{cand_unit_id}`",
                    cand_mod.document
                ),
            ));
        }

        let Some(&prev_idx) = prev_by_unit_id.get(cand_unit_id) else {
            if let Some(&idx) = prev_by_source
                .get(cand_mod.source.as_str())
                .or_else(|| prev_by_segments.get(cand_mod.segments.as_slice()))
            {
                let prev_id = previous_package.modules[idx].effective_unit_id();
                return Err(PassPackageError::new(
                    PassPackageErrorKind::MutatedModuleIdentity,
                    "mutated_unit_id",
                    Some(prev_id),
                    Some(&previous_package.modules[idx].source),
                    stage,
                    format!("module `{prev_id}` altered its unit identity to `{cand_unit_id}`"),
                ));
            }
            return Err(PassPackageError::new(
                PassPackageErrorKind::AddedUnit,
                "added_unit",
                Some(cand_unit_id),
                Some(&cand_mod.source),
                stage,
                format!("candidate package introduced unexpected module `{cand_unit_id}`"),
            ));
        };

        if prev_to_cand[prev_idx].is_some() {
            return Err(PassPackageError::new(
                PassPackageErrorKind::DuplicateUnit,
                "duplicate_matched_unit",
                Some(cand_unit_id),
                Some(&cand_mod.source),
                stage,
                format!("duplicate candidate unit for module `{cand_unit_id}`"),
            ));
        }
        prev_to_cand[prev_idx] = Some(cand_idx);
    }

    let mut matched = Vec::with_capacity(previous_package.modules.len());
    for (prev_idx, slot) in prev_to_cand.into_iter().enumerate() {
        let Some(cand_idx) = slot else {
            let prev_mod = &previous_package.modules[prev_idx];
            let unit_id = prev_mod.effective_unit_id();
            return Err(PassPackageError::new(
                PassPackageErrorKind::MissingUnit,
                "missing_unit",
                Some(unit_id),
                Some(&prev_mod.source),
                stage,
                format!("candidate package omitted required module `{unit_id}`"),
            ));
        };
        matched.push(cand_idx);
    }

    Ok(matched)
}

#[allow(clippy::result_large_err)]
fn validate_candidate_envelope_and_metadata(
    previous_package: &EmitterPackage,
    candidate_package: &EmitterPackage,
    prev_to_cand: &[usize],
    stage: Option<&PassStageContext>,
) -> Result<(), PassPackageError> {
    if candidate_package.entry != previous_package.entry {
        let offending = candidate_package
            .entry
            .as_deref()
            .or(previous_package.entry.as_deref());
        return Err(PassPackageError::new(
            PassPackageErrorKind::MutatedEntrySelection,
            "mutated_entry_selection",
            offending,
            offending,
            stage,
            format!(
                "package entry changed from {:?} to {:?}",
                previous_package.entry, candidate_package.entry
            ),
        ));
    }

    if candidate_package.manifest != previous_package.manifest {
        return Err(PassPackageError::new(
            PassPackageErrorKind::MutatedPackageMetadata,
            "mutated_manifest",
            previous_package.entry.as_deref(),
            previous_package.entry.as_deref(),
            stage,
            "candidate package mutated manifest metadata",
        ));
    }

    if candidate_package.device != previous_package.device {
        return Err(PassPackageError::new(
            PassPackageErrorKind::MutatedPackageMetadata,
            "mutated_device",
            previous_package.entry.as_deref(),
            previous_package.entry.as_deref(),
            stage,
            "candidate package mutated device document metadata",
        ));
    }

    if candidate_package.test_focus != previous_package.test_focus {
        return Err(PassPackageError::new(
            PassPackageErrorKind::MutatedPackageMetadata,
            "mutated_test_focus",
            previous_package.entry.as_deref(),
            previous_package.entry.as_deref(),
            stage,
            "candidate package mutated test_focus metadata",
        ));
    }

    for (prev_idx, prev_mod) in previous_package.modules.iter().enumerate() {
        let cand_mod = &candidate_package.modules[prev_to_cand[prev_idx]];
        let unit_id = prev_mod.effective_unit_id();

        if cand_mod.source != prev_mod.source
            || cand_mod.segments != prev_mod.segments
            || cand_mod.kind != prev_mod.kind
            || cand_mod.owner != prev_mod.owner
            || cand_mod.unit_id != prev_mod.unit_id
        {
            return Err(PassPackageError::new(
                PassPackageErrorKind::MutatedModuleIdentity,
                "mutated_module_identity",
                Some(unit_id),
                Some(&prev_mod.source),
                stage,
                format!(
                    "module `{unit_id}` altered its identity, kind, owner, or segment metadata"
                ),
            ));
        }

        if normalized_imports(&cand_mod.imports) != normalized_imports(&prev_mod.imports) {
            return Err(PassPackageError::new(
                PassPackageErrorKind::MutatedDependencyGraph,
                "mutated_module_imports",
                Some(unit_id),
                Some(&prev_mod.source),
                stage,
                format!("module `{unit_id}` mutated its local import dependency graph"),
            ));
        }

        if normalized_providers(&cand_mod.providers) != normalized_providers(&prev_mod.providers) {
            return Err(PassPackageError::new(
                PassPackageErrorKind::MutatedProviderOwnership,
                "mutated_module_providers",
                Some(unit_id),
                Some(&prev_mod.source),
                stage,
                format!("module `{unit_id}` mutated its external provider ownership"),
            ));
        }

        match (&prev_mod.module_digest, &cand_mod.module_digest) {
            (None, Some(_)) => {
                return Err(PassPackageError::new(
                    PassPackageErrorKind::DigestViolation,
                    "forged_module_digest",
                    Some(unit_id),
                    Some(&prev_mod.source),
                    stage,
                    format!("module `{unit_id}` forged module_digest where input package had none"),
                ));
            }
            (Some(_), None) => {
                return Err(PassPackageError::new(
                    PassPackageErrorKind::DigestViolation,
                    "missing_module_digest",
                    Some(unit_id),
                    Some(&prev_mod.source),
                    stage,
                    format!("module `{unit_id}` dropped required module_digest"),
                ));
            }
            (None, None) | (Some(_), Some(_)) => {}
        }
    }

    candidate_package.validate().map_err(|detail| {
        PassPackageError::new(
            PassPackageErrorKind::InvalidPackageEnvelope,
            "invalid_candidate_envelope",
            None,
            None,
            stage,
            detail,
        )
    })?;

    Ok(())
}

fn normalized_imports(imports: &[EmitterImport]) -> BTreeMap<&str, &str> {
    imports
        .iter()
        .map(|edge| (edge.binding.as_str(), edge.source.as_str()))
        .collect()
}

fn normalized_providers(providers: &[EmitterProvider]) -> Vec<(&str, bool, &str, &[String], &str)> {
    let mut rows: Vec<_> = providers
        .iter()
        .map(|prov| {
            (
                prov.binding.as_str(),
                prov.selective,
                prov.provider.as_str(),
                prov.module.as_slice(),
                prov.visibility.as_str(),
            )
        })
        .collect();
    rows.sort_unstable();
    rows
}

#[allow(clippy::result_large_err)]
fn reconcile_module_digest(
    prev_mod: &EmitterModule,
    cand_mod: &EmitterModule,
    validated_artifact: &HirArtifact,
    delta: &AdmittedPassDelta,
    stage: Option<&PassStageContext>,
) -> Result<Option<String>, PassPackageError> {
    let unit_id = prev_mod.effective_unit_id();
    match (&prev_mod.module_digest, &cand_mod.module_digest, delta) {
        (None, None, _) => Ok(None),
        (Some(prev_digest), Some(cand_digest), AdmittedPassDelta::Identity) => {
            if cand_digest != prev_digest {
                return Err(PassPackageError::new(
                    PassPackageErrorKind::DigestViolation,
                    "forged_or_stale_module_digest",
                    Some(unit_id),
                    Some(&prev_mod.source),
                    stage,
                    format!(
                        "unchanged module `{unit_id}` reported mismatched module_digest `{cand_digest}` (expected `{prev_digest}`)"
                    ),
                ));
            }
            Ok(Some(prev_digest.clone()))
        }
        (
            Some(prev_digest),
            Some(_),
            AdmittedPassDelta::ScalarIntReturnLiteralEdits(_)
            | AdmittedPassDelta::SynthesizedPrivateHelpers(_)
            | AdmittedPassDelta::Combined { .. },
        ) => Ok(Some(compute_transformed_module_digest(
            prev_digest,
            prev_mod,
            validated_artifact,
        ))),
        (None, Some(_), _) => Err(PassPackageError::new(
            PassPackageErrorKind::DigestViolation,
            "forged_module_digest",
            Some(unit_id),
            Some(&prev_mod.source),
            stage,
            format!("module `{unit_id}` forged unexpected module_digest"),
        )),
        (Some(_), None, _) => Err(PassPackageError::new(
            PassPackageErrorKind::DigestViolation,
            "missing_module_digest",
            Some(unit_id),
            Some(&prev_mod.source),
            stage,
            format!("module `{unit_id}` omitted required module_digest"),
        )),
    }
}

fn compute_transformed_module_digest(
    previous_digest: &str,
    module: &EmitterModule,
    validated_artifact: &HirArtifact,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(PACKAGE_MODULE_DIGEST_DOMAIN_V1);
    hasher.update(previous_digest.as_bytes());
    hasher.update(b"\0");
    hasher.update(module.effective_unit_id().as_bytes());
    hasher.update(b"\0");
    hasher.update(module.source.as_bytes());
    hasher.update(b"\0");
    hasher.update(module.kind.as_bytes());
    hasher.update(b"\0");
    hasher.update(validated_artifact.source_identity.content_hash.as_bytes());
    let mut digest = hasher.finalize_hex();
    if digest == previous_digest {
        let mut rehash = Sha256::new();
        rehash.update(PACKAGE_MODULE_DIGEST_DOMAIN_V1);
        rehash.update(b"distinct\0");
        rehash.update(digest.as_bytes());
        digest = rehash.finalize_hex();
    }
    digest
}

#[allow(clippy::result_large_err)]
fn validate_cross_module_coherence(
    package: &EmitterPackage,
    units: &[HirArtifact],
    external_defs: Option<&BTreeMap<String, ExternalDefinitionMap>>,
    stage: Option<&PassStageContext>,
) -> Result<(), PassPackageError> {
    let mut by_source = HashMap::with_capacity(package.modules.len());
    let mut by_unit_id = HashMap::with_capacity(package.modules.len());
    let mut by_segments: HashMap<String, Vec<usize>> = HashMap::new();

    for (idx, module) in package.modules.iter().enumerate() {
        by_source.insert(module.source.as_str(), idx);
        by_unit_id.insert(module.effective_unit_id(), idx);
        if !module.segments.is_empty() {
            by_segments
                .entry(module.segments.join("::"))
                .or_default()
                .push(idx);
        }
    }

    let reachable = compute_reachability(package, &by_source);

    // 1. Validate each module's imported local FileInterfaceSnapshot surfaces against owning modules.
    for (consumer_idx, consumer_mod) in package.modules.iter().enumerate() {
        let consumer_id = consumer_mod.effective_unit_id();
        let consumer_unit = &units[consumer_idx];
        let import_by_binding: HashMap<&str, usize> = consumer_mod
            .imports
            .iter()
            .filter_map(|edge| {
                by_source
                    .get(edge.source.as_str())
                    .map(|&target_idx| (edge.binding.as_str(), target_idx))
            })
            .collect();
        let provider_bindings: HashSet<&str> = consumer_mod
            .providers
            .iter()
            .map(|prov| prov.binding.as_str())
            .collect();

        for (ns_sym, iface) in &consumer_unit.resolver.file_interfaces {
            let Some(ns_name) = consumer_unit.interner.get(ns_sym.0 as usize) else {
                continue;
            };
            let is_external_package_provider = iface
                .identity
                .as_ref()
                .and_then(|id| id.package.as_deref())
                .is_some()
                && provider_bindings.contains(ns_name.as_str());
            if is_external_package_provider {
                continue;
            }
            let Some(&owner_idx) = import_by_binding.get(ns_name.as_str()) else {
                continue;
            };
            let owner_mod = &package.modules[owner_idx];
            let owner_unit = &units[owner_idx];
            let owner_id = owner_mod.effective_unit_id();

            if let Some(identity) = &iface.identity
                && identity.package.is_none()
                && identity.module_path != owner_mod.segments
            {
                return Err(PassPackageError::new(
                    PassPackageErrorKind::ExternalReferenceViolation,
                    "redirected_file_interface_identity",
                    Some(consumer_id),
                    Some(&consumer_unit.source_identity.relative_path),
                    stage,
                    format!(
                        "module `{consumer_id}` binds import `{ns_name}` to `{owner_id}`, but interface identity names `{:?}` instead of `{:?}`",
                        identity.module_path, owner_mod.segments
                    ),
                ));
            }

            for (export_sym, export_snap) in &iface.exports {
                let Some(export_name) = consumer_unit.interner.get(export_sym.0 as usize) else {
                    continue;
                };
                verify_file_export_against_owner(
                    consumer_id,
                    &consumer_unit.source_identity.relative_path,
                    owner_id,
                    owner_unit,
                    export_name,
                    export_snap,
                    stage,
                )?;
            }
        }
    }

    // 2. Validate per-module ExternalDefinitionMap entries against local reachability & owners.
    if let Some(ext_map) = external_defs {
        for (consumer_idx, consumer_mod) in package.modules.iter().enumerate() {
            let consumer_id = consumer_mod.effective_unit_id();
            let Some(unit_ext) = ext_map.get(consumer_id) else {
                continue;
            };
            let consumer_unit = &units[consumer_idx];
            let consumer_rel = &consumer_unit.source_identity.relative_path;

            for (def_id, expectation) in unit_ext.iter() {
                let Some(owner_idx) = resolve_local_provider_module(
                    consumer_mod,
                    consumer_unit,
                    &expectation.provider,
                    &by_source,
                    &by_unit_id,
                    &by_segments,
                ) else {
                    continue;
                };
                let owner_mod = &package.modules[owner_idx];
                let owner_id = owner_mod.effective_unit_id();

                if owner_idx == consumer_idx {
                    return Err(PassPackageError::new(
                        PassPackageErrorKind::ExternalReferenceViolation,
                        "self_external_reference",
                        Some(consumer_id),
                        Some(consumer_rel),
                        stage,
                        format!(
                            "module `{consumer_id}` cannot reference its own DefId({}) via external_defs",
                            def_id.0
                        ),
                    ));
                }

                if !reachable[consumer_idx].contains(&owner_idx) {
                    return Err(PassPackageError::new(
                        PassPackageErrorKind::ExternalReferenceViolation,
                        "redirected_external_reference",
                        Some(consumer_id),
                        Some(consumer_rel),
                        stage,
                        format!(
                            "module `{consumer_id}` references external DefId({}) from `{owner_id}` (`{}`), which is not reachable through its declared imports",
                            def_id.0, expectation.target
                        ),
                    ));
                }

                verify_external_expectation_against_owner(
                    consumer_id,
                    consumer_rel,
                    owner_id,
                    &units[owner_idx],
                    expectation,
                    stage,
                )?;
            }
        }
    }

    Ok(())
}

fn compute_reachability(
    package: &EmitterPackage,
    by_source: &HashMap<&str, usize>,
) -> Vec<BTreeSet<usize>> {
    let n = package.modules.len();
    let mut adj = vec![Vec::new(); n];
    for (idx, module) in package.modules.iter().enumerate() {
        for edge in &module.imports {
            if let Some(&target) = by_source.get(edge.source.as_str()) {
                adj[idx].push(target);
            }
        }
        if let Some(owner) = &module.owner
            && let Some(&target) = by_source.get(owner.as_str())
        {
            adj[idx].push(target);
        }
    }

    let mut reach = vec![BTreeSet::new(); n];
    for start in 0..n {
        let mut queue = VecDeque::new();
        for &next in &adj[start] {
            if reach[start].insert(next) {
                queue.push_back(next);
            }
        }
        while let Some(curr) = queue.pop_front() {
            for &next in &adj[curr] {
                if next != start && reach[start].insert(next) {
                    queue.push_back(next);
                }
            }
        }
    }
    reach
}

fn resolve_local_provider_module(
    consumer_mod: &EmitterModule,
    consumer_unit: &HirArtifact,
    provider_label: &str,
    by_source: &HashMap<&str, usize>,
    by_unit_id: &HashMap<&str, usize>,
    by_segments: &HashMap<String, Vec<usize>>,
) -> Option<usize> {
    if let Some(&idx) = by_source
        .get(provider_label)
        .or_else(|| by_unit_id.get(provider_label))
    {
        return Some(idx);
    }

    let is_external_provider = consumer_mod
        .providers
        .iter()
        .any(|prov| prov.provider == provider_label || prov.binding == provider_label);
    if is_external_provider {
        return None;
    }

    if let Some(candidates) = by_segments.get(provider_label)
        && let [only] = candidates.as_slice()
    {
        return Some(*only);
    }

    for (ns_sym, iface) in &consumer_unit.resolver.file_interfaces {
        let Some(ns_name) = consumer_unit.interner.get(ns_sym.0 as usize) else {
            continue;
        };
        let Some(edge) = consumer_mod
            .imports
            .iter()
            .find(|edge| edge.binding == *ns_name)
        else {
            continue;
        };
        let Some(identity) = &iface.identity else {
            continue;
        };
        let canonical = match &identity.package {
            Some(pkg) => format!("{pkg}::{}", identity.module_path.join("::")),
            None => identity.module_path.join("::"),
        };
        if canonical == provider_label
            && let Some(&idx) = by_source.get(edge.source.as_str())
        {
            return Some(idx);
        }
    }

    None
}

fn owner_has_reexports(owner: &HirArtifact) -> bool {
    !owner.libraries.reexports.is_empty()
        || owner
            .hir
            .items
            .iter()
            .any(|item| matches!(item.kind, HirItemKind::Import(_)))
}

fn item_name<'a>(artifact: &'a HirArtifact, item: &radix_hir::HirItem) -> Option<&'a str> {
    let sym = match &item.kind {
        HirItemKind::Function(func) => func.name,
        HirItemKind::Struct(s) => s.name,
        HirItemKind::Enum(e) => e.name,
        HirItemKind::Interface(i) => i.name,
        HirItemKind::TypeAlias(a) => a.name,
        HirItemKind::Schema(s) => s.name,
        HirItemKind::Constant(c) => c.name,
        HirItemKind::Space(sp) => sp.name,
        HirItemKind::Import(_) => return None,
    };
    artifact.interner.get(sym.0 as usize).map(String::as_str)
}

#[allow(clippy::result_large_err)]
fn verify_file_export_against_owner(
    consumer_id: &str,
    consumer_rel: &str,
    owner_id: &str,
    owner: &HirArtifact,
    export_name: &str,
    export_snap: &FileExportSnapshot,
    stage: Option<&PassStageContext>,
) -> Result<(), PassPackageError> {
    let matching: Vec<&radix_hir::HirItem> = owner
        .hir
        .items
        .iter()
        .filter(|item| item_name(owner, item) == Some(export_name))
        .collect();

    if matching.is_empty() {
        if owner_has_reexports(owner) {
            return Ok(());
        }
        return Err(PassPackageError::new(
            PassPackageErrorKind::PublicInterfaceViolation,
            "forged_cross_module_export",
            Some(consumer_id),
            Some(consumer_rel),
            stage,
            format!(
                "module `{consumer_id}` expects export `{export_name}` from `{owner_id}`, which declares no such item"
            ),
        ));
    }

    let compatible = matching.iter().any(|item| match (export_snap, &item.kind) {
        (FileExportSnapshot::Function(sig), HirItemKind::Function(func)) => {
            sig.type_params.len() == func.type_params.len()
                && sig.params.len() == func.params.len()
                && sig.is_async == func.is_async
                && sig.is_generator == func.is_generator
                && sig.is_pure == func.is_pure
                && sig.is_readonly == func.is_readonly
                && sig.is_static == func.is_static
                && sig.err.is_some() == func.err_ty.is_some()
        }
        (
            FileExportSnapshot::Struct {
                type_params,
                fields,
                methods,
                ..
            },
            HirItemKind::Struct(s),
        ) => {
            type_params.len() == s.type_params.len()
                && fields.len() == s.fields.len()
                && methods.len() == s.methods.len()
        }
        (
            FileExportSnapshot::Enum {
                variants,
                shared_fields,
                ..
            },
            HirItemKind::Enum(e),
        ) => variants.len() == e.variants.len() && shared_fields.len() == e.commune_fields.len(),
        (FileExportSnapshot::Space { axes, methods, .. }, HirItemKind::Space(sp)) => {
            axes.len() == sp.axes.len() && methods.len() == sp.methods.len()
        }
        (
            FileExportSnapshot::Type { .. },
            HirItemKind::TypeAlias(_)
            | HirItemKind::Struct(_)
            | HirItemKind::Enum(_)
            | HirItemKind::Interface(_)
            | HirItemKind::Space(_)
            | HirItemKind::Constant(_),
        ) => true,
        _ => false,
    });

    if !compatible {
        return Err(PassPackageError::new(
            PassPackageErrorKind::PublicInterfaceViolation,
            "mismatched_cross_module_signature",
            Some(consumer_id),
            Some(consumer_rel),
            stage,
            format!(
                "module `{consumer_id}` has stale or incompatible export signature for `{export_name}` owned by `{owner_id}`"
            ),
        ));
    }

    Ok(())
}

fn strip_target_kind_prefix(target: &str) -> &str {
    for prefix in [
        "fn:",
        "function:",
        "struct:",
        "enum:",
        "variant:",
        "interface:",
        "space:",
        "axis:",
        "method:",
        "const:",
        "type:",
        "field:",
    ] {
        if let Some(rest) = target.strip_prefix(prefix) {
            return rest;
        }
    }
    target
}

#[allow(clippy::result_large_err)]
fn verify_external_expectation_against_owner(
    consumer_id: &str,
    consumer_rel: &str,
    owner_id: &str,
    owner: &HirArtifact,
    expectation: &ExternalDefExpectation,
    stage: Option<&PassStageContext>,
) -> Result<(), PassPackageError> {
    let stripped = strip_target_kind_prefix(&expectation.target);

    if expectation.kind == ExternalDefKind::Variant
        && let Some((enum_name, variant_name)) = stripped.split_once("::")
    {
        let enums: Vec<&radix_hir::HirItem> = owner
            .hir
            .items
            .iter()
            .filter(|item| item_name(owner, item) == Some(enum_name))
            .collect();
        if enums.is_empty() && owner_has_reexports(owner) {
            return Ok(());
        }
        let has_matching_variant = enums.iter().any(|item| {
            if let HirItemKind::Enum(decl) = &item.kind {
                decl.variants.iter().any(|variant| {
                    owner
                        .interner
                        .get(variant.name.0 as usize)
                        .is_some_and(|name| name == variant_name)
                })
            } else {
                false
            }
        });
        if !has_matching_variant {
            return Err(PassPackageError::new(
                PassPackageErrorKind::ExternalReferenceViolation,
                "forged_or_wrong_kind_external_variant",
                Some(consumer_id),
                Some(consumer_rel),
                stage,
                format!(
                    "module `{consumer_id}` references variant `{}` in `{owner_id}`, which does not export that variant",
                    expectation.target
                ),
            ));
        }
        return Ok(());
    }

    if expectation.kind == ExternalDefKind::Method
        && let Some((owner_type_name, method_name)) = stripped.split_once("::")
    {
        let owners: Vec<&radix_hir::HirItem> = owner
            .hir
            .items
            .iter()
            .filter(|item| item_name(owner, item) == Some(owner_type_name))
            .collect();
        if owners.is_empty() && owner_has_reexports(owner) {
            return Ok(());
        }
        let has_matching_method = owners.iter().any(|item| match &item.kind {
            HirItemKind::Struct(s) => s.methods.iter().any(|m| {
                owner
                    .interner
                    .get(m.func.name.0 as usize)
                    .is_some_and(|name| name == method_name)
            }),
            HirItemKind::Interface(i) => i.methods.iter().any(|m| {
                owner
                    .interner
                    .get(m.name.0 as usize)
                    .is_some_and(|name| name == method_name)
            }),
            HirItemKind::Space(sp) => sp.methods.iter().any(|m| {
                owner
                    .interner
                    .get(m.name.0 as usize)
                    .is_some_and(|name| name == method_name)
            }),
            _ => false,
        });
        if !has_matching_method {
            return Err(PassPackageError::new(
                PassPackageErrorKind::ExternalReferenceViolation,
                "forged_or_wrong_kind_external_method",
                Some(consumer_id),
                Some(consumer_rel),
                stage,
                format!(
                    "module `{consumer_id}` references method `{}` in `{owner_id}`, which does not export that method",
                    expectation.target
                ),
            ));
        }
        return Ok(());
    }

    let matching: Vec<&radix_hir::HirItem> = owner
        .hir
        .items
        .iter()
        .filter(|item| item_name(owner, item) == Some(stripped))
        .collect();

    if matching.is_empty() {
        if owner_has_reexports(owner)
            || matches!(
                expectation.kind,
                ExternalDefKind::Field
                    | ExternalDefKind::Axis
                    | ExternalDefKind::Route
                    | ExternalDefKind::Synthetic
            )
        {
            return Ok(());
        }
        return Err(PassPackageError::new(
            PassPackageErrorKind::ExternalReferenceViolation,
            "forged_external_reference",
            Some(consumer_id),
            Some(consumer_rel),
            stage,
            format!(
                "module `{consumer_id}` references `{}` in `{owner_id}`, which declares no such definition",
                expectation.target
            ),
        ));
    }

    let kind_matches = matching.iter().any(|item| match &item.kind {
        HirItemKind::Function(_) => expectation.kind == ExternalDefKind::Function,
        HirItemKind::Struct(_) => expectation.kind == ExternalDefKind::Struct,
        HirItemKind::Enum(_) => expectation.kind == ExternalDefKind::Enum,
        HirItemKind::Interface(_) => expectation.kind == ExternalDefKind::Interface,
        HirItemKind::Space(_) => expectation.kind == ExternalDefKind::Space,
        HirItemKind::TypeAlias(_) => expectation.kind == ExternalDefKind::TypeAlias,
        HirItemKind::Constant(_) => expectation.kind == ExternalDefKind::Const,
        HirItemKind::Schema(_) | HirItemKind::Import(_) => false,
    });

    if !kind_matches {
        return Err(PassPackageError::new(
            PassPackageErrorKind::ExternalReferenceViolation,
            "wrong_kind_external_reference",
            Some(consumer_id),
            Some(consumer_rel),
            stage,
            format!(
                "module `{consumer_id}` references `{}` in `{owner_id}` as {:?}, which mismatches owning module declaration",
                expectation.target, expectation.kind
            ),
        ));
    }

    Ok(())
}

#[cfg(test)]
#[path = "pass_package_test.rs"]
mod tests;
