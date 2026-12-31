//! Product-level identity assembly and JSON inspection for an application/device plan.
//!
//! Joins an analyzed package with caller-supplied model identity, backend requirements, device
//! program, artifact packets, host-call facts, and repository revisions. Package naming comes from
//! `radix::program::artifact_plan::plan_package`; device construction and semantic validation
//! remain in `radix_kir_lower::device_program` and `radix_kir_lower::device_semantics`. This module does not
//! lower MIR, select a physical device, materialize artifacts, or execute a plan.
//!
//! `assemble_composite_plan` reads package source files for FNV-1a hashes, derives prepared regions
//! from the companion `DeviceSemantics`, sorts descriptive collections, and checks identity against
//! an independent `IdentitySource`. Device IDs and MIR type handles must already refer to the same
//! construction context. No type arena accompanies this plan, and assembly does not validate the
//! entire device program or prove target support. Public fields also permit unverified
//! construction.
//!
//! Verification stops at the first mismatch in model, backend, kernel, buffer, then source order;
//! assembly reads all source bytes before entering those comparisons. Artifact content and packet
//! SHA-256 digests are recomputed in their separate identity domains; source FNV-1a hashes are not
//! substitutes for artifact integrity. Read failures and mismatches become returned package
//! diagnostics, never repairs. Caller-supplied revisions are not discovered from Git. Planning and
//! source reads are not an atomic snapshot of the analyzed package: callers must keep disk state
//! stable if they require the hashes to identify the source that was analyzed. Apart from source
//! and package-planner reads, these operations construct owned data; they write no files, launch
//! no tools, and emit no diagnostics themselves.
//!
//! `render_composite_plan_v1` produces deterministic pretty JSON for a fixed value, not a
//! reloadable execution image: artifact payloads, recipe details, and some buffer metadata are
//! omitted, and element types currently render as `f32` without resolution. Assembly canonicalizes
//! descriptive rows but preserves kernel, launch, result, and derived-region order. See
//! `composite_plan_test.rs` for identity-mutation and rendering probes, and `package::mir` for
//! executable package images.

#![allow(dead_code)] // M1 shape surface; first consumers arrive in M2/M3/M4

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use radix::module::codegen::Target;
use radix::module::diagnostics::Diagnostic;
use radix_kir_lower::device_program::{
    BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceProgram,
    DeviceProgramLifetime, KernelUnit, LaunchId, LaunchUnit, ObservationCadence, PreparedRegion,
    RegistryBuffer, RegistryVersion, ResultBuffer,
};
use radix_kir_lower::device_semantics::DeviceSemantics;
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_mir::MirType;
use radix_mir::abi::{
    MirKernelDispatchSize, MirKernelResourceAccess, MirKernelWorkgroupCount, MirWorkgroupSize,
    ReducedProjection,
};
use radix_mir::layout::MirTensorStorageLayout;
use radix_mir_fmir::{DeviceTargetId, FmirDeviceArtifact, FmirDeviceBackend};
use serde::Serialize;

use radix::program::analyze::AnalyzedProgram;
use radix::program::artifact_plan::plan_package;

/// Schema label installed by assembly and copied into the inspection document.
///
/// This identifies the JSON view, not the FMIR artifact format or an execution ABI. Verification
/// does not enforce this label on a directly constructed plan; the renderer copies it verbatim.
pub const COMPOSITE_PLAN_SCHEMA: &str = "composite-plan v1";

/// Model artifact identity supplied by the model-graph producer, without its payload bytes.
///
/// Fields are freely constructible. Plan verification requires `sha-256`, a canonical lowercase
/// digest, and a positive byte length, but does not read the model artifact to recompute its hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ContentIdentity {
    /// Declared digest algorithm; verification accepts exactly `sha-256`.
    pub algorithm: String,
    /// Digest spelling: `sha256:` followed by exactly 64 lowercase hexadecimal digits.
    pub digestio: String,
    /// Declared payload length in bytes; verification rejects zero and negative values.
    pub longitudo: i64,
}

/// Package name and optional version from artifact planning, plus source-file fingerprints.
///
/// Source hashes use the package image path's FNV-1a spelling, not the artifact SHA-256 domain.
/// Only `source_hashes` participates in identity verification here: matching this row's name or
/// version to independently expected package metadata is outside the checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PackageIdentity {
    /// Package name selected by artifact planning, including its manifest/root-name fallback.
    pub name: String,
    /// Manifest version when known; `None` means no version was supplied by the planner.
    pub version: Option<String>,
    /// `(path, fnv64:<16 lowercase hex digits>)` pairs, sorted lexically by path at assembly.
    /// Paths are package-relative when possible, otherwise displayed as supplied. Empty means the
    /// analyzed package has no source nodes; bytes are read from disk at assembly time.
    pub source_hashes: Vec<(String, String)>,
}

/// Model-graph identity compared in full with the expected model row.
///
/// Architecture, tokenizer, and admission strings are opaque here: no model loader is invoked and
/// their nonemptiness or applicability is not checked.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelIdentity {
    /// Declared model artifact digest and size, subject to content-identity format checks.
    pub content: ContentIdentity,
    /// Producer-defined model architecture identifier, compared without normalization.
    pub architecture: String,
    /// Producer-defined tokenizer identity, compared without loading tokenizer data.
    pub tokenizer_identity: String,
    /// Producer-defined admission facts; key order is deterministic and an empty map is allowed.
    pub admission_facts: BTreeMap<String, String>,
    /// Producer-declared tensor count, compared without inspecting tensors.
    /// Zero is accepted when the expected row also carries zero; it is not interpreted here.
    pub tensor_count: u64,
}

/// Backend identities representable by this plan's selection row.
///
/// A leaf names a backend family, not a compiled-in emitter, available device, or supported run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendLeaf {
    /// Selects the Metal backend family; serializes as `metal`.
    Metal,
    /// Selects the CUDA backend family; serializes as `cuda`.
    Cuda,
}

impl BackendLeaf {
    /// Convert an FMIR backend identity without guessing an alternative backend.
    ///
    /// Returns `Some` only for Metal and CUDA; AMD and unknown IDs return `None`. This conversion
    /// does not check Cargo features, runtime availability, or target capabilities.
    #[must_use]
    pub fn from_fmir_backend(backend: &FmirDeviceBackend) -> Option<Self> {
        match backend {
            FmirDeviceBackend::Metal => Some(Self::Metal),
            FmirDeviceBackend::Cuda => Some(Self::Cuda),
            FmirDeviceBackend::Amd | FmirDeviceBackend::Unknown(_) => None,
        }
    }
}

/// Declared backend, target features, and capacity requirement for one plan.
///
/// Verification compares this row with the expected selection; it does not discover hardware,
/// interpret capacity text, or cross-check each artifact's target against this row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BackendSelection {
    /// Declared backend family; this is not a hardware-availability assertion.
    pub backend: BackendLeaf,
    /// Typed target identity and required features, carried without local capability checks.
    pub target: DeviceTargetId,
    /// Human-readable capacity requirement, such as `>= 24 GiB VRAM`.
    /// `None` means undeclared, not that the artifact needs no device memory.
    pub required_capacity: Option<String>,
}

/// Caller-declared association between a host call site and a prepared submission region.
///
/// Assembly sorts these rows but does not check uniqueness or resolve the referenced region.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HostCallFact {
    /// Caller-defined call-site identity, such as a static symbol or compiled host region.
    pub callsite: String,
    /// Numeric prepared-region ID in this plan's device-program context, not a vector index.
    pub prepared_region: u32,
}

/// Descriptive regime and shape labels for a caller-named prepared region.
///
/// These rows are sorted for inspection, not used to derive or validate region membership.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SubmissionRegionFact {
    /// Numeric prepared-region ID; existence is a producer obligation, not checked here.
    pub region: u32,
    /// Producer-defined execution-regime label, carried as an opaque string.
    pub regime: String,
    /// Producer-defined shape-class label; no tensor shape is reconstructed from it.
    pub shape_class: String,
}

/// Declared effects and capabilities retained for inspection, not enforced by this module.
///
/// Assembly sorts both lists without deduplicating them. Empty lists mean no declarations were
/// supplied, not proof that execution has no effects or requires no capabilities.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize)]
pub struct EffectCapabilityRequirements {
    /// Declared host effect requirements.
    pub effects: Vec<String>,
    /// Device capability requirements (target required features, etc.).
    pub capabilities: Vec<String>,
}

/// Caller-recorded repository revisions and aggregate working-tree state.
///
/// No Git command or revision validation runs here. Each `None` means the producer supplied no
/// revision for that repository; it is distinct from a clean tree or an empty revision string.
/// Default has no revisions and a false dirty flag, not a verified clean checkout.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize)]
pub struct SourceRevisions {
    /// Compiler repository revision, or `None` when unrecorded.
    pub radix: Option<String>,
    /// Model-graph producer repository revision, or `None` when unrecorded.
    pub gradus: Option<String>,
    /// Product repository revision, or `None` when unrecorded.
    pub faber: Option<String>,
    /// Host-integration repository revision, or `None` when unrecorded.
    pub hosts: Option<String>,
    /// Producer's aggregate dirty-tree flag; verification compares it with the expected value.
    pub dirty: bool,
}

/// Owned product join of package, model, backend, device-program, and source identities.
///
/// Assembly checks selected identity domains and canonicalizes descriptive rows. This type is
/// also directly constructible and mutable: possessing it does not prove verification, device
/// legality, artifact executability, or target availability. Rendering does not recheck it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompositePlan {
    /// Inspection-schema label; assembly sets `COMPOSITE_PLAN_SCHEMA`, rendering copies it.
    pub schema: &'static str,
    /// Planner-derived package naming and assembly-time source hashes.
    pub package_identity: PackageIdentity,
    /// Caller-supplied model facts, checked against the expected model row.
    pub model_identity: ModelIdentity,
    /// Declared target requirements, not a resolved physical device.
    pub backend_selection: BackendSelection,
    /// Target-neutral device program, carried verbatim with its program-local IDs.
    /// Its structural and semantic validation must be established by the producer. Verification
    /// compares kernel IDs/entries and derived buffer snapshots, not recipe bodies or geometry.
    pub device_program: DeviceProgram,
    /// Regions derived from companion semantics, preserving derived order.
    /// Verification compares region IDs and requires every declared launch to occur exactly once.
    pub prepared_regions: Vec<PreparedRegion>,
    /// Full artifact packets, including payloads, stably sorted by backend spelling/content digest.
    /// Equal-key packets retain caller order; nested metadata is not canonicalized. Verification
    /// recomputes both digests and compares full packets; JSON renders metadata only. Empty is
    /// allowed if the expected artifact list is also empty.
    pub device_artifacts: Vec<FmirDeviceArtifact>,
    /// Call-site/region associations sorted by call site and region; may be empty or repeated.
    pub host_call_facts: Vec<HostCallFact>,
    /// Descriptive rows sorted by region, regime, and shape class; may be empty or repeated.
    pub submission_region_facts: Vec<SubmissionRegionFact>,
    /// Sorted requirement declarations; this module does not enforce them.
    pub effect_capability_requirements: EffectCapabilityRequirements,
    /// Caller-recorded revisions and dirty state, compared without repository inspection.
    pub source_revisions: SourceRevisions,
}

/// Caller-owned inputs not derived from package naming or source-file reads.
///
/// The device program and semantics must come from the same construction context. Assembly
/// consumes these facts, derives regions, sorts descriptive collections, and checks against an
/// independently supplied `IdentitySource`; supplying matching rows is not an execution proof.
#[derive(Debug, Clone)]
pub struct CompositePlanFacts {
    /// Model-graph identity to compare against the expected model facts.
    pub model_identity: ModelIdentity,
    /// Backend and target requirements to compare without probing a device.
    pub backend_selection: BackendSelection,
    /// Device program whose kernel, launch, and result order assembly preserves.
    /// Empty vectors are not rejected on their own here; callers must run device validation.
    pub device_program: DeviceProgram,
    /// Companion semantics used only for prepared-region derivation here.
    /// Dependencies and observation facts must use this program's launch IDs; assembly does not
    /// call the complete device-program semantic validator.
    pub semantics: DeviceSemantics,
    /// Artifact packets with payloads and declared digests; assembly sorts but never repairs them.
    pub device_artifacts: Vec<FmirDeviceArtifact>,
    /// Call-site/region descriptions; empty is permitted and references are not checked here.
    pub host_call_facts: Vec<HostCallFact>,
    /// Region descriptions; empty is permitted and labels are not interpreted here.
    pub submission_region_facts: Vec<SubmissionRegionFact>,
    /// Requirement declarations to sort and carry, without capability enforcement.
    pub effect_capability_requirements: EffectCapabilityRequirements,
    /// Recorded revisions and dirty state; the caller must obtain these before assembly.
    pub source_revisions: SourceRevisions,
}

/// Categories checked in model, backend, kernel, buffer, then source order.
///
/// The first mismatch determines the returned error; these checks cover identity agreement, not
/// every invariant of the joined device program or descriptive rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdentityDomain {
    /// Full model row, then algorithm, canonical digest syntax, and positive byte length.
    Model,
    /// Backend selection, recomputed artifact digests, and exact ordered artifact-list agreement.
    Backend,
    /// Ordered kernel function IDs and entries, region IDs, and launch-membership partition.
    Kernel,
    /// Derived registry identities and versions in first-reference order; version zero is refused.
    Buffer,
    /// Ordered package source-file hashes and caller-recorded repository revisions.
    Source,
}

impl IdentityDomain {
    /// Return the lowercase category name used in the diagnostic's `domain` argument.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Backend => "backend",
            Self::Kernel => "kernel",
            Self::Buffer => "buffer",
            Self::Source => "source",
        }
    }
}

/// First identity mismatch returned by verification, without modifying the plan or expectations.
///
/// Conversion to a package diagnostic retains a machine-readable domain and a human-readable
/// detail. Later domains are not checked once this error is returned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompositePlanError {
    /// A compared identity or locally enforced format/partition invariant failed.
    DomainMismatch {
        /// The identity domain that failed first.
        domain: IdentityDomain,
        /// Human-readable reason, not a stable diagnostic code or localized message key.
        detail: String,
    },
}

impl CompositePlanError {
    /// The identity domain that diverged first.
    #[must_use]
    pub fn domain(&self) -> IdentityDomain {
        match self {
            Self::DomainMismatch { domain, .. } => *domain,
        }
    }

    /// Construct a package error diagnostic without emitting it.
    ///
    /// Sets `issue = composite_plan_identity_divergence` and adds `domain` and `detail` arguments;
    /// callers should inspect those facts rather than match the rendered message.
    #[must_use]
    pub fn to_diagnostic(&self) -> Diagnostic {
        match self {
            Self::DomainMismatch { domain, detail } => {
                crate::package_diagnostic_error(format!(
                    "composite-plan identity divergence: the {} identity domain does not match its typed source of truth",
                    domain.spelling()
                ))
                .with_arg("issue", "composite_plan_identity_divergence")
                .with_arg("domain", domain.spelling())
                .with_arg("detail", detail.clone())
            }
        }
    }
}

/// Expected identity of one kernel slot, not a copy or validation of its MIR body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelIdentity {
    /// Expected function ID in the joined MIR program's namespace, not a function-vector index.
    pub function: u32,
    /// Expected target-neutral logical entry name.
    pub entry: String,
}

/// Expected buffer snapshot in the derived registry's first-reference order.
///
/// The registry visits launched resources and then results; resources of unlaunched kernels do
/// not contribute. Callers must supply a validated program because registry derivation keeps
/// the first snapshot of repeated identities rather than diagnosing contradictions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedBuffer {
    /// Expected identity facts (id, name, role, storage, lifetime).
    pub identity: BufferIdentity,
    /// Expected version snapshots in first-reference order, not sorted by numeric version.
    /// Equality includes the carried shape and reduced projection; version zero is rejected.
    pub versions: Vec<BufferVersion>,
}

/// Expected source-file fingerprints and repository revisions for the source comparison.
///
/// Default leaves hashes empty and revisions absent; it does not discover source state.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ExpectedSource {
    /// Expected `(path, fnv64:<16 lowercase hex digits>)` pairs, already sorted by path.
    /// Comparison is order-sensitive and does not normalize path or hash spelling.
    pub source_hashes: Vec<(String, String)>,
    /// Expected exact repo revisions.
    pub revisions: SourceRevisions,
}

/// Independent expected facts used by the five identity comparisons.
///
/// Callers are responsible for provenance: cloning facts from the plan being checked only proves
/// self-consistency. Artifact expectations are stably sorted on comparison; equal-key packets must
/// already share the plan's tie order. Other ordered lists must follow the corresponding program,
/// derived-region, registry, or source-path order. Empty expected lists require empty actual lists;
/// they never mean "skip this domain."
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdentitySource {
    /// Expected full model row; canonical content-identity checks still apply if rows agree.
    pub model: ModelIdentity,
    /// Expected backend selection.
    pub backend: BackendSelection,
    /// Expected full artifact packets, including bytes; compared after sorting by artifact key.
    /// Duplicates are retained, and an empty list expects no artifacts.
    pub artifacts: Vec<FmirDeviceArtifact>,
    /// Expected kernel identities, in program order.
    pub kernels: Vec<KernelIdentity>,
    /// Expected prepared-region IDs in derived order; membership is checked as a partition,
    /// not compared with an expected per-region member list.
    pub regions: Vec<u32>,
    /// Expected buffer identity + version facts, in the derived registry's
    /// first-reference order.
    pub buffers: Vec<ExpectedBuffer>,
    /// Expected source identity facts.
    pub source_identity: ExpectedSource,
}

/// Join an analyzed package with device/model facts and check selected identity domains.
///
/// `target` is passed to package artifact planning for package naming; the planner's support or
/// rejection result is not used as an admission gate. The caller must supply a structurally and
/// semantically valid device program, matching semantics, and independently obtained expectations.
/// Prepared regions are derived from the supplied launch IDs and dependency/observation facts.
/// Derivation owns connectivity, topological member order, and observation boundaries; this join
/// retains the result rather than inferring submission boundaries from host-call descriptions.
///
/// Artifact, call-site, region-description, effect, and capability rows are sorted without
/// deduplication. Program order is preserved. Source hashes are sorted by path and read from the
/// files currently on disk, not from a captured analysis snapshot. Revisions remain caller data.
/// Success proves only the comparisons performed by `verify_identity_preservation`.
///
/// # Errors
///
/// Returns package diagnostics on the first unreadable source file or the first identity mismatch.
/// Source reads precede all identity checks, so an unreadable file can mask an unrelated model
/// mismatch. A mismatch sets `issue = composite_plan_identity_divergence` and names its domain.
/// No partial plan is returned, no expected fact is repaired, and no diagnostics are emitted.
pub(crate) fn assemble_composite_plan(
    package: &AnalyzedProgram,
    target: Target,
    facts: CompositePlanFacts,
    source: &IdentitySource,
) -> Result<CompositePlan, Vec<Diagnostic>> {
    let artifact_plan = plan_package(package, target);
    let launches: Vec<LaunchId> = facts
        .device_program
        .launches
        .iter()
        .map(|launch| launch.id)
        .collect();
    let prepared_regions = facts.semantics.derive_prepared_regions(&launches);

    // Canonicalize only descriptive collections: reordering kernels or launches would change
    // positional references and execution order. Stable sorting deliberately retains duplicates.
    let mut device_artifacts = facts.device_artifacts;
    device_artifacts.sort_by_key(artifact_sort_key);

    let mut host_call_facts = facts.host_call_facts;
    host_call_facts.sort_by(|left, right| {
        (left.callsite.as_str(), left.prepared_region)
            .cmp(&(right.callsite.as_str(), right.prepared_region))
    });

    let mut submission_region_facts = facts.submission_region_facts;
    submission_region_facts.sort_by(|left, right| {
        (left.region, left.regime.as_str(), left.shape_class.as_str()).cmp(&(
            right.region,
            right.regime.as_str(),
            right.shape_class.as_str(),
        ))
    });

    let mut effect_capability_requirements = facts.effect_capability_requirements;
    effect_capability_requirements.effects.sort();
    effect_capability_requirements.capabilities.sort();

    let plan = CompositePlan {
        schema: COMPOSITE_PLAN_SCHEMA,
        package_identity: PackageIdentity {
            name: artifact_plan.package.name,
            version: artifact_plan.package.version,
            source_hashes: package_source_hashes(package)?,
        },
        model_identity: facts.model_identity,
        backend_selection: facts.backend_selection,
        device_program: facts.device_program,
        prepared_regions,
        device_artifacts,
        host_call_facts,
        submission_region_facts,
        effect_capability_requirements,
        source_revisions: facts.source_revisions,
    };
    verify_identity_preservation(&plan, source).map_err(|error| vec![error.to_diagnostic()])?;
    Ok(plan)
}

/// Check model, backend, kernel, buffer, then source identity, stopping at the first failure.
///
/// Does not mutate either input, perform I/O, validate MIR bodies, or run the complete device
/// schema/semantics validator. Package name/version, host-call descriptions, requirement lists,
/// and the schema label are outside these comparisons. Success is not an execution certificate.
/// The plan's artifacts must already be sorted by `artifact_sort_key`, as assembly leaves them:
/// only expectations are sorted here. Equal-key artifact packets are compared in their tie order.
/// Buffer/type handles are compared as identities, not resolved against semantic arenas.
///
/// # Errors
///
/// Returns `CompositePlanError::DomainMismatch` for unequal expected facts or a failed local check
/// of model identity format, artifact digests, region partitioning, or nonzero buffer versions.
pub(crate) fn verify_identity_preservation(
    plan: &CompositePlan,
    source: &IdentitySource,
) -> Result<(), CompositePlanError> {
    verify_model_identity(plan, source)?;
    verify_backend_identity(plan, source)?;
    verify_kernel_identity(plan, source)?;
    verify_buffer_identity(plan, source)?;
    verify_source_identity(plan, source)?;
    Ok(())
}

/// Compare the full model row, then refuse noncanonical digest declarations even if both
/// inputs agree. This checks declaration syntax and positive length, not the model payload.
fn verify_model_identity(
    plan: &CompositePlan,
    source: &IdentitySource,
) -> Result<(), CompositePlanError> {
    let found = &plan.model_identity;
    let expected = &source.model;
    if found != expected {
        return Err(CompositePlanError::DomainMismatch {
            domain: IdentityDomain::Model,
            detail: model_divergence_detail(found, expected)
                .unwrap_or_else(|| "model identity differs from its typed source".to_owned()),
        });
    }
    if found.content.algorithm != "sha-256" {
        return Err(CompositePlanError::DomainMismatch {
            domain: IdentityDomain::Model,
            detail: format!(
                "content identity algorithm `{}` is not the canonical `sha-256`",
                found.content.algorithm
            ),
        });
    }
    if !is_canonical_sha256_digestio(&found.content.digestio) {
        return Err(CompositePlanError::DomainMismatch {
            domain: IdentityDomain::Model,
            detail: format!(
                "content digest `{}` is not a canonical `sha256:<64 lowercase hex>` value",
                found.content.digestio
            ),
        });
    }
    if found.content.longitudo <= 0 {
        return Err(CompositePlanError::DomainMismatch {
            domain: IdentityDomain::Model,
            detail: format!(
                "content byte length {} is not positive",
                found.content.longitudo
            ),
        });
    }
    Ok(())
}

/// The first divergent field of the model domain, for the typed diagnostic.
fn model_divergence_detail(found: &ModelIdentity, expected: &ModelIdentity) -> Option<String> {
    if found.content != expected.content {
        return Some(
            "content identity (algorithm/digest/byte length) differs from its typed source"
                .to_owned(),
        );
    }
    if found.architecture != expected.architecture {
        return Some(format!(
            "architecture `{}` differs from expected `{}`",
            found.architecture, expected.architecture
        ));
    }
    if found.tokenizer_identity != expected.tokenizer_identity {
        return Some("tokenizer identity differs from its typed source".to_owned());
    }
    if found.admission_facts != expected.admission_facts {
        return Some("admission facts differ from their typed source".to_owned());
    }
    if found.tensor_count != expected.tensor_count {
        return Some(format!(
            "tensor count {} differs from expected {}",
            found.tensor_count, expected.tensor_count
        ));
    }
    None
}

/// Compare backend selection, recompute each carried packet's two digests, then require exact
/// ordered agreement with the stably sorted expected packets. Missing, replaced, or mutated
/// packets are errors, not candidates for repair.
///
/// Digest agreement alone does not establish artifact admission: this does not check ABI/version
/// support, compiler-input parent relationships, payload encoding, or device availability. Exact
/// packet equality includes fields that packet hashing deliberately leaves outside its domain.
fn verify_backend_identity(
    plan: &CompositePlan,
    source: &IdentitySource,
) -> Result<(), CompositePlanError> {
    if plan.backend_selection != source.backend {
        return Err(CompositePlanError::DomainMismatch {
            domain: IdentityDomain::Backend,
            detail: "backend selection differs from its typed source".to_owned(),
        });
    }
    for artifact in &plan.device_artifacts {
        let content_digest = artifact.compute_content_sha256();
        if artifact.content_sha256 != content_digest {
            return Err(CompositePlanError::DomainMismatch {
                domain: IdentityDomain::Backend,
                detail: format!(
                    "artifact `{}` content_sha256 `{}` does not match the canonical digest `{}` of its bytes",
                    artifact.backend.spelling(),
                    artifact.content_sha256,
                    content_digest
                ),
            });
        }
        // Packet identity uses the stored content digest, so verify content first. Neither
        // computation is a repair: accepting freshly assigned digests would hide stale inputs.
        let packet_digest = artifact.compute_packet_sha256();
        if artifact.packet_sha256 != packet_digest {
            return Err(CompositePlanError::DomainMismatch {
                domain: IdentityDomain::Backend,
                detail: format!(
                    "artifact `{}` packet_sha256 `{}` does not match the canonical packet digest `{}`",
                    artifact.backend.spelling(),
                    artifact.packet_sha256,
                    packet_digest
                ),
            });
        }
    }
    // Expectations need not arrive pre-sorted, unlike the assembled artifact list. Compare full
    // packets after digest checks so matching declarations cannot conceal changed payload bytes.
    let mut expected_artifacts = source.artifacts.clone();
    expected_artifacts.sort_by_key(artifact_sort_key);
    if plan.device_artifacts != expected_artifacts {
        return Err(CompositePlanError::DomainMismatch {
            domain: IdentityDomain::Backend,
            detail: "device artifacts differ from their typed source (missing, replaced, or mutated artifact)"
                .to_owned(),
        });
    }
    Ok(())
}

/// Compare kernel identities and region IDs positionally, then check launch coverage.
/// Recipe bodies, launch geometry, and expected per-region membership are outside this check.
fn verify_kernel_identity(
    plan: &CompositePlan,
    source: &IdentitySource,
) -> Result<(), CompositePlanError> {
    if plan.device_program.kernels.len() != source.kernels.len() {
        return Err(CompositePlanError::DomainMismatch {
            domain: IdentityDomain::Kernel,
            detail: format!(
                "kernel count {} differs from expected {}",
                plan.device_program.kernels.len(),
                source.kernels.len()
            ),
        });
    }
    for (kernel_slot, kernel) in plan.device_program.kernels.iter().enumerate() {
        let expected = &source.kernels[kernel_slot];
        if kernel.function.0 != expected.function {
            return Err(CompositePlanError::DomainMismatch {
                domain: IdentityDomain::Kernel,
                detail: format!(
                    "kernel {kernel_slot} function id {} differs from expected {}",
                    kernel.function.0, expected.function
                ),
            });
        }
        if kernel.entry != expected.entry {
            return Err(CompositePlanError::DomainMismatch {
                domain: IdentityDomain::Kernel,
                detail: format!(
                    "kernel {kernel_slot} entry `{}` differs from expected `{}`",
                    kernel.entry, expected.entry
                ),
            });
        }
    }
    if plan.prepared_regions.len() != source.regions.len() {
        return Err(CompositePlanError::DomainMismatch {
            domain: IdentityDomain::Kernel,
            detail: format!(
                "prepared-region count {} differs from expected {}",
                plan.prepared_regions.len(),
                source.regions.len()
            ),
        });
    }
    for (region_slot, region) in plan.prepared_regions.iter().enumerate() {
        if region.id.0 != source.regions[region_slot] {
            return Err(CompositePlanError::DomainMismatch {
                domain: IdentityDomain::Kernel,
                detail: format!(
                    "prepared region {region_slot} id {} differs from expected {}",
                    region.id.0, source.regions[region_slot]
                ),
            });
        }
    }
    verify_region_partition(plan)
}

/// Require each distinct declared launch ID exactly once among all region members.
///
/// Set comparison catches unknown, repeated, and uncovered members. It assumes declaration IDs
/// are unique already; it does not detect duplicate launch declarations or duplicate region IDs.
/// Empty declared and covered sets pass, even if the plan contains empty regions. Nor does this
/// prove connectivity or observation-boundary legality: those require the companion semantics.
fn verify_region_partition(plan: &CompositePlan) -> Result<(), CompositePlanError> {
    let declared: BTreeSet<LaunchId> = plan
        .device_program
        .launches
        .iter()
        .map(|launch| launch.id)
        .collect();
    let mut covered: BTreeSet<LaunchId> = BTreeSet::new();
    for region in &plan.prepared_regions {
        for launch in &region.launches {
            if !declared.contains(launch) {
                return Err(CompositePlanError::DomainMismatch {
                    domain: IdentityDomain::Kernel,
                    detail: format!(
                        "prepared region {} references unknown launch {}",
                        region.id.0, launch.0
                    ),
                });
            }
            if !covered.insert(*launch) {
                return Err(CompositePlanError::DomainMismatch {
                    domain: IdentityDomain::Kernel,
                    detail: format!(
                        "launch {} appears in more than one prepared region",
                        launch.0
                    ),
                });
            }
        }
    }
    if covered.len() != declared.len() {
        return Err(CompositePlanError::DomainMismatch {
            domain: IdentityDomain::Kernel,
            detail: format!(
                "launches are not covered exactly once by prepared regions ({} covered, {} declared)",
                covered.len(),
                declared.len()
            ),
        });
    }
    Ok(())
}

/// Compare first-reference registry snapshots and reject the reserved version zero.
///
/// Registry derivation tolerates invalid launch references and keeps the first repeated snapshot;
/// upstream device validation is needed to catch those inconsistencies. Access-event lists are
/// derived for rendering but are not compared with `ExpectedBuffer`.
fn verify_buffer_identity(
    plan: &CompositePlan,
    source: &IdentitySource,
) -> Result<(), CompositePlanError> {
    let registry = plan.device_program.buffer_registry();
    if registry.buffers.len() != source.buffers.len() {
        return Err(CompositePlanError::DomainMismatch {
            domain: IdentityDomain::Buffer,
            detail: format!(
                "buffer count {} differs from expected {}",
                registry.buffers.len(),
                source.buffers.len()
            ),
        });
    }
    for (buffer_slot, entry) in registry.buffers.iter().enumerate() {
        let expected = &source.buffers[buffer_slot];
        if entry.identity != expected.identity {
            return Err(CompositePlanError::DomainMismatch {
                domain: IdentityDomain::Buffer,
                detail: format!(
                    "buffer {} identity facts differ from their typed source",
                    entry.identity.id.0
                ),
            });
        }
        if entry.versions.len() != expected.versions.len() {
            return Err(CompositePlanError::DomainMismatch {
                domain: IdentityDomain::Buffer,
                detail: format!(
                    "buffer {} version count {} differs from expected {}",
                    entry.identity.id.0,
                    entry.versions.len(),
                    expected.versions.len()
                ),
            });
        }
        for (version_slot, version_entry) in entry.versions.iter().enumerate() {
            if version_entry.version.version == 0 {
                return Err(CompositePlanError::DomainMismatch {
                    domain: IdentityDomain::Buffer,
                    detail: format!(
                        "buffer {} carries the reserved version 0",
                        entry.identity.id.0
                    ),
                });
            }
            if version_entry.version != expected.versions[version_slot] {
                return Err(CompositePlanError::DomainMismatch {
                    domain: IdentityDomain::Buffer,
                    detail: format!(
                        "buffer {} version {} differs from its typed source",
                        entry.identity.id.0, version_entry.version.version
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Compare ordered source-hash pairs and all revision fields, including dirty state.
/// No file read or repository lookup occurs during this comparison.
fn verify_source_identity(
    plan: &CompositePlan,
    source: &IdentitySource,
) -> Result<(), CompositePlanError> {
    if plan.package_identity.source_hashes != source.source_identity.source_hashes {
        return Err(CompositePlanError::DomainMismatch {
            domain: IdentityDomain::Source,
            detail: "package source hashes (A10 source half) differ from their typed source"
                .to_owned(),
        });
    }
    if plan.source_revisions != source.source_identity.revisions {
        return Err(CompositePlanError::DomainMismatch {
            domain: IdentityDomain::Source,
            detail: "source revisions differ from their typed source (stale or altered revision)"
                .to_owned(),
        });
    }
    Ok(())
}

/// Sort artifacts by backend spelling, then content digest, without inspecting payload text.
/// Equal keys retain input order; this key is not a total ordering of distinct packet metadata.
fn artifact_sort_key(artifact: &FmirDeviceArtifact) -> (String, String) {
    (artifact.backend.spelling(), artifact.content_sha256.clone())
}

/// Accept exactly `sha256:` plus 64 lowercase ASCII hexadecimal digits; no payload is read.
fn is_canonical_sha256_digestio(digestio: &str) -> bool {
    let Some(hex) = digestio.strip_prefix("sha256:") else {
        return false;
    };
    hex.len() == 64
        && hex
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// Render pretty JSON for inspection without artifact payloads or their base64 transport text.
///
/// Does not sort or verify the supplied value; assembly provides canonical descriptive ordering.
/// Repeated rendering of an unchanged value is deterministic. The view is intentionally partial:
/// it keeps recipe names but not recipe parameters, omits concrete buffer shape vectors, and
/// renders every element type as `f32`. It cannot round-trip an arbitrary device program. Derived
/// registry rows are reconstructed on each rendering, so malformed references inherit the
/// registry's tolerant first-snapshot behavior rather than producing rendering diagnostics.
///
/// # Errors
///
/// Returns a serde JSON serialization error as a string. No file is written.
pub(crate) fn render_composite_plan_v1(plan: &CompositePlan) -> Result<String, String> {
    serde_json::to_string_pretty(&CompositePlanDocument::from(plan))
        .map_err(|error| error.to_string())
}

/// Read current bytes of every analyzed source node and sort its path/fingerprint pair.
///
/// Empty packages produce an empty list. A failed read returns one package diagnostic with
/// `issue = composite_plan_source_identity_unreadable`; there is no fallback to stale analysis
/// text. File stability between analysis and these reads is a caller obligation.
fn package_source_hashes(
    package: &AnalyzedProgram,
) -> Result<Vec<(String, String)>, Vec<Diagnostic>> {
    let mut hashes = Vec::new();
    for unit in package.nodes.values() {
        let bytes = std::fs::read(&unit.path).map_err(|error| {
            vec![
                crate::package_diagnostic_error(format!(
                    "could not read composite-plan source identity for {}: {error}",
                    unit.path.display()
                ))
                .with_arg("issue", "composite_plan_source_identity_unreadable"),
            ]
        })?;
        hashes.push((
            relative_or_display(&package.spec.package_root, &unit.path),
            fnv64_hex(&bytes),
        ));
    }
    hashes.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(hashes)
}

/// Prefer a lexical package-relative path; paths outside the root keep their display spelling.
/// No canonicalization, separator normalization, or filesystem lookup is performed.
fn relative_or_display(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .display()
        .to_string()
}

// Source fingerprints deliberately retain the package-image convention. They identify source
// bytes for comparison; backend artifact integrity uses separate SHA-256 content/packet digests.

/// Compute FNV-1a over bytes with wrapping 64-bit multiplication, matching `package::mir`.
/// This noncryptographic source fingerprint must not stand in for artifact provenance.
fn fnv1a64(bytes: &[u8]) -> u64 {
    const FNV1A64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV1A64_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = FNV1A64_OFFSET;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV1A64_PRIME);
    }
    hash
}

/// Format a source fingerprint with a fixed-width lowercase `fnv64:` prefix convention.
fn fnv64_hex(bytes: &[u8]) -> String {
    format!("fnv64:{:016x}", fnv1a64(bytes))
}

// ---------------------------------------------------------------------------
// `composite-plan v1` document rendering.
// ---------------------------------------------------------------------------

/// Owned JSON projection, preserving supplied order and schema without revalidation.
/// Kept separate from the plan so artifact bytes and execution-only fields cannot leak by derive.
#[derive(Serialize)]
struct CompositePlanDocument {
    schema: String,
    package_identity: PackageIdentity,
    model_identity: ModelIdentity,
    backend_selection: BackendSelection,
    device_program: ProgramDocument,
    prepared_regions: Vec<RegionDocument>,
    device_artifacts: Vec<DeviceArtifactDocument>,
    host_call_facts: Vec<HostCallFact>,
    submission_region_facts: Vec<SubmissionRegionFact>,
    effect_capability_requirements: EffectCapabilityRequirements,
    source_revisions: SourceRevisions,
}

impl From<&CompositePlan> for CompositePlanDocument {
    fn from(plan: &CompositePlan) -> Self {
        Self {
            schema: plan.schema.to_owned(),
            package_identity: plan.package_identity.clone(),
            model_identity: plan.model_identity.clone(),
            backend_selection: plan.backend_selection.clone(),
            device_program: ProgramDocument::from(&plan.device_program),
            prepared_regions: plan
                .prepared_regions
                .iter()
                .map(RegionDocument::from)
                .collect(),
            device_artifacts: plan
                .device_artifacts
                .iter()
                .map(DeviceArtifactDocument::from)
                .collect(),
            host_call_facts: plan.host_call_facts.clone(),
            submission_region_facts: plan.submission_region_facts.clone(),
            effect_capability_requirements: plan.effect_capability_requirements.clone(),
            source_revisions: plan.source_revisions.clone(),
        }
    }
}

/// Artifact metadata projection without payload bytes, entry-point lists, or reflection.
/// Digests are copied, not recomputed here. An absent compiler-input parent stays JSON `null`.
/// Binary byte length comes from the actual bytes, whereas `encoding` uses the declared decoded
/// length: rendering deliberately exposes the declarations rather than validating their agreement.
#[derive(Serialize)]
struct DeviceArtifactDocument {
    backend: String,
    format: String,
    stage: String,
    target: DeviceTargetId,
    abi_version: u32,
    byte_length: usize,
    encoding: String,
    content_sha256: String,
    packet_sha256: String,
    compiler_input_packet_sha256: Option<String>,
}

impl From<&FmirDeviceArtifact> for DeviceArtifactDocument {
    fn from(artifact: &FmirDeviceArtifact) -> Self {
        Self {
            backend: artifact.backend.spelling(),
            format: artifact.format.spelling(),
            stage: artifact.stage.spelling().to_owned(),
            target: artifact.target.clone(),
            abi_version: artifact.abi_version,
            byte_length: artifact.bytes.len(),
            encoding: artifact_encoding_spelling(artifact),
            content_sha256: artifact.content_sha256.clone(),
            packet_sha256: artifact.packet_sha256.clone(),
            compiler_input_packet_sha256: artifact.compiler_input_packet_sha256.clone(),
        }
    }
}

/// Describe text or binary encoding without copying base64 transport data.
/// Binary spelling includes its encoding tag and declared decoded byte length.
fn artifact_encoding_spelling(artifact: &FmirDeviceArtifact) -> String {
    match &artifact.encoding {
        radix_mir_fmir::DevicePayloadEncoding::Text => "text".to_owned(),
        radix_mir_fmir::DevicePayloadEncoding::Binary {
            encoding_tag,
            decoded_byte_length,
            ..
        } => format!("binary:{encoding_tag}:{decoded_byte_length}"),
    }
}

/// Program summary preserving kernel/launch/result order and derived registry first-reference
/// order. Registry construction is not a substitute for upstream device-program validation.
#[derive(Serialize)]
struct ProgramDocument {
    kernels: Vec<KernelDocument>,
    launches: Vec<LaunchDocument>,
    buffers: Vec<RegistryBufferDocument>,
    lifetime: &'static str,
    results: Vec<ResultDocument>,
}

impl From<&DeviceProgram> for ProgramDocument {
    fn from(program: &DeviceProgram) -> Self {
        Self {
            kernels: program.kernels.iter().map(KernelDocument::from).collect(),
            launches: program.launches.iter().map(LaunchDocument::from).collect(),
            buffers: program
                .buffer_registry()
                .buffers
                .iter()
                .map(RegistryBufferDocument::from)
                .collect(),
            lifetime: program_lifetime_spelling(program.lifetime),
            results: program.results.iter().map(ResultDocument::from).collect(),
        }
    }
}

/// Kernel identity and launch/resource summary; only the recipe variant name survives.
#[derive(Serialize)]
struct KernelDocument {
    function: u32,
    entry: String,
    plan: String,
    launch: LaunchPlanDocument,
    resources: Vec<ResourceDocument>,
}

impl From<&KernelUnit> for KernelDocument {
    fn from(kernel: &KernelUnit) -> Self {
        Self {
            function: kernel.function.0,
            entry: kernel.entry.clone(),
            plan: plan_spelling(&kernel.plan).to_owned(),
            launch: LaunchPlanDocument::from(&kernel.launch),
            resources: kernel
                .resources
                .iter()
                .map(ResourceDocument::from)
                .collect(),
        }
    }
}

/// Declared launch geometry, not geometry resolved from runtime tensor bindings.
#[derive(Serialize)]
struct LaunchPlanDocument {
    workgroup: WorkgroupDocument,
    dispatch_size: DispatchDocument,
    workgroup_count: WorkgroupCountDocument,
}

impl From<&radix_kir_lower::device_program::KernelLaunchPlan> for LaunchPlanDocument {
    fn from(launch: &radix_kir_lower::device_program::KernelLaunchPlan) -> Self {
        Self {
            workgroup: WorkgroupDocument::from(&launch.workgroup),
            dispatch_size: DispatchDocument::from(&launch.dispatch_size),
            workgroup_count: WorkgroupCountDocument::from(&launch.workgroup_count),
        }
    }
}

/// Threads per workgroup along each axis, preserving the declaration without validation.
#[derive(Serialize)]
struct WorkgroupDocument {
    x: u32,
    y: u32,
    z: u32,
}

impl From<&MirWorkgroupSize> for WorkgroupDocument {
    fn from(size: &MirWorkgroupSize) -> Self {
        Self {
            x: size.x,
            y: size.y,
            z: size.z,
        }
    }
}

/// Declared invocation extents along X, Y, and Z.
#[derive(Serialize)]
struct DispatchDocument {
    x: u64,
    y: u64,
    z: u64,
}

impl From<&MirKernelDispatchSize> for DispatchDocument {
    fn from(size: &MirKernelDispatchSize) -> Self {
        Self {
            x: size.x,
            y: size.y,
            z: size.z,
        }
    }
}

/// Declared workgroup counts, retained separately from invocation extents.
#[derive(Serialize)]
struct WorkgroupCountDocument {
    x: u64,
    y: u64,
    z: u64,
}

impl From<&MirKernelWorkgroupCount> for WorkgroupCountDocument {
    fn from(count: &MirKernelWorkgroupCount) -> Self {
        Self {
            x: count.x,
            y: count.y,
            z: count.z,
        }
    }
}

/// One ordered resource slot with its buffer/version snapshot, binding, and access mode.
#[derive(Serialize)]
struct ResourceDocument {
    buffer: BufferIdentityDocument,
    version: BufferVersionDocument,
    binding: BindingDocument,
    access: &'static str,
}

impl From<&radix_kir_lower::device_program::DeviceResource> for ResourceDocument {
    fn from(resource: &radix_kir_lower::device_program::DeviceResource) -> Self {
        Self {
            buffer: BufferIdentityDocument::from(&resource.buffer),
            version: BufferVersionDocument::from(&resource.version),
            binding: BindingDocument::from(&resource.binding),
            access: access_spelling(resource.access),
        }
    }
}

/// Target-neutral group and binding numbers; neither is a buffer identity.
#[derive(Serialize)]
struct BindingDocument {
    group: u32,
    binding: u32,
}

impl From<&radix_kir_lower::device_program::Binding> for BindingDocument {
    fn from(binding: &radix_kir_lower::device_program::Binding) -> Self {
        Self {
            group: binding.group,
            binding: binding.binding,
        }
    }
}

/// Program-local buffer identity facts, separate from the content-version snapshot.
#[derive(Serialize)]
struct BufferIdentityDocument {
    id: u32,
    name: String,
    role: &'static str,
    storage: &'static str,
    lifetime: &'static str,
}

impl From<&BufferIdentity> for BufferIdentityDocument {
    fn from(identity: &BufferIdentity) -> Self {
        Self {
            id: identity.id.0,
            name: identity.name.clone(),
            role: role_spelling(identity.role),
            storage: storage_spelling(identity.storage),
            lifetime: lifetime_spelling(identity.lifetime),
        }
    }
}

/// Partial version view: element count and reduced projection, but no concrete shape vector.
/// A missing reduced projection is JSON `null`, not a zero-sized projection.
#[derive(Serialize)]
struct BufferVersionDocument {
    version: u32,
    element_type: String,
    element_count: u64,
    reduced_projection: Option<ReducedProjectionDocument>,
}

impl From<&BufferVersion> for BufferVersionDocument {
    fn from(version: &BufferVersion) -> Self {
        Self {
            version: version.version,
            element_type: data_type_spelling(version.element_ty),
            element_count: version.element_count,
            reduced_projection: version
                .reduced_projection
                .map(ReducedProjectionDocument::from),
        }
    }
}

/// Producer-carried axis extent and inner stride for reduced-buffer addressing.
#[derive(Serialize)]
struct ReducedProjectionDocument {
    axis_extent: u64,
    inner_stride: u64,
}

impl From<ReducedProjection> for ReducedProjectionDocument {
    fn from(projection: ReducedProjection) -> Self {
        Self {
            axis_extent: projection.axis_extent,
            inner_stride: projection.inner_stride,
        }
    }
}

/// Launch ID and positional kernel reference in the unchanged program kernel vector.
#[derive(Serialize)]
struct LaunchDocument {
    id: u32,
    kernel_index: usize,
}

impl From<&LaunchUnit> for LaunchDocument {
    fn from(launch: &LaunchUnit) -> Self {
        Self {
            id: launch.id.0,
            kernel_index: launch.kernel_index,
        }
    }
}

/// Declared observable version, producing launch ID, role, and readback cadence.
#[derive(Serialize)]
struct ResultDocument {
    buffer: BufferIdentityDocument,
    version: BufferVersionDocument,
    role: &'static str,
    produced_by: u32,
    cadence: &'static str,
}

impl From<&ResultBuffer> for ResultDocument {
    fn from(result: &ResultBuffer) -> Self {
        Self {
            buffer: BufferIdentityDocument::from(&result.buffer),
            version: BufferVersionDocument::from(&result.version),
            role: role_spelling(result.role),
            produced_by: result.produced_by.0,
            cadence: cadence_spelling(result.cadence),
        }
    }
}

/// First-reference buffer snapshot and version chain derived from launches and results.
#[derive(Serialize)]
struct RegistryBufferDocument {
    identity: BufferIdentityDocument,
    versions: Vec<RegistryVersionDocument>,
}

impl From<&RegistryBuffer> for RegistryBufferDocument {
    fn from(entry: &RegistryBuffer) -> Self {
        Self {
            identity: BufferIdentityDocument::from(&entry.identity),
            versions: entry
                .versions
                .iter()
                .map(RegistryVersionDocument::from)
                .collect(),
        }
    }
}

/// Version snapshot plus ordered producing/consuming launch IDs; repeated accesses remain.
#[derive(Serialize)]
struct RegistryVersionDocument {
    version: BufferVersionDocument,
    produced_by: Vec<u32>,
    consumed_by: Vec<u32>,
}

impl From<&RegistryVersion> for RegistryVersionDocument {
    fn from(entry: &RegistryVersion) -> Self {
        Self {
            version: BufferVersionDocument::from(&entry.version),
            produced_by: entry.produced_by.iter().map(|id| id.0).collect(),
            consumed_by: entry.consumed_by.iter().map(|id| id.0).collect(),
        }
    }
}

/// Prepared-region ID and ordered member launch IDs; neither list is sorted by rendering.
#[derive(Serialize)]
struct RegionDocument {
    id: u32,
    launches: Vec<u32>,
}

impl From<&PreparedRegion> for RegionDocument {
    fn from(region: &PreparedRegion) -> Self {
        Self {
            id: region.id.0,
            launches: region.launches.iter().map(|id| id.0).collect(),
        }
    }
}

/// Stable plan spelling for a kernel recipe variant (no backend tag; the
/// plan never carries one).
fn plan_spelling(plan: &CollectionKernelPlan) -> &'static str {
    match plan {
        CollectionKernelPlan::Elementwise => "elementwise",
        CollectionKernelPlan::TiledMatMul(_) => "tiled-matmul",
        CollectionKernelPlan::SharedInputGemv(_) => "shared-input-gemv",
        CollectionKernelPlan::TreeReduction(_) => "tree-reduction",
        CollectionKernelPlan::Transpose(_) => "transpose",
        CollectionKernelPlan::Permute(_) => "permute",
        CollectionKernelPlan::AxisReduction(_) => "axis-reduction",
        CollectionKernelPlan::RowSoftmax(_) => "row-softmax",
        CollectionKernelPlan::CruxEntropia(_) => "crux-entropia",
        CollectionKernelPlan::IntegerCrossEntropy(_) => "integer-cross-entropy",
        CollectionKernelPlan::LogSumExp(plan) if plan.vjp => "logsumexp-vjp",
        CollectionKernelPlan::LogSumExp(_) => "logsumexp",
        CollectionKernelPlan::Topk(_) => "tensor-topk",
        CollectionKernelPlan::LayerNormalization(_) => "layer-normalization",
        CollectionKernelPlan::Gather(_) => "gather",
        CollectionKernelPlan::ScatterAdd(_) => "scatter-add",
        CollectionKernelPlan::Indexed(_) => "indexed",
        CollectionKernelPlan::RmsNormalization(_) => "rms-normalization",
        CollectionKernelPlan::Rope(_) => "rope",
        CollectionKernelPlan::CausalMaskedSoftmax(_) => "causal-masked-softmax",
        CollectionKernelPlan::QuantizedMatMul(_) => "quantized-matmul",
        CollectionKernelPlan::GroupedMatMul(_) => "grouped-matmul",
        CollectionKernelPlan::BatchedAttention(_) => "batched-attention",
        CollectionKernelPlan::SsmConv1d(_) => "ssm-conv1d",
        CollectionKernelPlan::SsmScan(_) => "ssm-scan",
        CollectionKernelPlan::DistributedSum(_) => "distributed-sum",
        CollectionKernelPlan::LaneGrid { .. } => "lane-grid",
        CollectionKernelPlan::SingleLane => "single-lane",
        CollectionKernelPlan::GridReduce { .. } => "grid-reduce",
        CollectionKernelPlan::Scan { .. } => "scan",
    }
}

/// Return the inspection view's fixed `f32` spelling, ignoring the MIR type handle.
/// No type arena is available here, and rendering other element types faithfully is not
/// implemented. This value must not select an execution codec or validate a buffer.
fn data_type_spelling(_ty: MirType) -> String {
    "f32".to_owned()
}

/// Spell the declared single-run or repeating-step execution regime for JSON.
fn program_lifetime_spelling(lifetime: DeviceProgramLifetime) -> &'static str {
    match lifetime {
        DeviceProgramLifetime::SingleRun => "single-run",
        DeviceProgramLifetime::RepeatingStep => "repeating-step",
    }
}

/// Spell the buffer role without inferring access rights from individual resources.
fn role_spelling(role: BufferRole) -> &'static str {
    match role {
        BufferRole::Input => "input",
        BufferRole::Output => "output",
        BufferRole::InOut => "in-out",
    }
}

/// Preserve the declared storage-layout category in the inspection view.
fn storage_spelling(storage: MirTensorStorageLayout) -> &'static str {
    match storage {
        MirTensorStorageLayout::DeviceHandle => "device-handle",
        MirTensorStorageLayout::HostOwned => "host-owned",
        // Sparse layout is a distinct fact, not a synonym for either allocation location.
        MirTensorStorageLayout::Sparse => "sparse",
    }
}

/// Spell buffer retention policy independently of program execution lifetime.
fn lifetime_spelling(lifetime: BufferLifetime) -> &'static str {
    match lifetime {
        BufferLifetime::PerProgram => "per-program",
        BufferLifetime::PerStep => "per-step",
        BufferLifetime::ObservationPoint => "observation-point",
    }
}

/// Spell one resource slot's read/write access, not the buffer's aggregate role.
fn access_spelling(access: MirKernelResourceAccess) -> &'static str {
    match access {
        MirKernelResourceAccess::Read => "read",
        MirKernelResourceAccess::Write => "write",
        MirKernelResourceAccess::ReadWrite => "read-write",
    }
}

/// Spell when a result is observed, independently of buffer retention policy.
fn cadence_spelling(cadence: ObservationCadence) -> &'static str {
    match cadence {
        ObservationCadence::PerStep => "per-step",
        ObservationCadence::EndOfRun => "end-of-run",
    }
}

#[cfg(test)]
#[path = "composite_plan_test.rs"]
mod tests;
