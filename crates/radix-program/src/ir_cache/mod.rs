//! Versioned identities, derivation keys, and generation manifest contract for the local IR cache.
//!
//! This module defines the pure data model shared across compiler and CLI cache layers under
//! [`STORE_RELATIVE_ROOT`] (`target/faber/ir/v1`). One [`LogicalModuleId`] can carry multiple
//! independently materialized tier and [`TierProfile`] payloads; a [`GenerationManifest`] pins the
//! exact set of module artifacts and resolved package links used together for a generation.
//!
//! Content-addressed immutable blob publication and verified reads live in [`blob_store`].
//! Atomic generation commits and reader-pinned snapshots live in [`generation_store`].
//! Cache-scoped garbage collection, byte budgeting, clean, and bypass live in [`maintenance`].

use std::fmt;

mod blob_envelope;
mod blob_store;
mod combined_invalidation;
mod comptime_reads;
mod declaration_summary;
mod device_demand;
mod diagnostic_replay;
mod digest;
#[cfg(feature = "hir-fhir")]
mod dual_export;
mod exact_hit;
mod frontend_skip;
mod generation_store;
#[cfg(feature = "hir-fhir")]
mod hir_validation;
mod host_lir;
mod host_mir;
mod host_mir_binary;
mod identity;
mod import_contract;
mod input_fingerprint;
mod invalidation_plan;
#[cfg(feature = "hir-fhir")]
mod lazy_reload;
mod maintenance;
mod manifest;
mod package_checks;
mod package_kir;
mod package_record;
mod policy_fingerprint;
mod projection;
mod relocation;
mod semantic_digest;
mod standalone_air;
#[cfg(feature = "hir-fhir")]
mod standalone_export;
mod store_v2;
mod store_v2_budget;
mod template_deps;
mod transport_reuse;
#[cfg(feature = "hir-fhir")]
mod unit_reconstruct;

pub use blob_envelope::{
    BlobCodec, BlobEnvelopeError, BlobEnvelopeHeader, BlobEnvelopeLimits, BlobStorageFormat,
    DEFAULT_MAX_STORED_BYTES, DEFAULT_MAX_UNCOMPRESSED_BYTES, ENVELOPE_FLAGS_NONE,
    ENVELOPE_HEADER_LEN, ENVELOPE_MAGIC, ENVELOPE_SCHEMA_VERSION, MAX_ZSTD_WINDOW_LOG,
    MIN_COMPRESS_INPUT_BYTES, PreparedV2Blob, ZSTD_COMPRESSION_LEVEL, decode_v2_header,
    decode_v2_to_vec, encode_v2_envelope, inspect_v2_envelope_file, stream_decode_v2_reader,
    validate_v2_header_bounds,
};
pub use blob_store::{
    BLOB_EXTENSION, BLOBS_DIR_NAME, BlobDurability, BlobMissReason, BlobPublishOutcome,
    BlobReadOutcome, BlobStore, BlobStoreError, BlobVerifyOutcome, TMP_DIR_NAME,
};
pub use combined_invalidation::{
    ALLOWLIST_SCHEMA_VERSION, AllowlistEntry, AllowlistLayer, ColdPathExclusion,
    ColdPathExclusionEntry, CombinedDecision, CombinedInputs, CombinedInvalidationReason,
    CombinedMissReason, CombinedReuseClass, EligibilityClass, evaluate_combined_eligibility,
    ir_cache_allowlist, ir_cache_cold_path_exclusions,
};
pub use comptime_reads::{
    COMPTIME_READS_SCHEMA_VERSION, ComptimeBodyRead, ComptimeEmbeddedInput, ComptimeReadCapture,
    ComptimeReadKind, ComptimeReadManifest, ComptimeReadValidity, ComptimeReevaluateReason,
    ComptimeReuseVerdict, ComptimeUnknownReadReason, DownstreamFoldVerdict,
    DownstreamInvalidationReason, capture_comptime_reads_before_eval,
    compute_comptime_summary_digest, decide_downstream_after_republish, evaluate_comptime_reuse,
    evaluate_comptime_reuse_from_manifests,
};
pub use generation_store::{
    COMMIT_LOCK_FILE_NAME, CommitOutcome, CommitResult, GENERATION_EXTENSION, GENERATIONS_DIR_NAME,
    GenerationMissReason, GenerationOpenOutcome, GenerationStore, GenerationStoreError,
    HEAD_FILE_NAME, HeadPointer, MergeConflictPolicy, PIN_EXTENSION, PINS_DIR_NAME,
    PinnedGeneration, ReaderPin,
};

pub use declaration_summary::{
    DECLARATION_SUMMARY_SCHEMA_VERSION, DeclarationId, DeclarationInventory, DeclarationSummary,
    DeclarationSummaryError, LiveProviderRequirement, MemberId, MetadataPresence,
    SummaryAliasExport, SummaryAnnotationContract, SummaryAnnotationContractField,
    SummaryAppliedArg, SummaryAssocSizeSupply, SummaryAssocSizeSupplyRow, SummaryBodyChannel,
    SummaryBodyChannelState, SummaryBuiltinNominal, SummaryCallable, SummaryCallableParam,
    SummaryConstValue, SummaryDeclarationKind, SummaryDeprecation, SummaryDeviceContract,
    SummaryDeviceRole, SummaryDeviceVisibility, SummaryEligibility, SummaryEligibilityContract,
    SummaryEligibilityProof, SummaryEnumVariant, SummaryExport, SummaryExportKind,
    SummaryFieldDefault, SummaryFieldWalkTemplateState, SummaryGenericParam,
    SummaryGenericParamDefault, SummaryIndex, SummaryMemberDeprecation, SummaryMemberKind,
    SummaryMethodExport, SummaryNominalExport, SummaryNominalKind, SummaryNominalType,
    SummaryOrphanMetadata, SummaryParam, SummaryPolicyArg, SummaryQualifiedIdentity,
    SummaryRouteExport, SummaryRouteHandlerKind, SummarySpaceAxis, SummarySpaceExport,
    SummarySpaceMethod, SummaryStructExport, SummaryStructField,
    SummaryTensorEdgePolicyRequirement, SummaryType, SummaryTypeParamConstraint,
    SummaryUnavailable, SummaryUnboundSizeParam, SummaryVisibility, SummaryWordPolicyParam,
    canonical_interface_identity_for_module, project_summaries_into_arenas,
};
pub use diagnostic_replay::{
    DIAGNOSTIC_REPLAY_SCHEMA_VERSION, DiagnosticPolicyScopeMode, DiagnosticReplayArg,
    DiagnosticReplayEligibility, DiagnosticReplayHit, DiagnosticReplayMissReason,
    DiagnosticReplayOutcome, DiagnosticReplayPolicy, DiagnosticReplayRecord,
    DiagnosticReplayRequest, DiagnosticStage, ModuleDiagnosticState, ProviderFailureState,
    RecordedDeprecationState, RecordedDirectiveLevel, RecordedScopedPolicy,
    RenderedReplayedDiagnostic, ReplayedDiagnosticFact, ReplayedSeverity, compute_line_col_1based,
    deprecation_policy_digest, evaluate_warning_bearing_hit_eligibility,
    load_diagnostic_replay_blob, publish_diagnostic_replay_blob,
    render_replayed_diagnostics_with_pack, replay_diagnostics_for_hit,
};

pub use device_demand::{
    DEVICE_DEMAND_SCHEMA_VERSION, DemandEvidenceState, DemandFallbackReason, DemandTargetExport,
    DeviceCallRewriteRecord, DeviceCloneIdentity, DeviceDemandAudit, DeviceDemandInvalidationPlan,
    DeviceDemandPolicyProfile, DeviceDemandReuseVerdict, DeviceDemandSnapshot, DeviceRefusalRecord,
    ModuleDeviceDemandSummary, ProviderCloneAction, ProviderDemandDelta, RecomputedDemands,
    capture_device_demand_snapshot, capture_device_demand_snapshot_for_package,
    capture_device_demand_snapshot_if_applicable, extract_all_module_demand_summaries_for_package,
    extract_module_demand_summary, extract_module_demand_summary_for_package,
    plan_device_demand_invalidation, recompute_effective_demands,
    reconcile_with_clean_qualification,
};
pub use digest::{
    DerivationInputs, DerivationKey, PackageDerivationInputs, PayloadDigest, PayloadEncoding,
    Sha256Hex, compute_package_derivation_inputs_digest,
};
#[cfg(feature = "hir-fhir")]
pub use dual_export::{
    CachedHirCandidate, CachedHirPayload, DUAL_EXPORT_SCHEMA_VERSION, DualExportOptions,
    DualExportOutput, DualExportRefusal, DualExportRouteStatus, DualExportTierReport,
    dual_export_support_matrix, export_dual_document_to_path, project_dual_document,
    strip_dual_document, strip_dual_document_to_path,
};
pub use exact_hit::{
    EXACT_HIT_SCHEMA_VERSION, ExactHitVerdict, ExactPackageKey, NegotiatedCapabilities,
    PackageRouteKind, TierSchemaSpec, WASM_TARGET_NAME, WholePackageBuildOutcome,
    WholePackageEligibility, WholePackageMissReason, WholePackagePublishEligibility,
    WholePackageReuseRequest, compute_exact_package_key, evaluate_exact_hit,
    evaluate_publish_eligibility, evaluate_publish_eligibility_with_replay,
    evaluate_request_eligibility,
};
pub use frontend_skip::{
    FRONTEND_SKIP_SCHEMA_VERSION, FrontendSkipBaseline, FrontendSkipBaselineModule,
    FrontendSkipLibraryFacts, FrontendSkipMissReason, FrontendSkipModuleEvidence,
    check_evidence_eligible, check_evidence_eligible_with_template_deps,
    check_import_contract_eligible, check_library_summary_eligible_with_template_deps,
    check_package_routes_for_non_device_skip,
    check_package_routes_for_non_device_skip_with_template_deps,
    check_summary_eligible_for_non_device_skip, check_summary_eligible_with_template_deps,
    compute_non_device_semantic_digest, compute_non_device_semantic_digest_with_template_deps,
    has_hir_comptime_or_kernel, has_hir_param_defaults, logical_module_id_for_source,
    summary_has_generic_or_default, validate_external_inputs_unchanged,
};
#[cfg(feature = "hir-fhir")]
pub use hir_validation::{
    ExternalDefValidationError, ValidatedExternalDefs, build_external_definition_map,
    decode_package_hir_sexp, validate_package_hir_artifact,
};
pub use host_lir::{
    HOST_LIR_CACHE_SCHEMA_VERSION, HOST_LIR_DEFAULT_CALL_CONV, HOST_LIR_DEFAULT_LAYOUT_VERSION,
    HOST_LIR_DISPLAY_NAME, HOST_LIR_PROFILE_CLIF_HOST, HostLirAbiProfile, HostLirCache,
    HostLirCacheError, HostLirCacheKey, HostLirCacheKeyError, HostLirCacheKeyInputs,
    HostLirCachedArtifact, HostLirComputeOutcome, HostLirEndian, HostLirLookupOutcome,
    HostLirLoweringSettings, HostLirMissReason, HostLirPublishOutcome, HostLirWireFamily,
};
pub use host_mir::{
    HOST_MIR_CACHE_SCHEMA_VERSION, HOST_MIR_DISPLAY_NAME, HOST_MIR_PROFILE_PLAIN_HOST,
    HOST_MIR_WIRE_SCHEMA_VERSION, HostMirBatchPublishOutcome, HostMirCache, HostMirCacheContext,
    HostMirCacheError, HostMirCacheKey, HostMirCacheKeyError, HostMirCacheKeyInputs,
    HostMirCachedArtifact, HostMirComputeOutcome, HostMirDecodedLookupOutcome, HostMirEligibility,
    HostMirIneligibilityReason, HostMirLookupOutcome, HostMirLookupSession, HostMirLoweringPolicy,
    HostMirMissReason, HostMirPublishOutcome, HostMirResolvedImport,
};
#[cfg(feature = "package-mir")]
pub use host_mir::{
    check_local_unit_host_mir_eligibility, compute_imported_function_params_digest,
    compute_imported_nominal_layouts_digest, compute_validated_hir_digest,
    reconstruct_plain_host_mir_unit, unserializable_mir_sidecar, validate_self_contained_mir_bytes,
};
pub use host_mir_binary::{HOST_MIR_BINARY_FORMAT_VERSION, HOST_MIR_BINARY_MAGIC};
#[cfg(feature = "package-mir")]
pub use host_mir_binary::{
    decode_binary_host_mir_bytes, encode_binary_host_mir_bytes,
    reconstruct_binary_plain_host_mir_unit, validate_binary_host_mir_bytes,
};
pub use identity::{
    ArtifactTier, HirInitMode, LogicalModuleId, PackageInstanceId, ProviderCarriageMode,
    TierPolicy, TierProfile, normalize_source_path, validate_normalized_source_path,
};
pub use import_contract::{
    ContractAccessSeam, ContractEdgeOrigin, ContractTargetIdentity, ContractVisibilityTier,
    FileInterfaceSlot, IMPORT_CONTRACT_SCHEMA_VERSION, ImplicitConsoleContract, ImportBindingForm,
    ImportContractCaptureContext, ImportContractEligibility, ImportContractError,
    ImportContractMismatchReason, ImportContractVerification, ImportReexportVisibility,
    ResolvedImportContract, ResolvedNamespaceBinding, SelectiveBindingRecord,
    SelectiveImportRecord, ShadowProbeSlot, TemplateMountBinding, TestSelfImportContract,
    UnsupportedSeamReason,
};
pub use input_fingerprint::{
    FileStateDigest, ImportBindingKind, ImportTargetIdentity, InputCaptureContext,
    InputFingerprintError, InputMismatchReason, InputRevalidationOutcome, LibraryHomePolicy,
    LibrarySearchRootSnapshot, LockedProviderRootSnapshot, NegativeLookupRecord, NormaIdentity,
    ObservedImport, PackageInputFingerprint, ResolvedImportRecord, SelectedLibrarySnapshot,
    TemplateMountSnapshot, scan_library_specifiers_in_bytes,
};
pub use invalidation_plan::{
    AuditOutcome, AuditReport, INVALIDATION_PLAN_SCHEMA_VERSION, InvalidationPlan,
    InvalidationReason, PackagePlanSnapshot, PlanStage, PlanSummary, ResolvedDependencyEdge,
    StageAuditCounts, StagePrediction, UnitAuditEntry, UnitGroundTruth, UnitKind, UnitPlan,
    UnitSnapshot, audit_plan_against_fresh_builds, capture_snapshot_from_analyzed_program,
    capture_snapshot_from_analyzed_program_with_comptime_reads, plan_invalidation,
};
#[cfg(feature = "hir-fhir")]
pub use lazy_reload::{
    LazyProviderReloadRequest, LazyReloadContext, LazyReloadFailure, NodeExecutionPlan,
    plan_mixed_build_nodes, provider_unit_from_analyzed, reload_cached_provider,
};
pub use maintenance::{
    CacheControlMode, CacheDegradationReason, CacheOpOutcome, CleanHookReport, CleanReport,
    DEFAULT_MAX_BYTES, DEFAULT_STALE_TMP_AGE, FaultInjection, GcReport, MaintenanceError,
    ManagedCache, StorageBudget, StoreFaultPolicy, clean_store, clean_store_at,
    clean_store_at_with_hook, clean_store_with_hook, collect_garbage, collect_garbage_at,
    maybe_collect_garbage, measure_store_bytes_if_exists,
};
pub use manifest::{
    EntryMetadata, GenerationId, GenerationManifest, ModuleArtifactRecord, PackageLinkKind,
    PackageLinkRecord,
};
pub use package_checks::{
    ModuleRouteFacts, ModuleUnsupportedFlags, PackageCheckFallbackReason, PackageCheckSummary,
    RouteDefinitionFact, RouteHandlerVisibility, RouteModuleOrigin, RouteSpan, RouteUseSiteFact,
    SummaryPackageCheckOutcome, SummaryPackageCheckResult, check_package_routes_from_summaries,
};
pub use package_kir::{
    PACKAGE_KIR_CACHE_SCHEMA_VERSION, PACKAGE_KIR_DEFAULT_DEVICE_DOCUMENT,
    PACKAGE_KIR_DISPLAY_NAME, PACKAGE_KIR_DOCUMENT_HEADER, PACKAGE_KIR_METADATA_DISPLAY_NAME,
    PACKAGE_KIR_METADATA_SOURCE_PATH, PACKAGE_KIR_PROFILE_PREFIX, PackageKirAdmissionFacts,
    PackageKirAssociations, PackageKirCache, PackageKirCacheError, PackageKirCacheKey,
    PackageKirCacheKeyInputs, PackageKirCacheRecord, PackageKirCachedArtifact,
    PackageKirComputeOutcome, PackageKirKernelGraph, PackageKirKeyError, PackageKirLookupOutcome,
    PackageKirMissReason, PackageKirOptions, PackageKirPublishOutcome, PackageKirValidationMode,
    SUPPORTED_KIR_PROFILES, extract_kir_document_section, is_supported_kir_profile,
};
pub use package_record::{
    ADMISSION_RECORD_DISPLAY_NAME, ADMISSION_RECORD_SOURCE_PATH, BlobPublishStats,
    DEVICE_DEMAND_DISPLAY_NAME, DEVICE_DEMAND_SOURCE_PATH, DIAGNOSTIC_REPLAY_DISPLAY_NAME,
    DIAGNOSTIC_REPLAY_SOURCE_PATH, LoadedPackageMetadata, LoadedPackageRecord,
    PACKAGE_JSON_VERSION, PACKAGE_RECORD_SCHEMA_VERSION, PackageManifestMetadata,
    PackageRecordMissReason, PersistedModuleEntry, PersistedPackageAdmissionRecord,
    PersistedPolicySummary, PersistedProviderBinding, PreflightAdmissionFacts, PublishPackageError,
    PublishPackageResult, TEMPLATE_DEPS_DISPLAY_NAME, TEMPLATE_DEPS_SOURCE_PATH,
    ValidatedModuleDocument, ValidatedPackagePublishInput, load_device_demand_record,
    load_diagnostic_replay_record, load_template_deps_record, load_validated_package,
    load_validated_package_metadata, publish_validated_package,
    publish_validated_package_with_all_metadata, publish_validated_package_with_diagnostic_replay,
    publish_validated_package_with_metadata,
};
pub use policy_fingerprint::{
    CommandMode, DiagnosticCapPolicy, DiagnosticLevelPolicy, DiagnosticPolicyRule,
    EffectivePolicyFingerprint, ModeAndLintPolicy, POLICY_FINGERPRINT_SCHEMA_VERSION,
    PolicyDisableReason, PolicyFingerprintError, ProducerIdentity, ReaderPackFingerprint,
    ReuseEligibility, SourcePolicyInputs, TargetPolicyInputs, TierLoweringPolicy,
    reader_pack_rows_digest,
};
pub use projection::{
    BareMarkerPolicy, ByteEditRecord, ByteRange, CachedIrSectionSpec, CachedSectionDigest,
    DualExportBoundary, ExistingIrSectionSlice, FreshnessStampCheck, IntegritySurfaceReport,
    LineEndingStyle, OriginalBytesRetention, OriginalDocumentSlice, PROJECTION_SCHEMA_VERSION,
    PayloadDigestCheck, PreservedSectionSlice, ProjectionEditKind, ProjectionIntegritySurface,
    ProjectionOutput, ProjectionOutputMode, ProjectionRefusalReason, ReversalMetadata,
    SIGNATURE_SECTION_RANK, SignatureMarkerInfo, SignatureTrailerCheck, SignatureTrailerInfo,
    SignedInputPolicy, SourceProjectionPlan, inspect_integrity_surfaces, inspect_signature_trailer,
    merge_cached_sections, public_sexp_tier_name, snapshot_original_document,
    strip_cached_sections,
};
pub use relocation::{
    CanonicalExportKey, CanonicalTargetDescriptor, ConsumerRefId, ImportedReferenceRecord,
    ImportedReferenceTable, LocalIdSpace, ProviderExportEntry, ProviderExportMap,
    ProviderModuleExports, RELOCATION_SCHEMA_VERSION, ReferenceBindingMode, RelocationDeclKind,
    RelocationEligibility, RelocationError, RelocationIneligibilityReason, RelocationMissReason,
    RelocationResolution, ResolvedBindingKind, ResolvedReference, SyntheticTargetKind,
    compute_contract_digest, resolve_relocations,
};
pub use semantic_digest::{
    DeclarationProvenance, DigestFreshness, LineColumn, MemberProvenance, ProvenanceTable,
    SEMANTIC_DIGEST_SCHEMA_VERSION, SemanticDigestError, SemanticFrameSink,
    SemanticInterfaceDigest, SourceLocation, SummaryDigestOutcome, UnprovableFreshnessReason,
    compute_semantic_digest, compute_semantic_digest_with_sink, digest_summary_with_provenance,
    frame_semantic_summary_into,
};
pub use standalone_air::{
    AirMathPolicy, CachedDiagnosticArg, CachedDiagnosticIdentity, CachedDiagnosticSpan,
    STANDALONE_AIR_CACHE_SCHEMA_VERSION, STANDALONE_AIR_METADATA_DISPLAY_NAME,
    STANDALONE_AIR_METADATA_SOURCE_PATH, STANDALONE_AIR_PROFILE_PREFIX,
    StandaloneAirAdmissionFacts, StandaloneAirCacheError, StandaloneAirCacheOutcome,
    StandaloneAirCacheRecord, StandaloneAirCacheRequest, StandaloneAirCacheResult,
    StandaloneAirDependencyEvidence, StandaloneAirMissReason, StandaloneAirMode,
    StandaloneAirRoute, StandaloneAirTransformProfile, derive_standalone_air_key,
    emit_or_load_standalone_air, validate_standalone_air_section,
};
#[cfg(feature = "hir-fhir")]
pub use standalone_export::{
    StandaloneExportError, StandaloneExportRequest, StandaloneExportRoute, StandaloneExportSupport,
    StandaloneExportedDocument, StandaloneModuleSpec, StandaloneProviderTarget,
    export_standalone_hir_document, export_standalone_hir_to_path, standalone_export_support,
};
pub use store_v2::{
    BUDGET_STATE_FILE_NAME, CommitLockGuard, HEAD_EXTENSION, HEADS_DIR_NAME, HeadPointerV2,
    LIFETIME_LOCK_FILE_NAME, LLVM_FRAG_STAGE_DIR_PREFIX, LLVM_FRAGMENTS_DIR_NAME,
    LLVM_THINLTO_CACHE_DIR_NAME, LegacyV1Inspection, LifetimeExclusiveLease, LifetimeSharedLease,
    OUTPUTS_DIR_NAME, ROUTE_AIR, ROUTE_CHECK, ROUTE_CLIF_BUILD, ROUTE_CLIF_MIR, ROUTE_DEFAULT,
    ROUTE_KIR, ROUTE_LIR, ROUTE_LLVM_BUILD, ROUTE_LLVM_EMIT, ROUTE_RUN, ROUTE_TEST,
    ROUTE_WASM_BUILD, ROUTE_WASM_EMIT, STORE_V2_RELATIVE_ROOT, STORE_V2_SCHEMA_VERSION,
    V2CleanOutcome, V2CleanReport, V2GcOutcome, V2GcReport, V2HeadRoute, V2LockContentionStatus,
    V2LockProbe, V2MissReason, V2OpenOutcome, V2Snapshot, V2SnapshotOutcome, V2SnapshotView,
    V2Store, V2StoreError, V2StoreStatus, WASM_FRAG_STAGE_DIR_PREFIX, WASM_FRAGMENTS_DIR_NAME,
    clean_legacy_v1_store, inspect_legacy_v1_store,
};
pub use store_v2_budget::{
    ACCOUNTING_REFRESH_INTERVAL, MAX_TEMP_OVERSHOOT_BYTES_CAP, MAX_TEMP_OVERSHOOT_FRACTION_DENOM,
    RESERVATION_STALE_AGE, V2BudgetReservation, V2BudgetState, V2PendingReservation, V2RouteUsage,
    budget_overshoot_limit,
};
pub use template_deps::{
    ConcreteArgWitness, ModuleTemplateDeps, PackageTemplateDeps, ProviderTemplateBodies,
    TEMPLATE_DEPS_SCHEMA_VERSION, TemplateDepKind, TemplateDepRecord, TemplateDepsError,
    TemplateInstantiationKey, TemplateInvalidationReason, TemplateMissReason, TemplateReuseVerdict,
    capture_template_deps_from_analyzed_program, evaluate_module_template_reuse,
    evaluate_package_template_reuse, project_template_deps_for_incremental,
};
pub use transport_reuse::{
    TRANSPORT_REUSE_SCHEMA_VERSION, TransportReuseEvidence, TransportReuseKey,
    TransportReuseMissReason, TransportReuseVerdict, evaluate_module_transport_reuse,
    read_reusable_module_blob,
};
#[cfg(feature = "hir-fhir")]
pub use transport_reuse::{compute_own_unit_wire_digest, compute_retained_provider_closure_digest};
#[cfg(feature = "hir-fhir")]
pub use unit_reconstruct::{
    ReconstructedUnit, UnitReconstructContext, UnitReconstructMissReason, UnitReconstructOutcome,
    reconstruct_package_unit, reconstruct_package_unit_from_entry,
};

/// Schema version of the local v1 IR cache store contract.
pub const STORE_SCHEMA_VERSION: u32 = 1;

/// Package-local relative directory for the disposable v1 IR cache store.
///
/// The store sits alongside, and does not replace, `target/faber-hir`.
pub const STORE_RELATIVE_ROOT: &str = "target/faber/ir/v1";

/// Typed contract validation, versioning, and canonical encoding errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreContractError {
    /// Serialized manifest omitted the required `schema_version` field.
    MissingSchemaVersion,
    /// Serialized manifest carried a `schema_version` that is not a valid `u32`.
    InvalidSchemaVersion {
        /// Human-readable description of the malformed version value.
        detail: String,
    },
    /// Serialized manifest or derivation input used an unsupported schema version.
    UnsupportedSchemaVersion {
        /// Schema version found in the input.
        found: u32,
        /// Schema version expected by this reader ([`STORE_SCHEMA_VERSION`]).
        expected: u32,
    },
    /// Canonical JSON encoding or decoding failed.
    InvalidEncoding {
        /// Human-readable description of the codec failure.
        detail: String,
    },
    /// A digest field was not 64 lowercase hexadecimal ASCII characters.
    InvalidDigest {
        /// Field name carrying the invalid digest.
        field: &'static str,
        /// Rejected digest text.
        found: String,
    },
    /// A required identity or profile identifier was empty or contained invalid characters.
    InvalidIdentity {
        /// Field name carrying the invalid value.
        field: &'static str,
        /// Human-readable validation failure reason.
        detail: String,
    },
    /// A module source path was not in normalized forward-slash relative form.
    UnnormalizedPath {
        /// Field name carrying the rejected path.
        field: &'static str,
        /// Rejected path string.
        path: String,
    },
    /// A [`ModuleArtifactRecord`]'s `tier` did not match its `profile.tier()`.
    TierProfileMismatch {
        /// Declared record tier.
        tier: ArtifactTier,
        /// Tier implied by the record's [`TierProfile`].
        profile_tier: ArtifactTier,
    },
    /// Two module artifact records claimed the same `(module, tier, profile)` slot.
    DuplicateArtifact {
        /// Conflicting module identity.
        module: LogicalModuleId,
        /// Conflicting artifact tier.
        tier: ArtifactTier,
        /// Canonical description of the conflicting profile.
        profile_key: String,
    },
    /// Module artifact records were not strictly ordered by `(module, tier, profile)`.
    UnsortedArtifacts,
    /// Two package link records claimed the same `(from_module, binding)` slot.
    DuplicateLink {
        /// Importing module identity.
        from_module: LogicalModuleId,
        /// Duplicate binding name.
        binding: String,
    },
    /// Package link records were not strictly ordered by `(from_module, binding)`.
    UnsortedLinks,
    /// A package link violated local/library package ownership rules.
    InvalidLink {
        /// Human-readable explanation of the invalid link.
        detail: String,
    },
    /// A record referenced a package instance different from the manifest's package instance.
    PackageInstanceMismatch {
        /// Manifest package instance.
        expected: PackageInstanceId,
        /// Conflicting package instance found on the record.
        found: PackageInstanceId,
        /// Location within the manifest where the mismatch occurred.
        context: &'static str,
    },
    /// A manifest-level field or invariant was invalid.
    InvalidManifest {
        /// Human-readable validation failure reason.
        detail: String,
    },
}

impl fmt::Display for StoreContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSchemaVersion => {
                f.write_str("IR cache manifest is missing required `schema_version`")
            }
            Self::InvalidSchemaVersion { detail } => {
                write!(f, "invalid IR cache `schema_version`: {detail}")
            }
            Self::UnsupportedSchemaVersion { found, expected } => write!(
                f,
                "unsupported IR cache schema version {found} (expected {expected})"
            ),
            Self::InvalidEncoding { detail } => {
                write!(f, "invalid IR cache canonical encoding: {detail}")
            }
            Self::InvalidDigest { field, found } => {
                write!(f, "invalid SHA-256 hex digest in `{field}`: `{found}`")
            }
            Self::InvalidIdentity { field, detail } => {
                write!(f, "invalid IR cache identity in `{field}`: {detail}")
            }
            Self::UnnormalizedPath { field, path } => {
                write!(f, "unnormalized IR cache path in `{field}`: `{path}`")
            }
            Self::TierProfileMismatch { tier, profile_tier } => write!(
                f,
                "artifact record tier `{}` does not match profile tier `{}`",
                tier.as_str(),
                profile_tier.as_str()
            ),
            Self::DuplicateArtifact {
                module,
                tier,
                profile_key,
            } => write!(
                f,
                "duplicate artifact record for module `{}` tier `{}` profile `{profile_key}`",
                module.canonical_label(),
                tier.as_str()
            ),
            Self::UnsortedArtifacts => {
                f.write_str("IR cache manifest artifacts are not in canonical sorted order")
            }
            Self::DuplicateLink {
                from_module,
                binding,
            } => write!(
                f,
                "duplicate package link binding `{binding}` in module `{}`",
                from_module.canonical_label()
            ),
            Self::UnsortedLinks => {
                f.write_str("IR cache manifest links are not in canonical sorted order")
            }
            Self::InvalidLink { detail } => {
                write!(f, "invalid package link record: {detail}")
            }
            Self::PackageInstanceMismatch {
                expected,
                found,
                context,
            } => write!(
                f,
                "package instance mismatch in {context}: expected `{}`, found `{}`",
                expected.canonical_label(),
                found.canonical_label()
            ),
            Self::InvalidManifest { detail } => {
                write!(f, "invalid IR cache generation manifest: {detail}")
            }
        }
    }
}

impl std::error::Error for StoreContractError {}

pub(crate) fn validate_non_empty_field(
    field: &'static str,
    value: &str,
) -> Result<(), StoreContractError> {
    if value.is_empty() {
        return Err(StoreContractError::InvalidIdentity {
            field,
            detail: "must not be empty".to_owned(),
        });
    }
    if value.contains('\0') {
        return Err(StoreContractError::InvalidIdentity {
            field,
            detail: "must not contain NUL bytes".to_owned(),
        });
    }
    Ok(())
}

pub(crate) fn hash_len_prefixed_str(hasher: &mut handroll::Sha256, value: &str) {
    hasher.update(&(value.len() as u64).to_be_bytes());
    hasher.update(value.as_bytes());
}

#[cfg(test)]
#[path = "ir_cache_test.rs"]
mod ir_cache_test;

#[cfg(all(test, feature = "hir-fhir"))]
#[path = "hir_invalidation_matrix_test.rs"]
mod hir_invalidation_matrix_test;
