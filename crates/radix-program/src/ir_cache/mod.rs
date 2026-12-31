//! Versioned identities, derivation keys, and generation manifest contract for the local IR cache.
//!
//! Core store mechanics, blob envelopes, generation manifests, declaration summaries,
//! semantic digests, diagnostic replay, and host/KIR/AIR caches live in [`radix_ir_cache`].
//! Package-integrated invalidation, lazy reload, export, and validation modules live here.

#[cfg(feature = "hir-fhir")]
pub use radix_ir_cache::ir_cache::hir_validation;
pub use radix_ir_cache::ir_cache::*;
pub use radix_ir_cache::ir_cache::{
    blob_envelope, blob_store, declaration_summary, diagnostic_replay, digest, exact_hit,
    generation_store, host_lir, host_mir, host_mir_binary, identity, import_contract,
    input_fingerprint, maintenance, manifest, policy_fingerprint, projection, relocation,
    semantic_digest, standalone_air, store_v2, store_v2_budget,
};

mod combined_invalidation;
mod comptime_reads;
mod device_demand;
#[cfg(feature = "hir-fhir")]
mod dual_export;
mod frontend_skip;
mod invalidation_plan;
#[cfg(feature = "hir-fhir")]
mod lazy_reload;
mod package_checks;
mod package_kir;
mod package_record;
#[cfg(feature = "hir-fhir")]
mod standalone_export;
mod template_deps;
mod transport_reuse;
#[cfg(feature = "hir-fhir")]
mod unit_reconstruct;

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
#[cfg(feature = "hir-fhir")]
pub use dual_export::{
    CachedHirCandidate, CachedHirPayload, DUAL_EXPORT_SCHEMA_VERSION, DualExportOptions,
    DualExportOutput, DualExportRefusal, DualExportRouteStatus, DualExportTierReport,
    dual_export_support_matrix, export_dual_document_to_path, project_dual_document,
    strip_dual_document, strip_dual_document_to_path,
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
#[cfg(feature = "hir-fhir")]
pub use standalone_export::{
    StandaloneExportError, StandaloneExportRequest, StandaloneExportRoute, StandaloneExportSupport,
    StandaloneExportedDocument, StandaloneModuleSpec, StandaloneProviderTarget,
    export_standalone_hir_document, export_standalone_hir_to_path, standalone_export_support,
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

#[cfg(test)]
#[path = "ir_cache_suite_test.rs"]
mod ir_cache_suite_test;

#[cfg(test)]
#[path = "ir_cache_test.rs"]
mod ir_cache_test;

#[cfg(all(test, feature = "hir-fhir"))]
#[path = "hir_invalidation_matrix_test.rs"]
mod hir_invalidation_matrix_test;
