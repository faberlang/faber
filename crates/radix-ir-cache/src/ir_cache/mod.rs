//! Versioned identities, derivation keys, and generation manifest contract for the local IR cache.

use std::fmt;

pub mod blob_envelope;
pub mod blob_store;
pub mod declaration_summary;
pub mod diagnostic_replay;
pub mod digest;
pub mod exact_hit;
pub mod generation_store;
#[cfg(feature = "hir-fhir")]
pub mod hir_validation;
pub mod host_lir;
pub mod host_mir;
pub mod host_mir_binary;
pub mod identity;
pub mod import_contract;
pub mod input_fingerprint;
pub mod maintenance;
pub mod manifest;
pub mod policy_fingerprint;
pub mod projection;
pub mod relocation;
pub mod semantic_digest;
pub mod standalone_air;
pub mod store_v2;
pub mod store_v2_budget;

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
pub use digest::{
    DerivationInputs, DerivationKey, PackageDerivationInputs, PayloadDigest, PayloadEncoding,
    Sha256Hex, compute_package_derivation_inputs_digest,
};
pub use exact_hit::{
    EXACT_HIT_SCHEMA_VERSION, ExactHitVerdict, ExactPackageKey, NegotiatedCapabilities,
    PackageRouteKind, TierSchemaSpec, WASM_TARGET_NAME, WholePackageBuildOutcome,
    WholePackageEligibility, WholePackageMissReason, WholePackagePublishEligibility,
    WholePackageReuseRequest, compute_exact_package_key, evaluate_exact_hit,
    evaluate_publish_eligibility, evaluate_publish_eligibility_with_replay,
    evaluate_request_eligibility,
};
pub use generation_store::{
    COMMIT_LOCK_FILE_NAME, CommitOutcome, CommitResult, GENERATION_EXTENSION, GENERATIONS_DIR_NAME,
    GenerationMissReason, GenerationOpenOutcome, GenerationStore, GenerationStoreError,
    HEAD_FILE_NAME, HeadPointer, MergeConflictPolicy, PIN_EXTENSION, PINS_DIR_NAME,
    PinnedGeneration, ReaderPin,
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

/// Schema version of the local v1 IR cache store contract.
pub const STORE_SCHEMA_VERSION: u32 = 1;

/// Package-local relative directory for the disposable v1 IR cache store.
pub const STORE_RELATIVE_ROOT: &str = "target/faber/ir/v1";

/// Typed contract validation, versioning, and canonical encoding errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreContractError {
    MissingSchemaVersion,
    InvalidSchemaVersion {
        detail: String,
    },
    UnsupportedSchemaVersion {
        found: u32,
        expected: u32,
    },
    InvalidEncoding {
        detail: String,
    },
    InvalidDigest {
        field: &'static str,
        found: String,
    },
    InvalidIdentity {
        field: &'static str,
        detail: String,
    },
    UnnormalizedPath {
        field: &'static str,
        path: String,
    },
    TierProfileMismatch {
        tier: ArtifactTier,
        profile_tier: ArtifactTier,
    },
    DuplicateArtifact {
        module: LogicalModuleId,
        tier: ArtifactTier,
        profile_key: String,
    },
    UnsortedArtifacts,
    DuplicateLink {
        from_module: LogicalModuleId,
        binding: String,
    },
    UnsortedLinks,
    InvalidLink {
        detail: String,
    },
    PackageInstanceMismatch {
        expected: PackageInstanceId,
        found: PackageInstanceId,
        context: &'static str,
    },
    InvalidManifest {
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
            Self::InvalidLink { detail } => write!(f, "invalid package link record: {detail}"),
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

pub fn validate_non_empty_field(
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

pub fn hash_len_prefixed_str(hasher: &mut handroll::Sha256, value: &str) {
    hasher.update(&(value.len() as u64).to_be_bytes());
    hasher.update(value.as_bytes());
}
