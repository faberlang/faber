//! Post-typecheck semantic fact tables, capability queries, borrow-region analysis,
//! dependency facts, and analyzed-application snapshots for Radix.

pub mod access_facts;
pub mod analyzed_application;
pub mod artifact_expr_facts;
pub mod capability;
pub mod def_id_closure;
pub mod dependency_facts;
pub mod function_facts;
pub mod passes;
pub mod qualified_identity;
pub mod resolved_use;
pub mod target_qualification;

pub(crate) use radix_semantic_core::{
    AccessMarker, AnnotationContractMetadata, ConversionPair, Primitive, RadixLaneMetadata,
    Resolver, SemanticError, SemanticGenericParamDefault, SemanticParamMode, SymbolKind, Type,
    TypeId, TypeTable, axis_correspondence, cli, coverage, error, file_interface, ordinal_u32,
    radix_contract, scaled_contraction, shape_obligations,
};

pub use access_facts::{
    AccessFact, AccessFactTable, DeadSourceFact, DeadSourceReason, analyze_access_facts,
    analyze_access_facts_with_types,
};
pub use analyzed_application::{
    AnalysisStamp, AnalyzedApplication, AnalyzedApplicationDriverFields, AnalyzedApplicationError,
    AnalyzedApplicationParts, AnalyzedModuleApplicationView, PackageImportIdentities,
    QualificationStatus, TargetQualification, qualify_for_target,
};
pub use capability::{
    CAPABILITY_VOCABULARY_VERSION, CapabilityAnswer, CapabilityFamily, CapabilityKind,
    CapabilityQueries, CapabilityQuery, CapabilityReason, CapturePosture, CaptureRequirement,
    DerivedCapabilityQueries, EffectPosture, ExportVisibility, FailClosedCapabilityQueries,
    FunctionCapabilityAnswer, FunctionCapabilityKind, FunctionCapabilityProof,
    FunctionCapabilityQueries, FunctionCapabilitySummary, FunctionProof, FunctionProvenanceSummary,
    FunctionProvenanceTable, FunctionSummary, IndexCapabilityAnswer, IndexCapabilityKind,
    IndexCapabilityProof, IndexCapabilityQueries, IndexCapabilitySummary, IndexProof, IndexSummary,
    LastUseFact, Liveness, ParameterAccess, ParameterAccessPosture, PlaceCapabilityAnswer,
    PlaceCapabilityKind, PlaceCapabilityProof, PlaceCapabilityQueries, PlaceCapabilitySummary,
    PlaceProof, RecursionOutcome, RegionRelationship, RequiredRegionRelationships,
    ReturnedBorrowProvenance, SolvedIndexedIdentity, TypeCapabilityAnswer, TypeCapabilityKind,
    TypeCapabilityProof, TypeCapabilityQueries, TypeCapabilitySummary, TypeProof, TypeSummary,
};
pub use def_id_closure::{
    DEF_ID_CLOSURE_CODE, DEF_ID_CLOSURE_ISSUE, check_def_id_closure, def_id_closure_gaps,
    emit_def_table_name, missing_emit_def_diagnostic, resolved_reference_defs,
};
pub use dependency_facts::{
    DependencyAnalysisInput, DependencyEdge, DependencyEdgeKind, DependencyEdgeProvenance,
    DependencyEvidenceOrigin, DependencyFactInvalidation, DependencyFactProvenance,
    DependencyFactTable, DependencyModuleKey, DependencyOwner, DependencyPhase, DependencyTarget,
    EvidenceStatus, HostContractFact, HostContractOrigin, ImportBindingKind, ImportDeclarationFact,
    IncompleteEvidenceReason, IntrinsicCallFact, LocalHandlerDeclaration, LocalHandlerRegistration,
    NestedCallableMetadata, OpenCallableKind, OpenCallableSet, OwnerDependencyRow, RouteEvidence,
    RouteEvidenceKind, RouteIdentity, RouteOperandEvidence, RouteOperandRole, RouteOperandValue,
    StaticHandlerOp, TypeDemandRole, TypeDependencyFact, ValidatedDependencyFacts,
    analyze_dependency_facts, analyze_dependency_facts_with_presentation, compute_module_revision,
    compute_type_arena_revision, hash_provider_revisions, remap_dependency_facts,
};
pub use function_facts::{
    CaptureFact, CaptureMode, FunctionFact, FunctionFactTable, analyze_function_facts,
};
pub use qualified_identity::{
    QualifiedDeclKind, QualifiedIdentity, QualifiedIdentityTable, build_qualified_identities,
};
pub use resolved_use::{
    ResolvedUse, ResolvedUseIndex, ResolvedUseKey, ResolvedUseKind, analyze_resolved_uses,
};
