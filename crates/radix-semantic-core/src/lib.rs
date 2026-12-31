//! Core semantic data structures, resolver, file interfaces, facts, and shared pass helpers.

pub mod access_facts;
pub mod analyzed_application;
pub mod annotation_contract;
pub mod artifact_expr_facts;
pub mod axis_concat;
pub mod axis_correspondence;
pub mod broadcast_reduction;
pub mod builtins;
pub mod capability;
pub mod catalog;
pub mod catalog_semantic;
pub mod catalog_syntax;
pub mod cli;
pub mod coverage;
pub mod def_id_closure;
pub mod dependency_facts;
pub mod deprecated_io {
    /// Non-identifier import contract key, also the provider specifier.
    pub const CONSOLE: &str = "norma:console";
    /// Internal symbol for the Faber 1.x deprecated console namespace.
    pub use radix_types::DEPRECATED_IO_CONSOLE_NAMESPACE as CONSOLE_NAMESPACE;
}
pub mod dot4;
pub mod embed;
pub mod error;
pub mod evm_contract;
pub mod faber_annotations;
pub mod file_interface;
pub mod file_interface_default;
pub mod file_interface_field_walk;
pub mod format_type;
pub mod function_facts;
pub mod heap_type;
pub mod index;
pub mod index_infer;
pub mod index_unify;
pub mod init_state;
pub mod instant_precision;
pub mod kernel;
pub mod list_tensor_conversion;
pub mod live_receive_cursor;
pub mod locale;
pub mod matrix_shape;
pub mod numeric_width;
pub mod passes;
pub mod qualified_identity;
pub mod radix_contract;
pub mod radix_lane;
pub mod resolved_use;
pub mod routed_contraction;
pub mod scaled_contraction;
pub mod scope;
pub mod shape;
pub mod shape_obligations;
pub mod target_qualification;
pub mod template_holes;
pub mod tensor_bracket;
pub mod tensor_edge_policy;
pub mod tensor_element_lattice;
pub mod tensor_type_directed;
pub mod tuple_labels;
pub mod types;
pub mod vector_width;
#[doc(hidden)]
pub mod view_qualification;

pub use list_tensor_conversion as lista_tensor_conversio;
pub use radix_types::companion_abi;
pub use radix_types::{AirForwardOriginFacts, AirUnrollOrigin};

pub use access_facts::{
    AccessFact, AccessFactTable, DeadSourceFact, DeadSourceReason, analyze_access_facts,
    analyze_access_facts_with_types,
};
pub use analyzed_application::{
    AnalysisStamp, AnalyzedApplication, AnalyzedApplicationDriverFields, AnalyzedApplicationError,
    AnalyzedApplicationParts, AnalyzedModuleApplicationView, PackageImportIdentities,
    QualificationStatus, TargetQualification, qualify_for_target,
};
pub use annotation_contract::{
    AnnotationAttachmentTarget, AnnotationContract, AnnotationContractField,
    AnnotationContractMetadata, AnnotationContractRegistry, ContractFieldType,
    ContractPayloadValue, ResolvedContractApplication, ResolvedContractField,
    analyze as analyze_annotation_contracts, collect_local_contracts, register_imported_contract,
    validate_applications as validate_annotation_contract_applications,
};
pub use broadcast_reduction::compute_cotangent_reduction_axes;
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
pub use catalog::{arg_value, quote_arg};
pub use catalog_semantic::semantic_spec;
pub use catalog_syntax::{lex_spec, parse_message, parse_spec};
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
pub use error::{SemanticError, SemanticErrorKind, WarningKind};
pub use faber_annotations::{
    FaberAnnotationFacts, ScopedPolicyDirective, deprecated_api_use_error,
    radix_annotation_deprecated_error,
};
pub use file_interface::InterfaceDeprecation;
pub use format_type::{format_faber_type, format_faber_type_for_locale};
pub use function_facts::{
    CaptureFact, CaptureMode, FunctionFact, FunctionFactTable, analyze_function_facts,
};
pub use handroll::{FxHashMap, FxHashSet};
pub use index::{IndexExpr, IndexId, IndexVar, RuntimeExtentId};
pub use index_infer::{
    INCOMPATIBLE_INDEX_MSG, IndexConstraint, IndexInferError, IndexInferState,
    MISSING_TENSOR_SHAPE_MSG, SCALAR_TO_TENSOR_CONVERSION_MSG, TENSOR_ELEMENT_CONVERSION_MSG,
    TENSOR_SHAPE_CONVERSION_MSG, TENSOR_TO_SCALAR_CONVERSION_MSG,
};
pub use index_unify::{IndexUnifier, IndexUnifyError};
pub use init_state::InitState;
pub use instant_precision::InstansPrecision;
pub use matrix_shape::{
    MATRIX_INCOMPLETE_MSG, MATRIX_MISSING_FIGURA_MSG, MATRIX_SHAPE_TWO_DIM_MSG,
    literal_matrix_shape, lower_matrix_shape_expr,
};
pub use numeric_width::{
    DECIMAL_INDEX_SCALAR_MSG, DECIMAL_TENSOR_MEDIA_MSG, NumericWidth, TENSOR_ELEMENT_NUMERIC_MSG,
    TENSOR_INDEX_VECTOR_MSG, is_tensor_element_type, tensor_element_conversio_allowed,
};
pub use passes::shared::{LoweredProgram, PassConfig, try_parse_nondum_annotation};
pub use qualified_identity::{
    QualifiedDeclKind, QualifiedIdentity, QualifiedIdentityTable, build_qualified_identities,
};
pub use radix_hir::{DefId, HirAnnotation, HirAnnotationField, HirAnnotationValue};
pub use radix_lane::{RadixBackward, RadixLane, RadixLaneMetadata};
pub use resolved_use::{
    ResolvedUse, ResolvedUseIndex, ResolvedUseKey, ResolvedUseKind, analyze_resolved_uses,
};
pub use scope::{
    BareVariantLookup, CommuneField, ConversionPair, ConversionRow, ConversionRowConflict,
    QualifiedVariantPathLookup, Resolver, Scope, ScopeId, ScopeKind, Symbol, SymbolKind,
};
pub use shape::{
    FIGURA_NOT_INDEX_PARAM_MSG, FIGURA_TYPE_PARAM_IN_INDEX_MSG, FIGURA_UNKNOWN_INDEX_MSG,
    SPARSA_INCOMPLETE_MSG, SPARSA_MISSING_FIGURA_MSG, TENSOR_INCOMPLETE_MSG,
    TENSOR_MISSING_FIGURA_MSG, format_figura, i64s_from_literal_index, lower_figura_expr,
};
pub use shape_obligations::{
    RuntimeSizeBinding, ShapeObligationTable, ShapeRelation, ShapeRelationBoundary,
};
pub use tensor_edge_policy::{ResolvedTensorEdgePolicy, TensorEdgePolicyTable, TensorShiftContext};
pub use types::{
    ATOMIC_ELEMENT_MSG, AccessMarker, BuiltinTensorEdgePolicy, CollectionKind, CollectionTypeSpec,
    FuncSig, GenericBindingSource, GenericParamDescriptor, GenericParamSort, GenericWitness,
    INTERVALLUM_BOUND_MSG, ISSUE_ASSIGN_THROUGH_REF, ISSUE_ASSIGN_TO_DE_PARAMETER,
    ISSUE_CALL_MARKER_MISMATCH, ISSUE_CALL_MARKER_MISSING, ISSUE_CALL_MARKER_ON_READ_ONLY,
    ISSUE_COPY_NONDUPLICABLE_MEMBER, ISSUE_DEREF_INTO_OWN, ISSUE_FIELD_INTO_OWN,
    ISSUE_INDEX_INTO_OWN, ISSUE_MUT_INTO_OWN, ISSUE_MUT_LOCAL, ISSUE_MUTATING_RECEIVER_THROUGH_REF,
    ISSUE_PROJECTION_INTO_OWN, ISSUE_REF_INTO_OWN, ISSUE_REF_TO_MUT_OR_OWN_POSITION,
    ISSUE_SCALAR_ACCESS_MARKER, ISSUE_SHARED_INTO_OWN, ISSUE_SIZE_MARKER_REQUIRED,
    ISSUE_SIZE_MARKER_UNEXPECTED, ISSUE_UNMARKED_INTO_OWN, ISSUE_VIA_MARKER_REQUIRED,
    ISSUE_VIA_MARKER_UNEXPECTED, InferVar, MarkerFamily, ParamType, Primitive, PrimitiveTypeSpec,
    ResolvedGenericBinding, ResolvedGenericCall, SUGGESTION_COPY, SchemaColumnDef, SchemaDef,
    SemanticGenericParamDefault, SemanticMutability, SemanticParamMode, TensorFamilyKind,
    TensorFamilyTypeSpec, Type, TypeId, TypeParamConstraint, TypeTable, TypeTableSnapshot,
    access_marker_from_type_mode, collection_type_specs, is_atomic_element_type,
    is_intervallum_bound_type, lookup_collection_type_spec, lookup_primitive_type_spec,
    lookup_tensor_family_type_spec, primitive_type_specs, tensor_family_type_specs,
};
pub use vector_width::{
    VECTOR_INCOMPLETE_MSG, VECTOR_MISSING_WIDTH_MSG, VECTOR_WIDTH_SINGLE_DIM_ISSUE,
    VECTOR_WIDTH_SINGLE_DIM_MSG, VectorWidthError, is_vector_width_shape, literal_vector_width,
    lower_vector_width_expr,
};

/// Convert a position to the `u32` ordinal stored by HIR position carriers.
pub fn ordinal_u32(ordinal: usize) -> u32 {
    u32::try_from(ordinal).expect("HIR ordinal must fit in u32")
}

/// Assemble the diagnostic schema used to validate reader-locale templates.
pub fn all_diagnostic_specs() -> Vec<radix_diagnostics::DiagnosticSpec> {
    let mut specs = vec![
        radix_diagnostics::locale_suggestion_spec(),
        radix_diagnostics::locale_unknown_spec(),
        radix_diagnostics::mixed_script_identifier_spec(),
        radix_diagnostics::package_diagnostic_spec(),
        radix_diagnostics::generic_air_specialization_spec(),
        radix_diagnostics::serialized_by_backend_spec(),
        radix_diagnostics::host_interpreter_spec(),
        radix_diagnostics::lane_interpreter_spec(),
    ];
    specs.extend(
        catalog_syntax::LEX_ERROR_KINDS
            .iter()
            .copied()
            .map(catalog_syntax::lex_spec),
    );
    specs.extend(
        catalog_syntax::PARSE_ERROR_KINDS
            .iter()
            .copied()
            .map(catalog_syntax::parse_spec),
    );
    specs.extend(
        catalog_semantic::SEMANTIC_ERROR_KINDS
            .iter()
            .copied()
            .map(catalog_semantic::semantic_spec),
    );
    specs.extend(catalog_semantic::WARNING_KINDS.iter().copied().map(|kind| {
        catalog_semantic::semantic_spec(crate::error::SemanticErrorKind::Warning(kind))
    }));
    specs
}
