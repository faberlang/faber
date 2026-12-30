//! Semantic analysis from parsed Faber syntax to analyzed HIR and companion facts.
//!
//! This crate owns declaration collection, resolution, AST-to-HIR lowering,
//! typechecking, and post-typecheck analyses. It also exposes the locale, import
//! interface, annotation, and diagnostic models those phases share. Parsing lives
//! in `radix-parser`; HIR node definitions live in `radix-hir`. Module/package
//! assembly, target dispatch, MIR lowering, and code emission live downstream.
//!
//! [`analyze_with_cli`] is the execution coordinator; [`passes`] indexes the
//! individual analyses. Input is a parsed `Program`, the mutable `Interner` that
//! owns its symbols, and caller-supplied [`PassConfig`] context, including portable
//! import interfaces. Analysis creates one resolver and type/index arena, lowers
//! HIR with its presentation sidecar, then types it before folds, legality checks,
//! eligible AIR rewrites, access/region facts, mode/flow checks (including
//! failable-promise obligations), and configured
//! lints. Device-helper eligibility describes original typed bodies; it does not
//! turn host functions into authored kernels. Faber output probes AIR transforms
//! on clones so the retained HIR and presentation still describe authored loops.
//!
//! Definition-coherence errors stop before lowering. Missing names at use sites
//! may reach lowering to collect more diagnostics, but any error at the next
//! gate discards HIR. Typecheck and later diagnostics accumulate; some later
//! passes skip unreliable input, yet HIR and facts can still be returned on
//! failure. Use [`SemanticResult::success`], not HIR presence, as the success gate.
//! Warnings alone are non-fatal; an unsupported region shape fails closed with
//! a diagnostic rather than silently substituting approximate region facts.
//!
//! All returned IDs are local to this run's arenas and resolver. Keep them with
//! the supplied interner and carried side tables; HIR alone is not a complete
//! analyzed application. `radix-module` consumes this result, builds the
//! [`AnalyzedApplication`] snapshot, and applies further admission/target policy.
//! The coordinator mutates the interner and analysis-owned state and returns
//! diagnostics as data; it does not read embed files, launch tools, emit output,
//! or run the resulting program. File/locale loading APIs exposed by submodules
//! have their own effects; the driver supplies their resolved data here.

/// Derived storage-origin and transfer-site facts for analyzed HIR.
pub mod access_facts;
/// Coherent analyzed snapshots and the target-qualification boundary.
pub mod analyzed_application;
/// Annotation schema collection and application validation before HIR lowering.
pub mod annotation_contract;
/// Validated recovery and checking of expression-keyed artifact facts.
pub mod artifact_expr_facts;
/// Internal axis-concatenation validation and result-shape computation.
pub mod axis_concat;
/// Checked pre-specialization tensor axis correspondence.
pub mod axis_correspondence;
/// Read-only broadcast cotangent reduction-axis queries.
pub mod broadcast_reduction;
/// Capability queries derived from one snapshot's semantic authorities.
pub mod capability;
/// Companion identity allocation conventions owned by `radix-types::companion_abi`.
pub use radix_types::companion_abi;
/// Forward AIR unroll origin facts produced by AIR HIR transforms.
pub use radix_types::{AirForwardOriginFacts, AirUnrollOrigin};
/// Checks that resolved references belong to a consumer's definition table.
pub mod def_id_closure;
/// Read-only, owner-indexed direct dependency facts for analyzed snapshots.
pub mod dependency_facts;
/// Concrete operand classification for integer dot products.
pub mod dot4;
/// Driver-supplied embed contents/rejections and literal payload encoding.
pub mod embed;
/// Semantic diagnostic kinds, structured arguments, and warning severity policy.
pub mod error;
/// Compiler contract-marker recognition and field-free EVM profile refusals.
pub mod evm_contract;
/// `@ faber` directive validation, scoped diagnostic policies, and deprecation helpers.
pub mod faber_annotations;
/// Canonical Faber source spelling for semantic types.
pub mod format_type;
/// Function effect, capture, and call-graph facts for analyzed snapshots.
pub mod function_facts;
/// Index identities from `radix-types` and alias-argument substitution support.
mod heap_type;
pub mod index;
/// Shape constraints, inference substitutions, and finalization.
pub mod index_infer;
/// Strict and broadcast-aware unification of index expressions.
pub mod index_unify;
/// Path-join lattice used by definite-assignment analysis.
pub mod init_state;
/// Precision types and assignability rules re-exported from `radix-types`.
pub mod instant_precision;
/// List-to-tensor admission, shape classification, and literal inspection.
pub mod list_tensor_conversion;
pub mod routed_contraction;
/// Lazy block-scaled contraction operand validation (internal; not source-visible).
pub mod scaled_contraction;

/// Lowering and rendering of tensor shape terms in the shared index arena.
pub mod shape;
/// Compatibility re-export for downstream callers of the former module path.
pub use list_tensor_conversion as lista_tensor_conversio;
/// Two-dimensional matrix shape lowering and validation.
pub mod matrix_shape;
/// Numeric width policy from `radix-types` and conversion-hint recognition.
pub mod numeric_width;
/// Pass registry; the execution coordinator is [`analyze_with_cli`].
pub mod passes;
/// Portable declaration/import identities distinct from local `DefId`s.
pub mod qualified_identity;
/// Recognition of compiler-owned library contract-role annotations.
pub mod radix_contract;
/// Function lane annotations and backward-companion identity metadata.
pub mod radix_lane;
/// Resolved definition/import use sites consumed by package and output planning.
pub mod resolved_use;
/// Lexical scope lookup, definition registration, and imported interface remapping.
pub mod scope;
/// Runtime shape equalities retained at recoverable call/return boundaries.
pub mod shape_obligations;
/// Compatibility re-exports of the analyzed-application qualification API.
pub mod target_qualification;
/// Named/positional template-hole analysis independent of syntax and HIR.
pub mod template_holes;
/// Type and rank policy for tensor/matrix coordinate brackets.
pub mod tensor_bracket;
/// Tensor edge-policy fact carriers re-exported from `radix-hir`.
pub mod tensor_edge_policy;
/// Canonical tensor element specifications and conversion-pair enumeration.
pub mod tensor_element_lattice;
/// Complete tensor type-argument and construction/reshape policy.
pub mod tensor_type_directed;
/// Position-keyed tuple labels kept outside semantic tuple type identity.
pub mod tuple_labels;
/// Semantic-facing re-exports of `radix-types` and access-marker policy helpers.
pub mod types;
/// Single-dimensional vector width lowering and validation.
pub mod vector_width;
#[doc(hidden)]
pub mod view_qualification;

/// Compiler-injected types, builtin definitions, and conversion rows.
pub mod builtins;
/// Target-independent CLI annotation model and command-mount validation.
pub mod cli;
/// Typed-HIR lowerability classification without target tool execution.
pub mod coverage;
/// Discovery and identity for the reserved Faber 1.x console dependency.
pub mod deprecated_io;
/// Portable file export snapshots remapped into each importer's arenas.
pub mod file_interface;
pub use faber_annotations::{
    FaberAnnotationFacts, ScopedPolicyDirective, deprecated_api_use_error,
    radix_annotation_deprecated_error,
};
pub use file_interface::InterfaceDeprecation;
mod file_interface_default;
mod file_interface_field_walk;
/// Residual `faber:` import recognition and fail-closed module resolution.
pub mod kernel;
/// Direct cursor-call/local provenance shared with escape checking.
pub mod live_receive_cursor;
/// Reader pack schemas, validation, loading, and registry surface projection.
pub mod locale;
/// AST-to-HIR lowering and its coupled presentation sidecar.
pub mod lower;
/// In-memory semantic fixtures and diagnostic assertions for the crates' tests.
#[path = "test_support.rs"]
pub mod test_support;
#[cfg(test)]
#[path = "test_support_test.rs"]
mod test_support_test;
/// Hash-map implementation re-exported from `handroll` for semantic table APIs.
pub use handroll::FxHashMap;
/// Hash-set implementation re-exported from `handroll` for semantic set APIs.
pub use handroll::FxHashSet;
/// Lowering result carrier; its HIR/presentation contract is owned by [`lower`].
pub use lower::LoweredProgram;
/// Target-tagged annotation parser owned by `lower::annotation`.
pub use lower::annotation::try_parse_nondum_annotation;
/// Tensor element admissibility predicate owned by [`numeric_width`].
pub use numeric_width::is_tensor_element_type;
/// Tensor element conversion policy owned by [`numeric_width`].
pub use numeric_width::tensor_element_conversio_allowed;
/// HIR definition identities and annotation carriers owned by `radix-hir`.
pub use radix_hir::{DefId, HirAnnotation, HirAnnotationField, HirAnnotationValue};

/// Convert a position to the `u32` ordinal stored by HIR position carriers.
///
/// # Panics
///
/// Panics when `ordinal` exceeds `u32::MAX`; callers must not silently truncate
/// a position and let unrelated HIR sites acquire the same ordinal.
pub(crate) fn ordinal_u32(ordinal: usize) -> u32 {
    u32::try_from(ordinal).expect("HIR ordinal must fit in u32")
}

/// Diagnostic argument lookup and quoting; schema types come from `radix-diagnostics`.
pub mod catalog;
/// Semantic error/warning catalog schemas and structured help rendering.
pub mod catalog_semantic;
/// Lexer/parser catalog schemas and structured message/help rendering.
pub mod catalog_syntax;
/// Argument lookup/quoting helpers owned by [`catalog`].
pub use catalog::{arg_value, quote_arg};
/// Semantic diagnostic schema lookup owned by [`catalog_semantic`].
pub use catalog_semantic::semantic_spec;
/// Syntax diagnostic lookup/rendering functions owned by [`catalog_syntax`].
pub use catalog_syntax::{lex_spec, parse_message, parse_spec};

use radix_diagnostics::DiagnosticSpec;

/// Assemble the diagnostic schema used to validate reader-locale templates.
///
/// Returns a fresh vector in foundation, lexer, parser, semantic-error, then
/// warning order. Each entry describes a code and its named arguments, not a
/// diagnostic emitted for a source program. Entries follow the catalog lists;
/// this function neither sorts nor deduplicates them and performs no I/O.
pub fn all_diagnostic_specs() -> Vec<DiagnosticSpec> {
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

use crate::file_interface::{FileExportKind, FileInterface};
use crate::locale::{LocalePack, TypeBindingKind};
/// Access-fact carriers and providers owned by [`access_facts`].
pub use access_facts::{
    AccessFact, AccessFactTable, DeadSourceFact, DeadSourceReason, analyze_access_facts,
    analyze_access_facts_with_types,
};
/// Analyzed snapshot/view and qualification API owned by [`analyzed_application`].
pub use analyzed_application::{
    AnalysisStamp, AnalyzedApplication, AnalyzedApplicationDriverFields, AnalyzedApplicationError,
    AnalyzedApplicationParts, AnalyzedModuleApplicationView, PackageImportIdentities,
    QualificationStatus, TargetQualification, qualify_for_target,
};
/// Contract schema/application carriers and operations owned by [`annotation_contract`].
pub use annotation_contract::{
    AnnotationAttachmentTarget, AnnotationContract, AnnotationContractField,
    AnnotationContractMetadata, AnnotationContractRegistry, ContractFieldType,
    ContractPayloadValue, ResolvedContractApplication, ResolvedContractField,
    analyze as analyze_annotation_contracts, collect_local_contracts, register_imported_contract,
    validate_applications as validate_annotation_contract_applications,
};
/// Reduction-axis query exposed by [`broadcast_reduction`] from `radix-types`.
pub use broadcast_reduction::compute_cotangent_reduction_axes;
/// Capability vocabulary and derived-query facade exposed by [`capability`].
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
/// Definition-table closure queries and diagnostics owned by [`def_id_closure`].
pub use def_id_closure::{
    DEF_ID_CLOSURE_CODE, DEF_ID_CLOSURE_ISSUE, check_def_id_closure, def_id_closure_gaps,
    emit_def_table_name, missing_emit_def_diagnostic, resolved_reference_defs,
};
/// Owner-indexed direct dependency facts owned by [`dependency_facts`].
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
/// Diagnostic taxonomy owned by [`error`]; warnings share the error carrier.
pub use error::{SemanticError, SemanticErrorKind, WarningKind};
/// Canonical and locale-projected semantic type renderers owned by [`format_type`].
pub use format_type::{format_faber_type, format_faber_type_for_locale};
/// Function effect/capture/call fact API owned by [`function_facts`].
pub use function_facts::{
    CaptureFact, CaptureMode, FunctionFact, FunctionFactTable, analyze_function_facts,
};
/// Type-table-local index identities exposed by [`index`] from `radix-types`.
pub use index::{IndexExpr, IndexId, IndexVar, RuntimeExtentId};
/// Index constraints, solver state, and rejection labels owned by [`index_infer`].
pub use index_infer::{
    INCOMPATIBLE_INDEX_MSG, IndexConstraint, IndexInferError, IndexInferState,
    MISSING_TENSOR_SHAPE_MSG, SCALAR_TO_TENSOR_CONVERSION_MSG, TENSOR_ELEMENT_CONVERSION_MSG,
    TENSOR_SHAPE_CONVERSION_MSG, TENSOR_TO_SCALAR_CONVERSION_MSG,
};
/// Strict/broadcast index unifier and its errors, owned by [`index_unify`].
pub use index_unify::{IndexUnifier, IndexUnifyError};
/// Definite-assignment lattice owned by [`init_state`].
pub use init_state::InitState;
/// Precision identity exposed by [`instant_precision`] from `radix-types`.
pub use instant_precision::InstansPrecision;
/// Matrix shape diagnostics and queries owned by [`matrix_shape`].
pub use matrix_shape::{
    MATRIX_INCOMPLETE_MSG, MATRIX_MISSING_FIGURA_MSG, MATRIX_SHAPE_TWO_DIM_MSG,
    literal_matrix_shape, lower_matrix_shape_expr,
};
/// Numeric width and tensor element policy exposed by [`numeric_width`].
pub use numeric_width::{
    DECIMAL_INDEX_SCALAR_MSG, DECIMAL_TENSOR_MEDIA_MSG, NumericWidth, TENSOR_ELEMENT_NUMERIC_MSG,
    TENSOR_INDEX_VECTOR_MSG,
};
use passes::companion_predeclare::CompanionPredeclarations;
/// Deterministic [`TypeTable::space_domain`] reconstruction from validated HIR.
pub use passes::typecheck::space::reconstruct_space_domains_from_hir;
/// Portable identity builders/carriers owned by [`qualified_identity`].
pub use qualified_identity::{
    QualifiedDeclKind, QualifiedIdentity, QualifiedIdentityTable, build_qualified_identities,
};
use radix_hir::{HirModule, HirPresentation};
/// Lane and backward-companion metadata owned by [`radix_lane`].
pub use radix_lane::{RadixBackward, RadixLane, RadixLaneMetadata};
use radix_lexer::Interner;
use radix_syntax::{ImportKind, Program, StmtKind};
use radix_target::Target;
/// Resolved use-site fact carriers/providers owned by [`resolved_use`].
pub use resolved_use::{
    ResolvedUse, ResolvedUseIndex, ResolvedUseKey, ResolvedUseKind, analyze_resolved_uses,
};
/// Resolver, lexical scope, and conversion-registration API owned by [`scope`].
pub use scope::{
    BareVariantLookup, CommuneField, ConversionPair, ConversionRow, ConversionRowConflict,
    QualifiedVariantPathLookup, Resolver, Scope, ScopeId, ScopeKind, Symbol, SymbolKind,
};
/// Shape syntax diagnostics, lowering, and rendering owned by [`figura`].
pub use shape::{
    FIGURA_NOT_INDEX_PARAM_MSG, FIGURA_TYPE_PARAM_IN_INDEX_MSG, FIGURA_UNKNOWN_INDEX_MSG,
    SPARSA_INCOMPLETE_MSG, SPARSA_MISSING_FIGURA_MSG, TENSOR_INCOMPLETE_MSG,
    TENSOR_MISSING_FIGURA_MSG, format_figura, i64s_from_literal_index, lower_figura_expr,
};
/// Runtime shape-boundary obligations owned by [`shape_obligations`].
pub use shape_obligations::{
    RuntimeSizeBinding, ShapeObligationTable, ShapeRelation, ShapeRelationBoundary,
};
use std::collections::{BTreeMap, BTreeSet};
/// Edge-policy carriers exposed by [`tensor_edge_policy`] from `radix-hir`.
pub use tensor_edge_policy::{ResolvedTensorEdgePolicy, TensorEdgePolicyTable, TensorShiftContext};
/// Semantic type/arena/access vocabulary exposed by [`types`] from `radix-types`.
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
/// Vector width diagnostics and queries owned by [`vector_width`].
pub use vector_width::{
    VECTOR_INCOMPLETE_MSG, VECTOR_MISSING_WIDTH_MSG, VECTOR_WIDTH_SINGLE_DIM_ISSUE,
    VECTOR_WIDTH_SINGLE_DIM_MSG, VectorWidthError, is_vector_width_shape, literal_vector_width,
    lower_vector_width_expr,
};

/// Semantic state and diagnostics from one parsed program's analysis.
///
/// Early collection/resolution/lowering failure returns no HIR or access facts
/// but preserves available type, resolver, and annotation state for diagnostics.
/// Once the post-lowering gate passes, later errors do not remove the HIR;
/// [`Self::success`] is therefore the required success predicate, not `hir.is_some()`.
///
/// Carry this state with the interner passed to analysis. IDs and side tables
/// belong to the same run and must not be combined with another module's arenas.
/// This is not itself an `AnalyzedApplication` or proof of target lowerability.
pub struct SemanticResult {
    /// Lowered and subsequently analyzed tree, or `None` when an early gate
    /// discarded it. `Some` can still contain incomplete types after errors.
    pub hir: Option<HirModule>,

    /// Typed-HIR access facts constructed once, after eligible AIR passes.
    /// `None` means analysis stopped at an early gate; `Some` is carried even
    /// when later diagnostics make the result unusable.
    pub access_facts: Option<AccessFactTable>,

    /// Region-engine result built from this HIR and the carried access table,
    /// then passed to mode/borrow checks without recomputation. `None` means an
    /// early gate stopped analysis or region construction failed. Engine gaps
    /// produce a diagnostic unless resolution already owns the rejection;
    /// absence must not be read as an empty set of borrow relationships.
    pub region_facts: Option<crate::passes::borrow_region::RegionFacts>,

    /// Presentation sidecar from the same HIR lowering, updated by applicable
    /// rewrites and carried to the driver. Empty sentinel presentation when
    /// HIR is absent; semantic analyses otherwise stay trivia-blind.
    pub presentation: HirPresentation,
    /// Forward AIR origin facts from `air_unroll` (and later forward transforms).
    /// Empty when AIR passes did not run or produced no synthetic unroll locals.
    /// Consumed by HIR→AIR lowering to attach forward origin roles on AIR nodes.
    pub air_forward_origins: radix_types::AirForwardOriginFacts,
    /// Witness-dependent local constant obligations, keyed by template identity.
    pub local_constant_facts: Vec<passes::local_constants::LocalConstantFact>,
    /// Type/index arena for every type and shape ID in this result, including
    /// partial entries on failure. Owning the arena does not prove typing succeeded.
    pub types: TypeTable,
    /// Definition and scope metadata used to interpret this run's `DefId`s.
    pub resolver: Resolver,
    /// Function lane choices and backward-companion identities collected from
    /// annotations and updated by applicable specialization/unroll passes.
    pub radix_lanes: RadixLaneMetadata,
    /// Local/imported contract schemas and validated applications keyed by span.
    /// May be partial after contract diagnostics; not a separate success marker.
    pub annotation_contracts: AnnotationContractMetadata,
    /// Registered GPU builtin definition IDs paired with MIR builtin identities.
    /// These are resolver registration facts, not a list of calls observed in HIR.
    pub gpu_builtins: Vec<(radix_hir::DefId, radix_types::MirKernelBuiltin)>,
    /// Runtime shape relations retained after static typechecking for
    /// recoverable call, function-entry, and return boundary checks. An empty
    /// table means no relations were retained, or analysis stopped before checking.
    pub shape_obligations: ShapeObligationTable,
    /// Spans of `⊥` call defaults whose whole body the interval facts prove in
    /// range, so the default value is unreachable. Data only: this is not a
    /// diagnostic, and an empty list means no such default was recorded.
    pub dead_call_defaults: Vec<radix_lexer::Span>,
    /// Resolved policy callbacks reached through `limes` intrinsic calls; empty
    /// when no policies were recorded, including before typechecking on failure.
    pub tensor_edge_policies: TensorEdgePolicyTable,
    /// Per-kernel/device inferred width, range, and admission requirements.
    /// Default-empty if earlier errors skipped kernel legality/requirements;
    /// carrying a report does not establish support for a selected device.
    pub kernel_requirements: passes::kernel_requirements::KernelRequirementsReport,
    /// Device-helper eligibility inferred from original typed function bodies,
    /// independently of whether helper admission is enabled in the configuration.
    /// Early-gate failures leave this empty. Otherwise, definitions lacking an
    /// original-body proof, including later synthesized callables, are covered
    /// with unproven rows; absence or an unproven row is never positive evidence.
    pub kernel_eligibility: passes::kernel_eligibility::KernelEligibilityReport,
    /// Settled same-module callable discipline facts (`pure` and `static`) computed
    /// by fixed-point analysis without mutating authored HIR flags.
    pub callable_discipline: passes::callable_discipline::CallableDisciplineReport,
    /// Scoped `@ faber allow/warn/deny(...)` directives collected from the AST.
    pub scoped_policies: Vec<ScopedPolicyDirective>,
    /// Per-module structured `@ faber deprecated` metadata table.
    pub deprecations: radix_hir::HirDeprecationTable,
    /// Structured errors and warnings accumulated in phase execution order,
    /// without global sorting or deduplication. An empty vector means no findings
    /// were appended, not by itself that HIR and required facts are present.
    /// Render messages and apply any warnings-as-errors policy in the caller.
    pub diagnostics: Vec<SemanticError>,
}

impl SemanticResult {
    /// Whether HIR and access facts are present and no diagnostic is an error.
    ///
    /// Warnings are non-fatal here; callers imposing warnings-as-errors must do
    /// so separately. This predicate does not inspect region-fact presence,
    /// validate cross-table coherence, or perform driver/target qualification.
    /// Production analysis supplies those invariants through its construction
    /// and diagnostics; manually assembled results do not acquire them here.
    pub fn success(&self) -> bool {
        self.hir.is_some()
            && self.access_facts.is_some()
            && !self.diagnostics.iter().any(SemanticError::is_error)
    }

    /// Result-shaped alias of [`Self::success`] for in-crate tests.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn is_ok(&self) -> bool {
        self.success()
    }
}

/// Caller-supplied semantic policy and already resolved source/import context.
///
/// Collection, resolution, lowering, and typechecking always run until a hard
/// early gate stops analysis. These fields select later analyses and transforms
/// and supply portable import/locale/embed data; this coordinator does not
/// discover files. String binding keys must match the program's import bindings.
/// Target identity influences analysis but is not target availability or backend
/// qualification. [`Self::base`] supplies an import-free starting configuration.
// WHY: these are independent caller policy switches, not one state; callers set
// them per analysis request and the fields are read separately.
#[allow(clippy::struct_excessive_bools)]
pub struct PassConfig {
    /// Active Faber language edition for edition-gated semantic checks.
    pub edition: radix_diagnostics::Edition,
    /// Target identity used by target-tagged checks and rewrite policy; it does
    /// not prove a backend feature is compiled in or an output route exists.
    pub target: Target,
    /// Defer backend-dependent import, availability, and capability refusals.
    /// Common checking sets this without selecting an execution backend; `target`
    /// still controls HIR rewrite policy. Declared access/mode checks always run.
    pub defer_backend_checks: bool,
    /// Select the legacy combined mode/borrow path instead of mode-only checks.
    /// Both consume the same region facts; mode checks are never disabled.
    pub borrow_analysis: bool,
    /// Run pattern exhaustiveness checks. Return-path analysis still runs when false.
    pub exhaustiveness: bool,
    /// Run visibility/style lints and advisory complexity budgets. Does not
    /// disable type, flow, cursor-escape, kernel, or route-legality checks.
    pub lint: bool,
    /// Imported binding -> member name -> declared visibility for exported names.
    /// Empty means no caller-supplied export name table.
    pub namespace_exports:
        BTreeMap<String, BTreeMap<String, crate::passes::visibility_annotation::VisibilityTier>>,
    /// Imported binding -> whether it belongs to the same package. Missing
    /// entries are treated as cross-package, failing closed for visibility.
    pub namespace_seams: BTreeMap<String, bool>,
    /// Imported binding -> every top-level declared name -> visibility, including
    /// module-private names. Supports distinguishing inaccessible from absent names.
    pub namespace_declarations:
        BTreeMap<String, BTreeMap<String, crate::passes::visibility_annotation::VisibilityTier>>,
    /// Portable typed export interfaces keyed by the consumer's import binding.
    /// Imported types/definitions are remapped into this run's arenas; an empty
    /// map supplies no file interfaces and does not request filesystem discovery.
    pub file_interfaces: BTreeMap<String, FileInterface>,
    /// Reader pack already selected by the caller, used for type spellings,
    /// intrinsic families, imported surface projection, and diagnostic names.
    /// `None` supplies no additional pack bindings; this is not locale discovery.
    pub locale_pack: Option<LocalePack>,
    /// Install imported library interfaces at their canonical member names instead of
    /// projecting them through [`Self::locale_pack`]'s library-member table.
    ///
    /// Re-emission of emitted Faber text sets this: the emitter writes canonical member
    /// names, so a target pack with a partial library-member table must not skip those
    /// exports during reanalysis. Source analysis keeps the strict projection.
    pub identity_library_member_surfaces: bool,
    /// Import template name -> path mapping used by path validation.
    /// `None` supplies no configured templates; analysis does not resolve files.
    pub import_path_templates: Option<BTreeMap<String, String>>,
    /// Advisory cognitive-complexity budget per non-kernel function; `None`
    /// selects `passes::complexity::DEFAULT_COMPLEXITY_BUDGET`, and `Some(0)`
    /// disables `W0046` for non-kernel functions. Used only with lint.
    pub complexity_budget: Option<u32>,
    /// Separate advisory budget for kernel entries; `None` selects
    /// `passes::complexity::DEFAULT_KERNEL_COMPLEXITY_BUDGET`, and `Some(0)`
    /// disables `W0046` for kernel functions. Used only with lint,
    /// warns without gating kernel admission.
    pub kernel_complexity_budget: Option<u32>,
    /// Advisory line budget for top-of-file header comments (`W0070`); `None`
    /// selects `passes::header_comment::DEFAULT_HEADER_COMMENT_BUDGET`, and
    /// `Some(0)` disables `W0070` without affecting `W0071`.
    pub header_comment_budget: Option<u32>,
    /// Driver-resolved embed contents or path rejections, keyed by authored
    /// `insere` path. Empty outside file context; analysis never reads the files.
    pub insere_files: crate::embed::InsereFiles,
    /// Source text whose byte offsets match HIR spans, retained where diagnostics
    /// or trap metadata need expression text. `None` when no text was supplied.
    pub source_text: Option<std::sync::Arc<str>>,
    /// Permit literal-only float folding unless the target preserves source.
    /// Callers retaining authored expressions opt out; Faber/FHIR never fold
    /// regardless of this flag. See [`Self::folds_literal_floats`].
    pub fold_literal_floats: bool,
    /// Normalize kernel tier annotations to the default tier before typechecking.
    /// Implements the caller's safe-mode policy; false preserves authored tiers
    /// for the later legality and device-requirement analyses.
    pub deny_kernel_tiers: bool,
    /// Erase the loop-proven `0 ‥ E` range of `apud` coordinate binders to the
    /// plain integer carrier while typechecking. The driver sets this for the
    /// TypeScript (issue 2607) and Go (issue 2658) targets: those targets have
    /// no ranged-store lowering, so a ranged cell in the arena is refused by
    /// name before its emitter runs, and the binder's proven range has no
    /// store to apply. Loop-provenance facts are keyed by the binder
    /// definition and survive the erasure. False keeps the ranged binder
    /// types; a target without a ranged store that has not verified the erased
    /// shapes keeps the by-name refusal.
    pub erase_coordinate_ranges: bool,

    /// Sibling import specifier of a test-section unit's implicit self-import.
    ///
    /// Set only for the synthesized `+++ faber test` unit of a file that also has
    /// a program section. Names that fail ordinary resolution are checked against
    /// the program module's declarations under this key, so reaching for a
    /// module-private item reports the named `test_section_module_private` issue
    /// instead of a bare unknown name. `None` for every other unit.
    pub self_test_import: Option<String>,
    /// Whether this unit represents a `+++ faber test` section (co-located or
    /// standalone test-only). Skips main-section-only lints such as `W0070` and `W0071`.
    pub is_test_section: bool,
    /// Admit proven local device helpers to independence, legality, and
    /// requirement checks. Independence and requirements use a temporary
    /// kernel-marked proof view; legality receives the eligible identity set.
    /// Does not change authored roles in retained HIR or enable a device backend.
    /// Eligibility is still reported when false; unsupported bodies never gain
    /// a proof merely because this flag is true. Defaults to false.
    pub infer_kernel_helpers: bool,
    /// Imported annotation-contract route (`<import specifier>.<exported name>`)
    /// to target-binding spellings (for example `"vertex"` or `"fragment"`).
    ///
    /// Empty supplies no bound annotation roles. For an explicit active target,
    /// callers supply that target's binding spelling alone; for target-agnostic
    /// checking, callers may supply the union of declared target spellings so no
    /// non-stage target binding overwrites another target's stage role.
    /// `passes::lint` treats top-level functions carrying a resolved imported
    /// contract with a stage spelling (`"vertex"`, `"fragment"`) as entry points
    /// rather than unused functions; ordinary and non-stage annotations remain
    /// subject to `WARN003:unused_function`. Callers supply library manifest
    /// bindings so the compiler core names no library vocabulary.
    pub annotation_bindings: BTreeMap<String, BTreeSet<String>>,
    /// Route prefix alias table (`prefix -> "@owner/pkg[/subpath]"`) merged from
    /// package `[dependencies]`, `faber.toml [routes]`, and file frontmatter `[routes]`.
    pub route_aliases: BTreeMap<String, String>,
}

impl PassConfig {
    /// Whether `target` is a source-preserving one (Faber re-emit, FHIR
    /// serialization) that keeps authored expressions intact.
    #[must_use]
    pub const fn target_preserves_authored_hir(target: Target) -> bool {
        matches!(target, Target::HirFaber | Target::HirFhir)
    }

    /// Whether the target is a source-preserving one (Faber re-emit, FHIR
    /// serialization) that keeps authored expressions intact.
    #[must_use]
    pub fn preserves_authored_hir(&self) -> bool {
        Self::target_preserves_authored_hir(self.target)
    }

    /// Whether analysis folds literal-only float expressions: on unless the
    /// caller opted out or the target is a source-preserving one (Faber
    /// re-emit, FHIR serialization), which keep the author's expression.
    #[must_use]
    pub fn folds_literal_floats(&self) -> bool {
        self.fold_literal_floats && !self.preserves_authored_hir()
    }

    /// Construct the shared-analysis baseline with no import or source context.
    ///
    /// Uses Faber as the target tag, enables exhaustiveness and lints with
    /// default complexity budgets, selects mode-only checks, and preserves
    /// kernel tiers without admitting inferred device helpers. Float folding is
    /// permitted by its flag but remains off for this source-preserving target.
    /// Optional context is absent and maps are empty; callers install their
    /// selected target and context explicitly. This constructor does not perform
    /// target qualification.
    #[must_use]
    pub fn base() -> Self {
        Self {
            edition: radix_diagnostics::Edition::DEFAULT,
            target: Target::HirFaber,
            defer_backend_checks: false,
            borrow_analysis: false,
            exhaustiveness: true,
            lint: true,
            namespace_exports: BTreeMap::new(),
            namespace_seams: BTreeMap::new(),
            namespace_declarations: BTreeMap::new(),
            file_interfaces: BTreeMap::new(),
            locale_pack: None,
            identity_library_member_surfaces: false,
            import_path_templates: None,
            complexity_budget: None,
            kernel_complexity_budget: None,
            header_comment_budget: None,
            insere_files: crate::embed::InsereFiles::default(),
            source_text: None,
            fold_literal_floats: true,
            deny_kernel_tiers: false,
            erase_coordinate_ranges: false,
            infer_kernel_helpers: false,
            self_test_import: None,
            is_test_section: false,
            annotation_bindings: BTreeMap::new(),
            route_aliases: BTreeMap::new(),
        }
    }

    /// Check common semantics without qualifying an execution backend.
    ///
    /// Retains authored HIR using the source-preserving rewrite policy, but
    /// unlike `base` does not treat Faber as the backend for import bindings,
    /// target-qualified availability, or resource capabilities. Unqualified
    /// availability and declared access/mode checks remain active. Consumers
    /// needing backend refusals must explicitly use `for_target` or the driver
    /// qualification boundary; success here is not an emission guarantee.
    #[must_use]
    pub fn for_checking() -> Self {
        let mut config = Self::base();
        config.defer_backend_checks = true;
        config
    }

    /// Construct the baseline tagged with `target` for legacy single-shot callers.
    ///
    /// Only the target and borrow-path flag differ from [`Self::base`]: Rust
    /// selects the combined mode/borrow path, other targets keep mode-only
    /// checks. New driver callers use `base`, install target/context, and apply
    /// qualification after snapshot construction. Neither constructor verifies
    /// backend availability or proves that code generation will accept the HIR.
    #[must_use]
    pub fn for_target(target: Target) -> Self {
        let mut base = Self::base();
        base.target = target;
        base.borrow_analysis = matches!(target, Target::HirRust);
        base
    }
}

/// Preserve the Rust borrow-qualification API without semantic lifetime simulation.
///
/// Currently delegates to the retired `analyze_rust_lifetime` hook, which ignores
/// all three inputs and returns `Ok(())`. It does not inspect HIR, mutate state,
/// or invoke a Rust compiler. Declared access/mode checks run during base semantic
/// analysis; precise Rust borrow checking belongs to the generated program's
/// compiler. Success here is therefore not a lifetime-safety proof.
///
/// # Errors
///
/// Currently never returns `Err`; the result shape is retained for callers at
/// the target-qualification boundary.
pub fn qualify_rust_borrow(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
) -> Result<(), Vec<SemanticError>> {
    passes::borrow::analyze_rust_lifetime(hir, resolver, types)
}

/// Classify the three missing-use-name kinds allowed past the pre-lowering gate.
///
/// Matches only `VariableUndefined`, `FunctionUndefined`, and `MemberUndefined`.
/// These use-site misses allow lowering to add diagnostics without invalidating
/// the definition table; the post-lowering gate still rejects the full error set.
/// Every other kind, including warnings, returns false. The caller separately
/// tests severity before treating false as a reason to stop.
///
/// Classification uses only the kind, not span, phase, or diagnostic arguments.
/// Producers must reserve these kinds for missing uses, not definition-coherence
/// failures. Collection/import/alias/shape errors must keep the early gate closed.
#[must_use]
pub fn is_use_site_only_error(diag: &SemanticError) -> bool {
    matches!(
        diag.kind,
        SemanticErrorKind::VariableUndefined
            | SemanticErrorKind::FunctionUndefined
            | SemanticErrorKind::MemberUndefined
    )
}

/// Analyze a parsed program with no mounted CLI context.
///
/// Equivalent to [`analyze_with_cli`] with `cli_program == None`, including its
/// interner-coherence precondition, mutation, and diagnostic-return policy. This
/// does not disable ordinary CLI source lowering; it supplies no external mounts.
///
/// # Panics
///
/// May panic if syntax contains symbols outside the supplied interner.
pub fn analyze(program: &Program, config: &PassConfig, interner: &mut Interner) -> SemanticResult {
    analyze_with_cli(program, config, interner, None)
}

/// Pair each import binding with its statement span, keyed by binding text.
///
/// Mirrors the package contract's binding keys so interface-install skips can
/// point at the import that asked for the namespace: named imports bind the
/// alias or name, wildcard imports bind the required alias, and selective
/// imports keep the specifier spelling because they bind no namespace. A
/// duplicated binding keeps its last statement; contracts refuse duplicates
/// upstream, so only a recovered parse can reach one.
fn import_binding_spans(
    program: &Program,
    interner: &Interner,
) -> Vec<(String, radix_lexer::Span)> {
    let mut spans = Vec::new();
    for stmt in &program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            continue;
        }
        let binding = match &decl.kind {
            ImportKind::Named { name, alias, .. } => alias.as_ref().unwrap_or(name).name,
            ImportKind::Wildcard { alias } => alias.name,
            ImportKind::Selective { .. } => decl.path,
        };
        spans.push((interner.resolve(binding).to_owned(), decl.span));
    }
    spans
}

/// Run semantic analysis and optionally supply mounted CLI declaration context.
///
/// `program` must come from parsing with the supplied `interner`: all symbols in
/// syntax and optional CLI metadata must resolve there. `config` supplies the
/// selected reader context and portable import data; analysis creates fresh type
/// and resolver arenas, remapping imports rather than reusing producer-local IDs.
/// It may intern builtin, localized, or synthesized names even when analysis fails.
///
/// CLI metadata participates in HIR lowering because mounts refer to resolved
/// declarations and become entrypoint metadata. `None` means no external mount
/// context, not a prohibition on CLI declarations in `program`.
///
/// The returned HIR may be rewritten according to the target's analysis policy;
/// `program` is borrowed and is not rewritten. Access and region facts describe
/// the retained HIR, not a diagnostic-only clone used to probe a transform.
///
/// Failures are accumulated in [`SemanticResult::diagnostics`], not returned as
/// `Result::Err`. Definition-coherence or post-lowering errors return an early
/// result without HIR; later errors may retain partial HIR and facts. Always call
/// [`SemanticResult::success`] before building an analyzed snapshot or handing
/// state downstream. Warnings do not fail that predicate. Source reading, embed
/// resolution, output writing, and target tool execution remain caller-owned.
///
/// # Panics
///
/// May panic if syntax or CLI metadata contains symbols outside `interner`.
/// This is a caller-coherence violation, not malformed-source error recovery.
pub fn analyze_with_cli(
    program: &Program,
    config: &PassConfig,
    interner: &mut Interner,
    cli_program: Option<&crate::cli::CliProgram>,
) -> SemanticResult {
    let mut diagnostics = Vec::new();
    let mut kernel_requirements = passes::kernel_requirements::KernelRequirementsReport::default();
    let mut types = TypeTable::new();
    let mut resolver = Resolver::new();
    resolver.set_edition(config.edition);
    let mut radix_lanes = RadixLaneMetadata::default();

    // Seed builtin genera and conversion rows before collecting user declarations
    // so enrollment checks see the compiler-owned rows and cannot shadow them.
    crate::builtins::register_for_analysis(
        &mut resolver,
        &mut types,
        interner,
        !config
            .locale_pack
            .as_ref()
            .is_some_and(|pack| pack.metadata.id == "en"),
    );
    if crate::builtins::faults::FaultFamilyKind::ALL
        .into_iter()
        .zip(crate::builtins::faults::family_usage(program, interner))
        .any(|(kind, used)| kind == crate::builtins::faults::FaultFamilyKind::Conversio && used)
    {
        crate::builtins::faults::register_family(
            &mut resolver,
            &mut types,
            interner,
            crate::builtins::faults::FaultFamilyKind::Conversio,
        );
    }
    crate::builtins::register_frame_types_if_needed(
        program,
        &mut resolver,
        &mut types,
        interner,
        config.locale_pack.as_ref(),
    );
    intern_catalog_generic_names(interner);
    if let Some(pack) = config.locale_pack.as_ref() {
        register_locale_pack_type_spellings(pack, &mut resolver, &mut types, interner);
    }
    resolver.load_scribe_family_surfaces(config.locale_pack.as_ref(), interner);
    resolver.load_math_word_spellings(config.locale_pack.as_ref(), interner);
    resolver.load_siste_word_spelling(config.locale_pack.as_ref(), interner);
    resolver.set_namespace_exports_from_strings(&config.namespace_exports, interner);
    resolver.set_namespace_seams_from_strings(&config.namespace_seams, interner);
    resolver.set_namespace_declarations_from_strings(&config.namespace_declarations, interner);
    if let Some(specifier) = config.self_test_import.as_deref() {
        let symbol = resolver.set_self_test_import(specifier, interner);
        debug_assert_eq!(interner.resolve(symbol), specifier);
    }

    // Establish the AST-level symbol graph before any pass tries to bind names.
    if let Err(e) = passes::collect::collect(program, &mut resolver, &mut types) {
        diagnostics.extend(e);
    }

    // Register backward companion names before resolve so user code
    // can call them by identifier without SEM001. DefIds use the stable
    // 0x8000_0000 high-bit scheme shared with RadixLaneMetadata so
    // MIR/driver identity stays consistent.
    let companion_predeclarations =
        match passes::companion_predeclare::predeclare(program, &mut resolver, interner) {
            Ok(predecls) => predecls,
            Err(e) => {
                diagnostics.extend(e);
                CompanionPredeclarations::default()
            }
        };

    // Re-emission reanalysis opts out: the Faber emitter writes canonical member names, so a
    // target pack with a partial library-member table must not skip those exports here.
    let interface_locale_pack = if config.identity_library_member_surfaces {
        None
    } else {
        config.locale_pack.as_ref()
    };
    let import_binding_spans = import_binding_spans(program, interner);
    match resolver.set_file_interfaces_from_snapshots_with_locale(
        &config.file_interfaces,
        interner,
        &mut types,
        interface_locale_pack,
    ) {
        Ok(skipped) => {
            for skip in skipped {
                // A skip the consumer's own import can name points at that
                // statement; transitive installs keep the body-relative default.
                let span = import_binding_spans
                    .iter()
                    .find(|(binding, _)| *binding == skip.namespace)
                    .map_or_else(radix_lexer::Span::default, |(_, span)| *span);
                diagnostics.push(
                    SemanticError::from_id(
                        radix_diagnostics::DiagnosticId::FileInterfaceExportSkipped,
                        SemanticErrorKind::Warning(WarningKind::FileInterfaceExportSkipped),
                        span,
                    )
                    .with_arg("namespace", skip.namespace)
                    .with_arg("export", skip.export)
                    .with_arg("reason", skip.reason)
                    .with_arg("provider", skip.provider)
                    .with_arg("package", skip.package)
                    .with_arg("module", skip.module)
                    .with_arg("owner", skip.owner)
                    .with_arg("kind", skip.kind)
                    .with_arg("canonical_name", skip.canonical_name)
                    .with_arg(
                        "projected_surfaces",
                        serde_json::to_string(&skip.projected_surfaces)
                            .unwrap_or_else(|_| "[]".to_owned()),
                    )
                    .with_arg("remap_reason", skip.remap_reason),
                );
            }
        }
        Err(err) => {
            diagnostics.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::FileInterfaceImportFailed,
                    SemanticErrorKind::TypeUndefined,
                    radix_lexer::Span::default(),
                )
                .with_arg("error", format!("{err:?}")),
            );
        }
    }

    if let Err(e) = passes::kernel_namespace::validate_kernel_imports(program, interner) {
        diagnostics.extend(e);
    }

    if let Err(e) = passes::import_path::validate_import_paths(
        program,
        interner,
        config.import_path_templates.as_ref(),
    ) {
        diagnostics.extend(e);
    }

    // Resolve still runs after collection errors so users see as many name
    // diagnostics as possible before the hard stop at the AST/HIR boundary.
    if let Err(e) = passes::resolve::resolve(program, &mut resolver, interner, &mut types) {
        diagnostics.extend(e);
    }
    resolver.finish_deferred_rationals(&mut types);
    // Advisory UTS #39 confusable-skeleton check across distinct same-scope bindings.
    diagnostics.extend(passes::confusable_ident::check(program, interner));
    diagnostics.extend(passes::bare_numeric_family_param::check(
        program,
        interner,
        config.locale_pack.as_ref(),
    ));
    if config.lint && !config.is_test_section && config.self_test_import.is_none() {
        let header_budget = config
            .header_comment_budget
            .unwrap_or(passes::header_comment::DEFAULT_HEADER_COMMENT_BUDGET);
        diagnostics.extend(passes::header_comment::check(
            program,
            interner,
            header_budget,
        ));
    }
    resolver.canonicalize_policy_descriptors(program, interner, config.locale_pack.as_ref());

    let faber_annotations =
        faber_annotations::collect_and_validate(program, interner, &mut diagnostics);

    match radix_lane::collect(program, &resolver, interner, &companion_predeclarations) {
        Ok(metadata) => radix_lanes = metadata,
        Err(e) => diagnostics.extend(e),
    }

    // Contract applications need both local declarations and remapped imported
    // schemas before lowering consumes their normalized payloads.
    let annotation_contracts = collect_annotation_contract_metadata(
        program,
        &resolver,
        interner,
        &config.file_interfaces,
        &mut diagnostics,
    );

    // HIR lowering assumes definition identities are coherent; stop before
    // converting syntax when the AST-level contract is already broken.
    // Use-site-only name-resolution misses (missing symbols on uses) do not
    // break that contract — let lowering run so its diagnostics fold in before
    // the complete-set gate below. Warnings (e.g. skipped file-interface
    // exports) must not block lowering.
    if diagnostics
        .iter()
        .any(|diag| diag.is_error() && !is_use_site_only_error(diag))
    {
        return early_semantic_result(
            types,
            resolver,
            radix_lanes,
            annotation_contracts,
            // Region inference has not run at this failure point.
            None,
            faber_annotations.scoped_policies,
            diagnostics,
        );
    }

    let (mut lowered, lower_errors) = crate::lower::lower_with_route_aliases(
        crate::lower::LowerRequest {
            program,
            resolver: &mut resolver,
            types: &mut types,
            interner,
            cli_program,
            locale_pack: config.locale_pack.as_ref(),
            annotation_contracts: Some(&annotation_contracts),
        },
        &config.route_aliases,
    );
    let mut hir = lowered.hir;
    if config.deny_kernel_tiers {
        passes::kernel_tier::deny_tiers(&mut hir, interner);
    }

    for err in lower_errors {
        let mut semantic_error = SemanticError::structured(err.kind, err.span);
        semantic_error.diagnostic_id = err.diagnostic_id;
        semantic_error.args.extend(err.args);
        if let Some(id) = err.diagnostic_id
            && let Some(spec) = id.entry().deprecation
            && spec.outcome(config.edition) == radix_diagnostics::DeprecationOutcome::Error
        {
            semantic_error.hard_error = true;
        }
        diagnostics.push(semantic_error);
    }

    // Typecheck and later analyses assume HIR nodes carry the required semantic
    // attachments; lowering diagnostics are therefore fatal for this pipeline.
    // Pre-existing warnings (file-interface skips, etc.) must not abort analysis.
    diagnostics.extend(passes::companion_signature::validate_selected_params(
        &hir,
        &radix_lanes,
        &types,
        interner,
    ));

    if diagnostics.iter().any(SemanticError::is_error) {
        return early_semantic_result(
            types,
            resolver,
            radix_lanes,
            annotation_contracts,
            // Region inference has not run at this failure point.
            None,
            faber_annotations.scoped_policies,
            diagnostics,
        );
    }

    // Attach typed companion signatures so typecheck's collect_items registers
    // companion functions for call-site type validation. Must run after HIR
    // lowering (primal functions exist) and before typecheck.
    // Companion signatures are injected directly into the typecheck function table
    // rather than via HIR stubs -- bodyless HIR items with aggregate return types
    // poison MIR lowering.
    let companion_signatures = passes::companion_signature::attach_signatures(
        &hir,
        &radix_lanes,
        &mut resolver,
        &mut types,
        interner,
    );

    passes::typecheck::intern_place_temporaries(&hir, interner);
    passes::typecheck::intern_conversion_policies(interner);
    let mut shape_obligations = ShapeObligationTable::default();
    let mut tensor_edge_policies = TensorEdgePolicyTable::default();
    let mut dead_call_defaults = Vec::new();
    let mut callable_coercions = Vec::new();
    let mut implicit_throw_sites = Default::default();
    match passes::typecheck::typecheck_with_config(
        &mut hir,
        &resolver,
        &mut types,
        Some(interner),
        config,
        Some(&companion_signatures),
        Some(&mut lowered.presentation),
        Some(&lowered.comma_head_coords),
        Some(&lowered.member_name_spans),
        Some(&radix_lanes),
        &mut shape_obligations,
        &mut tensor_edge_policies,
        &mut dead_call_defaults,
        &mut callable_coercions,
        &mut implicit_throw_sites,
    ) {
        Ok(()) => {
            // Embeds need the expected slot type to select text versus bytes;
            // fold only after successful typing, using driver-supplied contents.
            diagnostics.extend(passes::embed_fold::fold(
                &mut hir,
                &config.insere_files,
                &types,
                interner,
            ));
            passes::decimal_integer_literal::respell(&mut hir, &types, interner);
            if config.folds_literal_floats() {
                passes::float_literal_fold::fold(&mut hir, &types, interner);
            }
        }
        Err(e) => diagnostics.extend(e),
    }
    for item in &mut hir.items {
        if let radix_hir::HirItemKind::Function(func) = &mut item.kind
            && func.field_walk_instance
            && let Some(mangled) = types.field_walk_instance_names.get(&item.def_id)
        {
            func.name = interner.intern(mangled);
        }
    }
    diagnostics.extend(evm_contract::validate_hir(&hir, &types, interner));
    let deprecations = faber_annotations::build_hir_deprecation_table(program, &hir, interner);
    diagnostics.extend(passes::deprecation_use::check(
        &hir,
        &deprecations,
        program,
        &resolver,
        &types,
        interner,
        config.edition,
        &faber_annotations.deprecated_body_spans,
    ));
    diagnostics.extend(passes::compat::check(
        &hir,
        &resolver,
        &types,
        interner,
        config.edition,
    ));
    let refusals = passes::ledger_gate::check(&hir, &types);
    passes::ledger_gate::replace_cascades(&mut diagnostics, refusals);
    let callable_discipline_report =
        passes::callable_discipline::infer(&hir, &resolver, &types, interner);
    let (coercion_diagnostics, coerced_pure_closures) =
        passes::callable_discipline::verify_coercions(
            &callable_coercions,
            &callable_discipline_report,
        );
    diagnostics.extend(coercion_diagnostics);
    diagnostics.extend(passes::callable_purity::check(
        &hir,
        &resolver,
        &types,
        interner,
        &callable_discipline_report,
        &coerced_pure_closures,
    ));
    diagnostics.extend(passes::callable_discipline::verify(
        &hir,
        &resolver,
        &types,
        interner,
        &callable_discipline_report,
    ));
    diagnostics.extend(passes::arena::check(&hir, &resolver, &types, interner));
    // Eligibility records proofs for original typed bodies even when helper
    // admission is disabled. A separate proof view lets contextual checkers see
    // admitted helpers as kernels without changing authored roles in output HIR.
    let mut kernel_eligibility = if diagnostics.iter().any(SemanticError::is_error) {
        passes::kernel_eligibility::KernelEligibilityReport::default()
    } else {
        passes::kernel_eligibility::infer(&hir, &resolver, &types, interner, &tensor_edge_policies)
    };
    let eligible_helpers = if config.infer_kernel_helpers {
        kernel_eligibility.device_helpers(&hir, &types, &resolver)
    } else {
        kernel_eligibility
            .inline_helper_depths(&hir, &types, &resolver)
            .into_keys()
            .collect()
    };
    let mut proof_hir = (!eligible_helpers.is_empty()).then(|| hir.clone());
    if let Some(proof) = &mut proof_hir {
        for item in &mut proof.items {
            if eligible_helpers.contains(&item.def_id)
                && let radix_hir::HirItemKind::Function(function) = &mut item.kind
            {
                function.is_kernel = true;
            }
        }
    }
    if !diagnostics.iter().any(SemanticError::is_error) {
        diagnostics.extend(passes::thread_independence::check_with_resolver(
            proof_hir.as_ref().unwrap_or(&hir),
            &types,
            interner,
            config.target,
            Some(&resolver),
            Some(&radix_lanes),
            Some(&tensor_edge_policies),
        ));
    }
    // Module constant evaluation needs finished types and must replace
    // initializers before later passes or backends consume them. Ordinary
    // top-level stores are rejected instead of becoming implicit runtime state.
    diagnostics.extend(passes::statics::reject_top_level_bindings(&hir, interner));
    // Marked locals deferred to a width witness are re-checked per instance
    // when concrete generic instances are materialized below.
    let mut local_constant_facts: Vec<passes::local_constants::LocalConstantFact> = Vec::new();
    if !diagnostics.iter().any(SemanticError::is_error) {
        diagnostics.extend(
            passes::statics::fold_with_imports_preserving_field_defaults(
                &mut hir,
                &types,
                interner,
                &resolver,
                config.preserves_authored_hir(),
            ),
        );
        // Local constants share the evaluator so they obey the same static
        // expression policy as module constants.
        if !diagnostics.iter().any(SemanticError::is_error) {
            let admission = passes::local_constants::check(
                &hir,
                &lowered.presentation,
                &types,
                interner,
                &resolver,
            );
            diagnostics.extend(admission.errors);
            local_constant_facts = admission.facts;
        }
        // Check transitive purity and static cycles before the driver can
        // evaluate `praefixum` bodies through the MIR runner.
        diagnostics.extend(passes::comptime::check(&hir, &types, interner, &resolver));
    }
    // Kernel legality needs trustworthy typed bodies in their original shape,
    // before AIR transforms can erase the constructs it must classify.
    if !diagnostics.iter().any(SemanticError::is_error) {
        let legality = passes::kernel_legality::check_with_eligible_helpers_for_target(
            &hir,
            &resolver,
            &types,
            interner,
            &tensor_edge_policies,
            &eligible_helpers,
            config.target,
        );
        // Constants are folded on the original HIR between independence and
        // requirements. Refresh the proof view rather than using stale bodies.
        if let Some(proof) = &mut proof_hir {
            proof.clone_from(&hir);
            for item in &mut proof.items {
                if eligible_helpers.contains(&item.def_id)
                    && let radix_hir::HirItemKind::Function(function) = &mut item.kind
                {
                    function.is_kernel = true;
                }
            }
        }
        kernel_requirements = passes::kernel_requirements::check(
            proof_hir.as_ref().unwrap_or(&hir),
            &resolver,
            &types,
            interner,
            &legality.recursive_kernels,
            &legality.kernel_calls,
            &tensor_edge_policies,
        );
        diagnostics.extend(legality.errors);
        diagnostics.extend(legality.warnings);
        diagnostics.extend(passes::kernel_requirements::language_errors(
            &kernel_requirements,
        ));
        diagnostics.extend(passes::kernel_requirements::performance_warnings(
            &kernel_requirements,
            &hir,
        ));
    }
    // Concrete generic AIR instances must exist before named unroll: symbolic
    // templates remain source/FHIR facts, while their reachable concrete clones
    // expose literal shapes and bounds to the existing transform.
    if !diagnostics.iter().any(SemanticError::is_error)
        && matches!(
            config.target,
            Target::MirStepper
                | Target::MirWasm
                | Target::MirClif
                | Target::MirAmd
                | Target::MirMetal
                | Target::MirScena
        )
    {
        match passes::numeric_specialize::materialize_checked(
            &mut hir,
            &mut radix_lanes,
            &mut types,
            interner,
            &resolver,
            config.locale_pack.as_ref(),
            &local_constant_facts,
            &[],
            passes::air_specialize::SpecializationSelector::AirLane,
            false,
        ) {
            Ok(report) => {
                report.transfer_tensor_edge_policies(
                    &mut tensor_edge_policies,
                    &hir,
                    &mut types,
                    interner,
                    &resolver,
                    config.locale_pack.as_ref(),
                );
                report.transfer_control_destinations(&mut lowered.presentation.loops);
            }
            Err(errors) => diagnostics.extend(errors),
        }
    }

    // Named unroll + AIR purity: concrete-N `itera ab` → straight line, before
    // air_purity. Skip when typecheck already failed — types on the rewritten
    // nodes would be unreliable, and a decline would describe a purity problem
    // the program does not have.
    //
    // Faber re-emits the authored loop instead of the execution-oriented rewrite,
    // so probe clones for diagnostics. Keep the retained tree, presentation, and
    // lane identities together rather than carrying witnesses for discarded nodes.
    let mut air_forward_origins = radix_types::AirForwardOriginFacts::new();
    if !diagnostics.iter().any(SemanticError::is_error) {
        if config.target == Target::HirFaber {
            let mut hir_probe = hir.clone();
            let mut presentation_probe = lowered.presentation.clone();
            let mut lanes_probe = radix_lanes.clone();
            let (air_diags, _) = run_air_passes(
                &mut hir_probe,
                &mut presentation_probe,
                &mut lanes_probe,
                interner,
                &types,
                &resolver,
            );
            diagnostics.extend(air_diags);
        } else {
            let (air_diags, origins) = run_air_passes(
                &mut hir,
                &mut lowered.presentation,
                &mut radix_lanes,
                interner,
                &types,
                &resolver,
            );
            diagnostics.extend(air_diags);
            air_forward_origins = origins;
        }
    }

    // Build access facts from the retained tree after eligible AIR rewrites,
    // then lend that exact table to region inference and carry both forward.
    // Unsupported region shapes get a named error, not a silent block-scope
    // approximation; resolution-owned invalid transfers need no duplicate error.
    let access_facts = analyze_access_facts_with_types(&hir, &types);
    let region_facts =
        match passes::borrow_region::analyze_with_interner(&hir, &types, &access_facts, interner) {
            Ok(facts) => Some(facts),
            Err(error) => {
                if let Some(diagnostic) = passes::borrow_region::fail_closed_diagnostic(&error) {
                    diagnostics.push(diagnostic);
                }
                None
            }
        };

    // Declared mode checks apply on every target. The legacy combined path
    // already includes them, so choosing it must not run mode checks twice.
    if let Err(e) = passes::borrow::analyze_with_throw_sites(
        &hir,
        &resolver,
        &types,
        interner,
        region_facts.as_ref(),
        &implicit_throw_sites,
        config.borrow_analysis,
    ) {
        diagnostics.extend(e);
    }

    if let Err(e) = passes::definite_assignment::analyze_with_throw_sites(
        &hir,
        &resolver,
        &types,
        interner,
        &implicit_throw_sites,
    ) {
        diagnostics.extend(e);
    }

    let enum_variants = passes::exhaustive::collect_all_enum_variants(&hir, &resolver);
    if config.exhaustiveness {
        let names = passes::exhaustive::CoverageNames {
            interner,
            resolver: &resolver,
            locale_pack: config.locale_pack.as_ref(),
        };
        let elige_ids = lowered
            .presentation
            .exprs
            .ids_with_mark(radix_hir::HirExprMarkKind::SwitchExpression)
            .collect();
        if let Err(e) =
            passes::exhaustive::check(&hir, &types, &enum_variants, &elige_ids, Some(&names))
        {
            diagnostics.extend(e);
        }
    }

    if let Err(e) = passes::return_path::analyze_with_throw_sites(
        &hir,
        &types,
        &enum_variants,
        Some(&implicit_throw_sites),
    ) {
        diagnostics.extend(e);
    }

    if let Err(e) = passes::live_receive_cursor_escape::analyze(&hir, &resolver, &types, interner) {
        diagnostics.extend(e);
    }

    // Handler legality and in-file route uniqueness depend only on the AST,
    // so prior HIR diagnostics do not make these additional findings unreliable.
    if let Err(e) = passes::routes::check(program, interner, &config.route_aliases) {
        diagnostics.extend(e);
    }

    if config.lint {
        let synthesized_range_coord_locals: handroll::FxHashSet<radix_hir::DefId> = lowered
            .presentation
            .loops
            .range_coordinates
            .iter()
            .map(|witness| witness.local)
            .collect();
        let lint_findings = passes::lint::lint_with_context(
            &hir,
            &resolver,
            &types,
            interner,
            config.locale_pack.as_ref(),
            &synthesized_range_coord_locals,
            &config.annotation_bindings,
        );
        diagnostics.extend(lint_findings);
        diagnostics.extend(passes::unit_step_loop::check(
            &hir,
            &resolver,
            &types,
            interner,
            config.locale_pack.as_ref(),
        ));
        diagnostics.extend(passes::prefer_membership::check(
            &hir,
            &lowered.presentation,
            &resolver,
            &types,
            interner,
            config.locale_pack.as_ref(),
            config.source_text.as_deref(),
            config.target,
        ));

        if let Err(e) = passes::visibility_annotation::check(program, interner) {
            diagnostics.extend(e);
        }
        // Identifier spelling is an AST property: normalized HIR names are not
        // a reliable witness for a leading underscore authored by the user.
        diagnostics.extend(passes::leading_underscore::check(program, interner));

        // Complexity is a structural per-function budget analysis with its own
        // options; warn-only, same gate as lint. Kernel entries measure
        // against their own advisory budget (never admission).
        let complexity_budget = config
            .complexity_budget
            .unwrap_or(passes::complexity::DEFAULT_COMPLEXITY_BUDGET);
        let kernel_complexity_budget = config
            .kernel_complexity_budget
            .unwrap_or(passes::complexity::DEFAULT_KERNEL_COMPLEXITY_BUDGET);
        diagnostics.extend(passes::complexity::complexity(
            &hir,
            interner,
            complexity_budget,
            kernel_complexity_budget,
        ));
    }

    // AIR can synthesize new callable identities after the original-body scan.
    // Cover them with missing-proof rows instead of inheriting a template's proof.
    kernel_eligibility.cover_synthesized(&hir);
    SemanticResult {
        kernel_eligibility,
        callable_discipline: callable_discipline_report,
        hir: Some(hir),
        access_facts: Some(access_facts),
        region_facts,
        presentation: lowered.presentation,
        air_forward_origins,
        local_constant_facts,
        types,
        radix_lanes,
        annotation_contracts,
        gpu_builtins: crate::builtins::gpu::builtin_calls(&resolver),
        shape_obligations,
        dead_call_defaults,
        tensor_edge_policies,
        kernel_requirements,
        resolver,
        scoped_policies: faber_annotations.scoped_policies,
        deprecations,
        diagnostics,
    }
}

/// Run named AIR unroll before checking AIR purity, returning their diagnostics.
///
/// Purity runs only when unroll reports no error: it expects accepted loops to
/// have their execution-oriented shape. Rewrites can mutate HIR, presentation,
/// lanes, and interned names; an error does not roll those mutations back.
/// Callers preserving authored structure must pass coherent disposable clones.
fn run_air_passes(
    hir: &mut HirModule,
    presentation: &mut HirPresentation,
    lanes: &mut RadixLaneMetadata,
    interner: &mut Interner,
    types: &TypeTable,
    resolver: &Resolver,
) -> (Vec<SemanticError>, radix_types::AirForwardOriginFacts) {
    let mut diagnostics = Vec::new();
    let mut origins = radix_types::AirForwardOriginFacts::new();
    match passes::air_unroll::unroll_with_resolver(
        hir,
        presentation,
        lanes,
        interner,
        types,
        Some(resolver),
    ) {
        Ok(facts) => origins = facts,
        Err(e) => diagnostics.extend(e),
    }
    if diagnostics.iter().any(SemanticError::is_error) {
        return (diagnostics, origins);
    }
    if let Err(e) =
        passes::air_purity::check_with_resolver(hir, lanes, interner, types, Some(resolver))
    {
        diagnostics.extend(e);
    }
    (diagnostics, origins)
}

/// Construct a failure result that deliberately withholds HIR and access facts.
///
/// Preserves the supplied partial arenas, annotation/lane metadata, diagnostics,
/// and region option, while resetting HIR-dependent tables and presentation.
/// Callers must supply the diagnostics explaining failure; this helper adds none.
/// Even an empty diagnostic list cannot make this result pass `success()`.
pub(crate) fn early_semantic_result(
    types: TypeTable,
    resolver: Resolver,
    radix_lanes: RadixLaneMetadata,
    annotation_contracts: AnnotationContractMetadata,
    // Region inference runs after typecheck, so every early-failure caller
    // has no region facts to carry and passes `None` here.
    region_facts: Option<crate::passes::borrow_region::RegionFacts>,
    scoped_policies: Vec<ScopedPolicyDirective>,
    diagnostics: Vec<SemanticError>,
) -> SemanticResult {
    SemanticResult {
        hir: None,
        access_facts: None,
        region_facts,
        presentation: empty_presentation(),
        air_forward_origins: radix_types::AirForwardOriginFacts::new(),
        local_constant_facts: Vec::new(),
        types,
        radix_lanes,
        annotation_contracts,
        shape_obligations: ShapeObligationTable::default(),
        dead_call_defaults: Vec::new(),
        tensor_edge_policies: TensorEdgePolicyTable::default(),
        kernel_requirements: passes::kernel_requirements::KernelRequirementsReport::default(),
        kernel_eligibility: passes::kernel_eligibility::KernelEligibilityReport::default(),
        callable_discipline: passes::callable_discipline::CallableDisciplineReport::default(),
        gpu_builtins: crate::builtins::gpu::builtin_calls(&resolver),
        resolver,
        scoped_policies,
        deprecations: radix_hir::HirDeprecationTable::default(),
        diagnostics,
    }
}

/// Empty presentation for a result with no retained HIR, even if lowering ran.
///
/// The zero anchor and default span are sentinels, not source boundaries; all
/// witness/attachment collections are empty and no region is recorded.
pub(crate) fn empty_presentation() -> HirPresentation {
    HirPresentation::empty()
}

/// Collect local schemas, add imported contracts, then validate applications.
/// Failure in either fallible step appends diagnostics and substitutes an empty
/// registry/application map so the coordinator can still reach its shared gate.
fn collect_annotation_contract_metadata(
    program: &Program,
    resolver: &Resolver,
    interner: &mut Interner,
    file_interfaces: &BTreeMap<String, FileInterface>,
    diagnostics: &mut Vec<SemanticError>,
) -> AnnotationContractMetadata {
    let mut registry =
        match annotation_contract::collect_local_contracts(program, resolver, interner) {
            Ok(registry) => registry,
            Err(e) => {
                diagnostics.extend(e);
                AnnotationContractRegistry::new()
            }
        };
    install_imported_annotation_contracts(file_interfaces, resolver, interner, &mut registry);
    let applications =
        match annotation_contract::validate_applications(program, &registry, resolver, interner) {
            Ok(applications) => applications,
            Err(e) => {
                diagnostics.extend(e);
                handroll::FxHashMap::default()
            }
        };
    AnnotationContractMetadata {
        registry,
        applications,
    }
}

/// Reconstruct imported annotation schemas against importer-local definitions.
/// Missing struct identities/metadata or unknown targets are skipped; unknown
/// field types are filtered out. This helper emits no diagnostics, so it must
/// not be mistaken for full validation of an arbitrary interface snapshot.
fn install_imported_annotation_contracts(
    file_interfaces: &BTreeMap<String, FileInterface>,
    resolver: &Resolver,
    interner: &mut Interner,
    registry: &mut AnnotationContractRegistry,
) {
    // Imported struct identities stay fixed during installation. Index names
    // once rather than rescanning every imported struct for every export.
    let mut imported_struct_by_name = handroll::FxHashMap::default();
    for (def_id, _fields, _methods, _type_params) in resolver.imported_file_structs() {
        if let Some(sym) = resolver.get_symbol(def_id) {
            let name = interner.resolve(sym.name).to_owned();
            imported_struct_by_name.entry(name).or_insert(def_id);
        }
    }
    for interface in file_interfaces.values() {
        for (member_name, export) in &interface.exports {
            let FileExportKind::Struct(strukt) = &export.kind else {
                continue;
            };
            let Some(meta) = &strukt.annotation_contract else {
                continue;
            };
            let Some(def_id) =
                imported_struct_def_id(resolver, interner, member_name, &imported_struct_by_name)
            else {
                continue;
            };
            let Some(target) = AnnotationAttachmentTarget::parse(meta.target.as_str()) else {
                continue;
            };
            let fields = meta
                .fields
                .iter()
                .filter_map(|field| {
                    let ty = ContractFieldType::from_type_name(field.ty.as_str())?;
                    Some(AnnotationContractField {
                        name: interner.intern(&field.name),
                        ty,
                        optional: field.optional,
                        span: radix_lexer::Span::default(),
                    })
                })
                .collect();
            register_imported_contract(
                registry,
                def_id,
                interner.intern(member_name),
                target,
                fields,
                radix_lexer::Span::default(),
            );
        }
    }
}

/// Find the consumer-side definition for an exported contract name.
/// Prefer an ordinary resolver lookup, then fall back to the imported-struct
/// name index. `None` means neither lookup found a binding; no file is loaded.
fn imported_struct_def_id(
    resolver: &Resolver,
    interner: &mut Interner,
    member_name: &str,
    imported_struct_by_name: &handroll::FxHashMap<String, radix_hir::DefId>,
) -> Option<radix_hir::DefId> {
    let member_sym = interner.intern(member_name);
    if let Some(def_id) = resolver.lookup(member_sym) {
        return Some(def_id);
    }
    imported_struct_by_name.get(member_name).copied()
}

/// Intern catalog generic names before typechecking's immutable name lookups.
/// Both receiver and namespace intrinsic catalogs share this prerequisite.
fn intern_catalog_generic_names(interner: &mut Interner) {
    for entry in radix_intrinsics::INTRINSICS {
        for param in entry.generic {
            interner.intern(param.name);
            if let Some(radix_intrinsics::CatalogGenericDefault::PolicyWord(word)) = param.default {
                interner.intern(word);
            }
        }
        for word in entry.valid_via_words {
            interner.intern(word);
        }
    }
    for entry in radix_intrinsics::NAMESPACE_INTRINSICS {
        for param in entry.generic {
            interner.intern(param.name);
        }
    }
}

/// Install absent locale type aliases and canonical intrinsic method symbols.
/// Primitive aliases carry a concrete type ID; rational and parameterized families receive
/// name-only aliases interpreted by lowering, so an unused rational spelling does not
/// populate the type arena and trigger target capability gates. Existing bindings win. Special
/// frame/error/policy types stay out of the value namespace to avoid collisions.
fn register_locale_pack_type_spellings(
    pack: &LocalePack,
    resolver: &mut Resolver,
    types: &mut TypeTable,
    interner: &mut Interner,
) {
    // Pre-intern canonical method names so typechecking can replace localized
    // surface symbols while lint and MIR lowering keep matching catalog names.
    // A pack with no intrinsic mappings requires no canonical-name additions.
    for canonical in pack.intrinsics.keys() {
        interner.intern(canonical);
    }
    for entry in pack.deprecated.intrinsics.values() {
        interner.intern(&entry.key);
    }
    for entry in pack.deprecated.types.values() {
        let Some(kind) = pack
            .types
            .get(&entry.key)
            .map(|binding| binding.kind)
            .or_else(|| crate::locale::type_binding_kind_for_key(&entry.key))
        else {
            continue;
        };
        if matches!(
            kind,
            TypeBindingKind::ParamSigned
                | TypeBindingKind::ParamUnsigned
                | TypeBindingKind::ParamBits
                | TypeBindingKind::ParamDecimal
                | TypeBindingKind::Frame(_)
                | TypeBindingKind::TensorEdgePolicy(_)
                | TypeBindingKind::Erratum
                | TypeBindingKind::Trapped
                | TypeBindingKind::FaultFamily(_)
        ) {
            continue;
        }
        let name = interner.intern(&entry.alias);
        if resolver.lookup_type(name).is_some() {
            continue;
        }
        let ty = match kind {
            TypeBindingKind::Primitive(prim) => Some(types.primitive(prim)),
            _ => None,
        };
        let symbol = scope::Symbol {
            def_id: resolver.fresh_builtin_def_id(),
            name,
            kind: SymbolKind::TypeAlias,
            ty,
            mutable: false,
            span: radix_lexer::Span::default(),
        };
        if let Ok(def_id) = resolver.define(symbol) {
            resolver.record_locale_pack_type_alias(def_id, name);
            if kind == TypeBindingKind::Rational {
                resolver.record_deferred_rational(def_id);
            }
        }
    }
    for (key, binding) in &pack.types {
        // Integer syntax identities do not register bare types until lowering exists.
        // Frame and edge-policy names resolve in type position through the
        // parser/lowerer. They stay ordinary value identifiers: a user
        // `fn send` or `fn wrap` must not collide with a type alias.
        if matches!(
            binding.kind,
            TypeBindingKind::ParamSigned
                | TypeBindingKind::ParamUnsigned
                | TypeBindingKind::ParamBits
                | TypeBindingKind::ParamDecimal
                | TypeBindingKind::Frame(_)
                | TypeBindingKind::TensorEdgePolicy(_)
                | TypeBindingKind::Erratum
                | TypeBindingKind::Trapped
                | TypeBindingKind::FaultFamily(_)
        ) {
            continue;
        }
        let spellings = std::iter::once(binding.canonical.as_str())
            .chain(binding.aliases.iter().map(String::as_str))
            .chain((binding.kind == TypeBindingKind::Rational).then_some(key.as_str()));
        for spelling in spellings {
            let name = interner.intern(spelling);
            if resolver.lookup_type(name).is_some() {
                continue;
            }
            let ty = match binding.kind {
                TypeBindingKind::Primitive(prim) => Some(types.primitive(prim)),
                // Families resolved lazily have no bare TypeId here: register
                // name-only aliases and let type lowering instantiate them.
                TypeBindingKind::ParamSigned
                | TypeBindingKind::ParamUnsigned
                | TypeBindingKind::ParamBits
                | TypeBindingKind::ParamDecimal
                | TypeBindingKind::Collection(_)
                | TypeBindingKind::TensorFamily(_)
                | TypeBindingKind::ModularWord
                | TypeBindingKind::SaturatingWord
                | TypeBindingKind::TrappingWord
                | TypeBindingKind::Relational(_)
                | TypeBindingKind::Ratio
                | TypeBindingKind::Rational
                | TypeBindingKind::Words
                | TypeBindingKind::Pages
                | TypeBindingKind::Complex
                | TypeBindingKind::Erratum
                | TypeBindingKind::Trapped
                | TypeBindingKind::FaultFamily(_)
                | TypeBindingKind::Frame(_)
                | TypeBindingKind::TensorEdgePolicy(_) => None,
            };
            let symbol = scope::Symbol {
                def_id: resolver.fresh_builtin_def_id(),
                name,
                kind: SymbolKind::TypeAlias,
                ty,
                mutable: false,
                span: radix_lexer::Span::default(),
            };
            if let Ok(def_id) = resolver.define(symbol) {
                resolver.record_locale_pack_type_alias(def_id, name);
                if binding.kind == TypeBindingKind::Rational {
                    resolver.record_deferred_rational(def_id);
                }
                // Only the bare signed integer and float primitives are ruled here.
                // Other numeric families must not acquire width-member metadata.
                if let Some(width) = ty.and_then(|ty| match types.get(ty) {
                    radix_types::Type::Primitive(
                        radix_types::Primitive::Int | radix_types::Primitive::Signed,
                    ) => Some(radix_types::numeric_width::NumericWidth::I64),
                    radix_types::Type::Primitive(radix_types::Primitive::Float) => {
                        Some(radix_types::numeric_width::NumericWidth::F64)
                    }
                    _ => None,
                }) {
                    resolver.record_width_marker(def_id, width);
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "air_faber_target_test.rs"]
mod air_faber_target_test;

#[cfg(test)]
#[path = "access_facts_test.rs"]
mod access_facts_test;

#[cfg(test)]
#[path = "capability_test.rs"]
mod capability_test;

#[cfg(test)]
#[path = "analyzed_application_test.rs"]
mod analyzed_application_test;

#[cfg(test)]
#[path = "annotation_contract_locale_test.rs"]
mod annotation_contract_locale_test;

#[cfg(test)]
#[path = "function_pack_type_word_test.rs"]
mod function_pack_type_word_test;

#[cfg(test)]
#[path = "annotation_contract_test.rs"]
mod annotation_contract_test;

#[cfg(test)]
#[path = "broadcast_reduction_test.rs"]
mod broadcast_reduction_test;

#[cfg(test)]
#[path = "def_id_closure_test.rs"]
mod def_id_closure_test;

#[cfg(test)]
#[path = "embed_test.rs"]
mod insere_test;

#[cfg(test)]
#[path = "embed_position_test.rs"]
mod insere_position_test;

#[cfg(test)]
#[path = "error_test.rs"]
mod error_test;

#[cfg(test)]
#[path = "shape_literal_test.rs"]
mod figura_literal_test;

#[cfg(test)]
#[path = "shape_test.rs"]
mod figura_test;

#[cfg(test)]
#[path = "file_interface_test.rs"]
mod file_interface_test;

#[cfg(test)]
#[path = "format_type_test.rs"]
mod format_type_test;

#[cfg(test)]
#[path = "function_facts_propagate_worklist_test.rs"]
mod function_facts_propagate_worklist_test;

#[cfg(test)]
#[path = "function_facts_test.rs"]
mod function_facts_test;

#[cfg(test)]
#[path = "index_infer_test.rs"]
mod index_infer_test;

#[cfg(test)]
#[path = "index_test.rs"]
mod index_test;

#[cfg(test)]
#[path = "index_unify_test.rs"]
mod index_unify_test;

#[cfg(test)]
#[path = "init_state_test.rs"]
mod init_state_test;

#[cfg(test)]
#[path = "instant_precision_test.rs"]
mod instans_precision_test;

#[cfg(test)]
#[path = "list_tensor_conversion_test.rs"]
mod list_tensor_conversion_test;

#[cfg(test)]
mod complex_shaped_conversion_test;
#[cfg(test)]
#[path = "mod_test.rs"]
mod mod_test;
#[cfg(test)]
mod shaped_conversion_test;

#[cfg(test)]
#[path = "numeric_width_test.rs"]
mod numeric_width_test;

#[cfg(test)]
#[path = "kernel_lane_test.rs"]
mod kernel_lane_test;

#[cfg(test)]
#[path = "radix_contract_test.rs"]
mod radix_contract_test;

#[cfg(test)]
#[path = "radix_lane_test.rs"]
mod radix_lane_test;

#[cfg(test)]
#[path = "radix_lane_wrt_test.rs"]
mod radix_lane_wrt_test;

#[cfg(test)]
#[path = "radix_lane_saved_test.rs"]
mod radix_lane_saved_test;

#[cfg(test)]
#[path = "scope_test.rs"]
mod scope_test;

#[cfg(test)]
#[path = "tensor_bracket_test.rs"]
mod tensor_bracket_test;

#[cfg(test)]
#[path = "tensor_element_lattice_test.rs"]
mod tensor_element_lattice_test;

#[cfg(test)]
#[path = "template_holes_test.rs"]
mod template_holes_test;

#[cfg(test)]
#[path = "types_test.rs"]
mod types_test;

#[cfg(test)]
#[path = "vector_width_test.rs"]
mod vector_width_test;

#[cfg(test)]
mod axis_correspondence_test;

#[cfg(test)]
mod axis_concat_test;

#[cfg(test)]
#[path = "await_corpus_refusal_test.rs"]
mod await_corpus_refusal_test;

#[cfg(test)]
#[path = "corpus_bounded_agreement_test.rs"]
mod corpus_bounded_agreement_test;

#[cfg(test)]
#[path = "corpus_purity_agreement_test.rs"]
mod corpus_purity_agreement_test;

#[cfg(test)]
#[path = "implied_lockstep_corpus_test.rs"]
mod implied_lockstep_corpus_test;

#[cfg(test)]
#[path = "map_staged_test.rs"]
mod map_staged_test;

#[cfg(test)]
mod heap_type_test;

#[cfg(test)]
mod assoc_size_projection_test;

#[cfg(test)]
mod assoc_size_projection_call_test;

#[cfg(test)]
mod rational_literal_test;

#[cfg(test)]
mod assoc_size_projection_read_test;

#[cfg(test)]
mod tacet_literal_test;
