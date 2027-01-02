//! Shared semantic types, arena-local identities, and value-level compiler contracts.
//!
//! [`TypeTable`] stores [`Type`] and [`IndexExpr`] nodes; [`TypeId`] and [`IndexId`] must
//! accompany the table that gives them meaning. [`DefId`] names definitions in an analyzed
//! namespace, not HIR nodes or source positions. Symbols in type/schema metadata require
//! the matching lexer interner. Serialization of these carriers alone is not a guarantee
//! that independently produced tables or definitions can be combined without remapping.
//!
//! The crate also owns capability answer vocabulary, exact literal arithmetic, formatting
//! rules, and provider-neutral relational plan data. Semantic collection, resolution,
//! typechecking, and capability derivation live in `radix-semantic`; HIR nodes live in
//! `radix-hir`. MIR lowering and emitters consume analyzed types rather than defining their
//! own type system. The crate depends on lexer/syntax data for focused lowering helpers,
//! but not on HIR, the parser, semantic pass orchestration, or code generation.
//!
//! Data constructors are not an analysis-success certificate. Fallible helpers return their
//! own errors or optional refusals; syntax lowering helpers may report through callbacks
//! and return error types for recovery. Arena access assumes valid local handles and may
//! panic on invalid ones. There is no file/process I/O here; per-table interning and memoized
//! queries can allocate or mutate local state. Public re-exports below identify each owner.

/// Stable identity for an annotatable HIR node.
///
/// Analysis tables use this ID to attach type facts, flow facts, and diagnostics
/// to statements and expressions without making those facts fields on every HIR
/// variant.
///
/// IDs come from one per-unit counter during AST-to-HIR lowering, and an
/// analysis that rewrites a node keeps its ID so existing tables stay valid.
/// A few synthesized nodes use sentinel values near `u32::MAX` (see
/// `HirLocal::await_store_init`), which the lowering counter never reaches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct HirId(pub u32);

mod air_forward_origins;
/// Shared static shape contract for fused attention.
pub mod attention;
/// Exact large-integer literal parsing and the shared bignum re-export.
pub mod big_literal;
mod capability;
/// Positional type layout for backward-companion signatures.
pub mod companion_abi;
/// Reference complex arithmetic, elementary math, and format rounding.
pub mod complex_math;
/// Parameterized fixed-point decimal format representation and bounds validation.
pub mod decimal_format;
mod def_id;
mod device_mode;
pub mod exact_rational;
mod filter;
/// Parameterized binary floating-point format representation and bit-level arithmetic.
pub mod float_format;
/// Format-spec parsing, subject validation, and reference value rendering.
pub mod format_spec;
mod index;
/// Timestamp precision marker lowering and widening queries.
pub mod instant_precision;
/// Numeric carrier range queries and interval reasoning.
pub mod numeric_range;
/// Numeric width vocabulary, lowering helpers, and carrier compatibility.
pub mod numeric_width;
/// Bounded, observation-local observed-group key table and field carrier (`#5052`).
pub mod observed_group;
/// Ordering capability classification for semantic types.
pub mod ordering;
/// Constraint storage for policy inference.
pub mod policy_inference;
/// Static source-identified record leaf selection and typed projection contracts.
pub mod record_projection;
pub mod routed_contraction;
/// Typed block-scaling evidence shared by semantic analysis and contraction IR.
pub mod scaled_contraction;

mod schema;
mod schema_subset;
/// Internal reference contract for fused shaped comparisons.
pub mod shaped_compare;
pub mod shaped_conversion;
/// Typed finite axis domains and specialization for computational spaces.
pub mod space;
/// Exact concrete counts for space metrics and ordinal arithmetic.
pub mod space_count;
/// Normalized dependent space bounds and evaluation helpers (`#4421`).
pub mod space_dependent;
/// Bounded symbolic expressions for space cardinalities.
pub mod space_expr;
/// Finite mapping member-count resolution.
pub mod space_mapping;
/// Pre-lowering device classification for bounded finite mappings.
pub mod space_mapping_device;
pub mod space_mapping_point;

/// Strongly connected components of declaration graphs keyed by definition identity.
pub mod type_graph;
mod types;
/// Shared execution-operation and lowering-result vocabulary.
pub mod vocabulary;
/// Arbitrary-precision integer owned by `handroll`; see [`big_literal`].
pub use big_literal::Magnus;
/// Backward-companion signature description; see [`companion_abi`].
pub use companion_abi::{BackwardCompanionAbi, SavedBackwardAbi};
/// Parameterized fixed-point decimal format; see [`decimal_format`].
pub use decimal_format::DecimalFormat;
pub use device_mode::DeviceMode;
/// Parameterized binary floating-point format; see [`float_format`].
pub use float_format::FloatFormat;
pub use radix_syntax::FieldLayout;

/// Forward AIR unroll origin facts recorded by HIR transforms, defined in
/// `air_forward_origins.rs`.
pub use air_forward_origins::{AirForwardOriginFacts, AirUnrollOrigin};
/// Target-neutral proof/rejection carriers, defined in `capability.rs`.
pub use capability::{
    CAPABILITY_VOCABULARY_VERSION, CapabilityAnswer, CapabilityFamily, CapabilityKind,
    CapabilityReason, CapturePosture, CaptureRequirement, EffectPosture, ExportVisibility,
    FunctionCapabilityAnswer, FunctionCapabilityKind, FunctionCapabilityProof,
    FunctionCapabilitySummary, IndexCapabilityAnswer, IndexCapabilityKind, IndexCapabilityProof,
    IndexCapabilitySummary, Liveness, ParameterAccess, ParameterAccessPosture,
    PlaceCapabilityAnswer, PlaceCapabilityKind, PlaceCapabilityProof, RecursionOutcome,
    RegionRelationship, RequiredRegionRelationships, ReturnedBorrowProvenance,
    SolvedIndexedIdentity, TypeCapabilityAnswer, TypeCapabilityKind, TypeCapabilityProof,
    TypeCapabilitySummary,
};
/// Definition handles and reserved allocation boundaries, defined in `def_id.rs`.
pub use def_id::{
    CLOSURE_LIFT_DEF_ID_BASE, COMPANION_DEF_ID_FLAG, DefId, HIR_SYNTHETIC_DEF_ID_BASE,
    PACKAGE_MIR_SYNTHETIC_DEF_BASE, PROVIDER_DEF_ID_BASE,
};
/// Provider-neutral relational plan and predicate carriers, defined in `filter.rs`.
pub use filter::{
    CapabilityRequirement, ColumnRef, ComparisonOp, FILTRUM_ENCODING_VERSION_V1, FiltrumPlan,
    OrderRow, Predicate, PredicateValue, SortDirection, SourceIdentity, Window, WindowError,
};
/// Execution/lowering vocabulary re-exported from [`vocabulary`].
pub use vocabulary::{
    CapabilityGap, CharClassification, DEPRECATED_IO_CONSOLE_NAMESPACE, DeviceSelection,
    FaultFamilyKind, FloatClassification, ImportedLibraryMemberRef, ImportedLibraryMembers,
    InterfaceLibraryIdentity, InterfaceMemberKind, KernelLowering, KernelModule, Lowerability,
    MirAtomicOp, MirBinaryMathFunction, MirCollectionOp, MirComplexOp, MirKernelAxis,
    MirKernelBuiltin, MirMathFunction, WordBitOp,
};

/// First resolver-allocated authored definition ID, separating user and builtin bands.
///
/// Compiler-injected builtins conventionally occupy `[1, USER_DEF_ID_BASE)`; authored
/// declarations occupy `[USER_DEF_ID_BASE, HIR_SYNTHETIC_DEF_ID_BASE)`. Higher ranges are
/// reserved for synthetic definitions, not additional authored declarations. Use the
/// [`DefId`] classification methods instead of interpreting every ID above this base as user
/// code. The constant lives with the handle so leaf consumers do not depend on the resolver.
pub const USER_DEF_ID_BASE: u32 = 0x0000_1000;
/// Arena-local index terms, runtime extent origins, and helpers, defined in `index.rs`.
pub use index::{
    EXPLICIT_POLICY_MARKER, EXPLICIT_SIZE_MARKER, ExplicitSize, IndexArithmeticError, IndexExpr,
    IndexId, IndexVar, RESOLVED_POLICY_MARKER, RuntimeExtentId, add_index_constant,
    add_index_terms, compose_index_affine_constant, compute_cotangent_reduction_axes,
    divide_index_exact, evaluate_index_dimension, i64s_from_literal_index,
    index_terms_linear_const_delta, index_terms_linear_equal, parse_assoc_size,
    parse_explicit_policy, parse_explicit_size, parse_natural_capacity, parse_spelled_shape,
    scale_index, spell_assoc_size, spell_explicit_policy, spell_explicit_size, spell_natural_shape,
    spell_resolved_policy, subtract_index_terms,
};
/// Timestamp precision helpers re-exported from [`instant_precision`].
pub use instant_precision::{
    InstansPrecision, InstansPrecisionError, InstansPrecisionRank, effective_instans_precision,
    is_instans_assignable, lower_sized_instans,
};
/// Width and numeric-carrier helpers re-exported from [`numeric_width`].
pub use numeric_width::{
    BitsWidth, DECIMAL_INDEX_SCALAR_MSG, DECIMAL_TENSOR_MEDIA_MSG, MAX_STATIC_BIT_WIDTH,
    NumericWidth, RangeEnd, TENSOR_ELEMENT_NUMERIC_MSG, TENSOR_INDEX_VECTOR_MSG, WidthError,
    WidthLowerIssue, complex_sugar_width_marker, effective_width, float_holds_integer,
    float_overflows, has_range_arg, is_ascii_format_hint, is_code_point_hint,
    is_conversio_radix_hint, is_decimal_index_scalar, is_integer_index_scalar,
    is_integer_index_vector, is_numeric_assignable, is_numeric_width_type_sugar,
    is_tensor_element_type, is_tensor_float_element, is_tensor_numeric_element,
    lista_sugar_width_marker, lower_modular_word, lower_ranged_list, lower_ranged_word,
    lower_ranged_word_with_sizes, lower_saturating_word, lower_standalone_width_type,
    lower_trapping_word, matrix_sugar_width_marker, packed_tensor_word_count,
    parse_out_of_range_int_width, resolve_ranged_float, resolve_ranged_int, resolve_ranged_list,
    sparsa_sugar_width_marker, standalone_width_type, tensor_element_conversio_allowed,
    tensor_media_width, tensor_method_requires_numeric_element, tensor_sugar_width_marker,
    vector_sugar_width_marker,
};
/// Bounded observed-group key table and field carrier, defined in `observed_group.rs`.
pub use observed_group::{
    NamedGroupKeySpec, NamedGroupReductionPlan, ObservedGroupError, ObservedGroupField,
    ObservedGroupKeyError, ObservedGroupKeyTable, classify_observed_group_key_type,
};
/// Ordered relational schema metadata from `schema.rs`, carrying symbols and type handles.
pub use schema::{SchemaColumnDef, SchemaDef};
/// Relational input/output compatibility checks, defined in `schema_subset.rs`.
pub use schema_subset::{
    SchemaSubsetError, extra_input_columns, schema_column_count, schema_subset,
};
/// Typed space axis domain specifications, defined in `space.rs`.
pub use space::{
    CompactFieldElementKind, CompactNullableFieldKind, CompactScalarFieldKind, DecodedSpacePoint,
    DensePosition, EXACT_COUNT_BUDGET, FieldAddress, FieldTranslateError,
    ImportedSpaceRefinementKey, MaskedFieldDomainError, MaskedFieldDomainLayout, MemberOrdinal,
    PointStoreCompatibility, SpaceApplicationWitness, SpaceAxisDomain, SpaceAxisSpec,
    SpaceAxisValue, SpaceBinderFiber, SpaceBinderSpec, SpaceCapacityError, SpaceCardinality,
    SpaceCardinalityUnknownReason, SpaceCoordinateCodec, SpaceDecodeError, SpaceDenseLayout,
    SpaceDomainMetrics, SpaceDomainSpec, SpaceFamilyCompatibility, SpaceFamilyParam,
    SpaceFamilySpec, SpaceFamilyValueParam, SpaceMethodSpec, SpacePointValue, SpacePredicateBinOp,
    SpacePredicateEvalError, SpacePredicateExpr, SpacePredicateProjectionStep, SpacePredicateUnOp,
    SpaceSpecializeError, SpaceWitnessArg, compact_field_carrier_type, compact_field_element_kind,
    compact_nullable_field_kind, compact_scalar_field_kind, masked_field_domain_layout,
    masked_field_domain_shape,
};
/// Normalized dependent space bounds re-exported from [`space_dependent`].
pub use space_dependent::{
    DEPENDENT_SUM_PREFIX_BUDGET, DependentAxisDomain, DependentAxisSpec, DependentSpaceMetrics,
    DependentSpaceSpec, DependentSumError, DependentSumPrefixTable, SpaceBoundBinder,
    SpaceBoundExpr, SpaceDependentEvalError, bound_expr_to_size_index, eval_space_bound_expr,
};
/// Semantic type carriers, arena storage, and type-family catalogs, defined in `types.rs`.
pub use types::{
    ATOMIC_ELEMENT_MSG, AbsenceAwarePredicate, AccessMarker, AppliedArg, BuiltinAttentionPolicy,
    BuiltinTensorEdgePolicy, BuiltinTypeHead, CollectionKind, CollectionTypeSpec,
    ComplexComponentIssue, ContractRef, FloatPolicy, FuncSig, GenericBindingSource,
    GenericParamDescriptor, GenericParamSort, GenericPolicyArg, GenericWitness, HeapDirection,
    INTERVALLUM_BOUND_MSG, InferVar, IntPolicy, MarkerFamily, ParamType, PolicyDomain,
    PolicyDomainKind, Primitive, PrimitiveTypeSpec, ResolvedGenericBinding, ResolvedGenericCall,
    SemanticGenericParamDefault, SemanticMutability, SemanticParamMode, SpaceRef, TensorFamilyKind,
    TensorFamilyTypeSpec, Type, TypeId, TypeParamConstraint, TypeTable, TypeTableSnapshot,
    collection_type_specs, find_resolved_generic_call, is_atomic_element_type,
    is_intervallum_bound_type, lookup_collection_type_spec, lookup_primitive_type_spec,
    lookup_tensor_family_type_spec, primitive_type_specs, ranged_float_display,
    ranged_float_range_display, tensor_family_type_specs, validate_complex_component,
};

#[cfg(test)]
#[path = "capability_test.rs"]
mod capability_test;

#[cfg(test)]
#[path = "lattice_property_test.rs"]
mod lattice_property_tests;

#[cfg(test)]
#[path = "schema_subset_test.rs"]
mod schema_subset_tests;

#[cfg(test)]
#[path = "filter_test.rs"]
mod filter_tests;

#[cfg(test)]
#[path = "smoke_test.rs"]
mod smoke_tests;

#[cfg(test)]
#[path = "record_projection_test.rs"]
mod record_projection_tests;

#[cfg(test)]
mod ranged_wrap_test;

#[cfg(test)]
mod shaped_compare_test;

#[cfg(test)]
mod companion_abi_test;

#[cfg(test)]
#[path = "builtin_type_head_test.rs"]
mod builtin_type_head_test;

#[cfg(test)]
#[path = "resolved_generic_call_test.rs"]
mod resolved_generic_call_test;

#[cfg(test)]
mod assoc_size_projection_test;

#[cfg(test)]
mod space_decode_test;

#[cfg(test)]
mod observed_group_test;
