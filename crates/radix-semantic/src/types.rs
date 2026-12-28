//! Semantic-facing type-model exports and shared access/generic-binding vocabulary.
//!
//! `radix-types` owns the arenas, carrier representations, schema metadata, and numeric
//! policy. Re-exporting here preserves those identities; a `TypeId` still requires its
//! originating `TypeTable`. This file adds only generic-prefix length checking, syntax-mode
//! conversion, and stable issue/suggestion strings shared by lowering and semantic passes.
//! Index-expression definitions are exposed by the sibling `index` module; definition/symbol
//! lookup and imported-table remapping belong to `scope`, not these type exports.
//!
//! The prefix predicate assumes declarations already place defaults in a trailing suffix;
//! it does not validate declarations or bind arguments. Marker conversion records access
//! posture, not carrier legality. Neither helper diagnoses or performs I/O: lowering,
//! typechecking, borrow, and definite-assignment passes own enforcement and recovery. Issue
//! constants identify diagnostic arguments, not translated prose or standalone diagnostics;
//! obtaining one here does not run its associated check. The same issue can be attached by
//! different phases, so its spelling does not encode a diagnostic code, severity, or span.
//! Access markers likewise describe declared discipline; they are not a runtime pointer
//! representation or evidence that borrow/ownership checks have completed.

/// Canonical arena/type identities, carrier catalogs, generic descriptors, and admissibility
/// predicates from `radix-types`; their defining crate owns construction and lookup contracts.
pub use radix_types::{
    ATOMIC_ELEMENT_MSG, AccessMarker, BuiltinTensorEdgePolicy, CollectionKind, CollectionTypeSpec,
    FuncSig, GenericBindingSource, GenericParamDescriptor, GenericParamSort, GenericWitness,
    INTERVALLUM_BOUND_MSG, InferVar, MarkerFamily, ParamType, Primitive, PrimitiveTypeSpec,
    ResolvedGenericBinding, ResolvedGenericCall, SemanticGenericParamDefault, SemanticMutability,
    SemanticParamMode, SpaceRef, TensorFamilyKind, TensorFamilyTypeSpec, Type, TypeId,
    TypeParamConstraint, TypeTable, TypeTableSnapshot, collection_type_specs,
    is_atomic_element_type, is_intervallum_bound_type, lookup_collection_type_spec,
    lookup_primitive_type_spec, lookup_tensor_family_type_spec, primitive_type_specs,
    tensor_family_type_specs,
};
/// Canonical schema and column metadata carried by semantic schema declarations.
pub use radix_types::{SchemaColumnDef, SchemaDef};

/// Whether an explicit generic prefix is admissible under the shared
/// explicit-prefix/default-suffix binder law.
///
/// Callers must already have checked that defaults form a trailing suffix. With that
/// precondition, accepts `len` between the leading required count and the total descriptor
/// count, inclusive. Empty descriptors accept only zero. No argument-sort/default-expression
/// checking is done, and a malformed non-suffix default list is not detected here. An omitted
/// suffix is only permitted by this length test; the binder must still obtain and validate
/// each default. A fully explicit list is accepted even when every parameter has a default.
/// For example, descriptors `[required, defaulted, defaulted]` accept lengths 1, 2, and 3,
/// but not 0 or 4. The predicate examines only whether each leading default is absent; it
/// neither evaluates defaults nor considers parameter sorts or argument contents. It does
/// not mutate descriptors or allocate entries in a type/index arena.
#[must_use]
pub fn generic_explicit_prefix_len_in_range(
    params: &[radix_types::GenericParamDescriptor],
    len: usize,
) -> bool {
    let required = params
        .iter()
        .take_while(|param| param.default.is_none())
        .count();
    len >= required && len <= params.len()
}

/// Stable lowering issue for a marker on a scalar carrier.
pub const ISSUE_SCALAR_ACCESS_MARKER: &str = "scalar_access_marker";

/// Mutating catalog intrinsic invoked through a `ref` root or view.
pub const ISSUE_MUTATING_RECEIVER_THROUGH_REF: &str = "mutating_receiver_through_ref";

/// Projection assignment through a `ref` root or view.
pub const ISSUE_ASSIGN_THROUGH_REF: &str = "assign_through_ref";
/// Write through a read-only (`de`) parameter; callee-local repointing is distinct.
pub const ISSUE_ASSIGN_TO_DE_PARAMETER: &str = "assign_to_de_parameter";

/// Passing a `ref` value into a `mut` or `own` position.
pub const ISSUE_REF_TO_MUT_OR_OWN_POSITION: &str = "ref_to_mut_or_own_position";

/// Call argument lacks the marker its `mut`/`own`/`copy` parameter declares.
/// The diagnostic producer supplies call-site context; this token does not identify which
/// parameter was missing its marker.
pub const ISSUE_CALL_MARKER_MISSING: &str = "call_marker_missing";

/// Call argument marker disagrees with the parameter's declared marker.
pub const ISSUE_CALL_MARKER_MISMATCH: &str = "call_marker_mismatch";

/// Call argument carries `mut`/`own`/`copy` against a read-only parameter.
pub const ISSUE_CALL_MARKER_ON_READ_ONLY: &str = "call_marker_on_read_only";

/// A call's explicit size argument was written without the `size` marker.
pub const ISSUE_SIZE_MARKER_REQUIRED: &str = "size_marker_required";

/// A call's explicit `size` argument has no `size` parameter to bind.
pub const ISSUE_SIZE_MARKER_UNEXPECTED: &str = "size_marker_unexpected";

/// A call's explicit policy argument was written without the `via` marker.
pub const ISSUE_VIA_MARKER_REQUIRED: &str = "via_marker_required";

/// A call's explicit `via` argument has no `via` parameter to bind.
pub const ISSUE_VIA_MARKER_UNEXPECTED: &str = "via_marker_unexpected";

/// Own-bind from a live unmarked source; the diagnostic suggests explicit `copy` acquisition.
pub const ISSUE_UNMARKED_INTO_OWN: &str = "unmarked_into_own";

/// Own-bind from a `ref` source; the diagnostic suggests explicit `copy` acquisition.
pub const ISSUE_REF_INTO_OWN: &str = "ref_into_own";

/// Own-bind from a `mut` source; the diagnostic suggests explicit `copy` acquisition.
pub const ISSUE_MUT_INTO_OWN: &str = "mut_into_own";

/// Lint issue for a local declared with a `mut` access marker, which the grammar permits.
/// This is distinct from an illegal write through a read-only root; it identifies a warning
/// about the local declaration rather than a failed projection assignment.
pub const ISSUE_MUT_LOCAL: &str = "mut_local";

/// Own-bind from a field projection; the diagnostic suggests explicit `copy` acquisition.
pub const ISSUE_FIELD_INTO_OWN: &str = "field_into_own";

/// Own-bind from an index projection; the diagnostic suggests explicit `copy` acquisition.
pub const ISSUE_INDEX_INTO_OWN: &str = "index_into_own";

/// Own-bind from a dereference; the diagnostic suggests explicit `copy` acquisition.
pub const ISSUE_DEREF_INTO_OWN: &str = "deref_into_own";

/// Own-bind from optional/non-null chaining; the diagnostic suggests explicit `copy` acquisition.
pub const ISSUE_PROJECTION_INTO_OWN: &str = "projection_into_own";

/// Own-bind from another shared/aliased right-hand side; suggests explicit `copy` acquisition.
pub const ISSUE_SHARED_INTO_OWN: &str = "shared_into_own";

/// Canonical `suggestion` argument used by own-bind diagnostics recommending duplication.
/// This is a diagnostic token, not an inserted acquisition or proof that copying is legal;
/// nonduplicable-member checking may still refuse the suggested operation.
pub const SUGGESTION_COPY: &str = "copy";

/// Issue for a `copy` acquisition whose value transitively holds a member that cannot
/// be duplicated (a conversation handle or another closable resource).
/// The duplicability checker supplies `head` and, for nested members, `path` arguments.
pub const ISSUE_COPY_NONDUPLICABLE_MEMBER: &str = "copy_nonduplicable_member";

/// Map a type-position syntax marker to its access fact without allocating a type.
///
/// `De` maps to `Ref`, `In` to `Mut`, and `Own`/`Copy` retain their acquisition posture.
/// This total mapping does not determine whether that marker is legal on a carrier or at
/// a binding site; the caller still has to enforce those constraints. No wrapper is interned,
/// and this type-position mapping is separate from value-argument mode validation.
/// No resolver, interner, or type table is needed: every `TypeMode` has exactly one access
/// fact, with no `None` or error sentinel for an omitted marker. Omission must be represented
/// by the caller before invoking this conversion.
#[must_use]
pub fn access_marker_from_type_mode(mode: radix_syntax::TypeMode) -> AccessMarker {
    match mode {
        radix_syntax::TypeMode::Ref => AccessMarker::Ref,
        radix_syntax::TypeMode::Mut => AccessMarker::Mut,
        radix_syntax::TypeMode::Own => AccessMarker::Own,
        radix_syntax::TypeMode::Copy => AccessMarker::Copy,
    }
}
