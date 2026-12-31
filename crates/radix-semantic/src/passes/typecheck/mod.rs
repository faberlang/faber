//! HIR typechecking: declaration contracts, body traversal, and checker-local inference state.
//!
//! Semantic analysis in `crate::analyze_with_cli` calls this phase after collection, resolution,
//! and AST-to-HIR lowering. Input HIR already contains resolved definitions and declared types;
//! expression types may still be absent. The resolver, type arena, interner, and optional
//! presentation and lane metadata must belong to the same analysis. `TypeId` and `Symbol` values
//! are arena-local, and `DefId`/`HirId` values identify definitions/nodes in that analysis, not
//! persistent source locations. Existing IDs must leave room for fresh `u32` identities during
//! normalization; `check_program` seeds the allocators from the complete HIR before traversal.
//!
//! This file owns pass setup, imported declaration registration, shared checker state, and the
//! module-level traversal order. `collect` gathers local contracts before `item`, `stmt`, and
//! `expr` check bodies. Expressions synthesize types or receive expected types from their context;
//! `infer` owns substitutions and compatibility, `index_infer` owns shape constraints, and
//! `finalize` resolves the collected facts back into HIR. Operator, call, and access rules live in
//! their corresponding child modules rather than in this coordinator.
//!
//! Checking mutates HIR and the shared type arena, including rewriting eligible source forms to
//! ordinary operators, stores, or other normalized expressions. `InferVar` substitutions belong
//! only to one checker; inspecting a raw inference entry without resolving it is not a final type
//! decision. Finalization diagnoses unresolved holes at its checked type slots, but does not fill
//! every absent optional annotation. The presentation sidecar receives canonicalized authored type
//! witnesses and rewrite identities; shape obligations and tensor edge policies replace the
//! caller-owned output tables even when diagnostics were produced. These outputs must stay with
//! the mutated HIR and arenas: none independently proves successful analysis.
//!
//! Failures normally append structured diagnostics and recover with the table-local `Type::Error`
//! sentinel so traversal can continue. The entry point returns `Err` for any nonempty diagnostic
//! list, including warning-only lists; the semantic coordinator decides admission by severity.
//! Mutations are not rolled back on that path, and recovered HIR is not a certificate for codegen.
//! This phase performs no file I/O or process execution. Build-time embeds are only typed here;
//! `passes::insere_fold` consumes supplied contents after a diagnostic-free typecheck result.
//! Later semantic analyses establish flow, ownership, and legality facts before the driver
//! assembles analyzed HIR for source emission or HIR-to-MIR lowering.

use crate::{
    FuncSig, GenericBindingSource, GenericParamSort, GenericWitness, IndexExpr, IndexId,
    IndexInferState, MarkerFamily, NumericWidth, ParamType, Primitive, ResolvedGenericBinding,
    ResolvedGenericCall, Resolver, RuntimeSizeBinding, SemanticError, SemanticErrorKind,
    SemanticGenericParamDefault, SemanticParamMode, ShapeObligationTable, ShapeRelation,
    ShapeRelationBoundary, Type, TypeId, TypeParamConstraint, TypeTable, WarningKind,
    types::InferVar,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::{
    DefId, HirArrayElement, HirAvailability, HirBinOp, HirBlock, HirCatch, HirConversionTarget,
    HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind, HirLiteral,
    HirLocal, HirMatchArm, HirModule, HirObjectField, HirObjectKey, HirParam, HirParamMode,
    HirPattern, HirPatternFamily, HirPresentation, HirStatement, HirStatementKind, HirStruct,
    HirTypeForm, HirTypeFormArg, HirTypeParam,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_target::{IntWidthAdmission, Target};
use radix_types::RuntimeExtentId;
use std::cell::RefCell;

/// Path, member, index, assignment-target, and nullability access checks.
pub mod access;
/// Aggregate literals, closure contracts, and nominal construction checks.
pub mod aggregate;
#[cfg(test)]
#[path = "applied_nullable_fields_test.rs"]
mod applied_nullable_fields_test;
#[cfg(test)]
#[path = "at_read_test.rs"]
mod at_read_test;
#[cfg(test)]
#[path = "axis_reduction_generic_test.rs"]
mod axis_reduction_generic_test;
#[cfg(test)]
#[path = "axis_reduction_multi_test.rs"]
mod axis_reduction_multi_test;
/// Function, constructor, and method invocation checking.
pub mod call;
#[cfg(test)]
#[path = "call_default_test.rs"]
mod call_default_test;
#[cfg(test)]
#[path = "call_test.rs"]
mod call_test;
#[cfg(test)]
#[path = "cfa_join_test.rs"]
mod cfa_join_test;
#[cfg(test)]
#[path = "checked_access_fault_channel_test.rs"]
mod checked_access_fault_channel_test;
#[cfg(test)]
#[path = "checked_store_failable_test.rs"]
mod checked_store_failable_test;
#[cfg(test)]
#[path = "closing_resource_target_refusal_test.rs"]
mod closing_resource_target_refusal_test;
/// Declaration contracts gathered before body traversal and cross-reference checks.
pub mod collect;
#[cfg(test)]
#[path = "const_share_into_var_test.rs"]
mod const_share_into_var_test;
/// Declared contract validation, bounded member lookup, and generic witness conformance.
mod contract_bound;
#[cfg(test)]
#[path = "contract_bound_test.rs"]
mod contract_bound_test;
/// Control-expression result types, error handlers, and branch refinements.
pub mod control;
/// Explicit conversion, cast, and reference-shape admission.
pub mod convert;
#[cfg(test)]
#[path = "copy_marked_operand_test.rs"]
mod copy_marked_operand_test;
mod deprecated_io;
/// Expected-type normalization of dense `empty` values to their typed zero construction.
mod empty_dense;
#[cfg(test)]
#[path = "enum_access_honesty_test.rs"]
mod enum_access_honesty_test;
/// Expression dispatch and propagation of expected types into child expressions.
pub mod expr;
/// Whole-expression kind dispatch for the expression entry point.
mod expr_dispatch;
#[cfg(test)]
#[path = "expr_exit_test.rs"]
mod expr_exit_test;
#[cfg(test)]
#[path = "failable_float_round_test.rs"]
mod failable_float_round_test;
#[cfg(test)]
#[path = "failable_intrinsic_typed_error_test.rs"]
mod failable_intrinsic_typed_error_test;
#[cfg(test)]
#[path = "failable_scalar_arith_test.rs"]
mod failable_scalar_arith_test;
#[cfg(test)]
#[path = "field_modifier_write_test.rs"]
mod field_modifier_write_test;
#[cfg(test)]
#[path = "fieldless_type_access_test.rs"]
mod fieldless_type_access_test;
/// Integer interval algebra, branch snapshots, and mutation-versioned length facts.
mod flow_range;
/// Interval evidence that discharges list/text intrinsic error-sink requirements.
mod flow_range_access;
#[cfg(test)]
#[path = "flow_range_access_test.rs"]
mod flow_range_access_test;
#[cfg(test)]
#[path = "flow_range_ceiling_test.rs"]
mod flow_range_ceiling_test;
#[cfg(test)]
#[path = "flow_range_count_methods_test.rs"]
mod flow_range_count_methods_test;
/// Whole-access interval proofs retained for bracket projection lowering.
mod flow_range_index;
#[cfg(test)]
#[path = "flow_range_index_test.rs"]
mod flow_range_index_test;
#[cfg(test)]
#[path = "flow_range_len_offset_test.rs"]
mod flow_range_len_offset_test;
#[cfg(test)]
#[path = "flow_range_mut_when_test.rs"]
mod flow_range_mut_when_test;
#[cfg(test)]
mod flow_range_probe;
/// Interval facts derived from typed expressions, guards, and loop binders.
mod flow_range_produce;
#[cfg(test)]
#[path = "flow_range_produce_test.rs"]
mod flow_range_produce_test;
#[cfg(test)]
#[path = "flow_range_test.rs"]
mod flow_range_test;
/// Performance warnings when kernels or thread lanes discard static range/axis facts.
mod flow_range_warn;
#[cfg(test)]
#[path = "flow_range_warn_test.rs"]
mod flow_range_warn_test;
#[cfg(test)]
#[path = "generic_policy_test.rs"]
mod generic_policy_test;
#[cfg(test)]
#[path = "group_prefix_test.rs"]
mod group_prefix_test;
/// Normalization and validation of call-site markers on compiler-owned intrinsic calls.
mod intrinsic_arg_markers;
#[cfg(test)]
#[path = "list_element_witness_test.rs"]
mod list_element_witness_test;
#[cfg(test)]
#[path = "loop_shape_test.rs"]
mod loop_shape_test;
#[cfg(test)]
#[path = "mutating_intrinsic_test.rs"]
mod mutating_intrinsic_test;
#[cfg(test)]
#[path = "non_null_mutating_receiver_test.rs"]
mod non_null_mutating_receiver_test;
#[cfg(test)]
#[path = "optional_element_get_test.rs"]
mod optional_element_get_test;
#[cfg(test)]
#[path = "register_shape_finalize_test.rs"]
mod register_shape_finalize_test;
#[cfg(test)]
#[path = "shape_obligations_test.rs"]
mod shape_obligations_test;
#[cfg(test)]
#[path = "sincos_scope_test.rs"]
mod sincos_scope_test;
#[cfg(test)]
#[path = "slot_lift_test.rs"]
mod slot_lift_test;
#[cfg(test)]
#[path = "space_coordinate_range_test.rs"]
mod space_coordinate_range_test;
#[cfg(test)]
#[path = "target_import_condition_test.rs"]
mod target_import_condition_test;
#[cfg(test)]
#[path = "target_import_ordering_test.rs"]
mod target_import_ordering_test;
#[cfg(test)]
#[path = "target_import_store_test.rs"]
mod target_import_store_test;
#[cfg(test)]
#[path = "target_import_structural_test.rs"]
mod target_import_structural_test;
#[cfg(test)]
#[path = "target_import_test.rs"]
mod target_import_test;
/// Deferred tensor edge-policy requirements and forwarding through generic calls.
mod tensor_edge_policy_generic;
#[cfg(test)]
#[path = "text_get_test.rs"]
mod text_get_test;
#[cfg(test)]
#[path = "unimplemented_function_test.rs"]
mod unimplemented_function_test;
#[cfg(test)]
#[path = "via_param_test.rs"]
mod via_param_test;
#[cfg(test)]
#[path = "word_route_test.rs"]
mod word_route_test;

/// Raw-bit literal, operator, and conversion rules, distinct from numeric arithmetic.
mod bits;
/// Character/text conversion checks and the code-point conversion hint.
pub mod char_conversion;
/// Closing-contract recognition, conversation methods, and possible retention-cycle warnings.
mod closing;
pub(crate) mod complex;
#[cfg(test)]
#[path = "construction_source_test.rs"]
mod construction_source_test;
/// Deep eligibility checks when acquiring a value through a `copy` marker.
mod duplicability;
#[cfg(test)]
#[path = "duplicability_test.rs"]
mod duplicability_test;
/// Expected-type admission for embeds; consuming supplied file contents belongs to `insere_fold`.
mod embed;
mod equality_comparability;
#[cfg(test)]
mod equality_comparability_test;
/// Resolution of inferred HIR types and authored type witnesses after checking.
pub mod finalize;
/// Element types and access posture for collection iteration.
pub mod for_element;
/// Concrete field walk (`itera ex` over a record or genus) unrolling.
pub mod for_fields;
/// Operand and format-specifier validation for the format operator.
pub mod format;
/// Call-site generic instantiation and witness binding.
pub mod generic;
/// Recursive eligibility checks for map keys and set elements.
pub mod hashable;
#[cfg(test)]
#[path = "index_containment_test.rs"]
mod index_containment_test;
/// Integration of shape constraints with checker-local index inference.
pub mod index_infer;
/// Bounded-to-unbounded integer widening at expression and store boundaries.
mod inf;
/// Type compatibility, inference substitutions, and occurs checks.
pub mod infer;
/// Integer constant evaluation and range-based arithmetic typing.
pub mod integer_range;
/// Range construction, step contracts, and membership operand checks.
pub mod interval;
/// Receiver-intrinsic checking against the shared intrinsic registry.
pub mod intrinsics;
/// Tensor attention signature checks for the registered uncached and cached rows.
pub mod intrinsics_attention;
mod intrinsics_routed;
pub mod intrinsics_scaled;
pub mod intrinsics_tensor_topk;
pub mod intrinsics_word_bit;
/// Declaration bodies and their return, error, device, and generic contexts.
pub mod item;
/// Validation of the compiler-owned JSON struct contract.
pub mod json_class;
/// Binder, source-family, and static-length checks for lockstep iteration.
pub mod lockstep;
/// Storage separation and own-coordinate access proof for tensor lockstep sources.
mod lockstep_independence;
/// Evidence-only shape comparison for tensor lockstep heads, without solving new equalities.
mod lockstep_shape;
#[cfg(test)]
mod lockstep_shape_test;
/// Lexical binding lookup, diagnostic construction, and semantic type predicates.
pub mod lookup;
/// Local refusals of shape/order-changing methods on actively iterated collection bindings.
mod loop_shape;
/// Concrete field map (`mapa ex` over a record or genus) unrolling.
mod map_fields;
/// Owner- and package-sensitive member visibility for reads, writes, and calls.
mod member_privacy;
/// Scalar numeric method normalization and canonical method names for presentation consumers.
mod numeric_twin;
mod pages;
mod projection_inference;
mod rational;
#[cfg(test)]
#[path = "scalar_extrema_join_test.rs"]
mod scalar_extrema_join_test;
/// Source-family admission and key/result typing for sort expressions.
mod sort_expr;
#[cfg(test)]
#[path = "sort_expr_test.rs"]
mod sort_expr_test;
/// Typed finite axis domains and specialization for computational spaces.
pub mod space;
mod words;
/// Pre-intern rewrite-local names while semantic analysis still owns the mutable interner.
pub(crate) use numeric_twin::intern_place_temporaries;
/// Pre-intern the closed conversion policy words so template probing can query them immutably.
pub(crate) fn intern_conversion_policies(interner: &mut Interner) {
    for policy in radix_syntax::ConversionPolicy::ALL {
        interner.intern(policy.keyword_key());
    }
}
/// Canonical numeric-twin names for presentation consumers; see each function's contract.
/// These table lookups do not validate receivers, recover source spellings, or select a locale.
pub use numeric_twin::{
    binary_twin_name, in_place_binary_twin_name, in_place_unary_twin_name, unary_twin_name,
};
/// Unary/binary operator typing and assignment compatibility.
pub mod ops;
/// Ordering-contract recognition, built-in conformance, and comparison-glyph normalization.
mod ordering;
/// Sinking-contract recognition; operand checking belongs to `call`.
mod sinking;
/// Pure scoped state machines and context frames for HIR typechecking.
mod state;
#[cfg(test)]
#[path = "state_proof_test.rs"]
mod state_proof_test;
/// Typed landing positions and their implicit numeric conversion/trap policies.
mod store;

#[cfg(test)]
pub(crate) use state::BodyPosture;
use state::CheckerAssertStack;
pub(crate) use state::{
    AccessCheckState, BodyFrame, CallableDecls, CallableSuspension, CheckerConfig, ConstValueDecls,
    ContractDecls, EnumVariantDecls, ErrorSink, ExprHandoffState, FailableCallTracker,
    FlowRefinementTables, FunctionScopeFrame, GenericBoundsContext, GenericParamContext,
    ImportDecls, InferState, IntervallumMode, LoopLockstepFacts, NominalDecls, PresentationOutputs,
    ReturnChannel, ScopeStack, ShapeBoundaryKind, ShapeParamSources, ShapeSiteState,
    SizeParamContext, StoreCheckState, SyntheticIds, TensorEdgePolicyState,
};
use state::{FlowEdgeFrame, FlowEdgeState};

#[cfg(test)]
#[path = "caught_union_test.rs"]
mod caught_union_test;
/// Conversation types inferred from visible route declarations.
pub mod channel_route;
#[cfg(test)]
#[path = "closing_test.rs"]
mod closing_test;
#[cfg(test)]
#[path = "empty_dense_test.rs"]
mod empty_dense_test;
/// Built-in conversions for ordered enum declarations.
pub mod enum_conversion;
/// Validation of tensor broadcast-back axis calls before ordinary call checking.
pub mod expanded_axis;
#[cfg(test)]
#[path = "family_pattern_test.rs"]
mod family_pattern_test;
mod field_walk_specialize;
#[cfg(test)]
#[path = "field_walk_specialize_test.rs"]
mod field_walk_specialize_test;
#[cfg(test)]
#[path = "kernel_arithmetic_widen_test.rs"]
mod kernel_arithmetic_widen_test;
#[cfg(test)]
#[path = "kernel_index_warning_test.rs"]
mod kernel_index_warning_test;
#[cfg(test)]
#[path = "kernel_int_literal_test.rs"]
mod kernel_int_literal_test;
#[cfg(test)]
#[path = "keyed_literal_test.rs"]
mod keyed_literal_test;
#[cfg(test)]
#[path = "match_closed_set_test.rs"]
mod match_closed_set_test;
#[cfg(test)]
#[path = "ordering_test.rs"]
mod ordering_test;
/// Pattern payload typing and introduction of pattern-local bindings.
pub mod pattern;
/// Binder and source checks for Cartesian range-product iteration.
pub mod range;
/// Reduction admission, term purity, and axis-reduction normalization.
pub mod reduction;
/// Shape evidence and element bindings for lockstep reductions.
mod reduction_lockstep;
#[cfg(test)]
#[path = "reduction_proof_test.rs"]
mod reduction_proof_test;
#[cfg(test)]
#[path = "reduction_test.rs"]
mod reduction_test;
/// Regression coverage for declared contract conformance and nominal relations.
#[cfg(test)]
pub mod relations_test;
/// Single-scalar text evidence used by ordering and interval bounds.
pub mod scalar_text;
/// Result typing and finite-domain constraints for ordered prefix scans.
pub mod scan;
#[cfg(test)]
#[path = "scan_test.rs"]
mod scan_test;
#[cfg(test)]
#[path = "sinking_test.rs"]
mod sinking_test;
#[cfg(test)]
#[path = "space_axis_type_test.rs"]
mod space_axis_type_test;
#[cfg(test)]
#[path = "space_decode_test.rs"]
mod space_decode_test;
#[cfg(test)]
#[path = "space_domain_metrics_test.rs"]
mod space_domain_metrics_test;
#[cfg(test)]
#[path = "space_method_test.rs"]
mod space_method_test;
#[cfg(test)]
#[path = "space_point_test.rs"]
mod space_point_test;
#[cfg(test)]
#[path = "space_predicate_test.rs"]
mod space_predicate_test;
/// Block scopes, local stores, returns, and other statement checks.
pub mod stmt;
/// Tensor shape relations and index constraints used by operator/intrinsic checks.
pub mod tensor_index;
/// Context-directed tensor construction and reshape admission.
pub mod tensor_type_directed;
#[cfg(test)]
#[path = "trap_test.rs"]
mod trap_test;
#[cfg(test)]
#[path = "type_pattern_test.rs"]
mod type_pattern_test;
#[cfg(test)]
#[path = "union_member_refinement_test.rs"]
mod union_member_refinement_test;
#[cfg(test)]
#[path = "union_overlap_access_test.rs"]
mod union_overlap_access_test;

/// Type information for a value currently visible in lexical scope.
///
/// Keyed by the binding's `DefId`, not by spelling. Inner scopes can temporarily replace the
/// same definition's facts for flow refinement; popping them restores the nearest outer row.
#[derive(Clone, Copy)]
pub(crate) struct BindingInfo {
    /// Current table-local type, possibly narrowed from the declaration by flow checking.
    ty: TypeId,
    /// Evidence that a text binding holds one Unicode scalar; false means no such proof.
    /// Literals, unit slices, predicates, and interval-bound parameters can establish it.
    scalar_text: bool,
    /// Whether writes through this binding are permitted (`varia` local or `in` parameter).
    mutable: bool,
}

/// Struct member information collected before expression checking begins.
pub(crate) struct StructInfo {
    /// Field contracts keyed by lowered field symbol.
    fields: FxHashMap<Symbol, StructFieldInfo>,

    /// Method signatures keyed by method name; receiver handling is performed
    /// by lookup/call checking rather than encoded in the signature table.
    methods: FxHashMap<Symbol, FuncSig>,

    /// Visibility overrides for non-public methods; an absent entry means public access.
    method_visibility: FxHashMap<Symbol, radix_syntax::MemberVisibility>,
}

/// Interface method contract plus availability metadata.
#[derive(Clone)]
pub(crate) struct InterfaceMethodInfo {
    /// Parameter, result, alternate-exit, and generic contract for the method.
    sig: FuncSig,
    /// Declared `axis` markers in parameter order; the echo rule reads this
    /// for a contract method call (its signature's `SemanticParamMode` cannot
    /// carry the marker).
    axis: Vec<bool>,
    /// Authored availability annotations; empty for imported interface methods here.
    availability: Vec<HirAvailability>,
    /// Declaration location for contract diagnostics; default span for imported methods.
    span: radix_lexer::Span,
}

/// Field contract used for struct literals and field access checks.
#[derive(Clone, Copy)]
struct StructFieldInfo {
    /// Declared field type in the shared type table.
    ty: TypeId,

    /// Whether ordinary field access produces an optional value.
    optional: bool,

    /// Whether a struct literal must provide this field explicitly.
    required: bool,

    /// Declaration span used when reporting missing required fields.
    span: radix_lexer::Span,

    /// Authored field modifier; `None` for unmarked and built-in fields.
    /// Gates writes outside construction literals.
    modifier: Option<radix_syntax::FieldModifier>,

    /// Member visibility used to gate access outside construction literals.
    visibility: radix_syntax::MemberVisibility,
}

/// Mutable state for one HIR typecheck run.
///
/// The checker is both a visitor and an inference engine. Collection tables hold
/// declarations discovered before expression checking, while scoped context frames
/// and state machines in [`state`] own lexical bindings, body posture, exit channels,
/// function-local generic metadata, shape boundaries, interval admission, and store/access
/// handoffs. Inference state is deliberately separate from the shared type table:
/// `Type::Infer` values are stored in the table, but their substitutions are only
/// meaningful through this checker instance.
///
/// Construct a fresh checker for each module. Register imported and local contracts before
/// checking bodies; `new` alone does not populate them. Scope/frame helpers restore nested
/// contexts, while declaration and inference tables last for the run. Finalization consumes
/// the gathered constraints before these private tables disappear.
pub(crate) struct TypeChecker<'a> {
    /// Resolver from collection/resolution, including imported contracts and built-in identities.
    /// Must describe the same HIR, type arena, and symbol namespace as this checker.
    pub resolver: &'a Resolver,

    /// Symbol table for name-sensitive lookup, locale handling, and diagnostic arguments.
    /// `None` is supported by tests but disables spelling-dependent probes such as numeric twins;
    /// production analysis supplies the module's interner. Symbols are not stable across runs.
    pub interner: Option<&'a Interner>,

    /// Shared semantic type arena. All `TypeId`s read or written here are local
    /// to this table and must not be compared against IDs from another run.
    pub types: &'a mut TypeTable,

    /// Structured diagnostics accumulated in traversal order, including warnings.
    /// A nonempty list makes the wrapper return `Err`; admission still depends on severity.
    pub errors: Vec<SemanticError>,

    /// Immutable per-run target, availability, locale, and source-text configuration.
    pub(crate) config: CheckerConfig<'a>,

    /// Active per-body posture, normal return channel, and alternate-exit sink.
    pub(crate) body: BodyFrame,

    /// Declaration-level function scope swapped atomically on function entry/exit.
    pub(crate) fn_scope: FunctionScopeFrame,

    /// Lexical binding stack paired with its synchronized O(1) nearest-binding shadow index.
    pub(crate) scopes: ScopeStack,

    /// Failable-call and proven-in-bounds counters for nested `⊥` call-default tracking.
    pub(crate) failable_calls: FailableCallTracker,
    active_throw_expr: Option<HirId>,

    /// Active interval step and unbounded `±∞` endpoint admission posture.
    pub(crate) intervallum_mode: IntervallumMode,

    /// Active call, argument, return-expression, field-path, and list-element shape boundary.
    pub(crate) shape_site: ShapeSiteState,

    /// Store-boundary state consumed at landing expressions and tracked for `wrapping` rings.
    pub(crate) store_state: StoreCheckState,

    /// Member-access, lvalue-write, kernel-slice receiver, and index-proof suppression context.
    pub(crate) access_state: AccessCheckState,

    /// Single-step expression handoff slots consumed by the next expression or closure check.
    pub(crate) expr_handoff: ExprHandoffState,

    /// While a reduction binder-conversion prelude is being checked, its bare
    /// failable conversions route their failure to the run's trap (the same
    /// channel an unhandled failure in the entry frame takes) instead of
    /// requiring a handler. Set only around the prelude statement loop in
    /// [`check_reduction_prelude`](crate::passes::typecheck::reduction), restored on exit; any nested
    /// body boundary swaps the whole frame and never inherits it.
    pub(crate) trapping_reduction_prelude: bool,

    /// Monotonic allocators for synthetic HIR node and local definition identities.
    pub(crate) ids: SyntheticIds,

    /// Source spelling for HIR-local bindings (parameters/locals) that need not appear in the
    /// resolver symbol table. Name recovery lets a local path shadow an imported namespace.
    pub binding_names: FxHashMap<DefId, Symbol>,

    /// Locals that may hold a conversation originating at an external route.
    pub(crate) external_sermo_locals: FxHashSet<DefId>,

    /// Immutable (`const`/`fixum`) local bindings. `const` is deep: nothing reachable through
    /// such a name may be modified, so a mutating receiver rooted in one is rejected.
    pub const_locals: FxHashSet<DefId>,

    /// Locals declared `let size`/`const size`. Lowering already registers every
    /// such binding as a dimension witness regardless of its source type, so
    /// typechecking records the same fact here: a size witness keeps its
    /// identity at shape boundaries even when its scalar carrier (bare
    /// `unsigned`) is not an admitted `i64` index scalar for ordinary values.
    pub(crate) size_witness_locals: FxHashSet<DefId>,

    /// Read-only parameters (unmarked or `de`) seen while checking bodies.
    /// Their aliases remain read-only, but a bind from the parameter is not SEM065.
    /// `DefId`s are unique, so the set needs no per-body scope.
    pub read_only_param_roots: FxHashSet<DefId>,

    /// The callee's declared (pre-instantiation) parameter types for the call
    /// whose arguments are being checked. A generic `copy` parameter decides
    /// duplicability at the call's concrete argument, not at its declaration.
    pub current_call_declared_params: Vec<TypeId>,

    /// `@ radix lane "air"` functions; the AIR subset admits no store node.
    pub(crate) air_lane_defs: FxHashSet<DefId>,
    /// Runtime shape relations discovered by typechecking.
    pub(crate) shape_obligations: ShapeObligationTable,
    /// Authored glyph node ids from lowering. On a decimal literal the only
    /// glyph is a math atom (`π`), whose digits round into a `d64`.
    glyph_ids: FxHashSet<HirId>,
    /// `Coalesce` node ids authored as `coalesce each`: the element-wise fill.
    pub(super) coalesce_each_ids: FxHashSet<HirId>,
    /// `Conversion` node ids lowered from conversion-directed construction fields
    /// (`field ↤ expr [via ...] [⊥ ...]`), whose target type is filled from the
    /// destination field slot.
    pub(super) field_conversion_assigns: FxHashSet<HirId>,
    /// Construction values authored as facts with `=`.
    pub(super) field_equals: FxHashSet<HirId>,
    pub(super) parenthesized_calls: FxHashSet<HirId>,
    /// Result type of each `t.sum(axis n)` expansion, read as the expected
    /// bucket shape when the synthesized reduction node is checked.
    axis_reduction_results: FxHashMap<HirId, TypeId>,
    /// The key count of each axis expansion is known independently of its runtime extents.
    axis_reduction_ranks: FxHashMap<HirId, usize>,

    /// Index shape inference state (parallel to type inference above).
    pub index_infer: IndexInferState,

    /// Policy inference hole constraint table (parallel to type and index inference).
    pub policy_infer: radix_types::policy_inference::PolicyInference,

    /// Call-site `via _` policy holes still unsolved after immediate argument and
    /// expected-type checking, drained once enclosing constraints have unified.
    pending_policy_calls: Vec<generic::PendingPolicyCall>,

    /// Outermost loop expression IDs for comma-separated `itera` heads with an
    /// `apud` clause, mapped to clause count and shadowed-outer bindings (from lowering).
    comma_head_coords: FxHashMap<HirId, crate::lower::CommaHeadCoordMeta>,
    /// Authored member/method identifier spans keyed by HIR expression ID (from lowering).
    member_name_spans: FxHashMap<HirId, Span>,
    /// Active comma-head `apud` splitting contexts while checking nested clauses.
    comma_head_coord_stack: Vec<expr::CommaHeadCoordState>,
    /// Active lane domains and the owner of each shared logical destination.
    lane_destination_stack: Vec<(u32, HirId)>,
    /// Active enclosing control destinations and forbidden boundaries.
    control_stack: Vec<expr::ControlFrame>,
    /// Per-body accumulator for `W0075` static fact degradation warnings.
    fact_warnings: flow_range_warn::FactWarningState,

    /// Lowering-produced error expressions already reported during checking.
    pub errored_exprs: FxHashSet<HirId>,

    /// Table-local sentinel used to keep traversing after hard failures.
    pub error_type: TypeId,

    /// `InferState` sub-table; see [`state::InferState`].
    pub(crate) infer: InferState,
    /// `CallableDecls` sub-table; see [`state::CallableDecls`].
    pub(crate) callables: CallableDecls,
    /// `NominalDecls` sub-table; see [`state::NominalDecls`].
    pub(crate) nominals: NominalDecls,
    /// `ContractDecls` sub-table; see [`state::ContractDecls`].
    pub(crate) contracts: ContractDecls,
    /// `EnumVariantDecls` sub-table; see [`state::EnumVariantDecls`].
    pub(crate) variants: EnumVariantDecls,
    /// `ImportDecls` sub-table; see [`state::ImportDecls`].
    pub(crate) imports: ImportDecls,
    /// `ConstValueDecls` sub-table; see [`state::ConstValueDecls`].
    pub(crate) const_values: ConstValueDecls,
    /// `PresentationOutputs` sub-table; see [`state::PresentationOutputs`].
    pub(crate) presentation: PresentationOutputs,
    /// `LoopLockstepFacts` sub-table; see [`state::LoopLockstepFacts`].
    pub(crate) loop_facts: LoopLockstepFacts,
    /// `TensorEdgePolicyState` sub-table; see [`state::TensorEdgePolicyState`].
    pub(crate) tensor_policy: TensorEdgePolicyState,
    /// `FlowRefinementTables` sub-table; see [`state::FlowRefinementTables`].
    pub(crate) flow: FlowRefinementTables,

    /// Local value-parameter families and aliases that still await values.
    pub(crate) family_spaces: FxHashSet<DefId>,
}

/// Test convenience entry point using the Rust target policy and no interner.
///
/// Uses `typecheck_with_interner` with `None`; spelling-dependent checks cannot all run in
/// this mode. HIR and the type table are mutated even if checking reports diagnostics.
/// Production analysis uses `typecheck_with_config` with the coherent analysis side tables.
///
/// # Errors
///
/// Returns every collected diagnostic, including warnings, as a nonempty `Err` list.
#[cfg(test)]
pub(crate) fn typecheck(
    hir: &mut HirModule,
    resolver: &Resolver,
    types: &mut TypeTable,
) -> Result<(), Vec<SemanticError>> {
    typecheck_with_interner(hir, resolver, types, None)
}
/// Test entry point using the Rust target policy, optionally enabling name-sensitive checks.
///
/// `hir`, `resolver`, `types`, and any supplied interner must come from the same analysis.
/// `None` disables spelling-dependent behavior; it is not equivalent to production checking.
/// This wrapper supplies no companion, presentation, or lane metadata, and discards the shape
/// and tensor-policy outputs. It leaves HIR/type mutations in place on either result path.
///
/// # Errors
///
/// Returns a nonempty list for any collected diagnostics, including warning-only results.
#[cfg(test)]
pub(crate) fn typecheck_with_interner(
    hir: &mut HirModule,
    resolver: &Resolver,
    types: &mut TypeTable,
    interner: Option<&Interner>,
) -> Result<(), Vec<SemanticError>> {
    let config = crate::PassConfig::for_target(Target::HirRust);
    let mut shape_obligations = crate::ShapeObligationTable::default();
    let mut tensor_edge_policies = crate::TensorEdgePolicyTable::default();
    let mut dead_call_defaults = Vec::new();
    let mut callable_coercions = Vec::new();
    typecheck_with_config(
        hir,
        resolver,
        types,
        interner,
        &config,
        None,
        None,
        None,
        None,
        None,
        &mut shape_obligations,
        &mut tensor_edge_policies,
        &mut dead_call_defaults,
        &mut callable_coercions,
        &mut FxHashSet::default(),
    )
}

/// Collect declaration contracts, check bodies, and finalize HIR under the selected pass policy.
///
/// The caller supplies resolved/lowered HIR and its matching resolver, type table, and symbols.
/// Production analysis first calls `intern_place_temporaries` while the interner is mutable;
/// this function borrows it read-only. `config` supplies target gates, reader locale, and
/// optional source text. A missing interner disables name-sensitive probes and limits messages.
///
/// Optional companions add callable signatures without body stubs. Optional presentation supplies
/// compile-time-local and authored enum facts, then receives finalized type witnesses and appended
/// rewrite provenance. Without it, those inputs and presentation updates are skipped. Missing lane
/// metadata supplies no AIR-lane definitions. The shape-obligation and tensor-policy output tables
/// are replaced, not merged, with this run's facts on both success and diagnostic paths.
///
/// `Ok(())` means no typecheck diagnostics were collected, not that later semantic passes or a
/// backend will accept the module. HIR/type mutations and side-table updates are never rolled back.
/// This is a single-run operation over lowered HIR, not a validator for arbitrary rewritten HIR:
/// some checks canonicalize method symbols in place and cannot be repeated as source-name lookup.
///
/// # Errors
///
/// Returns all collected `SemanticError` values when the list is nonempty: mismatches, invalid
/// operands/calls/stores, unresolved annotations, availability refusals, and warnings. A caller
/// must inspect severity rather than treating every `Err` as a hard source failure.
///
/// # Panics
///
/// Invalid arena-local handles can panic in table access. In builds with integer overflow checks,
/// exhausted HIR/definition ID space panics during allocator seeding or a subsequent rewrite;
/// exhaustion is not converted to a semantic diagnostic.
// WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
#[allow(clippy::too_many_arguments)]
pub(crate) fn typecheck_with_config(
    hir: &mut HirModule,
    resolver: &Resolver,
    types: &mut TypeTable,
    interner: Option<&Interner>,
    config: &crate::PassConfig,
    companion_signatures: Option<&crate::passes::companion_signature::CompanionSignatures>,
    presentation: Option<&mut HirPresentation>,
    comma_head_coords: Option<&FxHashMap<HirId, crate::lower::CommaHeadCoordMeta>>,
    member_name_spans: Option<&FxHashMap<HirId, Span>>,
    lanes: Option<&crate::RadixLaneMetadata>,
    shape_obligations: &mut crate::ShapeObligationTable,
    tensor_edge_policies: &mut crate::TensorEdgePolicyTable,
    dead_call_defaults: &mut Vec<Span>,
    callable_coercions: &mut Vec<crate::passes::callable_discipline::CallableCoercionObligation>,
    implicit_throw_sites: &mut FxHashSet<HirId>,
) -> Result<(), Vec<SemanticError>> {
    let mut checker = TypeChecker::new(resolver, types, interner, config.target);
    checker.config.check_backend = !config.defer_backend_checks;
    checker.config.erase_coordinate_ranges = config.erase_coordinate_ranges;
    checker.config.edition = config.edition;
    checker.config.locale_pack = config.locale_pack.as_ref();
    checker.config.source_text.clone_from(&config.source_text);
    if let Some(coords) = comma_head_coords {
        checker.comma_head_coords = coords.clone();
    }
    if let Some(spans) = member_name_spans {
        checker.member_name_spans = spans.clone();
    }
    if let Some(lanes) = lanes {
        checker.air_lane_defs = lanes
            .iter()
            .filter(|(_, lane)| *lane == crate::RadixLane::Air)
            .map(|(def_id, _)| def_id)
            .collect();
    }
    // Imported contracts must be visible while local collection resolves conformance and
    // signatures; all declaration collection precedes body checking to allow forward calls.
    checker.collect_imported_file_structs();
    checker.collect_imported_enum_variants();
    checker.collect_imported_file_interfaces();
    if let Some(companions) = companion_signatures {
        checker.register_companion_signatures(companions);
    }
    checker.collect_items(hir);
    checker.const_values.deferred_comptime.extend(
        crate::passes::comptime::sites(hir)
            .into_iter()
            .map(|site| site.def_id),
    );
    // Lowering retains authored distinctions outside HIR. Read the ones needed by checking
    // before any rewrite, then publish normalized witnesses only after inference has settled.
    if let Some(presentation) = presentation.as_deref() {
        fn collect_spaces(
            form: &radix_hir::HirTypeForm,
            out: &mut FxHashMap<TypeId, radix_hir::HirSpaceExpr>,
        ) {
            for arg in &form.args {
                match arg {
                    radix_hir::HirTypeFormArg::Space(space) => {
                        out.insert(form.ty, (**space).clone());
                    }
                    radix_hir::HirTypeFormArg::Type(child) => collect_spaces(child, out),
                    _ => {}
                }
            }
        }
        for authored in &presentation.authored_types {
            collect_spaces(&authored.form, &mut checker.presentation.authored_spaces);
        }
        checker.presentation.destructures = presentation.bindings.destructures.clone();
        checker.const_values.compile_time_locals.extend(
            presentation
                .decls
                .ids_with_mark(radix_hir::HirDefMarkKind::CompileTimeLocal),
        );
        checker.presentation.discard_binding_ids.extend(
            presentation
                .bindings
                .discards
                .iter()
                .map(|discard| discard.expr_id),
        );
        checker.presentation.discard_binding_types.extend(
            presentation
                .bindings
                .discards
                .iter()
                .filter_map(|discard| discard.ty.map(|ty| (discard.expr_id, ty))),
        );
        checker.presentation.discard_binding_awaits.extend(
            presentation
                .bindings
                .discards
                .iter()
                .filter(|discard| discard.is_await())
                .map(|discard| discard.expr_id),
        );
        checker.glyph_ids.extend(
            presentation
                .exprs
                .ids_with_mark(radix_hir::HirExprMarkKind::Glyph),
        );
        checker.coalesce_each_ids.extend(
            presentation
                .exprs
                .ids_with_mark(radix_hir::HirExprMarkKind::CoalesceEach),
        );
        checker.field_conversion_assigns.extend(
            presentation
                .exprs
                .ids_with_mark(radix_hir::HirExprMarkKind::FieldConversionAssign),
        );
        checker.field_equals.extend(
            presentation
                .exprs
                .ids_with_mark(radix_hir::HirExprMarkKind::FieldEquals),
        );
        checker.parenthesized_calls.extend(
            presentation
                .exprs
                .ids_with_mark(radix_hir::HirExprMarkKind::ParenthesizedCall),
        );
        checker.presentation.deprecated_debug_ids.extend(
            presentation
                .exprs
                .ids_with_mark(radix_hir::HirExprMarkKind::DeprecatedDebugOutput),
        );
        checker.collect_ordo_members(hir, presentation);
    }
    checker.check_program(hir);
    // Layout consumers need concrete nullable carriers even when no expression reads an
    // optional field. Wait until checking has discovered local and imported applications,
    // rather than finalizing only the generic declaration's `Option<T>` carrier.
    checker.finalize_applied_nullable_fields();
    // Generic policy forwarding can depend on bodies declared later in the module.
    checker.discharge_tensor_edge_policy_obligations(hir);
    if let Some(presentation) = presentation {
        checker.finalize_authored_forms(presentation);
        presentation.exprs.mark_many(
            checker.presentation.numeric_twin_ids.drain(..),
            radix_hir::HirExprMarkKind::NumericTwin,
        );
        presentation.exprs.mark_many(
            checker.presentation.empty_dense_ids.drain(..),
            radix_hir::HirExprMarkKind::EmptyDense,
        );
        presentation.exprs.mark_many(
            checker.presentation.inferred_constructor_ids.drain(..),
            radix_hir::HirExprMarkKind::InferredConstructor,
        );
        presentation.exprs.mark_many(
            checker.presentation.direct_route_call_ids.drain(..),
            radix_hir::HirExprMarkKind::Glyph,
        );
        presentation.exprs.mark_many(
            checker.presentation.split_deprecated_debug_ids.drain(..),
            radix_hir::HirExprMarkKind::DeprecatedDebugOutput,
        );
        presentation
            .loops
            .control_destinations
            .append(&mut checker.presentation.control_destinations);
        presentation
            .loops
            .axis_sugar
            .append(&mut checker.presentation.axis_sugar);
        presentation
            .loops
            .range_coordinates
            .append(&mut checker.presentation.range_coordinates);
    }
    // Preserve partial facts alongside partial HIR for diagnostics; the result below, not the
    // mere presence of output tables, determines whether this run was diagnostic-free.
    checker.finalize_call_shape_obligations();
    *shape_obligations = checker.shape_obligations;
    *tensor_edge_policies = checker.tensor_policy.tensor_edge_policies;
    *implicit_throw_sites = checker.failable_calls.throw_sites;
    *dead_call_defaults = checker.failable_calls.dead_defaults;
    *callable_coercions = checker.callables.callable_coercions;

    if checker.errors.is_empty() {
        checker.types.record_policy_solutions(&checker.policy_infer);
        Ok(())
    } else {
        Err(checker.errors)
    }
}

impl<'a> TypeChecker<'a> {
    /// Whether the explicit entry result folds to an exact integer outside POSIX status range.
    fn main_exit_is_const_out_of_range(&self, expr: &HirExpression) -> bool {
        if let Some(value) = integer_range::const_int_exact(expr) {
            return value.is_negative() || value.to_i128().is_none_or(|value| value > 255);
        }
        integer_range::const_int_value_resolved(expr, &self.const_values.const_int_values)
            .is_some_and(|value| !(0..=255).contains(&value))
    }

    /// Create empty per-module checking state over a coherent resolver, type arena, and interner.
    ///
    /// Interns the error sentinel and bootstraps index inference from existing table entries;
    /// it does not register declarations or inspect HIR. `target` selects availability policy,
    /// not a backend invocation. `None` for the interner supports reduced test contexts only.
    /// Use the collection methods before `check_program`, which seeds synthetic ID allocation
    /// from the actual HIR rather than relying on this constructor's provisional counters.
    ///
    /// # Panics
    ///
    /// Panics during index-inference bootstrapping if an existing index arena position cannot
    /// be represented by `u32`. This is an arena-capacity failure, not a source diagnostic.
    pub fn new(
        resolver: &'a Resolver,
        types: &'a mut TypeTable,
        interner: Option<&'a Interner>,
        target: Target,
    ) -> Self {
        let error_type = types.intern(Type::Error);
        let mut index_infer = IndexInferState::new();
        index_infer.bootstrap_from_types(types);
        Self {
            resolver,
            interner,
            types,
            errors: Vec::new(),
            config: CheckerConfig::for_target(target),
            body: BodyFrame::root_host(),
            fn_scope: FunctionScopeFrame::default(),
            scopes: ScopeStack::default(),
            failable_calls: FailableCallTracker::default(),
            active_throw_expr: None,
            intervallum_mode: IntervallumMode::Stored,
            shape_site: ShapeSiteState::default(),
            store_state: StoreCheckState::default(),
            access_state: AccessCheckState::default(),
            expr_handoff: ExprHandoffState::default(),
            trapping_reduction_prelude: false,
            ids: SyntheticIds::default(),
            binding_names: FxHashMap::default(),
            external_sermo_locals: FxHashSet::default(),
            const_locals: FxHashSet::default(),
            size_witness_locals: FxHashSet::default(),
            read_only_param_roots: FxHashSet::default(),
            current_call_declared_params: Vec::new(),
            air_lane_defs: FxHashSet::default(),
            shape_obligations: ShapeObligationTable::default(),
            glyph_ids: FxHashSet::default(),
            coalesce_each_ids: FxHashSet::default(),
            field_conversion_assigns: FxHashSet::default(),
            field_equals: FxHashSet::default(),
            parenthesized_calls: FxHashSet::default(),
            axis_reduction_results: FxHashMap::default(),
            axis_reduction_ranks: FxHashMap::default(),
            infer: InferState {
                next_infer: 0,
                infer_ids: FxHashMap::default(),
                substitutions: RefCell::new(FxHashMap::default()),
                empty_promise_witnesses: Vec::new(),
                canonical_cache: FxHashMap::default(),
                occurs_cache: FxHashMap::default(),
                union_members: RefCell::new(FxHashMap::default()),
                trap_error_holes: FxHashSet::default(),
            },
            callables: CallableDecls {
                functions: FxHashMap::default(),
                local_body_functions: FxHashSet::default(),
                local_body_methods: FxHashSet::default(),
                callable_coercions: Vec::new(),
                kernel_defs: FxHashSet::default(),
                inlinable_kernels: FxHashSet::default(),
                axis_params: FxHashMap::default(),
                kernel_methods: FxHashSet::default(),
                method_defs: FxHashMap::default(),
                instance_method_defs: FxHashSet::default(),
                unavailable_functions: FxHashMap::default(),
                unavailable_methods: FxHashMap::default(),
            },
            nominals: NominalDecls {
                structs: FxHashMap::default(),
                json_structs: FxHashSet::default(),
                instance_field_counts: FxHashMap::default(),
                struct_field_order: FxHashMap::default(),
                type_params_by_def: FxHashMap::default(),
                lane_positive_size_params: FxHashSet::default(),
                alias_type_params: FxHashMap::default(),
            },
            contracts: ContractDecls {
                interfaces: FxHashMap::default(),
                interface_sizes: FxHashMap::default(),
                struct_implements: Vec::new(),
                implemented_interfaces: FxHashMap::default(),
                implemented_contracts: FxHashMap::default(),
                deprecated_io_sinking_contract: None,
            },
            variants: EnumVariantDecls {
                variant_fields: FxHashMap::default(),
                variant_field_names: FxHashMap::default(),
                variant_parent: FxHashMap::default(),
                ordo_members: FxHashMap::default(),
            },
            imports: ImportDecls {
                import_receivers: FxHashSet::default(),
                tensor_namespaces: FxHashSet::default(),
                trusted_imports: FxHashSet::default(),
                other_module_structs: FxHashSet::default(),
                cross_package_structs: FxHashSet::default(),
                namespace_aliases: FxHashSet::default(),
                ad_routes: FxHashMap::default(),
            },
            const_values: ConstValueDecls {
                consts: FxHashMap::default(),
                const_int_values: FxHashMap::default(),
                const_float_values: FxHashMap::default(),
                const_bool_values: FxHashMap::default(),
                const_text_values: FxHashMap::default(),
                float_store_int_values: FxHashMap::default(),
                module_const_ints: FxHashSet::default(),
                static_size_values: FxHashMap::default(),
                compile_time_locals: FxHashSet::default(),
                deferred_comptime: FxHashSet::default(),
                shape_witnesses: FxHashMap::default(),
                static_collection_lengths: FxHashMap::default(),
                const_text_lengths: FxHashMap::default(),
            },
            presentation: PresentationOutputs {
                authored_spaces: FxHashMap::default(),
                destructures: Vec::new(),
                numeric_twin_ids: Vec::new(),
                empty_dense_ids: Vec::new(),
                inferred_constructor_ids: Vec::new(),
                direct_route_call_ids: Vec::new(),
                deprecated_debug_ids: FxHashSet::default(),
                split_deprecated_debug_ids: Vec::new(),
                axis_sugar: Vec::new(),
                range_coordinates: Vec::new(),
                control_destinations: Vec::new(),
                discard_binding_ids: FxHashSet::default(),
                discard_binding_types: FxHashMap::default(),
                none_only_paths: FxHashSet::default(),
                discard_binding_awaits: FxHashSet::default(),
                discard_binding_remaps: FxHashMap::default(),
            },
            loop_facts: LoopLockstepFacts {
                loop_iterated: Vec::new(),
                loop_aliases: FxHashMap::default(),
                loop_alias_exits: Vec::new(),
                next_loop_alias_group: 0,
                lockstep_path_aliases: FxHashMap::default(),
                lockstep_alias_unknown: FxHashSet::default(),
                coordinate_binder_extents: FxHashMap::default(),
                dimension_binders: FxHashSet::default(),
                computed_range_binders: FxHashSet::default(),
                carried_reduce_stack: Vec::new(),
                group_prefix_stack: Vec::new(),
            },
            tensor_policy: TensorEdgePolicyState {
                tensor_edge_policies: crate::TensorEdgePolicyTable::default(),
                tensor_edge_generic_calls: Vec::new(),
                pending_nominal_policy_args: Vec::new(),
                tensor_edge_policy_imported_requirements: FxHashMap::default(),
                tensor_edge_policy_runtime_params: FxHashSet::default(),
                imported_field_walk_calls: Vec::new(),
            },
            flow: FlowRefinementTables {
                flow_bases: FxHashMap::default(),
                field_facts: FxHashMap::default(),
                persistent_field_facts: FxHashMap::default(),
                range_flow: flow_range::RangeFlow::default(),
                space_point_binders: FxHashSet::default(),
                point_coords: FxHashMap::default(),
                point_expr_coords: FxHashMap::default(),
                assert_stack: CheckerAssertStack::default(),
            },
            family_spaces: FxHashSet::default(),
            index_infer,
            policy_infer: radix_types::policy_inference::PolicyInference::default(),
            pending_policy_calls: Vec::new(),
            comma_head_coords: FxHashMap::default(),
            member_name_spans: FxHashMap::default(),
            comma_head_coord_stack: Vec::new(),
            lane_destination_stack: Vec::new(),
            control_stack: Vec::new(),
            fact_warnings: flow_range_warn::FactWarningState::default(),
            errored_exprs: FxHashSet::default(),
            error_type,
        }
    }

    /// Register companion function signatures for call-site type validation.
    ///
    /// Companion bodies are generated later by the MIR reverse-AD transform,
    /// but the function signature must be available during typecheck so call
    /// sites can validate argument counts and types. Definition and type identities must already
    /// be in this analysis's namespaces. Existing rows with the same definition are replaced;
    /// an empty table is a no-op. Register before checking bodies; subsequent local collection
    /// can replace a colliding function row. This method neither generates bodies nor reports
    /// diagnostics.
    pub fn register_companion_signatures(
        &mut self,
        companions: &crate::passes::companion_signature::CompanionSignatures,
    ) {
        for (&def_id, sig) in &companions.functions {
            self.callables.functions.insert(def_id, sig.clone());
        }
    }

    /// Register resolver-provided imported struct contracts before local collection/checking.
    ///
    /// Copies fields, signatures, method identities, visibility, axis and availability metadata,
    /// generic parameter names, JSON/package markers, and declared conformance into checker
    /// tables. Imported IDs/symbols/types must already be remapped to the consumer's arenas by
    /// resolution. Existing keyed contracts are replaced; marker sets are extended.
    /// Field declaration spans use the default span because these imports carry no local site.
    /// No imports means no work; this method does not read files or validate imported bodies.
    pub fn collect_imported_file_structs(&mut self) {
        self.nominals
            .json_structs
            .extend(self.resolver.imported_json_structs());
        self.imports
            .other_module_structs
            .extend(self.resolver.imported_other_module_structs());
        self.imports
            .cross_package_structs
            .extend(self.resolver.imported_cross_package_structs());
        for (def_id, fields, methods, type_params) in self.resolver.imported_file_structs() {
            let instance_field_count = fields
                .iter()
                .filter(|field| field.modifier != Some(radix_syntax::FieldModifier::Const))
                .count();
            // Imported generic structs substitute construction size args into
            // field types exactly like local ones; without this entry
            // `check_struct_fields` leaves `tensor<f32, [D]>` rigid and every
            // same-shape initializer fires SEM010.
            if !type_params.is_empty() {
                self.nominals.type_params_by_def.insert(def_id, type_params);
            }
            // A concrete field walk over an imported genus unrolls in the
            // interface's declaration order, skipping static constants.
            self.nominals.struct_field_order.insert(
                def_id,
                fields
                    .iter()
                    .filter(|field| field.modifier != Some(radix_syntax::FieldModifier::Const))
                    .map(|field| field.name)
                    .collect(),
            );
            let fields = fields
                .into_iter()
                .map(|field| {
                    (
                        field.name,
                        StructFieldInfo {
                            ty: field.ty,
                            optional: field.optional,
                            required: field.required,
                            span: radix_lexer::Span::default(),
                            modifier: field.modifier,
                            visibility: field.visibility,
                        },
                    )
                })
                .collect();
            let method_visibility = methods
                .iter()
                .filter(|method| method.visibility != radix_syntax::MemberVisibility::Public)
                .map(|method| (method.name, method.visibility))
                .collect();
            for method in &methods {
                self.callables
                    .method_defs
                    .insert((def_id, method.name), method.def_id);
                // Imported methods keep their declared `axis` markers so a
                // call through this class echoes `axis` exactly like a local
                // method; signature parameter modes alone do not preserve the marker.
                self.callables
                    .axis_params
                    .insert(method.def_id, method.axis.clone());
                if !method.unavailable.is_empty() {
                    self.callables
                        .unavailable_methods
                        .insert((def_id, method.name), method.unavailable.clone());
                }
            }
            let methods = methods
                .into_iter()
                .map(|method| (method.name, method.sig))
                .collect();
            self.nominals.structs.insert(
                def_id,
                StructInfo {
                    fields,
                    methods,
                    method_visibility,
                },
            );
            self.nominals
                .instance_field_counts
                .insert(def_id, instance_field_count);
        }
        // Declared conformance of imported structs: the same pair
        // `resolve_struct_implements` fills for local ones, so an imported
        // struct is assignable only to contracts its own declaration names.
        for (def_id, contracts) in self.resolver.imported_struct_contracts() {
            self.contracts.implemented_interfaces.insert(
                def_id,
                contracts.iter().map(|contract| contract.contract).collect(),
            );
            self.contracts
                .implemented_contracts
                .insert(def_id, contracts);
        }
    }

    /// Register imported enum constructors with consumer-local enum and variant identities.
    ///
    /// Resolver metadata must use this checker's type and symbol arenas. Shared `commune` fields
    /// precede each variant's own payload fields in parallel type/name vectors, matching local
    /// constructor order. Empty vectors denote payload-free variants. Generic parameter names
    /// support later witness substitution. Parent mappings are written both to checker state
    /// and to `TypeTable::variant_parent`, so value lookup and type operations agree.
    /// Existing entries for these identities are replaced; imported bodies are not checked.
    pub fn collect_imported_enum_variants(&mut self) {
        for (enum_def, _, variants) in self.resolver.imported_file_enums() {
            // Same registration as a local enum (`collect.rs`): variant
            // construction substitutes applied witnesses through these names.
            if let Some(params) = self.resolver.imported_enum_type_params(enum_def) {
                self.nominals
                    .type_params_by_def
                    .insert(enum_def, params.to_vec());
            }
            let commune = self.resolver.commune_fields(enum_def);
            for variant in &variants {
                let mut fields: Vec<TypeId> = commune.iter().map(|field| field.ty).collect();
                fields.extend(variant.fields.iter().map(|f| f.ty));
                let mut field_names: Vec<Symbol> = commune.iter().map(|field| field.name).collect();
                field_names.extend(variant.fields.iter().map(|f| f.name));
                self.variants.variant_fields.insert(variant.def_id, fields);
                self.variants
                    .variant_field_names
                    .insert(variant.def_id, field_names);
                self.variants
                    .variant_parent
                    .insert(variant.def_id, enum_def);
                self.types.variant_parent.insert(variant.def_id, enum_def);
            }
        }
    }

    /// Register resolver-provided imported interface methods, generic names, and built-in roles.
    ///
    /// Metadata must already use the consumer's definition/type/symbol namespaces. Method rows
    /// retain signatures and axis markers, but use empty availability annotations and a default
    /// declaration span here. Entries replace existing interface rows; an empty import set is a
    /// no-op. This is metadata registration, not validation of an imported implementation.
    pub fn collect_imported_file_interfaces(&mut self) {
        for (def_id, methods) in self.resolver.imported_file_interface_surfaces() {
            // Interface shells normally carry contract parameters even at arity zero;
            // size requirements and nonempty legacy surfaces also identify contracts.
            if methods.is_empty()
                && self
                    .resolver
                    .imported_contract_type_params(def_id)
                    .is_none()
                && self.resolver.imported_contract_sizes(def_id).is_none()
            {
                continue;
            }
            let methods = methods
                .into_iter()
                .map(|method| {
                    (
                        method.name,
                        InterfaceMethodInfo {
                            sig: method.sig,
                            axis: method.axis,
                            availability: Vec::new(),
                            span: radix_lexer::Span::default(),
                        },
                    )
                })
                .collect();
            self.register_imported_contract_role(def_id);
            if let Some(params) = self.resolver.imported_contract_type_params(def_id) {
                self.nominals
                    .type_params_by_def
                    .insert(def_id, params.to_vec());
            }
            if let Some(sizes) = self.resolver.imported_contract_sizes(def_id) {
                self.contracts
                    .interface_sizes
                    .insert(def_id, sizes.to_vec());
            }
            self.contracts.interfaces.insert(def_id, methods);
        }
    }

    /// Check local items and the optional entry block, then finalize visited HIR type slots.
    ///
    /// Requires imported/local declaration tables to be populated first and all HIR identities
    /// to belong to this module. Seeds synthetic node/definition counters above HIR maxima;
    /// those counters and subsequent allocations must fit in `u32`. Items are checked in source
    /// order, while previously collected signatures allow forward calls. No entry block is a
    /// valid library-module shape. An entry inherits its authored async posture but is not an
    /// async-returning function body.
    ///
    /// Appends diagnostics and mutates HIR/types in place, continuing through recoverable errors.
    /// Finalization still runs after diagnostics to resolve available constraints and report
    /// unresolved holes; absent optional slots are not universally filled. This method does not
    /// discharge deferred tensor-policy obligations or export presentation/output tables; the
    /// configured wrapper owns those later steps.
    ///
    /// # Panics
    ///
    /// Invalid arena handles can panic in delegated checks. With integer overflow checks enabled,
    /// a maximal existing ID or exhausted synthetic ID counter panics rather than diagnosing
    /// identity exhaustion.
    pub fn check_program(&mut self, hir: &mut HirModule) {
        // Rewrites allocate identities during traversal, so reserve space beyond the whole
        // module before entering its first body rather than growing from a traversal prefix.
        self.ids.next_hir_id = crate::passes::statics::max_hir_id(hir) + 1;
        self.ids.next_synthetic_def = (crate::passes::statics::max_def_id(hir) + 1)
            .max(radix_types::HIR_SYNTHETIC_DEF_ID_BASE);
        self.reject_json_annotations_on_site(&hir.entry_annotations, "incipit");
        self.collect_ad_route_types(hir);
        self.collect_family_spaces(hir);
        field_walk_specialize::mark_field_walk_templates(hir, self.types);
        let local_spaces: FxHashSet<DefId> = hir
            .items
            .iter()
            .filter_map(|item| matches!(&item.kind, HirItemKind::Space(_)).then_some(item.def_id))
            .collect();
        let mut space_indices: Vec<usize> = hir
            .items
            .iter()
            .enumerate()
            .filter_map(|(idx, item)| matches!(&item.kind, HirItemKind::Space(_)).then_some(idx))
            .collect();
        let max_rounds = space_indices.len();
        for round in 0..=max_rounds {
            let final_pass = round == max_rounds;
            let mut remaining = Vec::new();
            for idx in space_indices {
                let def_id = hir.items[idx].def_id;
                let span = hir.items[idx].span;
                if let HirItemKind::Space(space) = &mut hir.items[idx].kind
                    && !self.try_check_space_decl(def_id, span, space, &local_spaces, final_pass)
                {
                    remaining.push(idx);
                }
            }
            space_indices = remaining;
            if space_indices.is_empty() {
                break;
            }
        }
        for item in &mut hir.items {
            if !matches!(&item.kind, HirItemKind::Space(_)) {
                self.check_item(item);
            }
        }
        self.warn_closable_cycles(hir);

        if let Some(entry) = &mut hir.entry {
            let entry_is_async = hir.entry_is_async;
            self.with_body_frame(BodyFrame::for_main_entry(entry_is_async), |tc| {
                let entry_ty = tc.check_block(entry, None);
                tc.flush_static_fact_degradations(entry);
                if let Some(exit_expr) = entry.expr.as_deref() {
                    if !tc.is_integer(entry_ty) {
                        tc.error_id(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::MainExitRequiresInteger,
                            exit_expr.span,
                        );
                    } else if tc.main_exit_is_const_out_of_range(exit_expr) {
                        tc.error_id(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::MainExitOutOfRange,
                            exit_expr.span,
                        );
                    }
                }
            });
        }

        // Resolve call-site `via _` holes linked to enclosing calls before field-walk
        // specialization inspects `resolved_generic_calls`.
        self.finalize_pending_policy_calls();

        // Instantiate and check field-walking generic templates per concrete witness before finalization.
        self.specialize_field_walk_templates(hir);

        // All body constraints must exist before canonicalization memoizes their solutions.
        self.finalize_hir(hir);
    }
}

/// Cross-module call site targeting an imported `field_walk_template`.
#[derive(Clone, Copy)]
pub(super) struct ImportedFieldWalkCall {
    pub(super) call_span: Span,
    pub(super) namespace: Symbol,
    pub(super) member: Symbol,
    pub(super) is_selective: bool,
}

impl TypeChecker<'_> {
    /// Build a nested body frame (closure or `praefixum` block) with explicit
    /// return and error channels, preserving the enclosing execution domain.
    pub(crate) fn nested_body_frame(
        &self,
        return_channel: ReturnChannel,
        error_sink: Option<ErrorSink>,
    ) -> BodyFrame {
        self.body.nested(return_channel, error_sink)
    }

    /// Execute `body` inside `frame`, restoring the exact previous [`BodyFrame`]
    /// on exit and returning `(result, inferred_return)`.
    pub(crate) fn with_body_frame<T>(
        &mut self,
        mut frame: BodyFrame,
        body: impl FnOnce(&mut Self) -> T,
    ) -> (T, Option<TypeId>) {
        self.body.swap_with(&mut frame);
        // A nested body never inherits the reduction prelude's trapping admission:
        // its own failures need their own handler.
        let enclosing_prelude = std::mem::replace(&mut self.trapping_reduction_prelude, false);
        let result = body(self);
        self.trapping_reduction_prelude = enclosing_prelude;
        let inferred = self.body.return_channel.take_inferred();
        self.body.swap_with(&mut frame);
        (result, inferred)
    }

    /// Execute `body` with a fresh inferred normal-return channel, restoring the
    /// enclosing return channel on exit and returning `(result, inferred_return)`.
    pub(crate) fn with_inferred_return<T>(
        &mut self,
        body: impl FnOnce(&mut Self) -> T,
    ) -> (T, Option<TypeId>) {
        let prev = self.body.enter_inferred_return();
        let result = body(self);
        let inferred = self.body.exit_inferred_return(prev);
        (result, inferred)
    }

    /// Execute `body` with a temporary alternate-exit sink, restoring the previous sink on exit.
    pub(crate) fn with_error_sink<T>(
        &mut self,
        sink: Option<ErrorSink>,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let prev = self.body.enter_error_sink(sink);
        let result = body(self);
        self.body.restore_error_sink(prev);
        result
    }

    /// Execute `body` inside a `capta` trap boundary, restoring the outer sink on exit
    /// and returning `(result, error_flowed)`.
    pub(crate) fn with_trap_sink<T>(
        &mut self,
        hole: InferVar,
        body: impl FnOnce(&mut Self) -> T,
    ) -> (T, bool) {
        let prev = self.body.enter_trap(hole);
        let result = body(self);
        let error_flowed = self.body.exit_trap(prev);
        (result, error_flowed)
    }

    /// Execute `body` inside a fresh declaration-level [`FunctionScopeFrame`],
    /// restoring the enclosing function scope on exit.
    pub(crate) fn with_function_scope<T>(
        &mut self,
        mut frame: FunctionScopeFrame,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        self.fn_scope.swap_with(&mut frame);
        let result = body(self);
        self.fn_scope.swap_with(&mut frame);
        result
    }

    /// Execute `body` inside a `genus` member scope, restoring the enclosing member
    /// owner, numeric type parameters, and size parameters on exit.
    ///
    /// The genus's own `magnitudo` parameters are the active lexical size
    /// parameters while member declarations are checked. Initializer checking
    /// uses that frame only for checked associated-size supplies; methods swap
    /// in their own function scope and do not inherit this frame.
    pub(crate) fn with_struct_member_scope<T>(
        &mut self,
        owner: DefId,
        numeric_params: FxHashMap<Symbol, radix_syntax::NumericParamKind>,
        width_params: FxHashMap<DefId, (Symbol, Option<radix_syntax::NumericParamKind>)>,
        genus_type_params: &[radix_hir::HirTypeParam],
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let prev_owner = self.access_state.enter_member_owner(owner);
        let prev_numeric = self.fn_scope.enter_numeric_params(numeric_params);
        let prev_width_names = self.fn_scope.enter_width_params(width_params);
        let prev_size_params = std::mem::take(&mut self.fn_scope.size_params);
        self.fn_scope.size_params = SizeParamContext::from_type_params(genus_type_params);
        let result = body(self);
        self.fn_scope.size_params = prev_size_params;
        self.fn_scope.enter_width_params(prev_width_names);
        self.fn_scope.restore_numeric_params(prev_numeric);
        self.access_state.restore_member_owner(prev_owner);
        result
    }

    /// Execute `body` with direct-step interval admission enabled, restoring the previous mode on exit.
    pub(crate) fn with_intervallum_direct_step<T>(
        &mut self,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let prev = self.intervallum_mode.enter_direct_step();
        let result = body(self);
        self.intervallum_mode.restore(prev);
        result
    }

    /// Execute `body` with direct walk-source interval admission enabled: a
    /// literal nonpositive step is deferred to the consuming walk's `RangeStep`
    /// entry trap. The previous mode is restored on exit.
    pub(crate) fn with_intervallum_walk_source<T>(
        &mut self,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let prev = self.intervallum_mode.enter_walk_source();
        let result = body(self);
        self.intervallum_mode.restore(prev);
        result
    }

    /// Execute `body` with direct unbounded `±∞` loop-head admission enabled,
    /// restoring the previous mode on exit.
    pub(crate) fn with_intervallum_unbounded_loop_head<T>(
        &mut self,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let prev = self.intervallum_mode.enter_unbounded_loop_head();
        let result = body(self);
        self.intervallum_mode.restore(prev);
        result
    }

    /// Execute `body` under an active shape-obligation call site, restoring the previous site on exit.
    pub(crate) fn with_shape_call<T>(
        &mut self,
        call: HirId,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let prev = self.shape_site.enter_call(call);
        // A nested call owns its argument ordinals and field paths. The enclosing
        // argument is checked after this call returns, not against its arguments.
        let argument = self.shape_site.argument.take();
        let fields = std::mem::take(&mut self.shape_site.fields);
        let element = std::mem::take(&mut self.shape_site.element);
        let result = body(self);
        self.shape_site.argument = argument;
        self.shape_site.fields = fields;
        self.shape_site.element = element;
        self.shape_site.restore_call(prev);
        result
    }

    /// Return the authored member/method identifier span for the active call site,
    /// falling back to `fallback` when the HIR node was synthesized without a member span.
    pub(super) fn current_member_name_span(&self, fallback: Span) -> Span {
        self.shape_site
            .call
            .and_then(|id| self.member_name_spans.get(&id).copied())
            .unwrap_or(fallback)
    }

    /// Emit the shared `LOCALE005` / `I0008` diagnostic (soft before `retired`, hard error
    /// at/after `retired`) with a localized `MachineApplicable` `TextEdit`.
    pub(super) fn emit_deprecated_spelling(
        &mut self,
        kind: crate::locale::DeprecatedSpellingKind,
        alias: &str,
        replacement: &str,
        retired: Option<radix_diagnostics::Edition>,
        span: Span,
    ) {
        self.errors
            .push(crate::locale::deprecated_spelling_semantic_error(
                self.config.edition,
                kind,
                alias,
                replacement,
                retired,
                span,
            ));
    }

    /// Execute `body` under an active call-argument ordinal for shape obligations,
    /// restoring the previous ordinal on exit.
    pub(crate) fn with_shape_argument<T>(
        &mut self,
        argument: u32,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let prev = self.shape_site.enter_argument(argument);
        let result = body(self);
        self.shape_site.restore_argument(prev);
        result
    }

    /// Execute `body` under an optional return-expression shape site, restoring the previous site on exit.
    pub(crate) fn with_shape_return_expr<T>(
        &mut self,
        expr: Option<HirId>,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let prev = self.shape_site.enter_return_expr(expr);
        let result = body(self);
        self.shape_site.restore_return_expr(prev);
        result
    }

    /// Execute `body` with both call-argument and return-expression shape boundaries cleared,
    /// restoring both on exit.
    pub(crate) fn with_cleared_shape_boundary<T>(
        &mut self,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let saved = self.shape_site.clear_boundary();
        let result = body(self);
        self.shape_site.restore_boundary(saved);
        result
    }

    /// Execute `body` with `current_store_expr` installed, restoring the previous expression on exit.
    pub(crate) fn with_store_expr<T>(
        &mut self,
        expr: HirId,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let prev = self.store_state.enter_expr(expr);
        let result = body(self);
        self.store_state.restore_expr(prev);
        result
    }

    /// Execute `body` with kernel-slice receiver admission set to `allowed`,
    /// restoring the previous value on exit.
    pub(crate) fn with_kernel_slice_receiver<T>(
        &mut self,
        allowed: bool,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let prev = self.access_state.enter_kernel_slice_receiver(allowed);
        let result = body(self);
        self.access_state.restore_kernel_slice_receiver(prev);
        result
    }

    /// Execute `body` with the lvalue field-write posture set to `write`,
    /// clearing it to `false` on exit.
    pub(crate) fn with_place_write<T>(
        &mut self,
        write: bool,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        self.access_state.enter_place_write(write);
        let result = body(self);
        self.access_state.clear_place_write();
        result
    }

    /// Execute `body` with the chorda-scalar closure-parameter handoff flag set to `armed`,
    /// restoring the previous flag on exit.
    pub(crate) fn with_chorda_scalar_closure_param<T>(
        &mut self,
        armed: bool,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let prev = self.expr_handoff.enter_chorda_scalar_closure_param(armed);
        let result = body(self);
        self.expr_handoff.restore_chorda_scalar_closure_param(prev);
        result
    }

    /// Execute `body` with pre-instantiation call parameter types installed,
    /// restoring the previous list on exit.
    pub(crate) fn with_call_declared_params<T>(
        &mut self,
        mut declared_params: Vec<TypeId>,
        body: impl FnOnce(&mut Self) -> T,
    ) -> T {
        std::mem::swap(&mut self.current_call_declared_params, &mut declared_params);
        let result = body(self);
        std::mem::swap(&mut self.current_call_declared_params, &mut declared_params);
        result
    }

    /// Override device-function posture directly in unit tests that bypass `check_function`.
    #[cfg(test)]
    pub(crate) fn set_device_function_for_test(&mut self, device: bool) {
        self.body.posture = if device {
            BodyPosture::Device {
                nucleum_entry: false,
                air_lane: false,
                suspension: CallableSuspension::Sync,
                unchecked_indexing: false,
            }
        } else {
            BodyPosture::default_host()
        };
    }
}

/// Translate source parameter access posture into a callable signature's semantic mode.
///
/// `axis` behaves as owned here; its required call-site marker is retained separately in
/// `axis_params` (or `InterfaceMethodInfo::axis`) rather than encoded in `SemanticParamMode`.
fn param_mode_from_hir(mode: HirParamMode) -> SemanticParamMode {
    match mode {
        HirParamMode::Owned | HirParamMode::Axis => SemanticParamMode::Owned,
        HirParamMode::Ref => SemanticParamMode::Ref,
        HirParamMode::Mut => SemanticParamMode::MutRef,
        HirParamMode::From => SemanticParamMode::Move,
    }
}

/// Compatibility re-export of the crate-level semantic test helpers.
#[cfg(test)]
#[path = "test_support.rs"]
pub mod test_support;

#[cfg(test)]
#[path = "access_operand_test.rs"]
mod access_operand_test;

#[cfg(test)]
#[path = "optional_chain_call_test.rs"]
mod optional_chain_call_test;

#[cfg(test)]
#[path = "axis_marker_test.rs"]
mod axis_marker_test;

#[cfg(test)]
#[path = "explicit_size_marker_test.rs"]
mod explicit_size_marker_test;

#[cfg(test)]
#[path = "generic_policy_via_marker_test.rs"]
mod generic_policy_via_marker_test;

#[cfg(test)]
#[path = "axis_sugar_test.rs"]
mod axis_sugar_test;

#[cfg(test)]
#[path = "imported_generic_enum_test.rs"]
mod imported_generic_enum_test;

#[cfg(test)]
#[path = "imported_axis_marker_test.rs"]
mod imported_axis_marker_test;

#[cfg(test)]
#[path = "ascii_cursor_test.rs"]
mod ascii_cursor_test;

#[cfg(test)]
#[path = "generator_cursor_test.rs"]
mod generator_cursor_test;

#[cfg(test)]
#[path = "ascii_index_test.rs"]
mod ascii_index_test;

#[cfg(test)]
#[path = "collection_closure_test.rs"]
mod collection_closure_test;

#[cfg(test)]
#[path = "bounded_capacity_slot_test.rs"]
mod bounded_capacity_slot_test;

#[cfg(test)]
#[path = "bounded_identity_test.rs"]
mod bounded_identity_test;

#[cfg(test)]
#[path = "bounded_list_test.rs"]
mod bounded_list_test;

#[cfg(test)]
#[path = "queue_stack_test.rs"]
mod queue_stack_test;

#[cfg(test)]
#[path = "list_operator_test.rs"]
mod list_operator_test;

#[cfg(test)]
#[path = "convert_test.rs"]
mod convert_test;

#[cfg(test)]
#[path = "ascription_optional_slot_test.rs"]
mod ascription_optional_slot_test;

#[cfg(test)]
#[path = "element_relaxation_test.rs"]
mod element_relaxation_test;

#[cfg(test)]
#[path = "type_argument_invariance_test.rs"]
mod type_argument_invariance_test;

#[cfg(test)]
#[path = "equality_exact_types_test.rs"]
mod equality_exact_types_test;

#[cfg(test)]
#[path = "decimal_width_literal_test.rs"]
mod decimal_width_literal_test;

#[cfg(test)]
#[path = "decimal_constant_join_test.rs"]
mod decimal_constant_join_test;

#[cfg(test)]
#[path = "float_family_crossing_test.rs"]
mod float_family_crossing_test;

#[cfg(test)]
#[path = "decimal_conversion_test.rs"]
mod decimal_conversion_test;

#[cfg(test)]
#[path = "gate_law_totality_test.rs"]
mod gate_law_totality_test;

#[cfg(test)]
#[path = "integer_range_test.rs"]
mod integer_range_test;

#[cfg(test)]
#[path = "interval_step_test.rs"]
mod interval_step_test;

#[cfg(test)]
#[path = "potentia_exponent_test.rs"]
mod potentia_exponent_test;

#[cfg(test)]
#[path = "store_position_test.rs"]
mod store_position_test;

#[cfg(test)]
#[path = "store_policy_test.rs"]
mod store_policy_test;

#[cfg(test)]
#[path = "store_ruling51_part3_test.rs"]
mod store_ruling51_part3_test;

#[cfg(test)]
#[path = "g1_repair_test.rs"]
mod g1_repair_test;

#[cfg(test)]
#[path = "float_param_test.rs"]
mod float_param_test;
#[cfg(test)]
#[path = "generic_call_test.rs"]
mod generic_call_test;

#[cfg(test)]
#[path = "generic_float_admission_test.rs"]
mod generic_float_admission_test;

#[cfg(test)]
#[path = "generic_value_callee_test.rs"]
mod generic_value_callee_test;

#[cfg(test)]
#[path = "generic_params_test.rs"]
mod generic_params_test;

#[cfg(test)]
#[path = "glyph_binary_test.rs"]
mod glyph_binary_test;

#[cfg(test)]
#[path = "glyph_same_shape_test.rs"]
mod glyph_same_shape_test;

#[cfg(test)]
#[path = "alias_transparency_test.rs"]
mod alias_transparency_test;

#[cfg(test)]
#[path = "gradient_test.rs"]
mod gradient_test;

#[cfg(test)]
#[path = "infer_test.rs"]
mod infer_test;

#[cfg(test)]
#[path = "control_destinations_test.rs"]
mod control_destinations_test;

#[cfg(test)]
#[path = "for_indexed_test.rs"]
mod for_indexed_test;
#[cfg(test)]
#[path = "for_fields_test.rs"]
mod itera_campi_test;

#[cfg(test)]
#[path = "map_fields_test.rs"]
mod map_fields_test;

#[cfg(test)]
#[path = "hashable_key_test.rs"]
mod hashable_key_test;

#[cfg(test)]
#[path = "tuple_key_index_test.rs"]
mod tuple_key_index_test;

#[cfg(test)]
#[path = "for_element_test.rs"]
mod itera_element_test;

#[cfg(test)]
#[path = "argmax_test.rs"]
mod argmax_test;

#[cfg(test)]
#[path = "list_selection_test.rs"]
mod list_selection_test;

#[cfg(test)]
#[path = "predicate_twins_test.rs"]
mod predicate_twins_test;

#[cfg(test)]
#[path = "infinity_literal_test.rs"]
mod infinity_literal_test;

#[cfg(test)]
#[path = "marker_hole_test.rs"]
mod marker_hole_test;

#[cfg(test)]
#[path = "matrix_intrinsic_test.rs"]
mod matrix_intrinsic_test;

#[cfg(test)]
#[path = "namespace_shadow_test.rs"]
mod namespace_shadow_test;

#[cfg(test)]
#[path = "class_optional_into_plain_test.rs"]
mod class_optional_into_plain_test;
#[cfg(test)]
#[path = "dead_call_default_test.rs"]
mod dead_call_default_test;
#[cfg(test)]
#[path = "diverging_guard_narrowing_test.rs"]
mod diverging_guard_narrowing_test;
#[cfg(test)]
#[path = "member_privacy_test.rs"]
mod member_privacy_test;
#[cfg(test)]
#[path = "narrowing_control_flow_test.rs"]
mod narrowing_control_flow_test;
#[cfg(test)]
#[path = "narrowing_mut_field_test.rs"]
mod narrowing_mut_field_test;
#[cfg(test)]
#[path = "optional_into_plain_test.rs"]
mod optional_into_plain_test;
#[cfg(test)]
#[path = "persistent_field_guard_test.rs"]
mod persistent_field_guard_test;

#[cfg(test)]
#[path = "numeric_value_equality_test.rs"]
mod numeric_value_equality_test;

#[cfg(test)]
#[path = "true_division_test.rs"]
mod true_division_test;

#[cfg(test)]
#[path = "bytes_endian_conversion_test.rs"]
mod bytes_endian_conversion_test;
#[cfg(test)]
#[path = "bytes_tensor_conversion_test.rs"]
mod bytes_tensor_conversion_test;
#[cfg(test)]
#[path = "register_conversion_test.rs"]
mod register_conversion_test;

#[cfg(test)]
#[path = "bounded_string_conversion_test.rs"]
mod bounded_string_conversion_test;

#[cfg(test)]
#[path = "bits_conversion_test.rs"]
mod bits_conversion_test;

#[cfg(test)]
#[path = "rounding_conversion_test.rs"]
mod rounding_conversion_test;

#[cfg(test)]
#[path = "bits_operator_test.rs"]
mod bits_operator_test;

#[cfg(test)]
#[path = "bits_same_width_conversion_test.rs"]
mod bits_same_width_conversion_test;

#[cfg(test)]
#[path = "bits_widening_test.rs"]
mod bits_widening_test;

#[cfg(test)]
#[path = "bytes_tensor_bytes_list_test.rs"]
mod bytes_tensor_bytes_list_test;

#[cfg(test)]
#[path = "enum_conversion_test.rs"]
mod ordo_conversion_test;

#[cfg(test)]
#[path = "enum_order_test.rs"]
mod enum_order_test;

#[cfg(test)]
#[path = "conversion_function_route_test.rs"]
mod conversion_function_route_test;

#[cfg(test)]
#[path = "bytes_list_conversion_test.rs"]
mod bytes_list_conversion_test;

#[cfg(test)]
#[path = "sort_key_test.rs"]
mod sort_key_test;

#[cfg(test)]
#[path = "chained_intrinsic_receiver_test.rs"]
mod chained_intrinsic_receiver_test;

#[cfg(test)]
#[path = "scalar_unknown_method_test.rs"]
mod scalar_unknown_method_test;

#[cfg(test)]
#[path = "builtin_unknown_method_test.rs"]
mod builtin_unknown_method_test;

#[cfg(test)]
#[path = "scalar_order_test.rs"]
mod scalar_order_test;

#[cfg(test)]
#[path = "tensor_index_test.rs"]
mod tensor_index_test;

#[cfg(test)]
#[path = "tensor_edge_policy_type_test.rs"]
mod tensor_edge_policy_type_test;

#[cfg(test)]
#[path = "tensor_edge_policy_call_test.rs"]
mod tensor_edge_policy_call_test;

#[cfg(test)]
#[path = "tensor_edge_policy_generic_test.rs"]
mod tensor_edge_policy_generic_test;

#[cfg(test)]
#[path = "tensor_index_width_test.rs"]
mod tensor_index_width_test;

#[cfg(test)]
#[path = "z3_signature_lift_test.rs"]
mod z3_signature_lift_test;

#[cfg(test)]
#[path = "z3_annotation_extent_test.rs"]
mod z3_annotation_extent_test;

#[cfg(test)]
#[path = "z3_anonymous_param_test.rs"]
mod z3_anonymous_param_test;

#[cfg(test)]
#[path = "tensor_lattice_matrix_test.rs"]
mod tensor_lattice_matrix_test;

#[cfg(test)]
#[path = "k10_tensor_shape_law_test.rs"]
mod k10_tensor_shape_law_test;

#[cfg(test)]
#[path = "shape_length_range_test.rs"]
mod shape_length_range_test;

#[cfg(test)]
#[path = "tensor_lift_test.rs"]
mod tensor_lift_test;

#[cfg(test)]
#[path = "scalar_math_test.rs"]
mod scalar_math_test;

#[cfg(test)]
#[path = "float_literal_receiver_test.rs"]
mod float_literal_receiver_test;

#[cfg(test)]
#[path = "tensor_math_test.rs"]
mod tensor_math_test;

#[cfg(test)]
#[path = "tensor_math2_test.rs"]
mod tensor_math2_test;

#[cfg(test)]
#[path = "register_math_test.rs"]
mod register_math_test;

#[cfg(test)]
#[path = "aggregate_compare_test.rs"]
mod aggregate_compare_test;

#[cfg(test)]
#[path = "matrix_lift_test.rs"]
mod matrix_lift_test;

#[cfg(test)]
#[path = "vector_lift_test.rs"]
mod vector_lift_test;

#[cfg(test)]
#[path = "tensor_type_directed_test.rs"]
mod tensor_type_directed_test;

#[cfg(test)]
#[path = "text_cursor_test.rs"]
mod text_cursor_test;

#[cfg(test)]
#[path = "type_hole_union_infer_test.rs"]
mod type_hole_union_infer_test;

#[cfg(test)]
#[path = "type_hole_union_join_test.rs"]
mod type_hole_union_join_test;

#[cfg(test)]
#[path = "type_hole_union_warnings_test.rs"]
mod type_hole_union_warnings_test;

#[cfg(test)]
#[path = "union_shared_test.rs"]
mod union_shared_test;

#[cfg(test)]
#[path = "union_conversion_test.rs"]
mod union_conversion_test;

#[cfg(test)]
#[path = "union_construction_test.rs"]
mod union_construction_test;

#[cfg(test)]
#[path = "optional_list_literal_test.rs"]
mod optional_list_literal_test;

#[cfg(test)]
#[path = "union_pattern_test.rs"]
mod union_pattern_test;

#[cfg(test)]
#[path = "est_finite_test.rs"]
mod est_finite_test;
#[cfg(test)]
#[path = "est_type_target_test.rs"]
mod est_type_target_test;

#[cfg(test)]
#[path = "union_value_test.rs"]
mod union_value_test;

#[cfg(test)]
#[path = "generic_defaults_test.rs"]
mod generic_defaults_test;

#[cfg(test)]
#[path = "format_test.rs"]
mod format_test;

#[cfg(test)]
#[path = "failable_conversion_handler_test.rs"]
mod failable_conversion_handler_test;
#[cfg(test)]
#[path = "regex_conversion_failable_test.rs"]
mod regex_conversion_failable_test;

#[cfg(test)]
#[path = "float_constant_conversion_bounds_test.rs"]
mod float_constant_conversion_bounds_test;

#[cfg(test)]
#[path = "inf_typing_test.rs"]
mod inf_typing_test;

#[cfg(test)]
#[path = "inf_widen_test.rs"]
mod inf_widen_test;

#[cfg(test)]
#[path = "coalesce_plain_test.rs"]
mod coalesce_plain_test;
#[cfg(test)]
#[path = "coalesce_tensor_read_test.rs"]
mod coalesce_tensor_read_test;
#[cfg(test)]
#[path = "inclusion_glyph_test.rs"]
mod inclusion_glyph_test;
#[cfg(test)]
#[path = "membership_member_widen_test.rs"]
mod membership_member_widen_test;

#[cfg(test)]
#[path = "conversion_extra_width_argument_test.rs"]
mod conversion_extra_width_argument_test;

#[cfg(test)]
#[path = "channel_route_typing_test.rs"]
mod sermo_route_typing_test;

#[cfg(test)]
#[path = "channel_view_locale_test.rs"]
mod channel_view_locale_test;

#[cfg(test)]
#[path = "tensor_permute_locale_test.rs"]
mod tensor_permute_locale_test;

#[cfg(test)]
#[path = "pin_store_test.rs"]
mod pin_store_test;

#[cfg(test)]
#[path = "bounded_text_argument_test.rs"]
mod bounded_text_argument_test;

#[cfg(test)]
#[path = "sink_method_test.rs"]
mod sink_method_test;

#[cfg(test)]
#[path = "width_constant_test.rs"]
mod width_constant_test;

#[cfg(test)]
#[path = "type_word_value_name_test.rs"]
mod type_word_value_name_test;

#[cfg(test)]
#[path = "value_map_key_test.rs"]
mod value_map_key_test;

#[cfg(test)]
mod policy_slot_visibility_test;

#[cfg(test)]
#[path = "closure_qualifier_widen_test.rs"]
mod closure_qualifier_widen_test;

#[cfg(test)]
#[path = "assoc_size_witness_test.rs"]
mod assoc_size_witness_test;

#[cfg(test)]
#[path = "decimal_abs_store_test.rs"]
mod decimal_abs_store_test;

#[cfg(test)]
mod never_channel_test;

#[cfg(test)]
#[path = "scaled_contraction_test.rs"]
mod scaled_contraction_test;

#[cfg(test)]
#[path = "logsumexp_test.rs"]
mod logsumexp_test;

#[cfg(test)]
mod bottom_join_test;

#[cfg(test)]
mod bottom_operand_test;

#[cfg(test)]
#[path = "rational_text_test.rs"]
mod rational_text_test;

#[cfg(test)]
#[path = "rational_test.rs"]
mod rational_test;

#[cfg(test)]
#[path = "imported_float_store_test.rs"]
mod imported_float_store_test;

#[cfg(test)]
#[path = "kernel_vector_slice_test.rs"]
mod kernel_vector_slice_test;
