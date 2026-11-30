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

use crate::locale::LocalePack;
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
    DefId, HirArrayElement, HirAvailability, HirBinOp, HirBlock, HirCape, HirCasuArm,
    HirConversioTarget, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirLiteral, HirLocal, HirModule, HirObjectField, HirObjectKey, HirParam, HirParamMode,
    HirPattern, HirPatternFamily, HirPresentation, HirStatement, HirStatementKind, HirStruct,
    HirTypeForm, HirTypeFormArg, HirTypeParam,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_target::Target;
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
#[path = "at_read_test.rs"]
mod at_read_test;
#[cfg(test)]
#[path = "cfa_join_test.rs"]
mod cfa_join_test;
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
/// Whole-access interval proofs retained for bracket projection lowering.
mod flow_range_index;
#[cfg(test)]
#[path = "flow_range_index_test.rs"]
mod flow_range_index_test;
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
#[cfg(test)]
#[path = "generic_policy_test.rs"]
mod generic_policy_test;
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
#[path = "nondum_function_test.rs"]
mod nondum_function_test;
#[cfg(test)]
#[path = "optional_element_get_test.rs"]
mod optional_element_get_test;
#[cfg(test)]
#[path = "ponde_failable_test.rs"]
mod ponde_failable_test;
#[cfg(test)]
#[path = "register_shape_finalize_test.rs"]
mod register_shape_finalize_test;
#[cfg(test)]
#[path = "shape_obligations_test.rs"]
mod shape_obligations_test;
#[cfg(test)]
#[path = "slot_lift_test.rs"]
mod slot_lift_test;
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
#[path = "word_route_test.rs"]
mod word_route_test;

/// Raw-bit literal, operator, and conversion rules, distinct from numeric arithmetic.
mod bits;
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
/// Resolution of inferred HIR types and authored type witnesses after checking.
pub mod finalize;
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
/// Expected-type admission for embeds; consuming supplied file contents belongs to `insere_fold`.
mod insere;
/// Integer constant evaluation and range-based arithmetic typing.
pub mod integer_range;
/// Range construction, step contracts, and membership operand checks.
pub mod intervallum;
/// Receiver-intrinsic checking against the shared intrinsic registry.
pub mod intrinsics;
/// Declaration bodies and their return, error, device, and generic contexts.
pub mod item;
/// Concrete field walk (`itera ex` over a record or genus) unrolling.
pub mod itera_campi;
/// Element types and access posture for collection iteration.
pub mod itera_element;
/// Validation of the compiler-owned JSON struct contract.
pub mod json_genus;
/// Character/text conversion checks and the code-point conversion hint.
pub mod littera_conversion;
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
/// Owner- and package-sensitive member visibility for reads, writes, and calls.
mod member_privacy;
/// Scalar numeric method normalization and canonical method names for presentation consumers.
mod numeric_twin;
mod pages;
/// Source-family admission and key/result typing for sort expressions.
mod sort_expr;
#[cfg(test)]
#[path = "sort_expr_test.rs"]
mod sort_expr_test;
mod words;
/// Pre-intern rewrite-local names while semantic analysis still owns the mutable interner.
pub(crate) use numeric_twin::intern_place_temporaries;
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
/// Typed landing positions and their implicit numeric conversion/trap policies.
mod store;

#[cfg(test)]
#[path = "closing_test.rs"]
mod closing_test;
#[cfg(test)]
#[path = "discerne_closed_set_test.rs"]
mod discerne_closed_set_test;
#[cfg(test)]
#[path = "empty_dense_test.rs"]
mod empty_dense_test;
/// Validation of tensor broadcast-back axis calls before ordinary call checking.
pub mod expanded_axis;
#[cfg(test)]
#[path = "family_pattern_test.rs"]
mod family_pattern_test;
mod field_walk_specialize;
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
#[path = "ordering_test.rs"]
mod ordering_test;
/// Built-in conversions for ordered enum declarations.
pub mod ordo_conversion;
/// Pattern payload typing and introduction of pattern-local bindings.
pub mod pattern;
/// Binder and source checks for Cartesian range-product iteration.
pub mod range;
/// Reduction admission, term purity, and axis-reduction normalization.
pub mod reduction;
/// Shape evidence and element bindings for lockstep reductions.
mod reduction_lockstep;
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
/// Conversation types inferred from visible route declarations.
pub mod sermo_route;
#[cfg(test)]
#[path = "sinking_test.rs"]
mod sinking_test;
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

/// Current alternate-exit context for `iace` and handled failable calls.
#[derive(Clone, Copy)]
pub(crate) enum ErrorSink {
    /// Function-level alternate-exit type declared on the current function.
    Function(TypeId),

    /// Local handler type introduced by `fac/cape` or handled blocks.
    Local(TypeId),

    /// Union hole collecting escaping error types inside `capta { ... }`.
    ///
    /// The hole supplies only the error parameter of the tagged `trapped` result;
    /// the body's success type is kept separately. An infallible body gives the
    /// error parameter `numquam` and an empty-channel warning, not an inference error.
    Trap(InferVar),
}

/// Main's explicit exit value is a process status and must have an integer type.
const ISSUE_MAIN_EXIT_REQUIRES_INTEGER: &str = "main_exit_requires_integer";
/// A compile-time-known main process status must be representable by POSIX.
const ISSUE_MAIN_EXIT_OUT_OF_RANGE: &str = "main_exit_out_of_range";

/// Mutable state for one HIR typecheck run.
///
/// The checker is both a visitor and an inference engine. Collection tables hold
/// declarations discovered before expression checking, while the scope stack
/// tracks lexical bindings introduced by blocks and patterns. Inference state is
/// deliberately separate from the shared type table: `Type::Infer` values are
/// stored in the table, but their substitutions are only meaningful through this
/// checker instance.
///
/// Construct a fresh checker for each module. Register imported and local contracts before
/// checking bodies; `new` alone does not populate them. Optional `current_*` fields denote the
/// innermost active checking context, with `None` meaning no such context unless stated otherwise.
/// Scope/frame helpers restore nested contexts, while declaration and inference tables last for
/// the run. Finalization consumes the gathered constraints before these private tables disappear.
// WHY: the boolean fields are independent checking contexts (body kind, deferral,
// lint, folding); collapsing them would not make an illegal combination impossible.
#[allow(clippy::struct_excessive_bools)]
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

    /// Lexical binding stack keyed by resolver or lowering-created `DefId`, innermost scope last.
    /// Empty outside a checked scope; binding insertion with no active scope is a no-op.
    pub scopes: Vec<FxHashMap<DefId, BindingInfo>>,

    /// Nearest visible binding per `DefId` across the scope stack (O(1) lookup).
    /// Keep synchronized through binding/scope helpers: insert updates both representations,
    /// while pop restores the nearest outer row or removes the index entry entirely.
    pub binding_shadow: FxHashMap<DefId, BindingInfo>,

    /// Source spelling for HIR-local bindings (parameters/locals) that need not appear in the
    /// resolver symbol table. Name recovery lets a local path shadow an imported namespace.
    pub binding_names: FxHashMap<DefId, Symbol>,

    /// Locals initialized directly from a module binding. `check_path` gives
    /// namespaces an `ignotum` type to keep qualified member lookup moving, so
    /// their identity must be kept separately to refuse calls through aliases.
    pub namespace_aliases: FxHashSet<DefId>,

    /// Immutable (`const`/`fixum`) local bindings. `const` is deep: nothing reachable through
    /// such a name may be modified, so a mutating receiver rooted in one is rejected.
    pub const_locals: FxHashSet<DefId>,

    /// Read-only parameters (unmarked or `de`) seen while checking bodies.
    /// Like a `const` local, such a parameter is a read-only value: a plain
    /// `mut T y ← p` of a shareable value is SEM065. `DefId`s
    /// are unique, so the set needs no per-body scope.
    pub read_only_param_roots: FxHashSet<DefId>,

    /// Function signatures collected before body checking so calls can be
    /// checked regardless of declaration order.
    pub functions: FxHashMap<DefId, FuncSig>,

    /// Nucleus roles keyed by function/method `DefId`. Call legality belongs to MIR
    /// instantiation/composition rather than rejection of fragment calls during typecheck.
    pub kernel_defs: FxHashSet<DefId>,

    /// Synchronous, infallible `@ nucleum` functions/methods eligible as reduction callees.
    /// This set admits the call signature; the later independence pass checks body effects.
    pub inlinable_kernels: FxHashSet<DefId>,
    /// Per declared function or method, which parameters are `axis`
    /// markers: the call must echo `axis` on exactly those positions.
    pub axis_params: FxHashMap<DefId, Vec<bool>>,

    /// Method kernel roles keyed by (struct-or-interface def, method name).
    pub kernel_methods: FxHashSet<(DefId, Symbol)>,

    /// Source method identities keyed by (owning class, method name).
    /// Intrinsic-selected callbacks such as tensor edge policies keep their
    /// ordinary method identity without introducing a synthetic call edge.
    pub method_defs: FxHashMap<(DefId, Symbol), DefId>,

    /// Class methods that have an ordinary instance receiver. Intrinsics that
    /// select policy callbacks must not accidentally admit static methods.
    pub instance_method_defs: FxHashSet<(DefId, Symbol)>,

    /// Number of per-instance fields on each struct. Static `generis` fields
    /// do not occupy the runtime policy value selected by `tensor.limes`.
    pub instance_field_counts: FxHashMap<DefId, usize>,

    /// Per-instance field names of each struct in declaration source order,
    /// with static (`fixum`) fields excluded. A concrete field walk unrolls in
    /// this order for determinism only; no field order is promised.
    pub struct_field_order: FxHashMap<DefId, Vec<Symbol>>,

    /// Constant declaration types available to path lookup.
    pub consts: FxHashMap<DefId, TypeId>,

    /// Struct field and method contracts available to literals/access/calls.
    pub structs: FxHashMap<DefId, StructInfo>,

    /// Struct declarations explicitly marked with compiler-owned `@ json`.
    pub json_structs: FxHashSet<DefId>,

    /// Interface method contracts available to method lookup.
    pub interfaces: FxHashMap<DefId, FxHashMap<Symbol, InterfaceMethodInfo>>,

    /// Declared `implet` contracts of local genus declarations in item order,
    /// with their spans, so contract resolution reports deterministically.
    pub struct_implements: Vec<(DefId, radix_lexer::Span, Vec<radix_types::ContractRef>)>,

    /// Kind-checked `implet` contract identities keyed by struct definition.
    /// Conformance comes from the struct's own declaration, not inferred structural similarity.
    pub implemented_interfaces: FxHashMap<DefId, FxHashSet<DefId>>,

    /// Well-formed `implet` contracts with their type arguments, keyed by
    /// struct definition. Bound satisfaction compares instantiated arguments against these.
    pub implemented_contracts: FxHashMap<DefId, Vec<radix_types::ContractRef>>,

    /// The callee's declared (pre-instantiation) parameter types for the call
    /// whose arguments are being checked. A generic `copy` parameter decides
    /// duplicability at the call's concrete argument, not at its declaration.
    pub current_call_declared_params: Vec<TypeId>,

    /// `implet` bounds of the generic parameters on the body currently being
    /// checked: bound members are callable on a `T` receiver, and a
    /// bounded `T` satisfies the same bound at a nested call.
    pub current_generic_bounds: FxHashMap<Symbol, Vec<radix_types::ContractRef>>,
    /// Next synthesized HIR identity, seeded above the module maximum by `check_program`.
    /// The constructor's provisional value is not a scan of the input module. Allocation uses
    /// ordinary `u32` increments without diagnostic overflow handling; callers must leave enough
    /// identity space for rewrites.
    next_hir_id: u32,
    /// Next synthesized local definition, seeded above the HIR maximum and no lower than
    /// `HIR_SYNTHETIC_DEF_ID_BASE` by `check_program`. Shares the no-overflow requirement above.
    next_synthetic_def: u32,

    /// Authored types for discard-binding initializer expressions. Name-hole and wildcard
    /// declarations retain no local HIR node, so type checking consults this side table when
    /// visiting the expression statement that evaluates their initializer.
    discard_binding_types: FxHashMap<HirId, TypeId>,
    /// Await-spelled discard bindings, keyed by their initializer expression id. Their
    /// initializer is a promissum, so the slot comparison uses its success payload rather
    /// than the future type.
    discard_binding_awaits: FxHashSet<HirId>,
    /// Store position of the expression about to be checked;
    /// consumed by the next `check_expr_with_expected` so only that node, not
    /// its operands, is treated as landing in the slot.
    pending_store: Option<store::StoreSite>,
    /// Initializer expression of the declaration store being checked; set by
    /// `check_local` so opaque axes can pin to the annotation's terms there.
    pub(crate) current_store_expr: Option<radix_hir::HirId>,
    /// Ring operators of a store into a `wrapping<W>` slot, keyed by the id of
    /// their first operand and mapped to the slot's word type. Where both
    /// operands are that word, the operator is typed in the word and reduces
    /// per operation, which cannot be observed because the store reduces the same value.
    /// Every other `wrapping` expression is exact.
    word_ring: FxHashMap<HirId, TypeId>,
    /// The synthesized type of the expression `check_expr_with_expected` last
    /// finished, before the expected-type unify replaced it with the error
    /// type on a mismatch. Tensor lifting diagnostics need that original operand type.
    last_synthesized_type: Option<TypeId>,

    /// For a local whose type was inferred (`_`): the span of the expression
    /// the type came from, named by an implicit store's trap.
    inferred_slot_sources: FxHashMap<DefId, radix_lexer::Span>,
    /// Analyzed source text for quoting an inferring expression in a trap.
    /// `None` means source text is unavailable, not that the source module is empty.
    pub(crate) source_text: Option<std::sync::Arc<str>>,
    /// `@ radix lane "air"` functions; the AIR subset admits no store node.
    pub(crate) air_lane_defs: FxHashSet<DefId>,
    /// Whether the function being checked is an AIR-lane function.
    pub(crate) current_air_function: bool,
    /// Locals and parameters iterated by the loops enclosing the expression
    /// being checked; the loop shape rule reads it (`loop_shape`).
    loop_iterated: Vec<DefId>,
    /// Declaration currently owning the body being checked.
    pub(crate) current_function_def: Option<DefId>,
    /// HIR identity of the call currently checking its argument contracts.
    pub(crate) current_shape_call: Option<HirId>,
    /// Receiver already checked by a method-rewrite probe, or `None` when no result is pending.
    /// Shared by numeric twins and axis-related probes. Checking is not
    /// idempotent (an intrinsic call rewrites its method symbol to the
    /// canonical spelling), so the next check of that expression adopts this
    /// type instead of checking the receiver a second time.
    pub(crate) twin_probed_receiver: Option<(HirId, TypeId)>,
    /// Returned expression whose runtime shape is checked against the result contract.
    pub(crate) current_shape_return_expr: Option<HirId>,
    /// Cross-module/cross-package calls to imported `field_walk_template`s recorded for
    /// per-concrete-type instantiation at the end of typechecking.
    pub(super) imported_field_walk_calls: Vec<ImportedFieldWalkCall>,
    /// Zero-based value-argument ordinal currently being checked.
    pub(crate) current_shape_argument: Option<u32>,
    /// Field path while recursively checking a record-valued call argument.
    pub(crate) current_shape_fields: Vec<Symbol>,
    /// Set while relating the element types of lists at a call boundary, so a retained axis
    /// equation reads the first element of the list argument rather than the list itself.
    pub(crate) current_shape_element: bool,
    /// Runtime carrier axes that witness generic size symbols in this function.
    pub(crate) current_shape_param_sources: FxHashMap<Symbol, IndexId>,
    /// Caller-owned binding witnesses used inside a nested call's index space.
    pub(crate) current_shape_param_call_sources: FxHashMap<Symbol, IndexId>,
    /// Runtime shape relations discovered by typechecking.
    pub(crate) shape_obligations: ShapeObligationTable,
    /// Kernel-local bindings whose initializer is an admitted tensor range slice.
    /// A bare use of one has no value; only a proven element access is admitted.
    pub(crate) kernel_slice_bindings: FxHashSet<DefId>,
    /// Set while checking the receiver of a bracket access, so a kernel slice
    /// binding may be named there but nowhere else.
    pub(crate) allow_kernel_slice_receiver: bool,
    /// Resolved edge-policy callbacks selected by tensor `limes` calls.
    pub(crate) tensor_edge_policies: crate::TensorEdgePolicyTable,
    /// Generic call bindings retained until deferred edge-policy obligations
    /// can be discharged after every local body has been checked.
    tensor_edge_generic_calls: Vec<tensor_edge_policy_generic::GenericPolicyCall>,
    /// Nesting depth of assignment-target checks. An index read inside a
    /// target is evaluated at the store, not where the checker meets it, so it
    /// records no proof that would incorrectly treat it as an earlier read.
    index_proof_suppressed: u32,
    /// Generic edge-policy obligations imported with namespace functions.
    /// These remain separate from local HIR summaries and carry only
    /// consumer-arena type identities.
    tensor_edge_policy_imported_requirements:
        FxHashMap<DefId, Vec<radix_hir::TensorEdgePolicyRequirement>>,
    /// Generic type parameters observed in runtime type positions. Builtin
    /// edge-policy markers may bind only parameters with no such use.
    tensor_edge_policy_runtime_params: FxHashSet<(DefId, Symbol)>,
    /// Locals declared `fixum T x = e`: their initializer is an `=`
    /// position, a compile-time store.
    compile_time_locals: FxHashSet<DefId>,
    /// Authored glyph node ids from lowering. On a decimal literal the only
    /// glyph is a math atom (`π`), whose digits round into a `d64`.
    glyph_ids: FxHashSet<HirId>,
    /// `Coalesce` node ids authored as `coalesce each`: the element-wise fill.
    pub(super) coalesce_each_ids: FxHashSet<HirId>,
    /// Static `const size N = 3` values keyed by binding `DefId`: figura
    /// references to a declared size lower as `Runtime(ScalarBinding(def))`,
    /// so the fold keys on the binding; an affine extent over a static size
    /// that folds provably negative fails its lift obligation at the store.
    pub(crate) static_size_values: FxHashMap<radix_hir::DefId, u64>,
    /// Exact values of compile-time integer bindings (immutable `const int`
    /// locals and module constants), keyed by binding `DefId`. The `axis`
    /// argument of an axis reduction accepts one of these.
    pub(crate) const_int_values: FxHashMap<radix_hir::DefId, i128>,
    /// The module constants among `const_int_values`: with the
    /// `compile_time_locals`, the bindings whose value is a compile-time
    /// fact, so an index naming one is proven like the literal it holds.
    pub(crate) module_const_ints: FxHashSet<radix_hir::DefId>,
    /// Node IDs of expressions normalized from numeric twin methods: the outer operator,
    /// assignment, or effect-hoisted block retains the authored call's identity. Appended to
    /// presentation when supplied, even after diagnostics; empty means no rewrite was recorded,
    /// not that the module has no numeric operators. This is provenance, not a validity proof.
    numeric_twin_ids: Vec<HirId>,
    /// Result type of each `t.sum(axis n)` expansion, read as the expected
    /// bucket shape when the synthesized reduction node is checked.
    axis_reduction_results: FxHashMap<HirId, TypeId>,
    /// The key count of each axis expansion is known independently of its runtime extents.
    axis_reduction_ranks: FxHashMap<HirId, usize>,
    /// Node ids of `empty` literals rewritten into the typed zero, handed to
    /// the presentation sidecar when the check finishes.
    pub(super) empty_dense_ids: Vec<HirId>,
    /// Node ids of inferred-constructor holes `_ { … }` the checker rewrote,
    /// handed to the presentation sidecar when the check finishes.
    pub(super) inferred_constructor_ids: Vec<HirId>,
    /// Authored axis and method of each `t.sum(axis n)` / `t.mean(axis n)`
    /// expansion, keyed by the expanded node id; handed to
    /// the presentation sidecar so emission can restore the authored call.
    pub(super) axis_sugar: Vec<radix_hir::HirAxisSugar>,

    /// Type-alias declaration parameter names keyed by alias def-id, in
    /// declaration order. Populated from HIR items so applied alias types
    /// (`Type::Applied(Alias, args)`) can be expanded at the unification
    /// boundary by substituting each argument for its parameter name.
    pub alias_type_params: FxHashMap<DefId, Vec<Symbol>>,

    /// Import bindings that behave like module/provider receivers.
    pub import_receivers: FxHashSet<DefId>,

    /// Bindings introduced by target-native imports (`import python "math"
    /// m`): trusted `ignotum` roots whose calls and member accesses are
    /// admitted unchecked.
    pub trusted_imports: FxHashSet<DefId>,

    /// Local free functions marked `@ nondum`, keyed by item definition.
    /// Every use is refused (SEM017 `nondum_function_for_target`) on a target
    /// the gate covers; the declaration itself is fine.
    pub unavailable_functions: FxHashMap<DefId, Vec<crate::file_interface::InterfaceUnavailable>>,

    /// `genus` methods marked `@ nondum`, keyed by (owning class, method
    /// name) like `method_defs`. Every call is refused the same way.
    pub unavailable_methods:
        FxHashMap<(DefId, Symbol), Vec<crate::file_interface::InterfaceUnavailable>>,

    /// Backend target selected for target-aware availability gates.
    pub target: Target,
    /// Whether backend-specific refusals apply, independently of rewrite policy.
    pub check_backend: bool,
    /// Whether `apud` coordinate binders erase their loop-proven `0 ‥ E` range
    /// to the plain integer carrier (`PassConfig::erase_coordinate_ranges`,
    /// set by the driver for the target whose emitter suite is verified for
    /// the erased shapes).
    pub erase_coordinate_ranges: bool,

    /// Enum constructor payload types, including shared `commune` fields before variant fields.
    /// Parallel to `variant_field_names` in constructor order; empty means a payload-free variant.
    pub variant_fields: FxHashMap<DefId, Vec<TypeId>>,

    /// Payload names in the same order and with the same length as `variant_fields`.
    pub variant_field_names: FxHashMap<DefId, Vec<Symbol>>,

    /// Parent enum for each known variant constructor, mirrored in `TypeTable::variant_parent`.
    /// Missing entries mean no registered constructor relationship, not a root-level enum.
    pub variant_parent: FxHashMap<DefId, DefId>,

    /// Local `ordo` members in declaration order, keyed by enum definition for conversion lookup.
    pub ordo_members: FxHashMap<DefId, Vec<ordo_conversion::OrdoMemberFact>>,

    /// Generic type parameters keyed by their declaring struct/enum def, in
    /// declaration order. Absent or empty means the nominal is not generic.
    pub type_params_by_def: FxHashMap<DefId, Vec<Symbol>>,

    /// Sorts of the generic parameters on the function body currently being
    /// checked. Explicit symbolic size arguments carry only a `Symbol` in
    /// `Type::Param`, so the active declaration row is needed to distinguish
    /// a caller-owned `magnitudo` witness from a caller-owned type parameter.
    pub current_generic_param_kinds: FxHashMap<Symbol, radix_syntax::GenericParamKind>,
    /// Type parameters of the genus whose method is being checked. They stay
    /// rigid inside the method body exactly like the method's own generics:
    /// a callee signature that mentions one (`out.append(x)` over `list<T>`)
    /// keeps `T` rather than instantiating a fresh inference variable.
    pub current_genus_type_params: FxHashSet<Symbol>,
    /// Enclosing function or genus type parameters declared with a numeric-family
    /// marker (`float F`, `signed I`, `unsigned U`), keyed by name. A rigid
    /// `Type::Param` witness here satisfies a nested parameter of the same family.
    pub current_numeric_type_params: FxHashMap<Symbol, radix_syntax::NumericParamKind>,

    /// `DefIds` of the active function's `magnitudo` (size) generic params.
    /// A size name in value position lowers as a `Path` on its `HirTypeParam`
    /// definition, which has no resolver symbol; this set supplies its value type.
    pub current_size_param_defs: FxHashSet<DefId>,
    /// The same `size` parameters by source name, for synthesized extent values.
    pub current_size_param_by_name: FxHashMap<Symbol, DefId>,
    /// Size generics whose positivity is implied by the active tensor lane domain.
    pub lane_positive_size_params: FxHashSet<DefId>,

    /// Expected normal result in the active body; `None` when no declared expectation is set.
    /// Inferred-return contexts additionally use `allow_inferred_return` and `inferred_return`.
    pub current_return: Option<TypeId>,

    /// Expected carried state types for active enclosing `CarriedReduce` expressions (innermost last).
    pub(super) carried_reduce_stack: Vec<TypeId>,

    /// Active alternate-exit target while checking `iace` or failable calls.
    /// `None` means no declared or locally handled error channel in the current frame.
    pub current_error: Option<ErrorSink>,

    /// Whether the active frame is the module entry block itself.
    /// Entry permits an otherwise unhandled failable call or await; helpers and closures clear
    /// this flag because the entry exemption does not supply them with an error channel.
    /// Runtime failure handling belongs to the downstream lowering/execution route.
    pub in_main_frame: bool,

    /// Count of failable calls (a signature with a `⇥` channel) checked so far.
    /// A construct that must reject a failable operand (`vel`/`coalesce`)
    /// compares the count around the operand's check.
    pub failable_calls_checked: u32,

    /// Count of `failable_calls_checked` entries whose bounds the interval facts
    /// already prove, so no handler is needed. A call default consumes its own
    /// nested proven calls and compares the remaining deltas: equal positive
    /// deltas mean every failable call in the body was proven, so the default
    /// value is unreachable.
    proven_failable_calls: u32,

    /// Spans of `⊥` defaults whose whole failable body was proven in range.
    /// Recorded as data only: this never becomes a diagnostic. A follow-up
    /// Norma regression test can assert it stays empty after cleanup.
    pub dead_call_defaults: Vec<Span>,

    /// Arm selected by the innermost checked failable call for function-level
    /// propagation. The expression dispatcher consumes and restores this slot
    /// so nested calls cannot leak their marker to an enclosing call.
    pub pending_conversion: Option<DefId>,

    /// Whether the active body is a systems device entry/helper.
    pub current_device_function: bool,

    /// Whether the active body is an `@ nucleum` device-entry kernel (not a
    /// fragment). The `summa … filum` placement check admits the
    /// distributed form only inside kernels.
    pub current_nucleum_entry: bool,

    /// Whether the active body is a cursor generator.
    pub current_generator_function: bool,

    /// Whether the active body may consume promissum values with await forms.
    pub current_await_context: bool,

    /// Whether the active body may use `reddet` to await and return.
    pub current_await_return_context: bool,

    /// Synthesized return type for expression contexts that allow inferred returns.
    pub inferred_return: Option<TypeId>,

    /// Whether the active return context may synthesize its normal return type from `redde`.
    pub allow_inferred_return: bool,

    /// Whether the current interval expression may carry a `per` step.
    pub allow_intervallum_step: bool,

    /// Whether the current root interval expression may use an unbounded `±∞` endpoint
    /// (admitted only in direct host `itera` loop heads).
    pub allow_unbounded_intervallum: bool,

    /// Monotonic counter for fresh inference variables within this checker.
    pub next_infer: u32,

    /// Whether any alternate-exit payload flowed toward the innermost active
    /// `capta` trap sink. Restored with `current_error` by `check_trap`;
    /// distinguishes "the T slot received error types" from "nothing inside
    /// the boundary can fail" (`trap_error_channel_empty`).
    pub trap_error_flow: bool,

    /// Reverse map from inference variable token to its table-local `TypeId`.
    pub infer_ids: FxHashMap<InferVar, TypeId>,

    /// Inference substitutions established by unification.
    /// Interior-mutable so `resolve_inferred_type` can path-compress under `&self`.
    pub substitutions: RefCell<FxHashMap<InferVar, TypeId>>,

    /// Finalization memo from input `TypeId` to canonical `TypeId`.
    /// Reuse assumes the relevant substitutions are settled before canonicalization.
    pub canonical_cache: FxHashMap<TypeId, TypeId>,

    /// Memo for `occurs_in` results keyed by `(InferVar, resolved TypeId)`.
    /// Cleared when substitutions change (each successful bind).
    pub occurs_cache: FxHashMap<(InferVar, TypeId), bool>,

    /// Union-hole member accumulation for `Type::InferUnion` (`∪` holes).
    ///
    /// A `∪` hole is solved by accumulation, not binding: every direct flow
    /// into the slot contributes a member type here (deduped via
    /// `TypeTable::equals`), and finalization solves the accumulated set into
    /// a `Union` or a missing-annotation error. Unlike `substitutions`, this
    /// map is never read by `resolve_inferred_type` — union holes stay open
    /// until finalize so later flows keep accumulating.
    pub union_members: RefCell<FxHashMap<InferVar, Vec<TypeId>>>,

    /// Union holes synthesized as a `capta` boundary's `T` slot (the trapped
    /// error channel). The slot solves to exactly the escaping error types, so
    /// WARN017's single-member cross-shape warning never applies to it; the
    /// empty channel carries `trap_error_channel_empty` instead.
    pub(super) trap_error_holes: FxHashSet<InferVar>,

    /// Index shape inference state (parallel to type inference above).
    pub index_infer: IndexInferState,

    /// Compile-time `lista<numerus>` shape witnesses for index constraint sources.
    pub shape_witnesses: FxHashMap<DefId, crate::index::IndexId>,
    /// List lengths recorded from initializers, for lockstep length proofs and
    /// shape-hole inference. Only immutable bindings' entries are read: a mutable
    /// binding's entry is its initializer count, not its live length.
    pub static_collection_lengths: FxHashMap<DefId, u64>,
    /// Immutable local bindings initialized directly from a path, used to
    /// resolve lockstep tensor source storage through an alias chain.
    lockstep_path_aliases: FxHashMap<DefId, DefId>,
    /// Local bindings whose storage identity is not stable through a path
    /// initializer (a mutable alias can be rebound), so lockstep refuses them.
    lockstep_alias_unknown: FxHashSet<DefId>,

    /// Loop coordinate binders (`apud [i, j]`) of a tensor iteration, mapped
    /// to the extent of the axis each one walks. A binder is in range of any
    /// tensor whose same axis has that extent; used to suppress unproven-index warnings.
    pub(crate) coordinate_binder_extents: FxHashMap<DefId, IndexId>,
    /// Every `apud` coordinate binder (`at [j]`), host and kernel. With `size N` value
    /// reads these are widthless dimensions: beside a typed integer peer they adopt it.
    pub(crate) dimension_binders: FxHashSet<DefId>,

    /// Outermost loop expression IDs for comma-separated `itera` heads with an
    /// `apud` clause, mapped to clause count and shadowed-outer bindings (from lowering).
    comma_head_coords: FxHashMap<HirId, crate::lower::CommaHeadCoordMeta>,
    /// Active comma-head `apud` splitting contexts while checking nested clauses.
    comma_head_coord_stack: Vec<expr::CommaHeadCoordState>,
    /// Presentation witnesses for range-clause `apud` coordinates materialized as
    /// leading immutable locals during typecheck.
    range_coordinates: Vec<radix_hir::HirRangeCoordinate>,

    /// Lowering-produced error expressions already reported during checking.
    pub errored_exprs: FxHashSet<HirId>,

    /// Table-local sentinel used to keep traversing after hard failures.
    pub error_type: TypeId,

    /// When set, the next checked closure's first parameter is a chorda scalar predicate slot.
    pub mark_chorda_scalar_closure_param: bool,

    /// Active reader-locale pack for intrinsic surface→canonical resolution at
    /// `check_intrinsic_method_call`. `None` when no pack is selected: lookup
    /// keeps the surface-only (Latin-identity) behavior.
    pub locale_pack: Option<&'a LocalePack>,

    /// Assertion-refinement undo frames, one per checked block, applied in reverse on exit.
    /// Each pair retains a binding's previous state; `None` means no previous binding existed.
    /// `adfirma r est M` can therefore narrow the rest of its block without escaping it.
    pub(crate) assert_refinements: Vec<Vec<(DefId, Option<BindingInfo>)>>,

    /// Interval and equal-length assertion undo frames, paired with `assert_refinements`.
    assert_range_undos: Vec<control::AssertRangeFrame>,

    /// Declared binding state remembered when a cross-statement fact first
    /// narrows a binding. Assignment invalidation restores this state instead
    /// of treating the narrowed type as the binding's new declaration.
    pub(crate) flow_bases: FxHashMap<DefId, BindingInfo>,

    /// Field-path narrowing facts in force for the current branch body:
    /// (base binding, root-to-leaf path) -> narrowed type. Inserted
    /// by `check_block_with_refinement`, removed at block exit; joins and the
    /// implicit fallthrough never carry them.
    pub(crate) field_facts: FxHashMap<(DefId, Vec<Symbol>), TypeId>,

    /// Integer interval facts in force at the current point, with the mutation
    /// versions of the sources their bounds name. Snapshotted,
    /// restored and joined with the type facts at every branch edge.
    range_flow: flow_range::RangeFlow,

    /// Conversation types of the `@ ad` routes this module can see, keyed
    /// by route. Routes absent here type as bare `sermo`.
    pub ad_routes: FxHashMap<Symbol, sermo_route::AdRouteTypes>,

    /// The `genus` whose members are being checked (its methods and field
    /// defaults), used to disambiguate `ego` from a type-name `Genus.CONST`
    /// read. `None` means no enclosing genus body.
    pub current_member_owner: Option<DefId>,

    /// Imported `genus` declarations defined in another module (excluding a
    /// co-located `+++ faber test` section's own program section); their
    /// `@ privata` members are unreachable here.
    pub other_module_structs: FxHashSet<DefId>,

    /// Imported `genus` declarations from another package; their `@ interna`
    /// members are unreachable here.
    pub cross_package_structs: FxHashSet<DefId>,

    /// Set by lvalue checking for the field access it is about to check, so
    /// the member-visibility gate reports a write rather than a read.
    pub(crate) place_write: bool,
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
        &mut shape_obligations,
        &mut tensor_edge_policies,
        &mut dead_call_defaults,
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
    lanes: Option<&crate::RadixLaneMetadata>,
    shape_obligations: &mut crate::ShapeObligationTable,
    tensor_edge_policies: &mut crate::TensorEdgePolicyTable,
    dead_call_defaults: &mut Vec<Span>,
) -> Result<(), Vec<SemanticError>> {
    let mut checker = TypeChecker::new(resolver, types, interner, config.target);
    checker.check_backend = !config.defer_backend_checks;
    checker.erase_coordinate_ranges = config.erase_coordinate_ranges;
    checker.locale_pack = config.locale_pack.as_ref();
    checker.source_text.clone_from(&config.source_text);
    if let Some(coords) = comma_head_coords {
        checker.comma_head_coords = coords.clone();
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
    // Lowering retains authored distinctions outside HIR. Read the ones needed by checking
    // before any rewrite, then publish normalized witnesses only after inference has settled.
    if let Some(presentation) = presentation.as_deref() {
        checker.compile_time_locals.extend(
            presentation
                .decls
                .ids_with_mark(radix_hir::HirDefMarkKind::CompileTimeLocal),
        );
        checker.discard_binding_types.extend(
            presentation
                .bindings
                .discards
                .iter()
                .filter_map(|discard| discard.ty.map(|ty| (discard.expr_id, ty))),
        );
        checker.discard_binding_awaits.extend(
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
            checker.numeric_twin_ids.drain(..),
            radix_hir::HirExprMarkKind::NumericTwin,
        );
        presentation.exprs.mark_many(
            checker.empty_dense_ids.drain(..),
            radix_hir::HirExprMarkKind::EmptyDense,
        );
        presentation.exprs.mark_many(
            checker.inferred_constructor_ids.drain(..),
            radix_hir::HirExprMarkKind::InferredConstructor,
        );
        presentation
            .loops
            .axis_sugar
            .append(&mut checker.axis_sugar);
        presentation
            .loops
            .range_coordinates
            .append(&mut checker.range_coordinates);
    }
    // Preserve partial facts alongside partial HIR for diagnostics; the result below, not the
    // mere presence of output tables, determines whether this run was diagnostic-free.
    shape_obligations.clone_from(&checker.shape_obligations);
    tensor_edge_policies.clone_from(&checker.tensor_edge_policies);
    dead_call_defaults.clone_from(&checker.dead_call_defaults);

    if checker.errors.is_empty() {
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
        integer_range::const_int_value_resolved(expr, &self.const_int_values)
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
            scopes: Vec::new(),
            binding_shadow: FxHashMap::default(),
            binding_names: FxHashMap::default(),
            namespace_aliases: FxHashSet::default(),
            const_locals: FxHashSet::default(),
            read_only_param_roots: FxHashSet::default(),
            functions: FxHashMap::default(),
            kernel_defs: FxHashSet::default(),
            inlinable_kernels: FxHashSet::default(),
            axis_params: FxHashMap::default(),
            kernel_methods: FxHashSet::default(),
            method_defs: FxHashMap::default(),
            instance_method_defs: FxHashSet::default(),
            instance_field_counts: FxHashMap::default(),
            struct_field_order: FxHashMap::default(),
            consts: FxHashMap::default(),
            structs: FxHashMap::default(),
            json_structs: FxHashSet::default(),
            interfaces: FxHashMap::default(),
            struct_implements: Vec::new(),
            implemented_interfaces: FxHashMap::default(),
            implemented_contracts: FxHashMap::default(),
            current_call_declared_params: Vec::new(),
            current_generic_bounds: FxHashMap::default(),
            next_hir_id: u32::MAX / 2,
            next_synthetic_def: radix_types::HIR_SYNTHETIC_DEF_ID_BASE,
            discard_binding_types: FxHashMap::default(),
            discard_binding_awaits: FxHashSet::default(),
            pending_store: None,
            current_store_expr: None,
            word_ring: FxHashMap::default(),
            last_synthesized_type: None,
            inferred_slot_sources: FxHashMap::default(),
            source_text: None,
            air_lane_defs: FxHashSet::default(),
            current_air_function: false,
            loop_iterated: Vec::new(),
            current_function_def: None,
            current_shape_call: None,
            twin_probed_receiver: None,
            current_shape_return_expr: None,
            imported_field_walk_calls: Vec::new(),
            current_shape_argument: None,
            current_shape_fields: Vec::new(),
            current_shape_element: false,
            current_shape_param_sources: FxHashMap::default(),
            current_shape_param_call_sources: FxHashMap::default(),
            shape_obligations: ShapeObligationTable::default(),
            tensor_edge_policies: crate::TensorEdgePolicyTable::default(),
            tensor_edge_generic_calls: Vec::new(),
            index_proof_suppressed: 0,
            tensor_edge_policy_imported_requirements: FxHashMap::default(),
            tensor_edge_policy_runtime_params: FxHashSet::default(),
            compile_time_locals: FxHashSet::default(),
            glyph_ids: FxHashSet::default(),
            coalesce_each_ids: FxHashSet::default(),
            static_size_values: FxHashMap::default(),
            const_int_values: FxHashMap::default(),
            module_const_ints: FxHashSet::default(),
            numeric_twin_ids: Vec::new(),
            axis_reduction_results: FxHashMap::default(),
            axis_reduction_ranks: FxHashMap::default(),
            empty_dense_ids: Vec::new(),
            inferred_constructor_ids: Vec::new(),
            axis_sugar: Vec::new(),
            alias_type_params: FxHashMap::default(),
            import_receivers: FxHashSet::default(),
            trusted_imports: FxHashSet::default(),
            unavailable_functions: FxHashMap::default(),
            unavailable_methods: FxHashMap::default(),
            target,
            check_backend: true,
            erase_coordinate_ranges: false,
            variant_fields: FxHashMap::default(),
            variant_field_names: FxHashMap::default(),
            variant_parent: FxHashMap::default(),
            ordo_members: FxHashMap::default(),
            type_params_by_def: FxHashMap::default(),
            current_generic_param_kinds: FxHashMap::default(),
            current_genus_type_params: FxHashSet::default(),
            current_numeric_type_params: FxHashMap::default(),
            current_size_param_defs: FxHashSet::default(),
            current_size_param_by_name: FxHashMap::default(),
            lane_positive_size_params: FxHashSet::default(),
            current_return: None,
            carried_reduce_stack: Vec::new(),
            current_error: None,
            in_main_frame: false,
            failable_calls_checked: 0,
            proven_failable_calls: 0,
            dead_call_defaults: Vec::new(),
            pending_conversion: None,
            current_device_function: false,
            current_nucleum_entry: false,
            current_generator_function: false,
            current_await_context: false,
            current_await_return_context: false,
            inferred_return: None,
            allow_inferred_return: false,
            allow_intervallum_step: false,
            allow_unbounded_intervallum: false,
            next_infer: 0,
            trap_error_flow: false,
            infer_ids: FxHashMap::default(),
            substitutions: RefCell::new(FxHashMap::default()),
            canonical_cache: FxHashMap::default(),
            occurs_cache: FxHashMap::default(),
            union_members: RefCell::new(FxHashMap::default()),
            trap_error_holes: FxHashSet::default(),
            index_infer,
            shape_witnesses: FxHashMap::default(),
            kernel_slice_bindings: FxHashSet::default(),
            allow_kernel_slice_receiver: false,
            static_collection_lengths: FxHashMap::default(),
            lockstep_path_aliases: FxHashMap::default(),
            lockstep_alias_unknown: FxHashSet::default(),
            coordinate_binder_extents: FxHashMap::default(),
            dimension_binders: FxHashSet::default(),
            comma_head_coords: FxHashMap::default(),
            comma_head_coord_stack: Vec::new(),
            range_coordinates: Vec::new(),
            errored_exprs: FxHashSet::default(),
            error_type,
            mark_chorda_scalar_closure_param: false,
            locale_pack: None,
            assert_refinements: Vec::new(),
            assert_range_undos: Vec::new(),
            flow_bases: FxHashMap::default(),
            field_facts: FxHashMap::default(),
            range_flow: flow_range::RangeFlow::default(),
            ad_routes: FxHashMap::default(),
            current_member_owner: None,
            other_module_structs: FxHashSet::default(),
            cross_package_structs: FxHashSet::default(),
            place_write: false,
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
            self.functions.insert(def_id, sig.clone());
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
        self.json_structs
            .extend(self.resolver.imported_json_structs());
        self.other_module_structs
            .extend(self.resolver.imported_other_module_structs());
        self.cross_package_structs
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
                self.type_params_by_def.insert(def_id, type_params);
            }
            // A concrete field walk over an imported genus unrolls in the
            // interface's declaration order, skipping static constants.
            self.struct_field_order.insert(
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
                .filter(|method| method.visibility != radix_syntax::MemberVisibility::Publica)
                .map(|method| (method.name, method.visibility))
                .collect();
            for method in &methods {
                self.method_defs
                    .insert((def_id, method.name), method.def_id);
                // Imported methods keep their declared `axis` markers so a
                // call through this class echoes `axis` exactly like a local
                // method; signature parameter modes alone do not preserve the marker.
                self.axis_params.insert(method.def_id, method.axis.clone());
                if !method.unavailable.is_empty() {
                    self.unavailable_methods
                        .insert((def_id, method.name), method.unavailable.clone());
                }
            }
            let methods = methods
                .into_iter()
                .map(|method| (method.name, method.sig))
                .collect();
            self.structs.insert(
                def_id,
                StructInfo {
                    fields,
                    methods,
                    method_visibility,
                },
            );
            self.instance_field_counts
                .insert(def_id, instance_field_count);
        }
        // Declared conformance of imported structs: the same pair
        // `resolve_struct_implements` fills for local ones, so an imported
        // struct is assignable only to contracts its own declaration names.
        for (def_id, contracts) in self.resolver.imported_struct_contracts() {
            self.implemented_interfaces.insert(
                def_id,
                contracts.iter().map(|contract| contract.contract).collect(),
            );
            self.implemented_contracts.insert(def_id, contracts);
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
                self.type_params_by_def.insert(enum_def, params.to_vec());
            }
            let commune = self.resolver.commune_fields(enum_def);
            for variant in &variants {
                let mut fields: Vec<TypeId> = commune.iter().map(|field| field.ty).collect();
                fields.extend(variant.fields.iter().map(|f| f.ty));
                let mut field_names: Vec<Symbol> = commune.iter().map(|field| field.name).collect();
                field_names.extend(variant.fields.iter().map(|f| f.name));
                self.variant_fields.insert(variant.def_id, fields);
                self.variant_field_names.insert(variant.def_id, field_names);
                self.variant_parent.insert(variant.def_id, enum_def);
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
        for (def_id, methods) in self.resolver.imported_file_interfaces() {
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
                self.type_params_by_def.insert(def_id, params.to_vec());
            }
            self.interfaces.insert(def_id, methods);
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
        self.next_hir_id = crate::passes::statica::max_hir_id(hir) + 1;
        self.next_synthetic_def = (crate::passes::statica::max_def_id(hir) + 1)
            .max(radix_types::HIR_SYNTHETIC_DEF_ID_BASE);
        self.reject_json_annotations_on_site(&hir.entry_annotations, "incipit");
        self.collect_ad_route_types(hir);
        field_walk_specialize::mark_field_walk_templates(hir, self.types);
        for item in &mut hir.items {
            self.check_item(item);
        }
        self.warn_closable_cycles(hir);

        if let Some(entry) = &mut hir.entry {
            let entry_is_async = hir.entry_is_async;
            self.with_body_frame(
                BodyFrame {
                    in_main_frame: true,
                    current_await_context: entry_is_async,
                    ..BodyFrame::default()
                },
                |tc| {
                    let entry_ty = tc.check_block(entry, None);
                    if let Some(exit_expr) = entry.expr.as_deref() {
                        if !tc.is_integer(entry_ty) {
                            tc.error_issue(
                                SemanticErrorKind::TypeMismatch,
                                ISSUE_MAIN_EXIT_REQUIRES_INTEGER,
                                exit_expr.span,
                            );
                        } else if tc.main_exit_is_const_out_of_range(exit_expr) {
                            tc.error_issue(
                                SemanticErrorKind::TypeMismatch,
                                ISSUE_MAIN_EXIT_OUT_OF_RANGE,
                                exit_expr.span,
                            );
                        }
                    }
                },
            );
        }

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

/// Complete per-body checking context swapped atomically at every body boundary
/// (functions, `praefixum` blocks, closures, and module entry) so no mode flag
/// can leak across nested bodies.
#[derive(Clone, Copy, Default)]
// WHY: the frame carries independent per-body posture flags; each is saved and
// restored separately at nested body boundaries.
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct BodyFrame {
    pub(crate) current_return: Option<TypeId>,
    pub(crate) current_error: Option<ErrorSink>,
    pub(crate) in_main_frame: bool,
    pub(crate) current_device_function: bool,
    pub(crate) current_air_function: bool,
    pub(crate) current_nucleum_entry: bool,
    pub(crate) current_generator_function: bool,
    pub(crate) current_await_context: bool,
    pub(crate) current_await_return_context: bool,
    pub(crate) inferred_return: Option<TypeId>,
    pub(crate) allow_inferred_return: bool,
    pub(crate) trap_error_flow: bool,
}

impl TypeChecker<'_> {
    fn swap_body_frame(&mut self, frame: BodyFrame) -> BodyFrame {
        BodyFrame {
            current_return: std::mem::replace(&mut self.current_return, frame.current_return),
            current_error: std::mem::replace(&mut self.current_error, frame.current_error),
            in_main_frame: std::mem::replace(&mut self.in_main_frame, frame.in_main_frame),
            current_device_function: std::mem::replace(
                &mut self.current_device_function,
                frame.current_device_function,
            ),
            current_air_function: std::mem::replace(
                &mut self.current_air_function,
                frame.current_air_function,
            ),
            current_nucleum_entry: std::mem::replace(
                &mut self.current_nucleum_entry,
                frame.current_nucleum_entry,
            ),
            current_generator_function: std::mem::replace(
                &mut self.current_generator_function,
                frame.current_generator_function,
            ),
            current_await_context: std::mem::replace(
                &mut self.current_await_context,
                frame.current_await_context,
            ),
            current_await_return_context: std::mem::replace(
                &mut self.current_await_return_context,
                frame.current_await_return_context,
            ),
            inferred_return: std::mem::replace(&mut self.inferred_return, frame.inferred_return),
            allow_inferred_return: std::mem::replace(
                &mut self.allow_inferred_return,
                frame.allow_inferred_return,
            ),
            trap_error_flow: std::mem::replace(&mut self.trap_error_flow, frame.trap_error_flow),
        }
    }

    /// The frame for a body nested inside the current one: a closure or a
    /// `praefixum` block. It runs where the enclosing body runs, so it keeps the
    /// device, AIR, kernel-entry and shader context; its exit, error, generator,
    /// trap and suspension channels start fresh.
    pub(crate) fn nested_body_frame(&self) -> BodyFrame {
        BodyFrame {
            current_device_function: self.current_device_function,
            current_air_function: self.current_air_function,
            current_nucleum_entry: self.current_nucleum_entry,
            ..BodyFrame::default()
        }
    }

    /// Execute `body` inside `frame`, restoring the exact previous [`BodyFrame`]
    /// on exit and returning `(result, inferred_return)`.
    pub(crate) fn with_body_frame<T>(
        &mut self,
        frame: BodyFrame,
        body: impl FnOnce(&mut Self) -> T,
    ) -> (T, Option<TypeId>) {
        let prev = self.swap_body_frame(frame);
        let result = body(self);
        let inferred = self.inferred_return.take();
        self.swap_body_frame(prev);
        (result, inferred)
    }
}

/// Translate source parameter access posture into a callable signature's semantic mode.
///
/// `axis` behaves as owned here; its required call-site marker is retained separately in
/// `axis_params` (or `InterfaceMethodInfo::axis`) rather than encoded in `SemanticParamMode`.
fn param_mode_from_hir(mode: HirParamMode) -> SemanticParamMode {
    match mode {
        HirParamMode::Owned | HirParamMode::Axis => SemanticParamMode::Owned,
        HirParamMode::De => SemanticParamMode::Ref,
        HirParamMode::In => SemanticParamMode::MutRef,
        HirParamMode::Ex => SemanticParamMode::Move,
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
#[path = "intervallum_step_test.rs"]
mod intervallum_step_test;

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
#[path = "alias_transparency_test.rs"]
mod alias_transparency_test;

#[cfg(test)]
#[path = "gradient_test.rs"]
mod gradient_test;

#[cfg(test)]
#[path = "infer_test.rs"]
mod infer_test;

#[cfg(test)]
#[path = "itera_apud_test.rs"]
mod itera_apud_test;
#[cfg(test)]
#[path = "itera_campi_test.rs"]
mod itera_campi_test;

#[cfg(test)]
#[path = "hashable_key_test.rs"]
mod hashable_key_test;

#[cfg(test)]
#[path = "tuple_key_index_test.rs"]
mod tuple_key_index_test;

#[cfg(test)]
#[path = "itera_element_test.rs"]
mod itera_element_test;

#[cfg(test)]
#[path = "argmaxima_test.rs"]
mod argmaxima_test;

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
#[path = "dead_call_default_test.rs"]
mod dead_call_default_test;
#[cfg(test)]
#[path = "diverging_guard_narrowing_test.rs"]
mod diverging_guard_narrowing_test;
#[cfg(test)]
#[path = "genus_optional_into_plain_test.rs"]
mod genus_optional_into_plain_test;
#[cfg(test)]
#[path = "member_privacy_test.rs"]
mod member_privacy_test;
#[cfg(test)]
#[path = "optional_into_plain_test.rs"]
mod optional_into_plain_test;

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
#[path = "bytes_tensor_bytes_list_test.rs"]
mod bytes_tensor_bytes_list_test;

#[cfg(test)]
#[path = "ordo_conversion_test.rs"]
mod ordo_conversion_test;

#[cfg(test)]
#[path = "ordo_order_test.rs"]
mod ordo_order_test;

#[cfg(test)]
#[path = "conversion_function_route_test.rs"]
mod conversion_function_route_test;

#[cfg(test)]
#[path = "bytes_list_conversion_test.rs"]
mod bytes_list_conversion_test;

#[cfg(test)]
#[path = "ordina_key_test.rs"]
mod ordina_key_test;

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
#[path = "union_commune_test.rs"]
mod union_commune_test;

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
#[path = "membership_member_widen_test.rs"]
mod membership_member_widen_test;

#[cfg(test)]
#[path = "conversion_extra_width_argument_test.rs"]
mod conversion_extra_width_argument_test;

#[cfg(test)]
#[path = "sermo_route_typing_test.rs"]
mod sermo_route_typing_test;

#[cfg(test)]
#[path = "sermo_view_locale_test.rs"]
mod sermo_view_locale_test;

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
#[path = "type_word_value_name_test.rs"]
mod type_word_value_name_test;

#[cfg(test)]
#[path = "valor_map_key_test.rs"]
mod valor_map_key_test;

#[cfg(test)]
#[path = "clausura_qualifier_widen_test.rs"]
mod clausura_qualifier_widen_test;
