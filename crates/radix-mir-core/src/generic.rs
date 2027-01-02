//! Generic witness inference and substitution shared by MIR validation and lowering.
//!
//! Call argument and destination types supply witnesses for type and size parameters. Validation
//! uses read-only instantiation against its existing `TypeTable`; monomorphization in
//! `crates/radix-mir-lower/src/lower/monomorphize.rs` and its neighbour `package_instantiate.rs`
//! can instead intern new types and index terms. Declaration lookup, instance discovery, layout
//! selection, and diagnostic rendering belong to callers, not to this module. No definition-field
//! side table is consulted: nominal struct, enum, and interface identities remain leaves.
//!
//! The consumer sequence is inference, type substitution, then body-constant folding. Bindings
//! accumulate across positions in one call signature, not across unrelated generic declarations.
//! After instance types are finalized, repair recognized tensor-construction shape producers before
//! the general constant walk; then reject surviving `ShapeSize` terms. These helpers do not prove
//! call arity, assignability, runtime shape equality, or complete parameter resolution. Rewritten
//! MIR still needs the structural checks in [`crate::validate`] before execution or emission.
//!
//! # Arena and mutation contracts
//!
//! Every `TypeId` and `IndexId`, including binding values, must belong to the supplied table;
//! parameter symbols must come from the matching interner. These helpers do not remap identities
//! or validate arena membership before access; out-of-range handles can panic. Recursive walks
//! require acyclic structural graphs except for the alias and occupancy guards described below.
//! The witness walk guards alias paths, and parameter detection guards revisited type nodes;
//! neither replaces semantic validation or a complete assignability check.
//!
//! New type bindings and instantiated `MirType` results carry semantic identity only, without a
//! layout. A successful witness need not bind every declared parameter, and unbound shape
//! parameters survive substitution. Mutable walks can leave earlier bindings, interned nodes, or
//! rewritten constants in place after failure; callers must not treat partial results as validated
//! MIR. Read-only access preserves arena structure, but comparisons and indexed lookup can
//! populate internal caches.
//!
//! Witness failures return `false`; instantiation returns `MirGenericError` at the supplied span.
//! Read-only metadata misses have a distinguished message so lowering can defer to an interning
//! pass. Constant folding uses `Option` or Boolean results, with the arithmetic limitation
//! documented on `fold_shape_size_constant`. No helper emits diagnostics, reads files, or launches
//! processes; callers turn failed or incomplete substitutions into phase errors.

use crate::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirCallee, MirCollectionOp, MirConstant,
    MirFunction, MirIntrinsic, MirOperand, MirOptionChainLink, MirOptionOp, MirPlace,
    MirProjection, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator,
    MirTerminatorKind, MirType, MirValue, MirValueKind,
};
use handroll::{FxHashMap, FxHashSet};
use radix_lexer::{Span, Symbol};
use radix_types::{
    BitsWidth, FuncSig, IndexExpr, IndexId, ParamType, Type, TypeId, TypeTable,
    i64s_from_literal_index,
};

/// Exact message used when read-only substitution cannot find an existing type or index term.
///
/// This is a control signal as well as diagnostic text: [`MirGenericError::is_missing_metadata`]
/// compares it verbatim. Lowering may defer such a miss to a mutable finalization pass; validation
/// reports it as an error. Unbound type parameters and invalid index arithmetic use other messages.
pub const MISSING_SEMANTIC_METADATA: &str =
    "instantiated generic type is missing semantic metadata";

/// Type-parameter witnesses keyed by parameter symbol, within one coherent type/symbol context.
///
/// An absent key means no witness has been recorded, not a default type. An empty map is valid
/// before inference or when no type parameters occur. Witness binding only inserts semantic
/// `MirType` values and compares repeated occurrences with [`TypeTable::equals`]; it never
/// overwrites an existing binding. Supplied binding values must use the caller's type table.
/// Keys identify symbols, not declarations: use a fresh inference environment for an unrelated
/// signature, even when its parameters have the same spelling.
pub type MirGenericBindings = FxHashMap<Symbol, MirType>;

/// Size-parameter witnesses parallel to [`MirGenericBindings`], using the same symbol context.
///
/// Values are `IndexId`s in the accompanying type table, not element types or evaluated integers;
/// they can still be symbolic. Missing keys remain unsubstituted, and an empty map requests no
/// size substitution. Repeated witnesses must satisfy [`TypeTable::index_equals`], including when
/// the witnesses contain distinct runtime origins. Equality here does not solve arithmetic or
/// consult a runtime shape-check side table.
pub type MirShapeBindings = FxHashMap<Symbol, IndexId>;

/// Policy-parameter witnesses parallel to [`MirGenericBindings`], mapping each
/// formal `via` parameter symbol to its bound canonical policy word symbol.
pub type MirPolicyBindings = FxHashMap<Symbol, Symbol>;

/// Space-witness bindings parallel to [`MirGenericBindings`], mapping each
/// formal `space T` parameter `DefId` to its originating [`radix_types::SpaceRef`].
/// Kept separate from `MirGenericBindings` (which carries `point P` and ordinary
/// type parameters) and `MirShapeBindings` (which carries `size N` terms) so
/// domain witnesses, point types, and sizes can never be conflated.
pub type MirSpaceBindings = FxHashMap<radix_types::DefId, radix_types::SpaceRef>;

struct WitnessEnv<'a> {
    generic: &'a mut MirGenericBindings,
    shape: &'a mut MirShapeBindings,
    policy: Option<&'a mut MirPolicyBindings>,
    space: Option<&'a mut MirSpaceBindings>,
    space_param_defs: Option<&'a FxHashSet<radix_types::DefId>>,
}

struct InstantiateEnv<'a> {
    generic: &'a MirGenericBindings,
    shape: &'a MirShapeBindings,
    policy: Option<&'a MirPolicyBindings>,
    space: Option<&'a MirSpaceBindings>,
}

/// Substitution failure for a caller to report or, for missing metadata, explicitly defer.
///
/// Construction does not emit a diagnostic. The message distinguishes an unresolved type
/// parameter, a read-only metadata miss, and invalid concrete index arithmetic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirGenericError {
    /// Diagnostic text, also used verbatim by [`Self::is_missing_metadata`].
    pub message: String,
    /// Source byte range supplied by the caller for the substitution site.
    pub span: Span,
}

impl MirGenericError {
    /// Retain a caller-selected source span and message without validating or reporting either.
    pub fn new(span: Span, message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            span,
        }
    }

    /// Whether the message exactly matches [`MISSING_SEMANTIC_METADATA`].
    ///
    /// This allows a caller that can later intern metadata to distinguish a read-only lookup miss
    /// from other substitution failures. It is not a separate proof of type well-formedness.
    #[must_use]
    pub fn is_missing_metadata(&self) -> bool {
        self.message == MISSING_SEMANTIC_METADATA
    }
}

// ---------------------------------------------------------------------------
// Structural witness
// ---------------------------------------------------------------------------

/// Infer type witnesses from an expected signature type and an actual call-site type.
///
/// This wraps [`bind_generic_type_witness_with_shapes`] with a fresh shape-binding map whose
/// contents are discarded. Reuse `generic_bindings` across arguments and destinations to enforce
/// repeated type parameters; use the shape-aware entry point if size witnesses must persist.
/// Both types and all existing bindings must refer to `types`.
///
/// `true` means the witness walk accepted this pair, not that the types are generally assignable
/// or every parameter was inferred. In particular, a parameter-free expected type returns `true`
/// without comparing `actual`. `false` restores the incoming witnesses and emits no diagnostic.
/// Discarding the temporary shape map also means repeated size parameters are not checked across
/// separate calls to this wrapper; use the shape-aware entry point for that consistency check.
///
/// # Panics
/// Panics if a visited type or index handle is outside the supplied table.
pub fn bind_generic_type_witness(
    types: &TypeTable,
    expected: MirType,
    actual: MirType,
    generic_bindings: &mut MirGenericBindings,
) -> bool {
    let mut shape_bindings = MirShapeBindings::default();
    bind_generic_type_witness_with_shapes(
        types,
        expected,
        actual,
        generic_bindings,
        &mut shape_bindings,
    )
}

/// Infer type and size witnesses, preserving both maps for subsequent call-site positions.
///
/// Parameter symbols and all semantic/index handles must share the supplied table's context.
/// Parameters bind to actual nodes as supplied, even if symbolic; repeated bindings must compare
/// equal and are never replaced. Matching descends supported structural forms, normalizes nullable
/// carriers, and backtracks over equal-length unions. Remaining cases use semantic assignability;
/// the walk does not structurally infer witnesses for every constructor accepted by substitution.
/// Interval witnesses currently inspect only the element, not the step index.
///
/// A parameter-free expected type is accepted without comparison. Fallback index comparisons can
/// also accept runtime or inference terms in an actual index without static equality. Repeated
/// parameter bindings still require structural equality; the permissive fallback does not override
/// them. The caller must separately check runtime shape obligations; this function neither emits
/// nor validates those checks.
///
/// Returns `false` for incompatible witnesses, revisited aliases, or unavailable literal witnesses
/// needed to invert shape arithmetic. Expected and actual alias paths share one guard, so a shared
/// alias can be refused even without a cycle on either side. Failed compound matches, including speculative union and intersection
/// pairings, restore all incoming maps. `true` does not prove
/// completeness.
///
/// # Panics
/// Panics if a visited type or index handle is outside the supplied table.
pub fn bind_generic_type_witness_with_shapes(
    types: &TypeTable,
    expected: MirType,
    actual: MirType,
    generic_bindings: &mut MirGenericBindings,
    shape_bindings: &mut MirShapeBindings,
) -> bool {
    bind_generic_type_witness_inner(
        types,
        expected,
        actual,
        &mut WitnessEnv {
            generic: generic_bindings,
            shape: shape_bindings,
            policy: None,
            space: None,
            space_param_defs: None,
        },
    )
}

/// Bind type, size, and `via` policy witnesses by structurally walking `expected` against `actual`.
pub fn bind_generic_type_witness_with_policies(
    types: &TypeTable,
    expected: MirType,
    actual: MirType,
    generic_bindings: &mut MirGenericBindings,
    shape_bindings: &mut MirShapeBindings,
    policy_bindings: &mut MirPolicyBindings,
) -> bool {
    bind_generic_type_witness_inner(
        types,
        expected,
        actual,
        &mut WitnessEnv {
            generic: generic_bindings,
            shape: shape_bindings,
            policy: Some(policy_bindings),
            space: None,
            space_param_defs: None,
        },
    )
}

/// Bind `point P` / type parameters, `size N` terms, and `space T` domain witnesses
/// independently, preserving each witness's originating [`radix_types::SpaceRef`].
/// `space_param_defs` identifies which `SpaceRef::Named(def_id)` nodes denote formal
/// `space T` witness parameters rather than concrete spaces.
pub fn bind_generic_type_witness_with_space_witnesses(
    types: &TypeTable,
    expected: MirType,
    actual: MirType,
    space_param_defs: &FxHashSet<radix_types::DefId>,
    generic_bindings: &mut MirGenericBindings,
    shape_bindings: &mut MirShapeBindings,
    space_bindings: &mut MirSpaceBindings,
) -> bool {
    bind_generic_type_witness_inner(
        types,
        expected,
        actual,
        &mut WitnessEnv {
            generic: generic_bindings,
            shape: shape_bindings,
            policy: None,
            space: Some(space_bindings),
            space_param_defs: Some(space_param_defs),
        },
    )
}

fn bind_generic_type_witness_inner(
    types: &TypeTable,
    expected: MirType,
    actual: MirType,
    env: &mut WitnessEnv<'_>,
) -> bool {
    // Nongeneric compatibility belongs to the caller's ordinary type checks; this walk exists
    // to infer witnesses, not to replace assignability validation at the call boundary.
    let has_space_param = env
        .space_param_defs
        .is_some_and(|defs| type_contains_space_param(types, expected.semantic_id(), defs));
    if !type_contains_param(types, expected.semantic_id()) && !has_space_param {
        return true;
    }
    let before = (
        env.generic.clone(),
        env.shape.clone(),
        env.policy.as_deref().cloned(),
        env.space.as_deref().cloned(),
    );
    let matched = try_bind_generic_type_witness(
        types,
        expected.semantic_id(),
        actual.semantic_id(),
        env,
        &mut FxHashSet::default(),
    );
    if !matched {
        *env.generic = before.0;
        *env.shape = before.1;
        if let (Some(policy), Some(saved)) = (env.policy.as_deref_mut(), before.2) {
            *policy = saved;
        }
        if let (Some(space), Some(saved)) = (env.space.as_deref_mut(), before.3) {
            *space = saved;
        }
    }
    matched
}

/// Structural witness walk with path-local alias cycle detection.
///
/// Remove aliases from `seen` on return so sibling positions can share a type, such as the two
/// arguments of `map<T, T>`. A parameter binds before actual-side alias peeling to preserve the
/// actual semantic identity. Peeling precedes nullable normalization so this walk controls alias
/// traversal and rejects a repeated alias on the current resolution path. Both sides share `seen`:
/// an alias reached from the actual side while resolving the same expected alias is also refused,
/// even if neither side alone contains a cycle.
fn try_bind_generic_type_witness(
    types: &TypeTable,
    expected: TypeId,
    actual: TypeId,
    env: &mut WitnessEnv<'_>,
    seen: &mut FxHashSet<TypeId>,
) -> bool {
    // Param binds to the actual TypeId as-is, including when actual is Alias.
    // That precedence must stay above Alias peeling on the actual side.
    if let Type::Param(sym) = types.get(expected) {
        return bind_type_param(types, *sym, actual, env.generic);
    }

    if let Type::Alias(_, inner) = types.get(expected) {
        if !seen.insert(expected) {
            return false;
        }
        let inner = *inner;
        let ok = try_bind_generic_type_witness(types, inner, actual, env, seen);
        seen.remove(&expected);
        return ok;
    }

    if let Type::Alias(_, inner) = types.get(actual) {
        if !seen.insert(actual) {
            return false;
        }
        let inner = *inner;
        let ok = try_bind_generic_type_witness(types, expected, inner, env, seen);
        seen.remove(&actual);
        return ok;
    }

    // Normalize nullable carriers so Option<T>, a two-arm nullable union, and a non-null payload
    // flowing into a nullable expectation share witness inference.
    if let Some(expected_inner) = types.nullable_inner(expected) {
        if let Some(actual_inner) = types.nullable_inner(actual) {
            return try_bind_generic_type_witness(types, expected_inner, actual_inner, env, seen);
        }
        if !matches!(
            types.get(actual),
            Type::Primitive(radix_types::Primitive::None)
        ) {
            return try_bind_generic_type_witness(types, expected_inner, actual, env, seen);
        }
    }

    match (types.get(expected), types.get(actual)) {
        (
            Type::Heap {
                element: a,
                capacity: ca,
                direction: da,
            },
            Type::Heap {
                element: b,
                capacity: cb,
                direction: db,
            },
        ) => {
            da == db
                && match (ca, cb) {
                    (None, None) => true,
                    (Some(ca), Some(cb)) => try_bind_index_witness(types, *ca, *cb, env.shape),
                    _ => false,
                }
                && try_bind_generic_type_witness(types, *a, *b, env, seen)
        }
        (Type::Array(expected_inner), Type::Array(actual_inner))
        | (Type::Set(expected_inner), Type::Set(actual_inner))
        | (Type::Promise(expected_inner), Type::Promise(actual_inner))
        | (Type::Cursor(expected_inner), Type::Cursor(actual_inner))
        | (Type::Queue(expected_inner), Type::Queue(actual_inner))
        | (Type::Stack(expected_inner), Type::Stack(actual_inner))
        | (Type::Range(expected_inner, _), Type::Range(actual_inner, _))
        | (Type::Option(expected_inner), Type::Option(actual_inner))
        | (Type::Complex(expected_inner), Type::Complex(actual_inner)) => {
            try_bind_generic_type_witness(types, *expected_inner, *actual_inner, env, seen)
        }
        (Type::PromiseFailable(success, _), Type::Promise(actual)) => {
            // Infallible arguments widen to any alternate channel and do
            // not overwrite the semantic checker's chosen error witness.
            try_bind_generic_type_witness(types, *success, *actual, env, seen)
        }
        (
            Type::PromiseFailable(success, error),
            Type::PromiseFailable(actual_success, actual_error),
        ) => {
            try_bind_generic_type_witness(types, *success, *actual_success, env, seen)
                && try_bind_generic_type_witness(types, *error, *actual_error, env, seen)
        }
        (
            Type::Tensor(expected_inner, expected_shape),
            Type::Tensor(actual_inner, actual_shape),
        )
        | (
            Type::Vector(expected_inner, expected_shape),
            Type::Vector(actual_inner, actual_shape),
        )
        | (
            Type::Matrix(expected_inner, expected_shape),
            Type::Matrix(actual_inner, actual_shape),
        )
        | (
            Type::Sparse(expected_inner, expected_shape),
            Type::Sparse(actual_inner, actual_shape),
        ) => {
            try_bind_index_witness(types, *expected_shape, *actual_shape, env.shape)
                && try_bind_generic_type_witness(types, *expected_inner, *actual_inner, env, seen)
        }
        (
            Type::BoundedBytes {
                capacity: expected_capacity,
            },
            Type::BoundedBytes {
                capacity: actual_capacity,
            },
        ) => try_bind_index_witness(types, *expected_capacity, *actual_capacity, env.shape),
        (
            Type::BoundedArray {
                element: expected_element,
                capacity: expected_capacity,
            },
            Type::BoundedBytes {
                capacity: actual_capacity,
            },
        ) => {
            let Some(byte_element) = types.find_equal(&Type::Bits(BitsWidth::B8)) else {
                return false;
            };
            try_bind_generic_type_witness(types, *expected_element, byte_element, env, seen)
                && try_bind_index_witness(types, *expected_capacity, *actual_capacity, env.shape)
        }
        (Type::BoundedString { capacity: expected }, Type::BoundedString { capacity: actual })
        | (Type::BoundedAscii { capacity: expected }, Type::BoundedAscii { capacity: actual }) => {
            try_bind_index_witness(types, *expected, *actual, env.shape)
        }
        (
            Type::Pages {
                count: expected_count,
            },
            Type::Pages {
                count: actual_count,
            },
        ) => try_bind_index_witness(types, *expected_count, *actual_count, env.shape),
        (
            Type::SymbolicFloat {
                sign: es,
                exp: ee,
                mant: em,
            },
            Type::SymbolicFloat {
                sign: as_,
                exp: ae,
                mant: am,
            },
        ) => {
            try_bind_index_witness(types, *es, *as_, env.shape)
                && try_bind_index_witness(types, *ee, *ae, env.shape)
                && try_bind_index_witness(types, *em, *am, env.shape)
        }
        (
            Type::SymbolicFloat {
                sign: es,
                exp: ee,
                mant: em,
            },
            Type::SizedNumeric(radix_types::Primitive::Float, width),
        ) => {
            let Some(fmt) = width.float_format() else {
                return false;
            };
            try_bind_index_literal(types, *es, u64::from(fmt.sign_bits()), env.shape)
                && try_bind_index_literal(types, *ee, u64::from(fmt.exp_bits()), env.shape)
                && try_bind_index_literal(types, *em, u64::from(fmt.mant_bits()), env.shape)
        }
        (
            Type::SymbolicFloat {
                sign: es,
                exp: ee,
                mant: em,
            },
            Type::Primitive(radix_types::Primitive::Float),
        ) => {
            let fmt = radix_types::FloatFormat::F64;
            try_bind_index_literal(types, *es, u64::from(fmt.sign_bits()), env.shape)
                && try_bind_index_literal(types, *ee, u64::from(fmt.exp_bits()), env.shape)
                && try_bind_index_literal(types, *em, u64::from(fmt.mant_bits()), env.shape)
        }
        (Type::SymbolicSigned { width: ew }, Type::SymbolicSigned { width: aw })
        | (Type::SymbolicUnsigned { width: ew }, Type::SymbolicUnsigned { width: aw })
        | (Type::SymbolicBits { width: ew }, Type::SymbolicBits { width: aw }) => {
            try_bind_index_witness(types, *ew, *aw, env.shape)
        }
        (Type::SymbolicBits { width: ew }, Type::Bits(width)) => {
            try_bind_index_literal(types, *ew, u64::from(width.bits()), env.shape)
        }
        (
            Type::SymbolicSigned { width: ew },
            Type::SizedNumeric(radix_types::Primitive::Int, width),
        ) => width
            .is_signed_int()
            .then(|| width.int_bit_width())
            .flatten()
            .is_some_and(|bits| try_bind_index_literal(types, *ew, u64::from(bits), env.shape)),
        (
            Type::SymbolicUnsigned { width: ew },
            Type::SizedNumeric(radix_types::Primitive::Int, width),
        ) => width
            .is_unsigned_int()
            .then(|| width.int_bit_width())
            .flatten()
            .is_some_and(|bits| try_bind_index_literal(types, *ew, u64::from(bits), env.shape)),
        (
            Type::SymbolicSigned { width: ew },
            Type::Primitive(radix_types::Primitive::Int | radix_types::Primitive::Signed),
        )
        | (
            Type::SymbolicUnsigned { width: ew },
            Type::Primitive(radix_types::Primitive::Unsigned),
        ) => try_bind_index_literal(types, *ew, 64, env.shape),
        (
            Type::SymbolicDecimal {
                width: ew,
                scale: es,
            },
            Type::SymbolicDecimal {
                width: aw,
                scale: as_,
            },
        ) => {
            try_bind_index_witness(types, *ew, *aw, env.shape)
                && try_bind_index_witness(types, *es, *as_, env.shape)
        }
        (
            Type::SymbolicDecimal {
                width: ew,
                scale: es,
            },
            Type::SizedNumeric(radix_types::Primitive::Int, width),
        ) => {
            let Some(fmt) = width.decimal_format() else {
                return false;
            };
            try_bind_index_literal(types, *ew, u64::from(fmt.bits()), env.shape)
                && try_bind_index_literal(types, *es, u64::from(fmt.scale()), env.shape)
        }
        (
            Type::SymbolicDecimal {
                width: ew,
                scale: es,
            },
            Type::Primitive(radix_types::Primitive::Decimal),
        ) => {
            let fmt = radix_types::DecimalFormat::D64;
            try_bind_index_literal(types, *ew, u64::from(fmt.bits()), env.shape)
                && try_bind_index_literal(types, *es, u64::from(fmt.scale()), env.shape)
        }
        (
            Type::BoundedArray {
                element: expected_element,
                capacity: expected_capacity,
            },
            Type::BoundedArray {
                element: actual_element,
                capacity: actual_capacity,
            },
        )
        | (
            Type::BoundedQueue {
                element: expected_element,
                capacity: expected_capacity,
            },
            Type::BoundedQueue {
                element: actual_element,
                capacity: actual_capacity,
            },
        )
        | (
            Type::BoundedStack {
                element: expected_element,
                capacity: expected_capacity,
            },
            Type::BoundedStack {
                element: actual_element,
                capacity: actual_capacity,
            },
        ) => {
            try_bind_index_witness(types, *expected_capacity, *actual_capacity, env.shape)
                && try_bind_generic_type_witness(
                    types,
                    *expected_element,
                    *actual_element,
                    env,
                    seen,
                )
        }
        (
            Type::RangedArray {
                element: expected_element,
                min: expected_min,
                max: expected_max,
            },
            Type::RangedArray {
                element: actual_element,
                min: actual_min,
                max: actual_max,
            },
        ) => {
            expected_min == actual_min
                && expected_max == actual_max
                && try_bind_generic_type_witness(
                    types,
                    *expected_element,
                    *actual_element,
                    env,
                    seen,
                )
        }
        (Type::Map(expected_key, expected_value), Type::Map(actual_key, actual_value))
        | (
            Type::AsyncCursor(expected_key, expected_value),
            Type::AsyncCursor(actual_key, actual_value),
        )
        | (Type::Ledger(expected_key, expected_value), Type::Ledger(actual_key, actual_value)) => {
            try_bind_generic_type_witness(types, *expected_key, *actual_key, env, seen)
                && try_bind_generic_type_witness(types, *expected_value, *actual_value, env, seen)
        }
        (Type::Tuple(expected_elements), Type::Tuple(actual_elements)) => {
            expected_elements.len() == actual_elements.len()
                && expected_elements.iter().zip(actual_elements.iter()).all(
                    |(expected_element, actual_element)| {
                        try_bind_generic_type_witness(
                            types,
                            *expected_element,
                            *actual_element,
                            env,
                            seen,
                        )
                    },
                )
        }
        (Type::Ref(expected_mode, expected_inner), Type::Ref(actual_mode, actual_inner))
            if expected_mode == actual_mode =>
        {
            try_bind_generic_type_witness(types, *expected_inner, *actual_inner, env, seen)
        }
        (Type::Applied(expected_base, expected_args), Type::Applied(actual_base, actual_args)) => {
            expected_args.len() == actual_args.len()
                && try_bind_generic_type_witness(types, *expected_base, *actual_base, env, seen)
                && expected_args
                    .iter()
                    .zip(actual_args.iter())
                    .all(
                        |(expected_arg, actual_arg)| match (expected_arg, actual_arg) {
                            (
                                radix_types::AppliedArg::Type(expected),
                                radix_types::AppliedArg::Type(actual),
                            ) => {
                                try_bind_generic_type_witness(types, *expected, *actual, env, seen)
                            }
                            (
                                radix_types::AppliedArg::Size(expected),
                                radix_types::AppliedArg::Size(actual),
                            ) => try_bind_index_witness(types, *expected, *actual, env.shape),
                            (
                                radix_types::AppliedArg::Policy(expected),
                                radix_types::AppliedArg::Policy(actual),
                            ) => bind_policy_arg(*expected, *actual, env.policy.as_deref_mut()),
                            // A size or policy argument cannot stand in for another sort.
                            _ => false,
                        },
                    )
        }
        (Type::Record(expected_fields), Type::Record(actual_fields)) => {
            expected_fields.len() == actual_fields.len()
                && expected_fields.iter().all(|(name, expected)| {
                    actual_fields.get(name).is_some_and(|actual| {
                        try_bind_generic_type_witness(types, *expected, *actual, env, seen)
                    })
                })
        }
        (Type::Union(expected_members), Type::Union(actual_members)) => {
            try_bind_union_members(types, expected_members, actual_members, env, seen)
        }
        (Type::Intersection(expected_members), _) => {
            try_bind_intersection_witness(types, expected_members, actual, env, seen)
                || types.is_assignable(actual, expected)
        }
        (Type::Func(expected_sig), Type::Func(actual_sig)) => {
            try_bind_function_signature(types, expected_sig, actual_sig, env, seen)
        }
        (Type::Space(expected_def), Type::Space(actual_def)) => try_bind_space_witness(
            types,
            &radix_types::SpaceRef::Named(*expected_def),
            &radix_types::SpaceRef::Named(*actual_def),
            env,
            seen,
        ),
        (Type::Point(expected_space), Type::Point(actual_space)) => {
            try_bind_space_witness(types, expected_space, actual_space, env, seen)
        }
        (
            Type::Field {
                domain: expected_domain,
                element: expected_elem,
                layout: expected_layout,
            },
            Type::Field {
                domain: actual_domain,
                element: actual_elem,
                layout: actual_layout,
            },
        ) => {
            expected_layout == actual_layout
                && try_bind_space_witness(types, expected_domain, actual_domain, env, seen)
                && try_bind_generic_type_witness(types, *expected_elem, *actual_elem, env, seen)
        }
        // Remaining constructors do not infer parameters here. Preserve the semantic table's
        // directional compatibility rules rather than requiring identical arena handles.
        _ => types.is_assignable(actual, expected),
    }
}

fn try_bind_space_witness(
    types: &TypeTable,
    expected: &radix_types::SpaceRef,
    actual: &radix_types::SpaceRef,
    env: &mut WitnessEnv<'_>,
    seen: &mut FxHashSet<TypeId>,
) -> bool {
    use radix_types::{AppliedArg, SpaceRef};
    match (expected, actual) {
        (SpaceRef::Named(def_id), actual_ref)
            if env
                .space_param_defs
                .is_some_and(|defs| defs.contains(def_id)) =>
        {
            let Some(bindings) = env.space.as_deref_mut() else {
                return false;
            };
            if let Some(bound) = bindings.get(def_id) {
                types.space_refs_equal(bound, actual_ref)
            } else {
                bindings.insert(*def_id, actual_ref.clone());
                true
            }
        }
        (
            SpaceRef::Specialize { base: eb, args: ea },
            SpaceRef::Specialize { base: ab, args: aa },
        ) => {
            ea.len() == aa.len()
                && try_bind_space_witness(types, eb, ab, env, seen)
                && ea.iter().zip(aa.iter()).all(|(e, a)| match (e, a) {
                    (AppliedArg::Type(et), AppliedArg::Type(at)) => {
                        try_bind_generic_type_witness(types, *et, *at, env, seen)
                    }
                    (AppliedArg::Size(es), AppliedArg::Size(as_)) => {
                        try_bind_index_witness(types, *es, *as_, env.shape)
                    }
                    (AppliedArg::Policy(ep), AppliedArg::Policy(ap)) => {
                        bind_policy_arg(*ep, *ap, env.policy.as_deref_mut())
                    }
                    _ => false,
                })
        }
        (
            SpaceRef::Refine { base: eb, span: es },
            SpaceRef::Refine {
                base: ab,
                span: as_,
            },
        )
        | (
            SpaceRef::Apply { base: eb, span: es },
            SpaceRef::Apply {
                base: ab,
                span: as_,
            },
        ) => es == as_ && try_bind_space_witness(types, eb, ab, env, seen),
        (
            SpaceRef::Mapping {
                domain: ed,
                codomain: ec,
            },
            SpaceRef::Mapping {
                domain: ad,
                codomain: ac,
            },
        ) => {
            try_bind_space_witness(types, ed, ad, env, seen)
                && try_bind_space_witness(types, ec, ac, env, seen)
        }
        (
            SpaceRef::Binary {
                left: el,
                op: eop,
                right: er,
            },
            SpaceRef::Binary {
                left: al,
                op: aop,
                right: ar,
            },
        ) => {
            eop == aop
                && try_bind_space_witness(types, el, al, env, seen)
                && try_bind_space_witness(types, er, ar, env, seen)
        }
        (
            SpaceRef::Binder {
                op: eop,
                domain: ed,
                body: eb,
                span: es,
            },
            SpaceRef::Binder {
                op: aop,
                domain: ad,
                body: ab,
                span: as_,
            },
        ) => {
            eop == aop
                && es == as_
                && try_bind_space_witness(types, ed, ad, env, seen)
                && try_bind_space_witness(types, eb, ab, env, seen)
        }
        (
            SpaceRef::Relation {
                left: el,
                right: er,
            },
            SpaceRef::Relation {
                left: al,
                right: ar,
            },
        ) => {
            try_bind_space_witness(types, el, al, env, seen)
                && try_bind_space_witness(types, er, ar, env, seen)
        }
        _ => types.space_refs_equal(expected, actual),
    }
}

fn type_contains_space_param(
    types: &TypeTable,
    ty: TypeId,
    space_param_defs: &FxHashSet<radix_types::DefId>,
) -> bool {
    if space_param_defs.is_empty() {
        return false;
    }
    fn space_contains(space: &radix_types::SpaceRef, defs: &FxHashSet<radix_types::DefId>) -> bool {
        match space {
            radix_types::SpaceRef::Named(def_id) => defs.contains(def_id),
            radix_types::SpaceRef::Specialize { base, .. }
            | radix_types::SpaceRef::Refine { base, .. }
            | radix_types::SpaceRef::Apply { base, .. } => space_contains(base, defs),
            radix_types::SpaceRef::Mapping {
                domain: left,
                codomain: right,
            }
            | radix_types::SpaceRef::Binder {
                domain: left,
                body: right,
                ..
            }
            | radix_types::SpaceRef::Binary { left, right, .. }
            | radix_types::SpaceRef::Relation { left, right } => {
                space_contains(left, defs) || space_contains(right, defs)
            }
        }
    }
    fn inner(
        types: &TypeTable,
        ty: TypeId,
        defs: &FxHashSet<radix_types::DefId>,
        seen: &mut FxHashSet<TypeId>,
    ) -> bool {
        if !seen.insert(ty) {
            return false;
        }
        match types.get(ty) {
            Type::Space(def_id) => defs.contains(def_id),
            Type::Point(space) => space_contains(space, defs),
            Type::Field {
                domain, element, ..
            } => space_contains(domain, defs) || inner(types, *element, defs, seen),
            Type::Alias(_, t)
            | Type::Ref(_, t)
            | Type::Option(t)
            | Type::Array(t)
            | Type::Queue(t)
            | Type::Stack(t)
            | Type::Set(t)
            | Type::Promise(t)
            | Type::Cursor(t)
            | Type::Atomic(t)
            | Type::BoundedArray { element: t, .. }
            | Type::RangedArray { element: t, .. }
            | Type::BoundedQueue { element: t, .. }
            | Type::BoundedStack { element: t, .. }
            | Type::Heap { element: t, .. } => inner(types, *t, defs, seen),
            Type::Tuple(items) | Type::Union(items) | Type::Intersection(items) => {
                items.iter().any(|item| inner(types, *item, defs, seen))
            }
            Type::Map(k, v)
            | Type::Ledger(k, v)
            | Type::PromiseFailable(k, v)
            | Type::AsyncCursor(k, v) => {
                inner(types, *k, defs, seen) || inner(types, *v, defs, seen)
            }
            Type::Func(sig) => {
                sig.params.iter().any(|p| inner(types, p.ty, defs, seen))
                    || inner(types, sig.ret, defs, seen)
                    || sig.err.is_some_and(|e| inner(types, e, defs, seen))
            }
            _ => false,
        }
    }
    inner(types, ty, space_param_defs, &mut FxHashSet::default())
}

fn bind_policy_arg(
    expected: radix_types::GenericPolicyArg,
    actual: radix_types::GenericPolicyArg,
    policy_bindings: Option<&mut MirPolicyBindings>,
) -> bool {
    match (expected, actual) {
        (
            radix_types::GenericPolicyArg::Policy(expected_sym),
            radix_types::GenericPolicyArg::Policy(actual_sym),
        ) => expected_sym == actual_sym,
        (
            radix_types::GenericPolicyArg::Param(param),
            radix_types::GenericPolicyArg::Policy(actual_sym)
            | radix_types::GenericPolicyArg::Param(actual_sym),
        ) => {
            let Some(bindings) = policy_bindings else {
                return true;
            };
            if let Some(&bound) = bindings.get(&param) {
                bound == actual_sym
            } else {
                bindings.insert(param, actual_sym);
                true
            }
        }
        _ => false,
    }
}

/// Mirror semantic intersection inference: consume identical concrete members first,
/// then pair the remaining members in order. A nominal source binds each direct
/// parameter to the whole source, as in `unify_into_destination_intersection`.
/// Failed inference must not leak witnesses into the assignability fallback.
fn try_bind_intersection_witness(
    types: &TypeTable,
    expected_members: &[TypeId],
    actual: TypeId,
    env: &mut WitnessEnv<'_>,
    seen: &mut FxHashSet<TypeId>,
) -> bool {
    let generic_before = env.generic.clone();
    let shape_before = env.shape.clone();
    let policy_before = env.policy.as_deref().cloned();
    let space_before = env.space.as_deref().cloned();
    let ok = if let Type::Intersection(actual_members) = types.get(actual) {
        if expected_members.len() != actual_members.len() {
            false
        } else {
            let mut remaining = actual_members.clone();
            let mut open = Vec::new();
            for &member in expected_members {
                // `unify_intersection_members` resolves earlier holes before
                // choosing pairs. A seeded T in T ∩ U is no longer an open slot.
                let fixed = match types.get(member) {
                    Type::Param(name) => env.generic.get(name).map(|ty| ty.semantic_id()),
                    _ => Some(member),
                };
                if let Some(fixed) = fixed
                    && let Some(index) = remaining
                        .iter()
                        .position(|&candidate| types.equals(candidate, fixed))
                {
                    remaining.remove(index);
                } else {
                    open.push(member);
                }
            }
            open.into_iter().zip(remaining).all(|(expected, actual)| {
                try_bind_generic_type_witness(types, expected, actual, env, seen)
            })
        }
    } else {
        // `unify_into_destination_intersection` assigns the same source to
        // every member. Concrete conformance was checked there, but another
        // member can itself infer witnesses (e.g. T ∩ record<value: U>).
        expected_members
            .iter()
            .any(|&member| matches!(types.get(member), Type::Param(_)))
            && expected_members.iter().all(|&member| {
                !type_contains_param(types, member)
                    || try_bind_generic_type_witness(types, member, actual, env, seen)
            })
    };
    if !ok {
        *env.generic = generic_before;
        *env.shape = shape_before;
        if let (Some(policy), Some(before)) = (env.policy.as_deref_mut(), policy_before) {
            *policy = before;
        }
        if let (Some(space), Some(before)) = (env.space.as_deref_mut(), space_before) {
            *space = before;
        }
    }
    ok
}

/// Bind a type parameter without overwriting an earlier witness.
///
/// Insert-only mutation lets union backtracking undo a failed candidate by removing new keys;
/// comparing semantic equality also permits equal types with different arena identities.
fn bind_type_param(
    types: &TypeTable,
    param: Symbol,
    actual: TypeId,
    generic_bindings: &mut MirGenericBindings,
) -> bool {
    let actual = MirType::semantic(actual);
    if let Some(bound) = generic_bindings.get(&param).copied() {
        types.equals(bound.semantic_id(), actual.semantic_id())
    } else {
        generic_bindings.insert(param, actual);
        true
    }
}

/// Detect index terms whose equality may require a separate runtime shape obligation.
///
/// Inference holes are accepted here alongside runtime origins; this is a permissive witness
/// rule, not evidence that either kind of term has a concrete extent.
fn index_contains_runtime(types: &TypeTable, index: IndexId) -> bool {
    match types.get_index(index) {
        IndexExpr::Runtime(_) | IndexExpr::Infer(_) => true,
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            index_contains_runtime(types, *base)
        }
        IndexExpr::Divide { numerator, .. } => index_contains_runtime(types, *numerator),
        IndexExpr::Tuple(items) => items
            .iter()
            .any(|item| index_contains_runtime(types, *item)),
        _ => false,
    }
}

/// Match shape structure, solving the supported single-parameter affine/division forms.
///
/// Literal inversion needs an already-interned natural witness because binding is read-only;
/// arithmetic failure or a missing literal refuses that candidate rather than allocating one.
/// Tuple dimensions are positional. The fallback accepts runtime-origin actual terms, leaving
/// their equality obligation to the caller. Earlier insertions are not rolled back here.
fn try_bind_index_witness(
    types: &TypeTable,
    expected: IndexId,
    actual: IndexId,
    shape_bindings: &mut MirShapeBindings,
) -> bool {
    if let IndexExpr::Param(sym) = types.get_index(expected) {
        return bind_shape_param(types, *sym, actual, shape_bindings);
    }
    match (types.get_index(expected), types.get_index(actual)) {
        (
            IndexExpr::Affine { base, offset },
            IndexExpr::Affine {
                base: actual_base,
                offset: actual_offset,
            },
        ) if offset == actual_offset => {
            try_bind_index_witness(types, *base, *actual_base, shape_bindings)
        }
        (IndexExpr::Affine { base, offset }, IndexExpr::Literal(value)) => {
            let IndexExpr::Param(parameter) = types.get_index(*base) else {
                return false;
            };
            let Some(base_value) = i128::from(*value)
                .checked_sub(*offset)
                .and_then(|value| u64::try_from(value).ok())
            else {
                return false;
            };
            let Some(witness) = existing_literal_index(types, base_value) else {
                return false;
            };
            bind_shape_param(types, *parameter, witness, shape_bindings)
        }
        (
            IndexExpr::Scale { base, factor },
            IndexExpr::Scale {
                base: actual_base,
                factor: actual_factor,
            },
        ) if factor == actual_factor && *factor != 0 => {
            try_bind_index_witness(types, *base, *actual_base, shape_bindings)
        }
        (IndexExpr::Scale { base, factor }, IndexExpr::Literal(value))
            if *factor != 0 && *value % *factor == 0 =>
        {
            let IndexExpr::Param(parameter) = types.get_index(*base) else {
                return false;
            };
            let Some(witness) = existing_literal_index(types, *value / *factor) else {
                return false;
            };
            bind_shape_param(types, *parameter, witness, shape_bindings)
        }
        (
            IndexExpr::Divide { numerator, divisor },
            IndexExpr::Divide {
                numerator: actual_numerator,
                divisor: actual_divisor,
            },
        ) if divisor == actual_divisor && *divisor != 0 => {
            try_bind_index_witness(types, *numerator, *actual_numerator, shape_bindings)
        }
        (IndexExpr::Divide { numerator, divisor }, IndexExpr::Literal(value)) if *divisor != 0 => {
            let IndexExpr::Param(parameter) = types.get_index(*numerator) else {
                return false;
            };
            let Some(numerator_value) = value.checked_mul(*divisor) else {
                return false;
            };
            let Some(witness) = existing_literal_index(types, numerator_value) else {
                return false;
            };
            bind_shape_param(types, *parameter, witness, shape_bindings)
        }
        (IndexExpr::Tuple(expected_dims), IndexExpr::Tuple(actual_dims)) => {
            expected_dims.len() == actual_dims.len()
                && expected_dims
                    .iter()
                    .zip(actual_dims.iter())
                    .all(|(expected_dim, actual_dim)| {
                        try_bind_index_witness(types, *expected_dim, *actual_dim, shape_bindings)
                    })
        }
        (IndexExpr::Add { .. } | IndexExpr::Subtract { .. }, _) => {
            match (
                eval_index_with_bindings(types, expected, shape_bindings),
                eval_index_with_bindings(types, actual, shape_bindings),
            ) {
                (Some(lhs), Some(rhs)) => lhs == rhs,
                // Multi-parameter additive/subtractive extents (such as `A + B`) cannot be
                // uniquely inverted from a concrete literal before explicit `<size ...>` args
                // are bound; match `try_bind_index_literal` and defer concrete checking to
                // specialization.
                (None, _) => true,
                _ => types.index_equals(expected, actual) || index_contains_runtime(types, actual),
            }
        }
        _ => {
            // Structural equality first, then concrete evaluation under any already-bound
            // shape parameters (such as `A + B` under `<size 40, size 24>`). A pair whose
            // caller-side axis is runtime-origin carries its equality in the emitted runtime
            // shape check (store/call obligation), so binding accepts it.
            types.index_equals(expected, actual)
                || index_contains_runtime(types, actual)
                || matches!(
                    (
                        eval_index_with_bindings(types, expected, shape_bindings),
                        eval_index_with_bindings(types, actual, shape_bindings),
                    ),
                    (Some(lhs), Some(rhs)) if lhs == rhs
                )
        }
    }
}

/// Find the first literal with this value in arena order, without creating a missing witness.
fn existing_literal_index(types: &TypeTable, value: u64) -> Option<IndexId> {
    (0..types.index_count()).find_map(|ordinal| {
        let id = u32::try_from(ordinal).ok().map(IndexId)?;
        matches!(types.get_index(id), IndexExpr::Literal(found) if *found == value).then_some(id)
    })
}

/// Bind a shape parameter to the supplied index node, which may still be symbolic.
///
/// Insert-only: when `param` is already bound, compares for structural index equality and never
/// overwrites. This mirrors `bind_type_param` so union backtracking can roll back by removing newly
/// inserted keys with `undo_bindings_to`.
fn bind_shape_param(
    types: &TypeTable,
    param: Symbol,
    actual: IndexId,
    shape_bindings: &mut MirShapeBindings,
) -> bool {
    if let Some(bound) = shape_bindings.get(&param).copied() {
        types.index_equals(bound, actual)
    } else {
        shape_bindings.insert(param, actual);
        true
    }
}

/// Evaluate an index using the current shape witnesses, if it is concrete and valid.
fn eval_index_with_bindings(
    types: &TypeTable,
    index_id: IndexId,
    shape_bindings: &MirShapeBindings,
) -> Option<u64> {
    match types.get_index(index_id) {
        IndexExpr::Literal(value) => Some(*value),
        IndexExpr::Param(sym) => {
            let bound = shape_bindings.get(sym).copied()?;
            eval_index_with_bindings(types, bound, shape_bindings)
        }
        IndexExpr::Affine { base, offset } => {
            let base = i128::from(eval_index_with_bindings(types, *base, shape_bindings)?);
            u64::try_from(base.checked_add(*offset)?).ok()
        }
        IndexExpr::Add { lhs, rhs } => {
            let lhs = eval_index_with_bindings(types, *lhs, shape_bindings)?;
            let rhs = eval_index_with_bindings(types, *rhs, shape_bindings)?;
            lhs.checked_add(rhs)
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let lhs = eval_index_with_bindings(types, *lhs, shape_bindings)?;
            let rhs = eval_index_with_bindings(types, *rhs, shape_bindings)?;
            lhs.checked_sub(rhs)
        }
        IndexExpr::Scale { base, factor } => {
            let base = eval_index_with_bindings(types, *base, shape_bindings)?;
            base.checked_mul(*factor)
        }
        IndexExpr::Divide { numerator, divisor } if *divisor > 0 => {
            let numerator = eval_index_with_bindings(types, *numerator, shape_bindings)?;
            (numerator % *divisor == 0).then_some(numerator / *divisor)
        }
        _ => None,
    }
}

fn try_bind_index_literal(
    types: &TypeTable,
    expected: IndexId,
    value: u64,
    shape_bindings: &mut MirShapeBindings,
) -> bool {
    match types.get_index(expected) {
        IndexExpr::Literal(lit) => *lit == value,
        IndexExpr::Param(sym) => {
            if let Some(bound) = shape_bindings.get(sym).copied() {
                matches!(types.get_index(bound), IndexExpr::Literal(lit) if *lit == value)
            } else {
                if let Some(witness) = existing_literal_index(types, value) {
                    shape_bindings.insert(*sym, witness);
                }
                true
            }
        }
        IndexExpr::Scale { base, factor } if *factor > 0 => {
            if value % *factor != 0 {
                return false;
            }
            try_bind_index_literal(types, *base, value / *factor, shape_bindings)
        }
        IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Divide { .. } => {
            match eval_index_with_bindings(types, expected, shape_bindings) {
                Some(evaluated) => evaluated == value,
                None => true,
            }
        }
        IndexExpr::Infer(_) => true,
        _ => false,
    }
}

/// Require a one-to-one union-member pairing without assuming a common member order.
///
/// Length equality prevents the backtracker from accepting a proper subset of the actual union.
fn try_bind_union_members(
    types: &TypeTable,
    expected_members: &[TypeId],
    actual_members: &[TypeId],
    env: &mut WitnessEnv<'_>,
    seen: &mut FxHashSet<TypeId>,
) -> bool {
    if expected_members.len() != actual_members.len() {
        return false;
    }

    let mut matched = vec![false; actual_members.len()];
    try_bind_union_member_at(
        types,
        0,
        expected_members,
        actual_members,
        &mut matched,
        env,
        seen,
    )
}

#[allow(clippy::too_many_arguments)]
fn try_bind_union_member_at(
    types: &TypeTable,
    index: usize,
    expected_members: &[TypeId],
    actual_members: &[TypeId],
    matched: &mut [bool],
    env: &mut WitnessEnv<'_>,
    seen: &mut FxHashSet<TypeId>,
) -> bool {
    let Some(expected) = expected_members.get(index).copied() else {
        return true;
    };

    // Every failed candidate rolls back to the same insert-only baseline.
    let keys_before: FxHashSet<Symbol> = env.generic.keys().copied().collect();
    let shape_keys_before: FxHashSet<Symbol> = env.shape.keys().copied().collect();
    let policy_keys_before: Option<FxHashSet<Symbol>> = env
        .policy
        .as_deref()
        .map(|bindings| bindings.keys().copied().collect());
    let space_keys_before: Option<FxHashSet<radix_types::DefId>> = env
        .space
        .as_deref()
        .map(|bindings| bindings.keys().copied().collect());

    for actual_index in 0..actual_members.len() {
        if matched[actual_index] {
            continue;
        }

        if try_bind_generic_type_witness(types, expected, actual_members[actual_index], env, seen) {
            matched[actual_index] = true;
            if try_bind_union_member_at(
                types,
                index + 1,
                expected_members,
                actual_members,
                matched,
                env,
                seen,
            ) {
                return true;
            }
            matched[actual_index] = false;
        }

        undo_bindings_to(env.generic, &keys_before);
        undo_bindings_to(env.shape, &shape_keys_before);
        if let (Some(policy), Some(before)) =
            (env.policy.as_deref_mut(), policy_keys_before.as_ref())
        {
            undo_bindings_to(policy, before);
        }
        if let (Some(space), Some(before)) = (env.space.as_deref_mut(), space_keys_before.as_ref())
        {
            space.retain(|key, _| before.contains(key));
        }
    }

    false
}

/// Remove any keys inserted after `keys_before` was captured.
///
/// Valid only while bindings are insert-only, as in `bind_type_param` and `bind_shape_param`.
fn undo_bindings_to<V>(bindings: &mut FxHashMap<Symbol, V>, keys_before: &FxHashSet<Symbol>) {
    bindings.retain(|key, _| keys_before.contains(key));
}

/// Bind callable parameter/result types only when arity, access flags, and execution posture agree.
///
/// Alternate results must be present on both sides or neither. Generic declarations themselves
/// are not compared: this walk infers occurrences in the callable's value-level signature.
fn try_bind_function_signature(
    types: &TypeTable,
    expected_sig: &FuncSig,
    actual_sig: &FuncSig,
    env: &mut WitnessEnv<'_>,
    seen: &mut FxHashSet<TypeId>,
) -> bool {
    expected_sig.params.len() == actual_sig.params.len()
        && expected_sig.is_async == actual_sig.is_async
        && expected_sig.is_generator == actual_sig.is_generator
        && expected_sig
            .params
            .iter()
            .zip(actual_sig.params.iter())
            .all(|(expected_param, actual_param)| {
                expected_param.mode == actual_param.mode
                    && expected_param.optional == actual_param.optional
                    && expected_param.sponte == actual_param.sponte
                    && try_bind_generic_type_witness(
                        types,
                        expected_param.ty,
                        actual_param.ty,
                        env,
                        seen,
                    )
            })
        && try_bind_generic_type_witness(types, expected_sig.ret, actual_sig.ret, env, seen)
        && match (expected_sig.err, actual_sig.err) {
            (Some(expected_err), Some(actual_err)) => {
                try_bind_generic_type_witness(types, expected_err, actual_err, env, seen)
            }
            (None, None) => true,
            _ => false,
        }
}

// ---------------------------------------------------------------------------
// Existing-type instantiation
// ---------------------------------------------------------------------------

/// Substitute type parameters using only semantic types already represented in `types`.
///
/// Uses an empty shape-binding map; size parameters pass through unchanged. Like
/// [`instantiate_existing_generic_type_with_shapes`], this builds a lookup index per call and
/// returns a semantic-only `MirType`, discarding any input layout. Handles in `ty` and bindings
/// must belong to `types`, and the traversed structural graph must be acyclic.
///
/// # Errors
/// Returns [`MirGenericError`] at `span` for an unbound type parameter or a missing reconstructed
/// type/index term. A metadata miss carries [`MISSING_SEMANTIC_METADATA`].
///
/// # Panics
/// Panics if a visited type or index handle is outside the supplied table.
pub fn instantiate_existing_generic_type(
    types: &TypeTable,
    ty: MirType,
    generic_bindings: &MirGenericBindings,
    span: Span,
) -> Result<MirType, MirGenericError> {
    instantiate_existing_generic_type_with_shapes(
        types,
        ty,
        generic_bindings,
        &MirShapeBindings::default(),
        span,
    )
}

/// Substitute type and size parameters without interning semantic or index nodes.
///
/// Builds an [`ExistingTypeIndex`] for this call; validation can reuse one through
/// [`instantiate_existing_generic_type_with_index`] instead. Each reconstructed compound type
/// must match a candidate already in `types`; an input layout is not retained in the result.
/// Unbound size parameters survive, unlike unbound type parameters, which are errors. A binding
/// replaces an occurrence directly, without recursively substituting inside the binding value.
/// All handles must belong to `types`, and traversed structural graphs must be acyclic.
///
/// # Errors
/// Returns [`MirGenericError`] at `span` for an unbound type parameter, missing reconstructed
/// type/index metadata, or invalid concrete affine/exact-division arithmetic reached during
/// substitution. Metadata misses carry [`MISSING_SEMANTIC_METADATA`]. No arena nodes are added.
///
/// # Panics
/// Panics if a visited type or index handle is outside the supplied table.
pub fn instantiate_existing_generic_type_with_shapes(
    types: &TypeTable,
    ty: MirType,
    generic_bindings: &MirGenericBindings,
    shape_bindings: &MirShapeBindings,
    span: Span,
) -> Result<MirType, MirGenericError> {
    let index = ExistingTypeIndex::build(types);
    instantiate_existing_generic_type_with_index(
        types,
        ty,
        generic_bindings,
        shape_bindings,
        span,
        &index,
    )
}

/// Read-only substitution using a caller-held lookup cache for the same type table.
///
/// The result and substitution rules are those of
/// [`instantiate_existing_generic_type_with_shapes`], without a full-table index build per call.
/// `index` must have been built from, or only ever used with, this table; it catches up with any
/// entries appended since its last use but cannot be shared across unrelated tables. Arena
/// structure stays unchanged, but lookups can populate the index's resolution memo and the type
/// table's comparison caches.
///
/// # Errors
/// Returns [`MirGenericError`] at `span` for an unbound type parameter, missing reconstructed
/// type/index metadata, or invalid concrete index arithmetic during substitution. A missing
/// candidate carries [`MISSING_SEMANTIC_METADATA`].
///
/// # Panics
/// Panics if a visited type or index handle, including an ID held by `index`, is outside `types`.
pub fn instantiate_existing_generic_type_with_index(
    types: &TypeTable,
    ty: MirType,
    generic_bindings: &MirGenericBindings,
    shape_bindings: &MirShapeBindings,
    span: Span,
    index: &ExistingTypeIndex,
) -> Result<MirType, MirGenericError> {
    let mut walk = types;
    let env = InstantiateEnv {
        generic: generic_bindings,
        shape: shape_bindings,
        policy: None,
        space: None,
    };
    let instantiated = instantiate_type_id(&mut walk, ty.semantic_id(), &env, span, index)?;
    Ok(MirType::semantic(instantiated))
}

/// Read-only instantiation that also substitutes `via` policy parameters in applied types.
///
/// # Errors
/// Returns [`MirGenericError`] at `span` for an unbound type parameter or missing type/index term.
pub fn instantiate_existing_generic_type_with_policies(
    types: &TypeTable,
    ty: MirType,
    generic_bindings: &MirGenericBindings,
    shape_bindings: &MirShapeBindings,
    policy_bindings: &MirPolicyBindings,
    span: Span,
    index: &ExistingTypeIndex,
) -> Result<MirType, MirGenericError> {
    let mut walk = types;
    let env = InstantiateEnv {
        generic: generic_bindings,
        shape: shape_bindings,
        policy: Some(policy_bindings),
        space: None,
    };
    let instantiated = instantiate_type_id(&mut walk, ty.semantic_id(), &env, span, index)?;
    Ok(MirType::semantic(instantiated))
}

/// Read-only instantiation that substitutes `point P` / type parameters, `size N`
/// terms, and `space T` domain witnesses independently, retaining each witness's
/// originating [`radix_types::SpaceRef`].
///
/// # Errors
/// Returns [`MirGenericError`] at `span` for an unbound type parameter or missing metadata.
pub fn instantiate_existing_generic_type_with_space_witnesses(
    types: &TypeTable,
    ty: MirType,
    generic_bindings: &MirGenericBindings,
    shape_bindings: &MirShapeBindings,
    space_bindings: &MirSpaceBindings,
    span: Span,
    index: &ExistingTypeIndex,
) -> Result<MirType, MirGenericError> {
    let mut walk = types;
    let env = InstantiateEnv {
        generic: generic_bindings,
        shape: shape_bindings,
        policy: None,
        space: Some(space_bindings),
    };
    let instantiated = instantiate_type_id(&mut walk, ty.semantic_id(), &env, span, index)?;
    Ok(MirType::semantic(instantiated))
}

/// Instantiate a type, interning reconstructed types and substituted index terms as needed.
///
/// Monomorphization uses this path because a concrete result shape can be absent from the original
/// arena. A fresh [`ExistingTypeIndex`] accelerates candidate reuse for this call. Handles and
/// bindings must use `types`, and traversed structural graphs must be acyclic. The returned
/// `MirType` carries no layout; nominal definitions are not expanded or rewritten here.
///
/// Bound type/size occurrences are replaced directly, not recursively within binding values.
/// Unbound size parameters remain symbolic. Index arithmetic is folded when possible, but failed
/// arithmetic is retained structurally by [`substitute_index_params`], not rejected by this path.
/// Success therefore does not prove that the result is concrete or arithmetically valid.
///
/// # Errors
/// Returns [`MirGenericError`] at `span` when a traversed type parameter is unbound. Nodes interned
/// before the error remain in the table; substitution is not transactional.
///
/// # Panics
/// Panics if a visited type or index handle is outside the supplied table.
pub fn instantiate_generic_type_with_shapes(
    types: &mut TypeTable,
    ty: MirType,
    generic_bindings: &MirGenericBindings,
    shape_bindings: &MirShapeBindings,
    span: Span,
) -> Result<MirType, MirGenericError> {
    let index = ExistingTypeIndex::build(types);
    instantiate_generic_type_with_shapes_with_index(
        types,
        ty,
        generic_bindings,
        shape_bindings,
        span,
        &index,
    )
}

/// Mutable instantiation with a reusable, table-specific [`ExistingTypeIndex`].
///
/// Applies the rules of [`instantiate_generic_type_with_shapes`] while sharing lookup work across
/// a batch. Build `index` from `types` (or start from `ExistingTypeIndex::default()`, which indexes
/// lazily) and keep it paired with that table for the batch. Interned types are recorded in the
/// index and cached misses are discarded; types appended by any other means are picked up on the
/// next lookup, which also discards the resolution memo. Another table requires a fresh index.
/// Symbolic sizes and structurally retained arithmetic failures are not rejected here.
///
/// # Errors
/// Returns [`MirGenericError`] at `span` for an unbound type parameter. Earlier arena and index
/// additions remain visible after an error.
///
/// # Panics
/// Panics if a visited type or index handle, including an ID held by `index`, is outside `types`.
pub fn instantiate_generic_type_with_shapes_with_index(
    types: &mut TypeTable,
    ty: MirType,
    generic_bindings: &MirGenericBindings,
    shape_bindings: &MirShapeBindings,
    span: Span,
    index: &ExistingTypeIndex,
) -> Result<MirType, MirGenericError> {
    let env = InstantiateEnv {
        generic: generic_bindings,
        shape: shape_bindings,
        policy: None,
        space: None,
    };
    let instantiated = instantiate_type_id(types, ty.semantic_id(), &env, span, index)?;
    Ok(MirType::semantic(instantiated))
}

/// Mutable instantiation that also substitutes `via` policy parameters in applied types.
///
/// # Errors
/// Returns [`MirGenericError`] at `span` for an unbound type parameter.
pub fn instantiate_generic_type_with_policies(
    types: &mut TypeTable,
    ty: MirType,
    generic_bindings: &MirGenericBindings,
    shape_bindings: &MirShapeBindings,
    policy_bindings: &MirPolicyBindings,
    span: Span,
    index: &ExistingTypeIndex,
) -> Result<MirType, MirGenericError> {
    let env = InstantiateEnv {
        generic: generic_bindings,
        shape: shape_bindings,
        policy: Some(policy_bindings),
        space: None,
    };
    let instantiated = instantiate_type_id(types, ty.semantic_id(), &env, span, index)?;
    Ok(MirType::semantic(instantiated))
}

/// Mutable instantiation that substitutes `point P` / type parameters, `size N`
/// terms, and `space T` domain witnesses independently, retaining each witness's
/// originating [`radix_types::SpaceRef`].
///
/// # Errors
/// Returns [`MirGenericError`] at `span` for an unbound type parameter.
pub fn instantiate_generic_type_with_space_witnesses(
    types: &mut TypeTable,
    ty: MirType,
    generic_bindings: &MirGenericBindings,
    shape_bindings: &MirShapeBindings,
    space_bindings: &MirSpaceBindings,
    span: Span,
    index: &ExistingTypeIndex,
) -> Result<MirType, MirGenericError> {
    let env = InstantiateEnv {
        generic: generic_bindings,
        shape: shape_bindings,
        policy: None,
        space: Some(space_bindings),
    };
    let instantiated = instantiate_type_id(types, ty.semantic_id(), &env, span, index)?;
    Ok(MirType::semantic(instantiated))
}

#[path = "existing_type_index.rs"]
mod existing_type_index;
pub use existing_type_index::ExistingTypeIndex;
#[cfg(test)]
use existing_type_index::type_id_at;

/// Separate traversal policy from arena access so read-only and mutable walks share coverage.
///
/// Owned node reads avoid keeping arena borrows across recursive interning. Resolution either
/// reuses existing metadata or interns it; index substitution has the corresponding policy.
trait InstantiateWalk {
    /// Clone a semantic node before recursive traversal can mutate its arena.
    fn get(&self, ty: TypeId) -> Type;

    /// Clone an index node from the underlying table.
    fn get_index(&self, id: IndexId) -> IndexExpr;

    /// Resolve a reconstructed type, reporting a read-only miss at the caller's span.
    fn resolve(
        &mut self,
        candidate: &Type,
        span: Span,
        index: &ExistingTypeIndex,
    ) -> Result<TypeId, MirGenericError>;

    /// Substitute shape terms using the walk's read-only lookup or mutable interning policy.
    fn eval_index(&self, index_id: IndexId, shape_bindings: &MirShapeBindings) -> Option<u64>;

    fn substitute_index(
        &mut self,
        index_id: IndexId,
        shape_bindings: &MirShapeBindings,
        span: Span,
        index: &ExistingTypeIndex,
    ) -> Result<IndexId, MirGenericError>;
}

impl InstantiateWalk for &TypeTable {
    fn get(&self, ty: TypeId) -> Type {
        (*self).get(ty).clone()
    }

    fn get_index(&self, id: IndexId) -> IndexExpr {
        (*self).get_index(id).clone()
    }

    fn resolve(
        &mut self,
        candidate: &Type,
        span: Span,
        index: &ExistingTypeIndex,
    ) -> Result<TypeId, MirGenericError> {
        find_existing_type(self, candidate, span, index)
    }

    fn eval_index(&self, index_id: IndexId, shape_bindings: &MirShapeBindings) -> Option<u64> {
        eval_index_with_bindings(self, index_id, shape_bindings)
    }

    fn substitute_index(
        &mut self,
        index_id: IndexId,
        shape_bindings: &MirShapeBindings,
        span: Span,
        index: &ExistingTypeIndex,
    ) -> Result<IndexId, MirGenericError> {
        substitute_existing_index_params(self, index_id, shape_bindings, span, index)
    }
}

impl InstantiateWalk for TypeTable {
    fn get(&self, ty: TypeId) -> Type {
        TypeTable::get(self, ty).clone()
    }

    fn get_index(&self, id: IndexId) -> IndexExpr {
        TypeTable::get_index(self, id).clone()
    }

    fn resolve(
        &mut self,
        candidate: &Type,
        _span: Span,
        index: &ExistingTypeIndex,
    ) -> Result<TypeId, MirGenericError> {
        Ok(intern_or_find(self, candidate, index))
    }

    fn eval_index(&self, index_id: IndexId, shape_bindings: &MirShapeBindings) -> Option<u64> {
        eval_index_with_bindings(self, index_id, shape_bindings)
    }

    fn substitute_index(
        &mut self,
        index_id: IndexId,
        shape_bindings: &MirShapeBindings,
        _span: Span,
        _index: &ExistingTypeIndex,
    ) -> Result<IndexId, MirGenericError> {
        Ok(substitute_index_params(self, index_id, shape_bindings))
    }
}

/// Keep candidate resolution behind the same policy boundary as recursive type traversal.
fn resolve_type<W: InstantiateWalk>(
    types: &mut W,
    candidate: &Type,
    span: Span,
    index: &ExistingTypeIndex,
) -> Result<TypeId, MirGenericError> {
    types.resolve(candidate, span, index)
}

// Alias cycles are not bottom; do not loop on malformed arena input.
fn instantiated_is_never<W: InstantiateWalk>(types: &W, mut id: TypeId) -> bool {
    let mut seen = FxHashSet::default();
    while seen.insert(id) {
        match types.get(id) {
            Type::Alias(_, inner) => id = inner,
            Type::Primitive(radix_types::Primitive::Never) => return true,
            _ => return false,
        }
    }
    false
}

// Alias cycles are not null; do not loop on malformed arena input.
fn instantiated_is_none<W: InstantiateWalk>(types: &W, mut id: TypeId) -> bool {
    let mut seen = FxHashSet::default();
    while seen.insert(id) {
        match types.get(id) {
            Type::Alias(_, inner) => id = inner,
            Type::Primitive(radix_types::Primitive::None) => return true,
            _ => return false,
        }
    }
    false
}

// Alias cycles are not optional; do not loop on malformed arena input.
fn instantiated_is_optional<W: InstantiateWalk>(types: &W, mut id: TypeId) -> bool {
    let mut seen = FxHashSet::default();
    while seen.insert(id) {
        match types.get(id) {
            Type::Alias(_, inner) => id = inner,
            Type::Option(_) => return true,
            Type::Union(members) => {
                return members
                    .iter()
                    .any(|&member| instantiated_is_none(types, member));
            }
            _ => return false,
        }
    }
    false
}

/// Rebuild structural children before resolving their parent under the chosen arena policy.
///
/// Type bindings are terminal replacements. Nominal definition IDs, inference/error leaves, and
/// function generic declarations are preserved rather than expanded or discharged. This walk has
/// no visited set, so its structural input must be acyclic; it is not a validator for arbitrary
/// arena graphs. Any mutable interning completed before a later error remains visible.
fn instantiate_type_id<W: InstantiateWalk>(
    types: &mut W,
    ty: TypeId,
    env: &InstantiateEnv<'_>,
    span: Span,
    index: &ExistingTypeIndex,
) -> Result<TypeId, MirGenericError> {
    match types.get(ty) {
        Type::Param(sym) => env
            .generic
            .get(&sym)
            .map(|ty| ty.semantic_id())
            .ok_or_else(|| {
                MirGenericError::new(span, "generic call signature has unresolved type parameter")
            }),
        Type::Array(inner) => instantiate_unary_type(types, inner, env, span, index, Type::Array),
        Type::Complex(inner) => {
            instantiate_unary_type(types, inner, env, span, index, Type::Complex)
        }
        Type::Map(key, value) => {
            let key = instantiate_type_id(types, key, env, span, index)?;
            let value = instantiate_type_id(types, value, env, span, index)?;
            resolve_type(types, &Type::Map(key, value), span, index)
        }
        Type::Ledger(key, value) => {
            let key = instantiate_type_id(types, key, env, span, index)?;
            let value = instantiate_type_id(types, value, env, span, index)?;
            resolve_type(types, &Type::Ledger(key, value), span, index)
        }
        Type::Record(fields) => {
            let fields = fields
                .iter()
                .map(|(name, field_ty)| {
                    instantiate_type_id(types, *field_ty, env, span, index)
                        .map(|field_ty| (*name, field_ty))
                })
                .collect::<Result<FxHashMap<_, _>, _>>()?;
            resolve_type(types, &Type::Record(fields), span, index)
        }
        Type::Tuple(elements) => {
            let elements = elements
                .iter()
                .map(|element| instantiate_type_id(types, *element, env, span, index))
                .collect::<Result<Vec<_>, _>>()?;
            resolve_type(types, &Type::Tuple(elements), span, index)
        }
        Type::Set(inner) => instantiate_unary_type(types, inner, env, span, index, Type::Set),
        Type::Promise(inner) => {
            instantiate_unary_type(types, inner, env, span, index, Type::Promise)
        }
        Type::PromiseFailable(success, alternate) => {
            let success = instantiate_type_id(types, success, env, span, index)?;
            let alternate = instantiate_type_id(types, alternate, env, span, index)?;
            let promise = if instantiated_is_never(types, alternate) {
                Type::Promise(success)
            } else {
                Type::PromiseFailable(success, alternate)
            };
            resolve_type(types, &promise, span, index)
        }
        Type::Cursor(inner) => instantiate_unary_type(types, inner, env, span, index, Type::Cursor),
        Type::Queue(inner) => instantiate_unary_type(types, inner, env, span, index, Type::Queue),
        Type::Stack(inner) => instantiate_unary_type(types, inner, env, span, index, Type::Stack),
        Type::Heap {
            element,
            capacity,
            direction,
        } => {
            let element = instantiate_type_id(types, element, env, span, index)?;
            let capacity = capacity
                .map(|capacity| types.substitute_index(capacity, env.shape, span, index))
                .transpose()?;
            resolve_type(
                types,
                &Type::Heap {
                    element,
                    capacity,
                    direction,
                },
                span,
                index,
            )
        }
        Type::AsyncCursor(item, alternate) => {
            let item = instantiate_type_id(types, item, env, span, index)?;
            let alternate = instantiate_type_id(types, alternate, env, span, index)?;
            resolve_type(types, &Type::AsyncCursor(item, alternate), span, index)
        }
        Type::Range(inner, step) => {
            let inner = instantiate_type_id(types, inner, env, span, index)?;
            let step = types.substitute_index(step, env.shape, span, index)?;
            resolve_type(types, &Type::Range(inner, step), span, index)
        }
        Type::Option(inner) => {
            let inner = instantiate_type_id(types, inner, env, span, index)?;
            if instantiated_is_never(types, inner) {
                resolve_type(
                    types,
                    &Type::Primitive(radix_types::Primitive::None),
                    span,
                    index,
                )
            } else if instantiated_is_optional(types, inner) {
                Ok(inner)
            } else {
                resolve_type(types, &Type::Option(inner), span, index)
            }
        }
        Type::Ref(mode, inner) => {
            let inner = instantiate_type_id(types, inner, env, span, index)?;
            resolve_type(types, &Type::Ref(mode, inner), span, index)
        }
        Type::Tensor(inner, shape) => {
            instantiate_indexed_type(types, inner, shape, env, span, index, Type::Tensor)
        }
        Type::Vector(inner, width) => {
            instantiate_indexed_type(types, inner, width, env, span, index, Type::Vector)
        }
        Type::Matrix(inner, shape) => {
            instantiate_indexed_type(types, inner, shape, env, span, index, Type::Matrix)
        }
        Type::Sparse(inner, shape) => {
            instantiate_indexed_type(types, inner, shape, env, span, index, Type::Sparse)
        }
        Type::RangedArray { element, min, max } => {
            let element = instantiate_type_id(types, element, env, span, index)?;
            resolve_type(types, &Type::RangedArray { element, min, max }, span, index)
        }
        Type::BoundedArray { element, capacity } => {
            let element = instantiate_type_id(types, element, env, span, index)?;
            let capacity = types.substitute_index(capacity, env.shape, span, index)?;
            let mut carrier_element = element;
            let mut seen = FxHashSet::default();
            while seen.insert(carrier_element) {
                match types.get(carrier_element) {
                    Type::Alias(_, inner) => carrier_element = inner,
                    _ => break,
                }
            }
            let candidate = if matches!(types.get(carrier_element), Type::Bits(BitsWidth::B8)) {
                Type::BoundedBytes { capacity }
            } else {
                Type::BoundedArray { element, capacity }
            };
            resolve_type(types, &candidate, span, index)
        }
        Type::BoundedQueue { element, capacity } => instantiate_indexed_type(
            types,
            element,
            capacity,
            env,
            span,
            index,
            |element, capacity| Type::BoundedQueue { element, capacity },
        ),
        Type::BoundedStack { element, capacity } => instantiate_indexed_type(
            types,
            element,
            capacity,
            env,
            span,
            index,
            |element, capacity| Type::BoundedStack { element, capacity },
        ),
        Type::BoundedString { capacity } => {
            let capacity = types.substitute_index(capacity, env.shape, span, index)?;
            resolve_type(types, &Type::BoundedString { capacity }, span, index)
        }
        Type::BoundedAscii { capacity } => {
            let capacity = types.substitute_index(capacity, env.shape, span, index)?;
            resolve_type(types, &Type::BoundedAscii { capacity }, span, index)
        }
        Type::BoundedBytes { capacity } => {
            let capacity = types.substitute_index(capacity, env.shape, span, index)?;
            resolve_type(types, &Type::BoundedBytes { capacity }, span, index)
        }
        Type::Pages { count } => {
            let count = types.substitute_index(count, env.shape, span, index)?;
            resolve_type(types, &Type::Pages { count }, span, index)
        }
        Type::SymbolicFloat { sign, exp, mant } => {
            let sign = types.substitute_index(sign, env.shape, span, index)?;
            let exp = types.substitute_index(exp, env.shape, span, index)?;
            let mant = types.substitute_index(mant, env.shape, span, index)?;
            let concrete = match (
                types.get_index(sign),
                types.get_index(exp),
                types.get_index(mant),
            ) {
                (IndexExpr::Literal(s), IndexExpr::Literal(e), IndexExpr::Literal(m)) => {
                    match (s, u8::try_from(e), u8::try_from(m)) {
                        (0 | 1, Ok(exp_bits), Ok(mant_bits)) => {
                            radix_types::NumericWidth::float_bits(s == 1, exp_bits, mant_bits)
                                .map(|w| Type::SizedNumeric(radix_types::Primitive::Float, w))
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            let target = concrete.unwrap_or(Type::SymbolicFloat { sign, exp, mant });
            resolve_type(types, &target, span, index)
        }
        Type::SymbolicSigned { width } => {
            if let Some(w) = types
                .eval_index(width, env.shape)
                .and_then(|bits| u16::try_from(bits).ok())
                .and_then(radix_types::NumericWidth::signed_int)
            {
                return resolve_type(
                    types,
                    &Type::SizedNumeric(radix_types::Primitive::Int, w),
                    span,
                    index,
                );
            }
            let width = types.substitute_index(width, env.shape, span, index)?;
            let concrete = match types.get_index(width) {
                IndexExpr::Literal(bits) => u16::try_from(bits)
                    .ok()
                    .and_then(radix_types::NumericWidth::signed_int)
                    .map(|w| Type::SizedNumeric(radix_types::Primitive::Int, w)),
                _ => None,
            };
            let target = concrete.unwrap_or(Type::SymbolicSigned { width });
            resolve_type(types, &target, span, index)
        }
        Type::SymbolicUnsigned { width } => {
            if let Some(w) = types
                .eval_index(width, env.shape)
                .and_then(|bits| u16::try_from(bits).ok())
                .and_then(radix_types::NumericWidth::unsigned_int)
            {
                return resolve_type(
                    types,
                    &Type::SizedNumeric(radix_types::Primitive::Int, w),
                    span,
                    index,
                );
            }
            let width = types.substitute_index(width, env.shape, span, index)?;
            let concrete = match types.get_index(width) {
                IndexExpr::Literal(bits) => u16::try_from(bits)
                    .ok()
                    .and_then(radix_types::NumericWidth::unsigned_int)
                    .map(|w| Type::SizedNumeric(radix_types::Primitive::Int, w)),
                _ => None,
            };
            let target = concrete.unwrap_or(Type::SymbolicUnsigned { width });
            resolve_type(types, &target, span, index)
        }
        Type::SymbolicBits { width } => {
            if let Some(bits) = types
                .eval_index(width, env.shape)
                .and_then(|bits| u16::try_from(bits).ok())
                .and_then(radix_types::BitsWidth::from_bits)
            {
                return resolve_type(types, &Type::Bits(bits), span, index);
            }
            let width = types.substitute_index(width, env.shape, span, index)?;
            let concrete = match types.get_index(width) {
                IndexExpr::Literal(bits) => u16::try_from(bits)
                    .ok()
                    .and_then(radix_types::BitsWidth::from_bits)
                    .map(Type::Bits),
                _ => None,
            };
            let target = concrete.unwrap_or(Type::SymbolicBits { width });
            resolve_type(types, &target, span, index)
        }
        Type::SymbolicDecimal { width, scale } => {
            if let (Some(bits), Some(scale_val)) = (
                types
                    .eval_index(width, env.shape)
                    .and_then(|bits| u8::try_from(bits).ok()),
                types
                    .eval_index(scale, env.shape)
                    .and_then(|scale| u8::try_from(scale).ok()),
            ) && let Some(resolved) = radix_types::NumericWidth::decimal_bits(bits, scale_val)
            {
                return resolve_type(
                    types,
                    &Type::SizedNumeric(radix_types::Primitive::Int, resolved),
                    span,
                    index,
                );
            }
            let width = types.substitute_index(width, env.shape, span, index)?;
            let scale = types.substitute_index(scale, env.shape, span, index)?;
            let concrete = match (types.get_index(width), types.get_index(scale)) {
                (IndexExpr::Literal(bits), IndexExpr::Literal(scale_val)) => {
                    match (u8::try_from(bits), u8::try_from(scale_val)) {
                        (Ok(b), Ok(s)) => radix_types::NumericWidth::decimal_bits(b, s)
                            .map(|w| Type::SizedNumeric(radix_types::Primitive::Int, w)),
                        _ => None,
                    }
                }
                _ => None,
            };
            let target = concrete.unwrap_or(Type::SymbolicDecimal { width, scale });
            resolve_type(types, &target, span, index)
        }
        Type::Atomic(inner) => instantiate_unary_type(types, inner, env, span, index, Type::Atomic),
        Type::Alias(def_id, inner) => {
            let inner = instantiate_type_id(types, inner, env, span, index)?;
            resolve_type(types, &Type::Alias(def_id, inner), span, index)
        }
        Type::Applied(base, args) => {
            let base = instantiate_type_id(types, base, env, span, index)?;
            let args = args
                .iter()
                .map(|arg| match arg {
                    radix_types::AppliedArg::Type(id) => {
                        instantiate_type_id(types, *id, env, span, index)
                            .map(radix_types::AppliedArg::Type)
                    }
                    radix_types::AppliedArg::Size(id) => types
                        .substitute_index(*id, env.shape, span, index)
                        .map(radix_types::AppliedArg::Size),
                    radix_types::AppliedArg::Policy(policy) => {
                        let substituted = match policy {
                            radix_types::GenericPolicyArg::Param(name) => env
                                .policy
                                .and_then(|map| map.get(name).copied())
                                .map(radix_types::GenericPolicyArg::Policy)
                                .unwrap_or(*policy),
                            _ => *policy,
                        };
                        Ok(radix_types::AppliedArg::Policy(substituted))
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            resolve_type(types, &Type::Applied(base, args), span, index)
        }
        Type::Union(members) => {
            let members = members
                .iter()
                .map(|member| instantiate_type_id(types, *member, env, span, index))
                .collect::<Result<Vec<_>, _>>()?;
            let mut members = members;
            if members
                .iter()
                .any(|&member| !instantiated_is_never(types, member))
            {
                members.retain(|&member| !instantiated_is_never(types, member));
            }
            if members.len() == 1
                || (!members.is_empty() && members.iter().all(|&m| instantiated_is_never(types, m)))
            {
                Ok(members[0])
            } else {
                resolve_type(types, &Type::Union(members), span, index)
            }
        }
        Type::Intersection(members) => {
            let members = members
                .iter()
                .map(|member| instantiate_type_id(types, *member, env, span, index))
                .collect::<Result<Vec<_>, _>>()?;
            resolve_type(types, &Type::Intersection(members), span, index)
        }
        Type::Func(sig) => {
            let sig = FuncSig {
                type_params: sig.type_params.clone(),
                params: sig
                    .params
                    .iter()
                    .map(|param| {
                        instantiate_type_id(types, param.ty, env, span, index).map(|ty| ParamType {
                            ty,
                            mode: param.mode,
                            optional: param.optional,
                            sponte: param.sponte,
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                ret: instantiate_type_id(types, sig.ret, env, span, index)?,
                err: sig
                    .err
                    .map(|err| instantiate_type_id(types, err, env, span, index))
                    .transpose()?,
                is_async: sig.is_async,
                is_generator: sig.is_generator,
                is_capturing: sig.is_capturing,
                is_pure: sig.is_pure,
                is_readonly: sig.is_readonly,
                is_static: sig.is_static,
            };
            resolve_type(types, &Type::Func(sig), span, index)
        }
        Type::Point(ref space)
        | Type::Field {
            domain: ref space, ..
        } => {
            fn instantiate_space<W: InstantiateWalk>(
                types: &mut W,
                space: &radix_types::SpaceRef,
                env: &InstantiateEnv<'_>,
                span: Span,
                index: &ExistingTypeIndex,
            ) -> Result<radix_types::SpaceRef, MirGenericError> {
                match space {
                    radix_types::SpaceRef::Named(def_id) => Ok(env
                        .space
                        .and_then(|map| map.get(def_id))
                        .cloned()
                        .unwrap_or(radix_types::SpaceRef::Named(*def_id))),
                    radix_types::SpaceRef::Specialize { base, args } => {
                        let base = instantiate_space(types, base, env, span, index)?;
                        let args = args
                            .iter()
                            .map(|arg| match arg {
                                radix_types::AppliedArg::Type(id) => {
                                    instantiate_type_id(types, *id, env, span, index)
                                        .map(radix_types::AppliedArg::Type)
                                }
                                radix_types::AppliedArg::Size(id) => types
                                    .substitute_index(*id, env.shape, span, index)
                                    .map(radix_types::AppliedArg::Size),
                                radix_types::AppliedArg::Policy(policy) => {
                                    let substituted = match policy {
                                        radix_types::GenericPolicyArg::Param(name) => env
                                            .policy
                                            .and_then(|map| map.get(name).copied())
                                            .map(radix_types::GenericPolicyArg::Policy)
                                            .unwrap_or(*policy),
                                        _ => *policy,
                                    };
                                    Ok(radix_types::AppliedArg::Policy(substituted))
                                }
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        Ok(radix_types::SpaceRef::Specialize {
                            base: Box::new(base),
                            args,
                        })
                    }
                    radix_types::SpaceRef::Refine { base, span: rspan } => {
                        let base = instantiate_space(types, base, env, span, index)?;
                        Ok(radix_types::SpaceRef::Refine {
                            base: Box::new(base),
                            span: *rspan,
                        })
                    }
                    radix_types::SpaceRef::Apply { base, span: aspan } => {
                        let base = instantiate_space(types, base, env, span, index)?;
                        Ok(radix_types::SpaceRef::Apply {
                            base: Box::new(base),
                            span: *aspan,
                        })
                    }
                    radix_types::SpaceRef::Binder {
                        op,
                        domain,
                        body,
                        span: bspan,
                    } => {
                        let domain = instantiate_space(types, domain, env, span, index)?;
                        let body = instantiate_space(types, body, env, span, index)?;
                        Ok(radix_types::SpaceRef::Binder {
                            op: *op,
                            domain: Box::new(domain),
                            body: Box::new(body),
                            span: *bspan,
                        })
                    }
                    radix_types::SpaceRef::Mapping { domain, codomain } => {
                        Ok(radix_types::SpaceRef::Mapping {
                            domain: Box::new(instantiate_space(types, domain, env, span, index)?),
                            codomain: Box::new(instantiate_space(
                                types, codomain, env, span, index,
                            )?),
                        })
                    }
                    radix_types::SpaceRef::Relation { left, right } => {
                        Ok(radix_types::SpaceRef::Relation {
                            left: Box::new(instantiate_space(types, left, env, span, index)?),
                            right: Box::new(instantiate_space(types, right, env, span, index)?),
                        })
                    }
                    radix_types::SpaceRef::Binary { left, op, right } => {
                        let left = instantiate_space(types, left, env, span, index)?;
                        let right = instantiate_space(types, right, env, span, index)?;
                        Ok(radix_types::SpaceRef::Binary {
                            left: Box::new(left),
                            op: *op,
                            right: Box::new(right),
                        })
                    }
                }
            }
            let space = instantiate_space(types, space, env, span, index)?;
            let result = match types.get(ty) {
                Type::Point(_) => Type::Point(space),
                Type::Field {
                    element, layout, ..
                } => Type::Field {
                    domain: space,
                    element: instantiate_type_id(types, element, env, span, index)?,
                    layout,
                },
                _ => unreachable!(),
            };
            resolve_type(types, &result, span, index)
        }
        Type::Space(def_id) => {
            if let Some(radix_types::SpaceRef::Named(target)) =
                env.space.and_then(|map| map.get(&def_id))
            {
                resolve_type(types, &Type::Space(*target), span, index)
            } else {
                Ok(ty)
            }
        }
        Type::Rational
        | Type::Primitive(_)
        | Type::TensorEdgePolicy(_)
        | Type::SizedNumeric(_, _)
        | Type::ModularWord(_)
        | Type::Bits(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SizedInstant(_)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Error => Ok(ty),
    }
}

/// Share child substitution for wrappers while preserving each wrapper's outer constructor.
fn instantiate_unary_type<W: InstantiateWalk>(
    types: &mut W,
    inner: TypeId,
    env: &InstantiateEnv<'_>,
    span: Span,
    index: &ExistingTypeIndex,
    build: impl FnOnce(TypeId) -> Type,
) -> Result<TypeId, MirGenericError> {
    let inner = instantiate_type_id(types, inner, env, span, index)?;
    resolve_type(types, &build(inner), span, index)
}

/// Rebuild both the element type and index term before resolving an indexed parent type.
fn instantiate_indexed_type<W: InstantiateWalk>(
    types: &mut W,
    inner: TypeId,
    index_id: IndexId,
    env: &InstantiateEnv<'_>,
    span: Span,
    index: &ExistingTypeIndex,
    build: impl FnOnce(TypeId, IndexId) -> Type,
) -> Result<TypeId, MirGenericError> {
    let inner = instantiate_type_id(types, inner, env, span, index)?;
    let shape = types.substitute_index(index_id, env.shape, span, index)?;
    resolve_type(types, &build(inner, shape), span, index)
}

/// Translate an unsuccessful read-only candidate lookup into the deferrable metadata signal.
fn find_existing_type(
    types: &TypeTable,
    candidate: &Type,
    span: Span,
    index: &ExistingTypeIndex,
) -> Result<TypeId, MirGenericError> {
    index
        .find(types, candidate)
        .ok_or_else(|| MirGenericError::new(span, MISSING_SEMANTIC_METADATA))
}

// ---------------------------------------------------------------------------
// Shape-param substitution
// ---------------------------------------------------------------------------

/// Replace bound size occurrences without interning, preserving unbound parameters as-is.
///
/// Any changed compound index or folded literal must already exist in the table; a concrete
/// operand can supply that metadata, but this walk does not assume its presence. Invalid concrete
/// arithmetic is an error, unlike the mutable path's structural fallback. Unchanged subterms
/// return early, so this is not a general arithmetic validation pass.
fn substitute_existing_index_params(
    types: &TypeTable,
    index_id: IndexId,
    shape_bindings: &MirShapeBindings,
    span: Span,
    index: &ExistingTypeIndex,
) -> Result<IndexId, MirGenericError> {
    match types.get_index(index_id).clone() {
        IndexExpr::Param(sym) => Ok(shape_bindings.get(&sym).copied().unwrap_or(index_id)),
        IndexExpr::Tuple(dims) => {
            let substituted = dims
                .iter()
                .map(|dim| {
                    substitute_existing_index_params(types, *dim, shape_bindings, span, index)
                })
                .collect::<Result<Vec<_>, _>>()?;
            if substituted.iter().zip(dims.iter()).all(|(a, b)| a == b) {
                return Ok(index_id);
            }
            find_existing_index(types, index, &IndexExpr::Tuple(substituted), span)
        }
        IndexExpr::Affine { base, offset } => {
            let substituted =
                substitute_existing_index_params(types, base, shape_bindings, span, index)?;
            if substituted == base {
                return Ok(index_id);
            }
            let candidate = match radix_types::evaluate_index_dimension(substituted, types) {
                Ok(Some(value)) => {
                    let value = i128::from(value).checked_add(offset).ok_or_else(|| {
                        MirGenericError::new(span, "invalid affine shape arithmetic")
                    })?;
                    if value < 0 {
                        return Err(MirGenericError::new(span, "negative affine shape extent"));
                    }
                    IndexExpr::Literal(u64::try_from(value).map_err(|_| {
                        MirGenericError::new(span, "affine shape extent exceeds the natural range")
                    })?)
                }
                Ok(None) if offset == 0 => return Ok(substituted),
                Ok(None) => IndexExpr::Affine {
                    base: substituted,
                    offset,
                },
                Err(_) => {
                    return Err(MirGenericError::new(
                        span,
                        "invalid affine shape arithmetic",
                    ));
                }
            };
            find_existing_index(types, index, &candidate, span)
        }
        IndexExpr::Scale { base, factor } => {
            let substituted =
                substitute_existing_index_params(types, base, shape_bindings, span, index)?;
            if substituted == base {
                return Ok(index_id);
            }
            let candidate = match radix_types::evaluate_index_dimension(substituted, types) {
                Ok(Some(value)) => match value.checked_mul(factor) {
                    Some(product) => IndexExpr::Literal(product),
                    None => {
                        return Err(MirGenericError::new(
                            span,
                            "invalid scaled shape arithmetic",
                        ));
                    }
                },
                Err(_) => {
                    return Err(MirGenericError::new(
                        span,
                        "invalid scaled shape arithmetic",
                    ));
                }
                Ok(None) if factor == 1 => return Ok(substituted),
                Ok(None) => IndexExpr::Scale {
                    base: substituted,
                    factor,
                },
            };
            find_existing_index(types, index, &candidate, span)
        }
        IndexExpr::Divide { numerator, divisor } => {
            let substituted =
                substitute_existing_index_params(types, numerator, shape_bindings, span, index)?;
            if substituted == numerator {
                return Ok(index_id);
            }
            let candidate = match radix_types::evaluate_index_dimension(substituted, types) {
                Ok(Some(value)) if divisor != 0 && value % divisor == 0 => {
                    IndexExpr::Literal(value / divisor)
                }
                Ok(Some(_)) | Err(_) => {
                    return Err(MirGenericError::new(
                        span,
                        "invalid exact-division shape arithmetic",
                    ));
                }
                Ok(None) if divisor == 1 => return Ok(substituted),
                Ok(None) => IndexExpr::Divide {
                    numerator: substituted,
                    divisor,
                },
            };
            find_existing_index(types, index, &candidate, span)
        }
        IndexExpr::Add { lhs, rhs } => {
            if let Some(sum) = eval_index_with_bindings(types, index_id, shape_bindings) {
                return find_existing_index(types, index, &IndexExpr::Literal(sum), span);
            }
            let new_lhs =
                substitute_existing_index_params(types, lhs, shape_bindings, span, index)?;
            let new_rhs =
                substitute_existing_index_params(types, rhs, shape_bindings, span, index)?;
            if new_lhs == lhs && new_rhs == rhs {
                return Ok(index_id);
            }
            let candidate = match (
                radix_types::evaluate_index_dimension(new_lhs, types),
                radix_types::evaluate_index_dimension(new_rhs, types),
            ) {
                (Ok(Some(a)), Ok(Some(b))) => match a.checked_add(b) {
                    Some(sum) => IndexExpr::Literal(sum),
                    None => {
                        return Err(MirGenericError::new(
                            span,
                            "invalid additive shape arithmetic",
                        ));
                    }
                },
                (Err(_), _) | (_, Err(_)) => {
                    return Err(MirGenericError::new(
                        span,
                        "invalid additive shape arithmetic",
                    ));
                }
                _ => IndexExpr::Add {
                    lhs: new_lhs,
                    rhs: new_rhs,
                },
            };
            find_existing_index(types, index, &candidate, span)
        }
        IndexExpr::Subtract { lhs, rhs } => {
            if let Some(diff) = eval_index_with_bindings(types, index_id, shape_bindings) {
                return find_existing_index(types, index, &IndexExpr::Literal(diff), span);
            }
            let new_lhs =
                substitute_existing_index_params(types, lhs, shape_bindings, span, index)?;
            let new_rhs =
                substitute_existing_index_params(types, rhs, shape_bindings, span, index)?;
            if new_lhs == lhs && new_rhs == rhs {
                return Ok(index_id);
            }
            let candidate = match (
                radix_types::evaluate_index_dimension(new_lhs, types),
                radix_types::evaluate_index_dimension(new_rhs, types),
            ) {
                (Ok(Some(a)), Ok(Some(b))) => match a.checked_sub(b) {
                    Some(diff) => IndexExpr::Literal(diff),
                    None => {
                        return Err(MirGenericError::new(
                            span,
                            "invalid subtractive shape arithmetic",
                        ));
                    }
                },
                (Err(_), _) | (_, Err(_)) => {
                    return Err(MirGenericError::new(
                        span,
                        "invalid subtractive shape arithmetic",
                    ));
                }
                _ => IndexExpr::Subtract {
                    lhs: new_lhs,
                    rhs: new_rhs,
                },
            };
            find_existing_index(types, index, &candidate, span)
        }
        IndexExpr::Literal(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Runtime(_)
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => Ok(index_id),
    }
}

/// Find an existing index by structure, or report the same metadata miss as type lookup.
fn find_existing_index(
    types: &TypeTable,
    index: &ExistingTypeIndex,
    candidate: &IndexExpr,
    span: Span,
) -> Result<IndexId, MirGenericError> {
    index
        .find_index(types, candidate)
        .ok_or_else(|| MirGenericError::new(span, MISSING_SEMANTIC_METADATA))
}

/// Compare one candidate constructor, using structural index equality for its children.
fn index_expr_matches(types: &TypeTable, id: IndexId, candidate: &IndexExpr) -> bool {
    match (types.get_index(id), candidate) {
        (IndexExpr::Literal(a), IndexExpr::Literal(b)) => a == b,
        (IndexExpr::Param(a), IndexExpr::Param(b)) => a == b,
        (IndexExpr::Runtime(a), IndexExpr::Runtime(b)) => a == b,
        (
            IndexExpr::Affine {
                base: a_base,
                offset: a_offset,
            },
            IndexExpr::Affine {
                base: b_base,
                offset: b_offset,
            },
        ) => a_offset == b_offset && types.index_equals(*a_base, *b_base),
        (
            IndexExpr::Scale {
                base: a_base,
                factor: a_factor,
            },
            IndexExpr::Scale {
                base: b_base,
                factor: b_factor,
            },
        ) => a_factor == b_factor && types.index_equals(*a_base, *b_base),
        (
            IndexExpr::Divide {
                numerator: a_numerator,
                divisor: a_divisor,
            },
            IndexExpr::Divide {
                numerator: b_numerator,
                divisor: b_divisor,
            },
        ) => a_divisor == b_divisor && types.index_equals(*a_numerator, *b_numerator),
        (
            IndexExpr::Add {
                lhs: a_lhs,
                rhs: a_rhs,
            },
            IndexExpr::Add {
                lhs: b_lhs,
                rhs: b_rhs,
            },
        )
        | (
            IndexExpr::Subtract {
                lhs: a_lhs,
                rhs: a_rhs,
            },
            IndexExpr::Subtract {
                lhs: b_lhs,
                rhs: b_rhs,
            },
        ) => types.index_equals(*a_lhs, *b_lhs) && types.index_equals(*a_rhs, *b_rhs),
        (IndexExpr::Tuple(a), IndexExpr::Tuple(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b.iter())
                    .all(|(a, b)| types.index_equals(*a, *b))
        }
        (IndexExpr::Infer(a), IndexExpr::Infer(b)) => a == b,
        (IndexExpr::Unspecified, IndexExpr::Unspecified) => true,
        _ => false,
    }
}

/// Substitute bound size parameters in an index term, allocating changed compound terms as needed.
///
/// `index_id` and binding values must refer to `types`; traversed index graphs must be acyclic.
/// A bound parameter returns its binding directly, without recursively rewriting that value.
/// Unbound parameters, runtime origins, inference holes, literals, and unspecified terms survive.
/// An empty binding map therefore preserves parameter leaves, but arithmetic visits can still
/// allocate nodes.
///
/// Affine and exact-division terms use the semantic arithmetic helpers to fold concrete values.
/// If those helpers fail, this function interns the substituted expression structurally instead
/// of returning an error. The result is not a proof of valid natural-number arithmetic. New tuple
/// nodes are not deduplicated; use [`canonical_index`] when identity is needed for an instance key.
/// This function does not emit runtime checks for retained symbolic obligations.
///
/// # Panics
/// Panics if a visited index handle is outside the supplied table.
pub fn substitute_index_params(
    types: &mut TypeTable,
    index_id: IndexId,
    shape_bindings: &MirShapeBindings,
) -> IndexId {
    match types.get_index(index_id).clone() {
        IndexExpr::Param(sym) => shape_bindings.get(&sym).copied().unwrap_or(index_id),
        IndexExpr::Tuple(dims) => {
            let mut substituted = Vec::with_capacity(dims.len());
            let mut changed = false;
            for dim in dims {
                let sub = substitute_index_params(types, dim, shape_bindings);
                changed |= sub != dim;
                substituted.push(sub);
            }
            if changed {
                types.intern_index(IndexExpr::Tuple(substituted))
            } else {
                index_id
            }
        }
        IndexExpr::Affine { base, offset } => {
            let base = substitute_index_params(types, base, shape_bindings);
            radix_types::add_index_constant(types, base, offset)
                .unwrap_or_else(|_| types.intern_index(IndexExpr::Affine { base, offset }))
        }
        IndexExpr::Scale { base, factor } => {
            let base = substitute_index_params(types, base, shape_bindings);
            radix_types::scale_index(types, base, factor)
                .unwrap_or_else(|_| types.intern_index(IndexExpr::Scale { base, factor }))
        }
        IndexExpr::Divide { numerator, divisor } => {
            let numerator = substitute_index_params(types, numerator, shape_bindings);
            radix_types::divide_index_exact(types, numerator, divisor)
                .unwrap_or_else(|_| types.intern_index(IndexExpr::Divide { numerator, divisor }))
        }
        IndexExpr::Add { lhs, rhs } => {
            let lhs = substitute_index_params(types, lhs, shape_bindings);
            let rhs = substitute_index_params(types, rhs, shape_bindings);
            radix_types::add_index_terms(types, lhs, rhs)
                .unwrap_or_else(|_| types.intern_index(IndexExpr::Add { lhs, rhs }))
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let lhs = substitute_index_params(types, lhs, shape_bindings);
            let rhs = substitute_index_params(types, rhs, shape_bindings);
            radix_types::subtract_index_terms(types, lhs, rhs)
                .unwrap_or_else(|_| types.intern_index(IndexExpr::Subtract { lhs, rhs }))
        }
        IndexExpr::Literal(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Runtime(_)
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => index_id,
    }
}

/// Reuse a supported candidate or intern it, publishing the result to the batch index.
///
/// A substituted shape can be new to the table; the read-only path must report a metadata miss,
/// while this path establishes its arena identity for subsequent occurrences. This does not
/// validate retained symbolic terms or arithmetic obligations.
fn intern_or_find(types: &mut TypeTable, candidate: &Type, index: &ExistingTypeIndex) -> TypeId {
    if let Some(id) = index.find(types, candidate) {
        return id;
    }
    let id = types.intern(candidate.clone());
    index.record_intern(types, candidate, id);
    id
}

/// Return the first structurally equal index in this table's arena order.
///
/// Shape terms are not content-addressed, so equal shapes can have different `IndexId`s. Instance
/// keys use this read-only scan to collapse that difference. `id` and its reachable children must
/// be valid in `types`; equality is structural, not algebraic, and the walk assumes acyclic index
/// terms. No new nodes are interned. If no candidate matches, the original `id` is returned.
/// This identity is local to the table, not stable across arena imports or remapping.
///
/// # Panics
/// Panics if structural comparison dereferences an index handle outside the supplied table.
#[must_use]
pub fn canonical_index(types: &TypeTable, id: IndexId) -> IndexId {
    (0..types.index_count())
        .find_map(|index| {
            let candidate = index_id_at(index);
            types.index_equals(candidate, id).then_some(candidate)
        })
        .unwrap_or(id)
}

/// Convert an index scan ordinal under the arena's existing u32-sized identity assumption.
fn index_id_at(index: usize) -> IndexId {
    // IndexId is a u32 arena index by design (radix-types::index).
    #[expect(
        clippy::cast_possible_truncation,
        reason = "IndexId is a u32 arena index by design"
    )]
    IndexId(index as u32)
}

// ---------------------------------------------------------------------------
// Shape equality for interned candidates
// ---------------------------------------------------------------------------

/// Recognize reusable constructors with semantic child equality and structural index equality.
///
/// This deliberately remains separate from fingerprint equality: aliases and other semantically
/// equal children need not have identical IDs. Union/intersection membership is order-insensitive;
/// tuple and applied arguments are positional. Unsupported outer pairs return `false`. Interval
/// candidates currently compare only their element types, not their step indices.
fn type_matches_candidate(types: &TypeTable, id: TypeId, candidate: &Type) -> bool {
    match (types.get(id), candidate) {
        (Type::Primitive(a), Type::Primitive(b)) => a == b,
        (Type::SizedNumeric(ap, aw), Type::SizedNumeric(bp, bw)) => ap == bp && aw == bw,
        (Type::SizedInstant(a), Type::SizedInstant(b)) => a == b,
        (Type::Map(ak, av), Type::Map(bk, bv)) | (Type::Ledger(ak, av), Type::Ledger(bk, bv)) => {
            types.equals(*ak, *bk) && types.equals(*av, *bv)
        }
        (Type::Record(a), Type::Record(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(name, a_ty)| b.get(name).is_some_and(|b_ty| types.equals(*a_ty, *b_ty)))
        }
        (
            Type::Heap {
                element: a,
                capacity: ca,
                direction: da,
            },
            Type::Heap {
                element: b,
                capacity: cb,
                direction: db,
            },
        ) => {
            da == db
                && types.equals(*a, *b)
                && match (ca, cb) {
                    (None, None) => true,
                    (Some(ca), Some(cb)) => types.index_equals(*ca, *cb),
                    _ => false,
                }
        }
        (Type::Array(a), Type::Array(b))
        | (Type::Set(a), Type::Set(b))
        | (Type::Promise(a), Type::Promise(b))
        | (Type::Cursor(a), Type::Cursor(b))
        | (Type::Queue(a), Type::Queue(b))
        | (Type::Stack(a), Type::Stack(b))
        | (Type::Range(a, _), Type::Range(b, _))
        | (Type::Option(a), Type::Option(b))
        | (Type::Atomic(a), Type::Atomic(b))
        | (Type::Complex(a), Type::Complex(b)) => types.equals(*a, *b),
        (Type::AsyncCursor(a_item, a_alternate), Type::AsyncCursor(b_item, b_alternate)) => {
            types.equals(*a_item, *b_item) && types.equals(*a_alternate, *b_alternate)
        }
        (
            Type::PromiseFailable(a_success, a_alternate),
            Type::PromiseFailable(b_success, b_alternate),
        ) => types.equals(*a_success, *b_success) && types.equals(*a_alternate, *b_alternate),
        (Type::Tensor(a_ty, a_shape), Type::Tensor(b_ty, b_shape))
        | (Type::Vector(a_ty, a_shape), Type::Vector(b_ty, b_shape))
        | (Type::Matrix(a_ty, a_shape), Type::Matrix(b_ty, b_shape))
        | (Type::Sparse(a_ty, a_shape), Type::Sparse(b_ty, b_shape)) => {
            types.equals(*a_ty, *b_ty) && types.index_equals(*a_shape, *b_shape)
        }
        (
            Type::RangedArray {
                element: a_elem,
                min: a_min,
                max: a_max,
            },
            Type::RangedArray {
                element: b_elem,
                min: b_min,
                max: b_max,
            },
        ) => types.equals(*a_elem, *b_elem) && a_min == b_min && a_max == b_max,
        (
            Type::BoundedArray {
                element: a_elem,
                capacity: a_cap,
            },
            Type::BoundedArray {
                element: b_elem,
                capacity: b_cap,
            },
        )
        | (
            Type::BoundedQueue {
                element: a_elem,
                capacity: a_cap,
            },
            Type::BoundedQueue {
                element: b_elem,
                capacity: b_cap,
            },
        )
        | (
            Type::BoundedStack {
                element: a_elem,
                capacity: a_cap,
            },
            Type::BoundedStack {
                element: b_elem,
                capacity: b_cap,
            },
        ) => types.equals(*a_elem, *b_elem) && types.index_equals(*a_cap, *b_cap),
        (Type::BoundedString { capacity: a }, Type::BoundedString { capacity: b })
        | (Type::BoundedAscii { capacity: a }, Type::BoundedAscii { capacity: b })
        | (Type::BoundedBytes { capacity: a }, Type::BoundedBytes { capacity: b })
        | (Type::Pages { count: a }, Type::Pages { count: b }) => types.index_equals(*a, *b),
        (Type::Ref(a_mode, a_ty), Type::Ref(b_mode, b_ty)) => {
            a_mode == b_mode && types.equals(*a_ty, *b_ty)
        }
        (Type::Struct(a), Type::Struct(b))
        | (Type::Enum(a), Type::Enum(b))
        | (Type::Interface(a), Type::Interface(b)) => a == b,
        (Type::Alias(a_def, a_inner), Type::Alias(b_def, b_inner)) => {
            a_def == b_def && types.equals(*a_inner, *b_inner)
        }
        (Type::Func(a), Type::Func(b)) => function_signature_matches(types, a, b),
        (Type::Applied(a_base, a_args), Type::Applied(b_base, b_args)) => {
            applied_type_args_match(types, *a_base, *b_base, a_args, b_args)
        }
        (Type::Union(a), Type::Union(b)) | (Type::Intersection(a), Type::Intersection(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|a_ty| b.iter().any(|b_ty| types.equals(*a_ty, *b_ty)))
        }
        (Type::Tuple(a_elems), Type::Tuple(b_elems)) => {
            a_elems.len() == b_elems.len()
                && a_elems
                    .iter()
                    .zip(b_elems.iter())
                    .all(|(a, b)| types.equals(*a, *b))
        }
        (Type::Param(a), Type::Param(b)) => a == b,
        (Type::Infer(a), Type::Infer(b)) => a == b,
        (Type::Point(a), Type::Point(b)) => types.space_refs_equal(a, b),
        (
            Type::Field {
                domain: a,
                element: ae,
                layout: al,
            },
            Type::Field {
                domain: b,
                element: be,
                layout: bl,
            },
        ) => al == bl && types.space_refs_equal(a, b) && types.equals(*ae, *be),
        (Type::Error, Type::Error) => true,
        _ => false,
    }
}

/// Compare the applied base and ordered arguments without conflating type and size arguments.
fn applied_type_args_match(
    types: &TypeTable,
    a_base: TypeId,
    b_base: TypeId,
    a_args: &[radix_types::AppliedArg],
    b_args: &[radix_types::AppliedArg],
) -> bool {
    types.equals(a_base, b_base)
        && a_args.len() == b_args.len()
        && a_args
            .iter()
            .zip(b_args.iter())
            .all(|(a_arg, b_arg)| match (a_arg, b_arg) {
                (radix_types::AppliedArg::Type(a), radix_types::AppliedArg::Type(b)) => {
                    types.equals(*a, *b)
                }
                (radix_types::AppliedArg::Size(a), radix_types::AppliedArg::Size(b)) => {
                    types.index_equals(*a, *b)
                }
                (radix_types::AppliedArg::Policy(a), radix_types::AppliedArg::Policy(b)) => a == b,
                _ => false,
            })
}

/// Compare callable value signatures, including access/optional flags and both result channels.
///
/// Generic declaration lists are not compared here; this matcher reuses instantiated value types.
fn function_signature_matches(types: &TypeTable, a: &FuncSig, b: &FuncSig) -> bool {
    a.params.len() == b.params.len()
        && a.params
            .iter()
            .zip(b.params.iter())
            .all(|(a_param, b_param)| {
                a_param.mode == b_param.mode
                    && a_param.optional == b_param.optional
                    && a_param.sponte == b_param.sponte
                    && types.equals(a_param.ty, b_param.ty)
            })
        && types.equals(a.ret, b.ret)
        && match (a.err, b.err) {
            (Some(a_err), Some(b_err)) => types.equals(a_err, b_err),
            (None, None) => true,
            _ => false,
        }
        && a.is_async == b.is_async
        && a.is_generator == b.is_generator
}

// ---------------------------------------------------------------------------
// Param occupancy
// ---------------------------------------------------------------------------

/// Whether the traversed semantic structure contains a type or size parameter occurrence.
///
/// `ty` and all children must be valid in `types`. A visited-type set makes shared subgraphs and
/// type cycles finite; index recursion assumes acyclic terms. Nominal struct/enum/interface IDs
/// are leaves because this helper has no definition-field side table. Generic declarations alone
/// do not count as occurrences, nor do inference holes, runtime extents, or error leaves.
///
/// Size terms are inspected for indexed collections, bounded carriers, and applied size arguments.
/// Interval types currently inspect only their element type, not their step. Thus `false` describes
/// this walk's coverage, not a general proof that every semantic fact is concrete. No nodes are
/// interned and no diagnostic is emitted.
///
/// # Panics
/// Panics if a visited type or index handle is outside the supplied table.
#[must_use]
pub fn type_contains_param(types: &TypeTable, ty: TypeId) -> bool {
    let mut seen = FxHashSet::default();
    type_contains_param_inner(types, ty, &mut seen)
}

/// Track all visited type nodes: occupancy is an existential query, not path-sensitive matching.
fn type_contains_param_inner(types: &TypeTable, ty: TypeId, seen: &mut FxHashSet<TypeId>) -> bool {
    if !seen.insert(ty) {
        return false;
    }
    let ty = types.get(ty);
    match ty {
        Type::Param(_) => true,
        Type::Tensor(inner, shape)
        | Type::Vector(inner, shape)
        | Type::Matrix(inner, shape)
        | Type::Sparse(inner, shape) => {
            index_contains_param(types, *shape) || type_contains_param_inner(types, *inner, seen)
        }
        Type::Array(inner)
        | Type::Set(inner)
        | Type::Promise(inner)
        | Type::Cursor(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::Atomic(inner)
        | Type::Complex(inner)
        | Type::Range(inner, _)
        | Type::Option(inner)
        | Type::Ref(_, inner)
        | Type::Alias(_, inner) => type_contains_param_inner(types, *inner, seen),
        Type::RangedArray { element, .. } => type_contains_param_inner(types, *element, seen),
        Type::BoundedArray { element, capacity }
        | Type::BoundedQueue { element, capacity }
        | Type::BoundedStack { element, capacity } => {
            index_contains_param(types, *capacity)
                || type_contains_param_inner(types, *element, seen)
        }
        Type::Heap {
            element, capacity, ..
        } => {
            capacity.is_some_and(|capacity| index_contains_param(types, capacity))
                || type_contains_param_inner(types, *element, seen)
        }
        Type::BoundedString { capacity }
        | Type::BoundedAscii { capacity }
        | Type::BoundedBytes { capacity }
        | Type::Pages { count: capacity } => index_contains_param(types, *capacity),
        Type::SymbolicFloat { sign, exp, mant } => {
            index_contains_param(types, *sign)
                || index_contains_param(types, *exp)
                || index_contains_param(types, *mant)
        }
        Type::SymbolicSigned { width }
        | Type::SymbolicUnsigned { width }
        | Type::SymbolicBits { width } => index_contains_param(types, *width),
        Type::SymbolicDecimal { width, scale } => {
            index_contains_param(types, *width) || index_contains_param(types, *scale)
        }
        Type::Map(key, value)
        | Type::Ledger(key, value)
        | Type::PromiseFailable(key, value)
        | Type::AsyncCursor(key, value) => {
            type_contains_param_inner(types, *key, seen)
                || type_contains_param_inner(types, *value, seen)
        }
        Type::Record(fields) => fields
            .values()
            .any(|field_ty| type_contains_param_inner(types, *field_ty, seen)),
        Type::Tuple(elements) => elements
            .iter()
            .any(|element| type_contains_param_inner(types, *element, seen)),
        Type::Func(sig) => {
            sig.params
                .iter()
                .any(|param| type_contains_param_inner(types, param.ty, seen))
                || type_contains_param_inner(types, sig.ret, seen)
                || sig
                    .err
                    .is_some_and(|err| type_contains_param_inner(types, err, seen))
        }
        Type::Applied(base, args) => {
            type_contains_param_inner(types, *base, seen)
                || args.iter().any(|arg| match arg {
                    radix_types::AppliedArg::Type(id) => {
                        type_contains_param_inner(types, *id, seen)
                    }
                    radix_types::AppliedArg::Size(id) => index_contains_param(types, *id),
                    radix_types::AppliedArg::Policy(policy) => {
                        matches!(
                            policy,
                            radix_types::GenericPolicyArg::Param(_)
                                | radix_types::GenericPolicyArg::Infer(_)
                        )
                    }
                })
        }
        Type::Union(members) | Type::Intersection(members) => members
            .iter()
            .any(|member| type_contains_param_inner(types, *member, seen)),
        Type::Point(space) | Type::Field { domain: space, .. } => {
            fn space_contains_param(
                types: &TypeTable,
                space: &radix_types::SpaceRef,
                seen: &mut FxHashSet<TypeId>,
            ) -> bool {
                match space {
                    radix_types::SpaceRef::Named(_) => false,
                    radix_types::SpaceRef::Specialize { base, args } => {
                        space_contains_param(types, base, seen)
                            || args.iter().any(|arg| match arg {
                                radix_types::AppliedArg::Type(id) => {
                                    type_contains_param_inner(types, *id, seen)
                                }
                                radix_types::AppliedArg::Size(id) => {
                                    index_contains_param(types, *id)
                                }
                                radix_types::AppliedArg::Policy(policy) => matches!(
                                    policy,
                                    radix_types::GenericPolicyArg::Param(_)
                                        | radix_types::GenericPolicyArg::Infer(_)
                                ),
                            })
                    }
                    radix_types::SpaceRef::Refine { base, .. }
                    | radix_types::SpaceRef::Apply { base, .. } => {
                        space_contains_param(types, base, seen)
                    }
                    radix_types::SpaceRef::Mapping {
                        domain: left,
                        codomain: right,
                    }
                    | radix_types::SpaceRef::Binder {
                        domain: left,
                        body: right,
                        ..
                    }
                    | radix_types::SpaceRef::Binary { left, right, .. }
                    | radix_types::SpaceRef::Relation { left, right } => {
                        space_contains_param(types, left, seen)
                            || space_contains_param(types, right, seen)
                    }
                }
            }
            space_contains_param(types, space, seen)
                || matches!(ty, Type::Field { element, .. } if type_contains_param_inner(types, *element, seen))
        }
        Type::Rational
        | Type::Primitive(_)
        | Type::TensorEdgePolicy(_)
        | Type::SizedNumeric(_, _)
        | Type::ModularWord(_)
        | Type::Bits(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SizedInstant(_)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Space(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Error => false,
    }
}

/// Detect size-parameter occurrences, including inside affine, division, and tuple index terms.
///
/// Runtime extents and inference holes are unresolved facts but are not declared size parameters.
fn index_contains_param(types: &TypeTable, id: IndexId) -> bool {
    match types.get_index(id) {
        IndexExpr::Param(_) => true,
        IndexExpr::Tuple(dims) => dims.iter().any(|dim| index_contains_param(types, *dim)),
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            index_contains_param(types, *base)
        }
        IndexExpr::Divide { numerator, .. } => index_contains_param(types, *numerator),
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            index_contains_param(types, *lhs) || index_contains_param(types, *rhs)
        }
        IndexExpr::Literal(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Runtime(_)
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => false,
    }
}

// ---------------------------------------------------------------------------
// Shape-size scalar substitution
// ---------------------------------------------------------------------------

/// Rewrite constants stored directly in a function body, in deterministic vector/field order.
///
/// This is body storage order, not control-flow or execution order: unreachable blocks and lazy
/// option payloads are visited too. The walk neither resolves type handles nor consults side
/// tables. It visits block statements before their terminator, including place index operands,
/// closure environments, conversion recovery/default operands, aggregates, option links, and
/// switch-case constants. `Temp` and `Value` references are not followed to their definitions.
/// Definitions are visited at their own stored positions. Signature and type metadata is not
/// traversed.
///
/// `rewrite` mutates each constant and returns whether traversal should continue. The first `false`
/// stops the walk and is returned; `true` means every stored constant was accepted, including when
/// there were none. Earlier edits, including the rejecting callback's edits, are not rolled back.
/// This provides traversal, not MIR validation or execution-order analysis.
///
/// # Panics
/// Propagates any panic from `rewrite`, leaving earlier edits in place.
#[must_use]
pub fn rewrite_function_constants(
    function: &mut MirFunction,
    rewrite: &mut impl FnMut(&mut MirConstant) -> bool,
) -> bool {
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            if !rewrite_statement_constants(statement, rewrite) {
                return false;
            }
        }
        if !rewrite_terminator_constants(&mut block.terminator, rewrite) {
            return false;
        }
    }
    true
}

/// Fold a shape-size term after directly substituting its bound size parameters.
///
/// `shape` and binding values must belong to `types`, with acyclic index terms. `axis: None`
/// requests the product of dimensions; an empty rank-zero tuple has product one. `Some(axis)`
/// requests a zero-based extent, with negative axes counted from the end (`-1` is the last).
/// A scalar shape has one dimension, so only axes `0` and `-1` select it. A rank-zero tuple has
/// no valid axis; nested tuples are not scalar dimensions and cannot be folded.
///
/// A bare parameter in the original `shape` with no axis produces [`MirConstant::Int`]; all other
/// successful folds produce [`MirConstant::Float`], even when the value is integral. The `f64`
/// carrier can round integer values above its exact-integer range. Substitution can intern index
/// nodes even if folding later fails; it does not change the binding map.
///
/// Returns `None` for an unresolved dimension (including runtime origins), invalid index
/// arithmetic, a dimension outside `i64`, or an invalid axis. Every dimension must be concrete,
/// even when only one axis is requested. Product overflow is not represented by `None`.
///
/// # Panics
/// With overflow checks enabled, multiplying dimensions for `axis: None` can panic if the `i64`
/// product overflows. Without those checks the product wraps. Callers needing an exact element
/// count must ensure its intermediate products fit in `i64`. A visited index handle outside
/// `types` also panics.
#[must_use]
pub fn fold_shape_size_constant(
    types: &mut TypeTable,
    shape: IndexId,
    axis: Option<i64>,
    shape_bindings: &MirShapeBindings,
) -> Option<MirConstant> {
    let size_param = axis.is_none() && matches!(types.get_index(shape), IndexExpr::Param(_));
    let substituted = substitute_index_params(types, shape, shape_bindings);
    let dims = i64s_from_literal_index(substituted, types)?;
    let value = match axis {
        None => dims.iter().product::<i64>(),
        Some(a) => *dims.get(axis_extent_index(a, dims.len())?)?,
    };
    if size_param {
        return Some(MirConstant::Int(value));
    }
    // Extent and tuple-size consumers expect the floating carrier rather than a size-parameter
    // integer; changing that carrier here would also change conversion operands downstream.
    #[expect(clippy::cast_precision_loss)]
    Some(MirConstant::Float(value as f64))
}

/// Convert an axis to a possible extent index without overflowing or truncating its magnitude.
///
/// Negative axes are checked against rank here; positive axes still need the caller's bounds-
/// checked dimension lookup. `i64::MIN` and unrepresentable magnitudes return `None`.
fn axis_extent_index(axis: i64, rank: usize) -> Option<usize> {
    if axis >= 0 {
        // Guarded: `axis >= 0`; `try_from` rejects values beyond usize
        // instead of truncating on 32-bit targets.
        usize::try_from(axis).ok()
    } else {
        // `checked_neg` fails closed for `axis == i64::MIN` instead of
        // panicking on the negation in debug builds.
        let neg = usize::try_from(axis.checked_neg()?).ok()?;
        rank.checked_sub(neg)
    }
}

/// Replace stored [`MirConstant::ShapeSize`] terms until the first term that cannot fold.
///
/// Uses [`rewrite_function_constants`] and [`fold_shape_size_constant`], including their traversal,
/// arena, and numeric contracts. A bare size-parameter total becomes an integer; other successful
/// folds use the floating carrier. Terms after the first failure are not visited. That failed term
/// remains intact and the function returns `false`, preserving prior rewrites and interned nodes.
/// Returns `true` when all visited shape-size terms fold, including when there are none.
///
/// Callers must reject surviving terms rather than emitting a partial substitution result; use
/// [`function_contains_shape_size`] as the final survivor check. No diagnostic is emitted here.
///
/// # Panics
/// Inherits the handle-access and dimension-product overflow panics of
/// [`fold_shape_size_constant`].
#[must_use]
pub fn substitute_shape_size_constants(
    types: &mut TypeTable,
    function: &mut MirFunction,
    shape_bindings: &MirShapeBindings,
) -> bool {
    rewrite_function_constants(function, &mut |constant| match constant {
        MirConstant::ShapeSize { shape, axis } => {
            match fold_shape_size_constant(types, *shape, *axis, shape_bindings) {
                Some(folded) => {
                    *constant = folded;
                    true
                }
                None => false,
            }
        }
        _ => true,
    })
}

/// Repair the recognized `TensorFromFlat` dimension producer using its finalized result shape.
///
/// After a package merge, a body constant can still carry a source-local index while the tensor
/// result type has already been remapped. This helper ignores that constant's shape and folds its
/// axis against the result tensor's shape instead. Callers must finalize result types first and
/// supply binding values from the merged `types` arena. Run this repair before general
/// [`substitute_shape_size_constants`], which would otherwise trust the stale index.
///
/// Recognized calls have a temporary as argument 2 and a tensor return type, optionally through
/// aliases. Within the same block, that temporary must be constructed with ordered fields of
/// dimension temporaries. Each dimension must be written by a runtime call whose first argument
/// is a `ShapeSize` constant. The first matching constructor and runtime writer are used. Searches
/// match destination bases without checking projections or statement order; this is a producer-
/// pattern repair, not reaching-definition analysis. The caller must supply the unambiguous
/// lowering pattern rather than arbitrary assignments to the same temporaries.
///
/// Unrecognized calls are skipped. For recognized calls, missing producer pieces or a failed fold
/// set the result to `false`, but later candidates are still attempted and successful edits remain.
/// `true` includes the case of no recognized calls; it does not prove that all body constants were
/// folded. Terms outside this pattern require the general substitution and survivor check.
/// Substitution can intern index nodes, and the arithmetic/panic contract of
/// [`fold_shape_size_constant`] applies here too.
///
/// # Panics
/// Panics if a visited type or index handle is outside `types`. A total-size fold can also overflow
/// the unchecked `i64` product in [`fold_shape_size_constant`].
#[must_use]
pub fn substitute_tensor_from_flat_shape_size_constants(
    types: &mut TypeTable,
    function: &mut MirFunction,
    shape_bindings: &MirShapeBindings,
) -> bool {
    let mut all_folded = true;
    for block in &mut function.blocks {
        // Snapshot recognized consumers before mutating their producers. The finalized result
        // type supplies the shape even when a constant's source-local index no longer does.
        let shape_targets = block
            .statements
            .iter()
            .filter_map(|statement| {
                let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                    return None;
                };
                let MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat) = &call.intrinsic
                else {
                    return None;
                };
                let MirOperand::Temp(shape_temp) = call.args.get(2)? else {
                    return None;
                };
                let shape = tensor_shape(types, call.return_ty)?;
                Some((*shape_temp, shape))
            })
            .collect::<Vec<_>>();

        for (shape_temp, target_shape) in shape_targets {
            let Some(aggregate) = block.statements.iter().find_map(|statement| {
                let MirStatementKind::Construct {
                    destination,
                    aggregate,
                } = &statement.kind
                else {
                    return None;
                };
                matches!(&destination.base, crate::MirPlaceBase::Temp(temp) if *temp == shape_temp)
                    .then_some(aggregate)
            }) else {
                all_folded = false;
                continue;
            };
            let dimension_temps = {
                let MirAggregateFields::Ordered(items) = &aggregate.fields else {
                    all_folded = false;
                    continue;
                };
                items
                    .iter()
                    .map(|item| match item {
                        MirAggregateItem::Operand(MirOperand::Temp(temp)) => Some(*temp),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            };
            for dimension_temp in dimension_temps {
                let Some(dimension_temp) = dimension_temp else {
                    all_folded = false;
                    continue;
                };
                let Some(call) = block.statements.iter_mut().find_map(|statement| {
                    let MirStatementKind::RuntimeCall { destination, call } = &mut statement.kind
                    else {
                        return None;
                    };
                    matches!(
                        destination.as_ref().map(|place| &place.base),
                        Some(crate::MirPlaceBase::Temp(temp)) if *temp == dimension_temp
                    )
                    .then_some(call)
                }) else {
                    all_folded = false;
                    continue;
                };
                let Some(MirOperand::Constant(MirConstant::ShapeSize { axis, .. })) =
                    call.args.first_mut()
                else {
                    all_folded = false;
                    continue;
                };
                let Some(folded) =
                    fold_shape_size_constant(types, target_shape, *axis, shape_bindings)
                else {
                    all_folded = false;
                    continue;
                };
                call.args[0] = MirOperand::Constant(folded);
            }
        }
    }
    all_folded
}

/// Resolve only tensor types through aliases; cycles and other outer constructors return `None`.
fn tensor_shape(types: &TypeTable, ty: MirType) -> Option<IndexId> {
    let mut current = ty.semantic_id();
    let mut seen = FxHashSet::default();
    loop {
        if !seen.insert(current) {
            return None;
        }
        match types.get(current) {
            Type::Tensor(_, shape) => return Some(*shape),
            Type::Alias(_, target) => current = *target,
            _ => return None,
        }
    }
}

/// Whether any stored body constant remains a [`MirConstant::ShapeSize`] after substitution.
///
/// Uses the same coverage as [`rewrite_function_constants`] and stops at the first survivor.
/// The mutable reference is required by that shared walker, but this query changes no constants
/// or metadata. `false` also covers a body with no constants; it is not a type-validation result.
#[must_use]
pub fn function_contains_shape_size(function: &mut MirFunction) -> bool {
    // The rewriter returns `false` as soon as the visitor does, so a `false`
    // result means a `ShapeSize` term was seen.
    !rewrite_function_constants(function, &mut |constant| {
        !matches!(constant, MirConstant::ShapeSize { .. })
    })
}

/// Visit statement-owned constants, keeping destination projections in the same coverage as inputs.
fn rewrite_statement_constants(
    statement: &mut MirStatement,
    rewrite: &mut impl FnMut(&mut MirConstant) -> bool,
) -> bool {
    match &mut statement.kind {
        MirStatementKind::Assign { place, value } => {
            rewrite_place_constants(place, rewrite) && rewrite_value_constants(value, rewrite)
        }
        MirStatementKind::Call {
            destination,
            callee,
            args,
        } => {
            destination
                .as_mut()
                .is_none_or(|place| rewrite_place_constants(place, rewrite))
                && rewrite_callee_constants(callee, rewrite)
                && args
                    .iter_mut()
                    .all(|arg| rewrite_operand_constants(arg, rewrite))
        }
        MirStatementKind::RuntimeCall { destination, call } => {
            destination
                .as_mut()
                .is_none_or(|place| rewrite_place_constants(place, rewrite))
                && rewrite_runtime_call_constants(call, rewrite)
        }
        MirStatementKind::Construct {
            destination,
            aggregate,
        } => {
            rewrite_place_constants(destination, rewrite)
                && rewrite_aggregate_constants(aggregate, rewrite)
        }
    }
}

/// Include edge operands and switch dispatch literals, but do not follow successor blocks here.
///
/// The outer function walk already visits each stored block, including unreachable ones.
fn rewrite_terminator_constants(
    terminator: &mut MirTerminator,
    rewrite: &mut impl FnMut(&mut MirConstant) -> bool,
) -> bool {
    match &mut terminator.kind {
        MirTerminatorKind::Return(Some(operand)) | MirTerminatorKind::ReturnError(operand) => {
            rewrite_operand_constants(operand, rewrite)
        }
        MirTerminatorKind::TryCall {
            destination,
            callee,
            args,
            error_place,
            ..
        } => {
            destination
                .as_mut()
                .is_none_or(|place| rewrite_place_constants(place, rewrite))
                && rewrite_callee_constants(callee, rewrite)
                && args
                    .iter_mut()
                    .all(|arg| rewrite_operand_constants(arg, rewrite))
                && rewrite_place_constants(error_place, rewrite)
        }
        MirTerminatorKind::Branch { condition, .. } => {
            rewrite_operand_constants(condition, rewrite)
        }
        MirTerminatorKind::Switch { value, cases, .. } => {
            rewrite_operand_constants(value, rewrite)
                && cases.iter_mut().all(|case| rewrite(&mut case.value))
        }
        MirTerminatorKind::Return(None)
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => true,
    }
}

/// Walk embedded value operands without treating the value's type or ID as constant payloads.
fn rewrite_value_constants(
    value: &mut MirValue,
    rewrite: &mut impl FnMut(&mut MirConstant) -> bool,
) -> bool {
    match &mut value.kind {
        MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => {
            rewrite_operand_constants(operand, rewrite)
        }
        MirValueKind::Closure(closure) => {
            rewrite_operand_constants(&mut closure.environment, rewrite)
        }
        MirValueKind::Binary { lhs, rhs, .. } => {
            rewrite_operand_constants(lhs, rewrite) && rewrite_operand_constants(rhs, rewrite)
        }
        MirValueKind::Option(op) => rewrite_option_op_constants(op, rewrite),
        MirValueKind::TensorExtent { tensor, .. } => rewrite_operand_constants(tensor, rewrite),
    }
}

/// Rewrite embedded constants only; temporary/value references do not own their definitions.
fn rewrite_operand_constants(
    operand: &mut MirOperand,
    rewrite: &mut impl FnMut(&mut MirConstant) -> bool,
) -> bool {
    match operand {
        MirOperand::Place(place) => rewrite_place_constants(place, rewrite),
        MirOperand::Temp(_) | MirOperand::Value(_) => true,
        MirOperand::Constant(constant) => rewrite(constant),
    }
}

/// Include both ordinary and proven index operands: a bounds proof does not make a term concrete.
fn rewrite_place_constants(
    place: &mut MirPlace,
    rewrite: &mut impl FnMut(&mut MirConstant) -> bool,
) -> bool {
    for projection in &mut place.projections {
        if let MirProjection::Index(index) | MirProjection::ProvenIndex(index) = projection
            && !rewrite_operand_constants(index, rewrite)
        {
            return false;
        }
    }
    true
}

/// Indirect calls can hide constants in a callable value or closure environment.
///
/// Direct function/definition identities and explicit type arguments are not constant payloads.
fn rewrite_callee_constants(
    callee: &mut MirCallee,
    rewrite: &mut impl FnMut(&mut MirConstant) -> bool,
) -> bool {
    match callee {
        MirCallee::Closure(closure) => rewrite_operand_constants(&mut closure.environment, rewrite),
        MirCallee::Value(operand) => rewrite_operand_constants(operand, rewrite),
        MirCallee::Function(_) | MirCallee::Definition { .. } => true,
    }
}

/// Include conversion recovery and struct defaults, which are stored outside the normal arg list.
///
/// Other intrinsic metadata is not traversed as operands by this constant walker.
fn rewrite_runtime_call_constants(
    call: &mut MirRuntimeCall,
    rewrite: &mut impl FnMut(&mut MirConstant) -> bool,
) -> bool {
    call.args
        .iter_mut()
        .all(|arg| rewrite_operand_constants(arg, rewrite))
        && match &mut call.intrinsic {
            MirIntrinsic::Convert(conversion) => {
                conversion
                    .recovery
                    .as_mut()
                    .is_none_or(|recovery| rewrite_operand_constants(recovery, rewrite))
                    && conversion.struct_defaults.iter_mut().all(|defaults| {
                        defaults
                            .fields
                            .iter_mut()
                            .all(|field| rewrite_operand_constants(&mut field.value, rewrite))
                    })
            }
            _ => true,
        }
}

/// Preserve aggregate storage order, visiting keyed entries' keys before their values.
///
/// Spreads are operands too; excluding them would let symbolic constants escape substitution.
fn rewrite_aggregate_constants(
    aggregate: &mut MirAggregate,
    rewrite: &mut impl FnMut(&mut MirConstant) -> bool,
) -> bool {
    match &mut aggregate.fields {
        MirAggregateFields::Ordered(items) => items.iter_mut().all(|item| match item {
            MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand) => {
                rewrite_operand_constants(operand, rewrite)
            }
        }),
        MirAggregateFields::Named(items) => items
            .iter_mut()
            .all(|item| rewrite_operand_constants(&mut item.value, rewrite)),
        MirAggregateFields::Keyed(items) => items.iter_mut().all(|item| {
            rewrite_operand_constants(&mut item.key, rewrite)
                && rewrite_operand_constants(&mut item.value, rewrite)
        }),
    }
}

/// Visit all stored option operands, including lazy fallback/link payloads regardless of execution.
fn rewrite_option_op_constants(
    op: &mut MirOptionOp,
    rewrite: &mut impl FnMut(&mut MirConstant) -> bool,
) -> bool {
    match op {
        MirOptionOp::None => true,
        MirOptionOp::Some(value)
        | MirOptionOp::IsNil(value)
        | MirOptionOp::IsNotNil(value)
        | MirOptionOp::Unwrap { value, .. } => rewrite_operand_constants(value, rewrite),
        MirOptionOp::Coalesce { value, fallback } => {
            rewrite_operand_constants(value, rewrite)
                && rewrite_operand_constants(fallback, rewrite)
        }
        MirOptionOp::Chain { base, link } => {
            rewrite_operand_constants(base, rewrite)
                && rewrite_option_chain_link_constants(link, rewrite)
        }
    }
}

/// Optional calls include both callee payload and arguments; field identities contain no constants.
fn rewrite_option_chain_link_constants(
    link: &mut MirOptionChainLink,
    rewrite: &mut impl FnMut(&mut MirConstant) -> bool,
) -> bool {
    match link {
        MirOptionChainLink::Field(_) | MirOptionChainLink::VariantField { .. } => true,
        MirOptionChainLink::Index(operand) => rewrite_operand_constants(operand, rewrite),
        MirOptionChainLink::Call { callee, args } => {
            rewrite_callee_constants(callee, rewrite)
                && args
                    .iter_mut()
                    .all(|arg| rewrite_operand_constants(arg, rewrite))
        }
    }
}

#[cfg(test)]
#[path = "generic_test.rs"]
mod tests;
