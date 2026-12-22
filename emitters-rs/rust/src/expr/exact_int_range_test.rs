//! `exact_int_range` proof pins: the conservative interval and
//! intermediate-safety facts an emitter may assume about exact integer
//! expressions (need 609bd925 unit 1 A5), with unknown for everything the
//! rules do not cover. Floor division and remainder over a sign-definite
//! divisor, and the trapping-integer-conversion intersection, extend the
//! covered shapes (kernel-clusters p2-d). Integer clamps over one literal,
//! the slot-bounded trapping conversion and immutable-local read-through
//! extend them further (fusion receipts perf-2026-11-04, increment 1).

use super::{
    Interval, LocalInits, ProveEnv, RangeProof, native_carrier, native_width, prove, prove_with,
    range_binder_hull,
};
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirCallArg, HirConversionTarget, HirExpression, HirExpressionKind,
    HirFunction, HirId, HirItem, HirItemKind, HirLiteral, HirLocal, HirModule, HirRangeKind,
    HirStatement, HirStatementKind, HirUnOp,
};
use radix_lexer::{Span, Symbol};
use radix_syntax::CallablePosture;
use radix_types::{
    IndexExpr, IntPolicy, NumericWidth, Primitive, SemanticMutability, Type, TypeId, TypeTable,
};

/// The `u64::MAX` magnitude a plain integer literal carries.
const U64_MAX: u64 = 18446744073709551615;

fn leaf(kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(1),
        kind,
        ty,
        span: Span::new(0, 0),
    }
}

fn literal(value: u64) -> HirExpression {
    leaf(HirExpressionKind::Literal(HirLiteral::Int(value)), None)
}

fn path(ty: Option<TypeId>) -> HirExpression {
    leaf(HirExpressionKind::Path(DefId(9001)), ty)
}

fn path_def(def: u32, ty: Option<TypeId>) -> HirExpression {
    leaf(HirExpressionKind::Path(DefId(def)), ty)
}

fn neg(operand: HirExpression) -> HirExpression {
    leaf(
        HirExpressionKind::Unary(HirUnOp::Neg, Box::new(operand)),
        None,
    )
}

fn binary(op: HirBinOp, lhs: HirExpression, rhs: HirExpression) -> HirExpression {
    leaf(
        HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)),
        None,
    )
}

/// A `tensor<E, [4]>` type.
fn tensor_of(types: &mut TypeTable, element: TypeId) -> TypeId {
    let shape = types.intern_index(IndexExpr::Literal(4));
    types.tensor_with_shape(element, shape)
}

/// A direct tensor element read `t[[0]]` of element type `element`.
fn load(from: TypeId, element: TypeId) -> HirExpression {
    leaf(
        HirExpressionKind::Index(Box::new(path(Some(from))), Box::new(literal(0))),
        Some(element),
    )
}

/// An effectful leaf: a call the analysis cannot see through.
fn call(types: &TypeTable) -> HirExpression {
    leaf(
        HirExpressionKind::Call(
            Box::new(path(Some(types.primitive(Primitive::Int)))),
            Vec::new(),
            Vec::new(),
            None,
        ),
        Some(types.primitive(Primitive::Int)),
    )
}

fn sized(types: &mut TypeTable, width: NumericWidth) -> TypeId {
    types.sized_numeric(Primitive::Int, width)
}

fn ranged(
    types: &mut TypeTable,
    policy: IntPolicy,
    width: NumericWidth,
    lo: i128,
    hi: i128,
) -> TypeId {
    types.ranged_int(policy, width, lo, hi)
}

fn alias_over(types: &mut TypeTable, inner: TypeId) -> TypeId {
    types.intern(Type::Alias(DefId(7001), inner))
}

/// A trapping ranged-cell leaf `[lo, hi]` at `i32` width.
fn ranged_leaf(types: &mut TypeTable, lo: i128, hi: i128) -> HirExpression {
    path(Some(ranged(
        types,
        IntPolicy::Trapping,
        NumericWidth::I32,
        lo,
        hi,
    )))
}

/// `source ↦ target`, an explicit conversion (the implicit store node shares
/// the HIR shape through `implicit`).
fn conversion(source: HirExpression, target: TypeId) -> HirExpression {
    leaf(
        HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(target),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        Some(target),
    )
}

fn conversion_with_recovery(
    source: HirExpression,
    target: TypeId,
    recovery: HirExpression,
) -> HirExpression {
    leaf(
        HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(target),
            params: Vec::new(),
            recovery: Some(Box::new(recovery)),
            route: None,
            implicit: None,
        },
        Some(target),
    )
}

fn proves(expr: &HirExpression, types: &TypeTable) -> Option<RangeProof> {
    prove(expr, types)
}

fn proves_interval(expr: &HirExpression, types: &TypeTable, lo: i128, hi: i128, safe: bool) {
    let proof = proves(expr, types).unwrap_or_else(|| {
        panic!("proof of {expr:?} is None, expected [{lo}, {hi}] with safe={safe}")
    });
    assert_eq!(proof.interval, Interval { lo, hi }, "interval of {expr:?}");
    assert_eq!(
        proof.intermediates_in_interval, safe,
        "intermediate fact of {expr:?}"
    );
}

/// [`proves_interval`] with the value envelope pinned exactly: the proof must
/// carry `Some([envelope_lo, envelope_hi])` beside the interval and the
/// intermediate fact.
fn proves_interval_with_envelope(
    expr: &HirExpression,
    types: &TypeTable,
    lo: i128,
    hi: i128,
    safe: bool,
    envelope_lo: i128,
    envelope_hi: i128,
) {
    assert_eq!(
        proves(expr, types),
        Some(RangeProof {
            interval: Interval { lo, hi },
            intermediates_in_interval: safe,
            envelope: Some(Interval {
                lo: envelope_lo,
                hi: envelope_hi,
            }),
        }),
        "proof of {expr:?}"
    );
}

// ---------------------------------------------------------------------------
// Leaves
// ---------------------------------------------------------------------------

#[test]
fn literal_proves_its_point_interval_up_to_the_container_top() {
    let types = TypeTable::new();
    proves_interval(&literal(255), &types, 255, 255, true);
    proves_interval(
        &literal(U64_MAX),
        &types,
        i128::from(U64_MAX),
        i128::from(U64_MAX),
        true,
    );
}

#[test]
fn bare_int_leaf_proves_the_i64_carrier() {
    let types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    proves_interval(
        &path(Some(int)),
        &types,
        i128::from(i64::MIN),
        i128::from(i64::MAX),
        true,
    );
}

#[test]
fn sized_leaf_proves_its_width_range() {
    let mut types = TypeTable::new();
    let u8_leaf = path(Some(sized(&mut types, NumericWidth::U8)));
    proves_interval(&u8_leaf, &types, 0, 255, true);
    let i16_leaf = path(Some(sized(&mut types, NumericWidth::I16)));
    proves_interval(
        &i16_leaf,
        &types,
        i128::from(i16::MIN),
        i128::from(i16::MAX),
        true,
    );
}

#[test]
fn ranged_leaf_proves_the_cell_range_under_every_policy() {
    let mut types = TypeTable::new();
    for policy in [
        IntPolicy::Trapping,
        IntPolicy::Wrapping,
        IntPolicy::Saturating,
    ] {
        let cell = path(Some(ranged(&mut types, policy, NumericWidth::U8, 5, 200)));
        proves_interval(&cell, &types, 5, 200, true);
    }
}

#[test]
fn alias_leaf_peels_to_its_stored_range() {
    let mut types = TypeTable::new();
    let u8_leaf = sized(&mut types, NumericWidth::U8);
    proves_interval(
        &path(Some(alias_over(&mut types, u8_leaf))),
        &types,
        0,
        255,
        true,
    );
    // An alias chain peels to the same stored form.
    let inner = alias_over(&mut types, u8_leaf);
    let chained = alias_over(&mut types, inner);
    proves_interval(&path(Some(chained)), &types, 0, 255, true);
    // An alias over a ranged cell peels to the cell's range.
    let cell = ranged(&mut types, IntPolicy::Trapping, NumericWidth::I8, -3, 3);
    proves_interval(
        &path(Some(alias_over(&mut types, cell))),
        &types,
        -3,
        3,
        true,
    );
}

// ---------------------------------------------------------------------------
// Unknown and effectful leaves
// ---------------------------------------------------------------------------

#[test]
fn unbounded_inf_leaf_is_unknown() {
    let mut types = TypeTable::new();
    let inf_leaf = path(Some(sized(&mut types, NumericWidth::Inf)));
    assert_eq!(proves(&inf_leaf, &types), None);
}

#[test]
fn policy_word_leaf_is_unknown() {
    let mut types = TypeTable::new();
    // A full-width wrapping range interns as the `wrapping<u64>` word.
    let word = ranged(
        &mut types,
        IntPolicy::Wrapping,
        NumericWidth::U64,
        0,
        i128::from(U64_MAX),
    );
    assert_eq!(proves(&path(Some(word)), &types), None);
}

#[test]
fn non_integer_and_untyped_leaves_are_unknown() {
    let types = TypeTable::new();
    let float_leaf = path(Some(types.primitive(Primitive::Float)));
    assert_eq!(proves(&float_leaf, &types), None);
    assert_eq!(proves(&path(None), &types), None);
}

#[test]
fn effectful_call_leaf_is_unknown() {
    let types = TypeTable::new();
    assert_eq!(proves(&call(&types), &types), None);
}

#[test]
fn bigint_literal_is_unknown() {
    let types = TypeTable::new();
    let big = leaf(
        HirExpressionKind::Literal(HirLiteral::BigInt("2".into())),
        None,
    );
    assert_eq!(proves(&big, &types), None);
}

// ---------------------------------------------------------------------------
// Tensor and list element reads
// ---------------------------------------------------------------------------

#[test]
fn tensor_load_proves_the_full_element_interval() {
    let mut types = TypeTable::new();
    let i8_elem = sized(&mut types, NumericWidth::I8);
    let i8_tensor = tensor_of(&mut types, i8_elem);
    proves_interval(&load(i8_tensor, i8_elem), &types, -128, 127, true);
    let i32_elem = sized(&mut types, NumericWidth::I32);
    let i32_tensor = tensor_of(&mut types, i32_elem);
    proves_interval(
        &load(i32_tensor, i32_elem),
        &types,
        i128::from(i32::MIN),
        i128::from(i32::MAX),
        true,
    );
    let i64_elem = sized(&mut types, NumericWidth::I64);
    let i64_tensor = tensor_of(&mut types, i64_elem);
    proves_interval(
        &load(i64_tensor, i64_elem),
        &types,
        i128::from(i64::MIN),
        i128::from(i64::MAX),
        true,
    );
    let u64_elem = sized(&mut types, NumericWidth::U64);
    let u64_tensor = tensor_of(&mut types, u64_elem);
    proves_interval(
        &load(u64_tensor, u64_elem),
        &types,
        0,
        i128::from(U64_MAX),
        true,
    );
}

#[test]
fn tensor_load_peels_aliases_and_refs_to_the_element_interval() {
    let mut types = TypeTable::new();
    let i32_elem = sized(&mut types, NumericWidth::I32);
    let tensor = tensor_of(&mut types, i32_elem);
    // An alias over the tensor is the same storage: the element interval
    // peels through unchanged.
    let aliased = alias_over(&mut types, tensor);
    proves_interval(
        &load(aliased, i32_elem),
        &types,
        i128::from(i32::MIN),
        i128::from(i32::MAX),
        true,
    );
    // A `ref`/marked tensor parameter reads the same storage.
    let referenced = types.reference(SemanticMutability::Mutable, tensor);
    proves_interval(
        &load(referenced, i32_elem),
        &types,
        i128::from(i32::MIN),
        i128::from(i32::MAX),
        true,
    );
}

#[test]
fn list_load_proves_bounded_integer_elements_and_native_product_width() {
    let mut types = TypeTable::new();
    let i32_elem = sized(&mut types, NumericWidth::I32);
    let bounded_capacity = types.intern_index(IndexExpr::Literal(8));
    let lists = [
        types.array(i32_elem),
        types.bounded_array(i32_elem, bounded_capacity),
        types.ranged_array(i32_elem, 1, Some(8)),
    ];
    for list in lists {
        let read = load(list, i32_elem);
        proves_interval(
            &read,
            &types,
            i128::from(i32::MIN),
            i128::from(i32::MAX),
            true,
        );
        let product = binary(HirBinOp::Mul, read.clone(), read);
        let proof = proves(&product, &types).expect("bounded list product proves");
        assert_eq!(proof.interval.lo, -4_611_686_016_279_904_256);
        assert_eq!(proof.interval.hi, 4_611_686_018_427_387_904);
        assert_eq!(super::native_width(&proof), Some(NumericWidth::I64));
    }
}

#[test]
fn list_load_peels_aliases_and_refs_and_supports_widening_conversion() {
    let mut types = TypeTable::new();
    let i32_elem = sized(&mut types, NumericWidth::I32);
    let i64_ty = sized(&mut types, NumericWidth::I64);
    let list = types.array(i32_elem);
    let aliased = alias_over(&mut types, list);
    proves_interval(
        &load(aliased, i32_elem),
        &types,
        i128::from(i32::MIN),
        i128::from(i32::MAX),
        true,
    );
    let referenced = types.reference(SemanticMutability::Mutable, list);
    let read = load(referenced, i32_elem);
    proves_interval(
        &conversion(read, i64_ty),
        &types,
        i128::from(i32::MIN),
        i128::from(i32::MAX),
        true,
    );
}

#[test]
fn non_tensor_non_list_and_non_integer_element_loads_are_unknown() {
    let mut types = TypeTable::new();
    let i32_elem = sized(&mut types, NumericWidth::I32);
    // Queues and scalar objects are not direct indexed list/tensor reads.
    assert_eq!(proves(&load(types.queue(i32_elem), i32_elem), &types), None);
    let list = types.array(i32_elem);
    let option = types.option(i32_elem);
    let nullable_read = leaf(
        HirExpressionKind::Index(Box::new(path(Some(list))), Box::new(literal(0))),
        Some(option),
    );
    assert_eq!(proves(&nullable_read, &types), None);
    // A float-element tensor or list has no integer interval to prove.
    let float_elem = types.primitive(Primitive::Float);
    let float_tensor = tensor_of(&mut types, float_elem);
    assert_eq!(proves(&load(float_tensor, float_elem), &types), None);
    assert_eq!(
        proves(&load(types.array(float_elem), float_elem), &types),
        None
    );
}

#[test]
fn stencil_shaped_sum_of_tensor_loads_proves_its_wide_interval_and_a_fitting_final_value() {
    let mut types = TypeTable::new();
    let i32_elem = sized(&mut types, NumericWidth::I32);
    let tensor = tensor_of(&mut types, i32_elem);
    let (a, b, c) = (
        load(tensor, i32_elem),
        load(tensor, i32_elem),
        load(tensor, i32_elem),
    );
    // `a + 2*b + c` over three i32 loads: the stencil's intermediate is the
    // 34-bit interval [-2^33, 2^33 - 4], with every nested intermediate
    // inside it, so the whole sum computes in one i64 carrier.
    let sum = binary(
        HirBinOp::Add,
        binary(
            HirBinOp::Add,
            a.clone(),
            binary(HirBinOp::Mul, literal(2), b.clone()),
        ),
        c.clone(),
    );
    proves_interval(&sum, &types, -(1 << 33), (1 << 33) - 4, true);
    // The masked sum `sum * 0` proves the i32-fitting final value [0, 0]
    // while the 34-bit sum escapes it as an intermediate: the ruling-17a
    // caution — the value fits, the computation still traps on what it
    // computes to get there. (The analysis is interval-based, never
    // relational: a syntactic `sum - sum` proves its wide interval.)
    proves_interval(
        &binary(HirBinOp::Mul, sum.clone(), literal(0)),
        &types,
        0,
        0,
        false,
    );
}

#[test]
fn tensor_load_trees_track_intermediates_under_negation_and_multiplication() {
    let mut types = TypeTable::new();
    let i8_elem = sized(&mut types, NumericWidth::I8);
    let i8_tensor = tensor_of(&mut types, i8_elem);
    let (a, b) = (load(i8_tensor, i8_elem), load(i8_tensor, i8_elem));
    // `-(a - b)` over i8 loads: symmetric interval, operand values inside.
    let symmetric = binary(HirBinOp::Sub, a.clone(), b.clone());
    proves_interval(&neg(symmetric.clone()), &types, -255, 255, true);
    // A bare negated load keeps the operand as an escaping intermediate.
    proves_interval(&neg(a.clone()), &types, -127, 128, false);
    // Products of differences stay provable end to end: [-255, 255] squared
    // covers both operands.
    proves_interval(
        &binary(HirBinOp::Mul, symmetric.clone(), symmetric),
        &types,
        -65025,
        65025,
        true,
    );
}

// ---------------------------------------------------------------------------
// Unary negation
// ---------------------------------------------------------------------------

#[test]
fn negation_mirrors_the_interval_but_loses_intermediate_safety() {
    let mut types = TypeTable::new();
    let u8_leaf = path(Some(sized(&mut types, NumericWidth::U8)));
    // Computing `-x` holds `x` itself as an intermediate, and `0..255` does
    // not fit `[-255, 0]`.
    proves_interval(&neg(u8_leaf.clone()), &types, -255, 0, false);
    // A negated literal at the container's bottom edge stays a point proof.
    proves_interval(
        &neg(literal(9223372036854775808)),
        &types,
        i128::from(i64::MIN),
        i128::from(i64::MIN),
        false,
    );
}

#[test]
fn negation_over_a_symmetric_interval_keeps_everything_provable() {
    let mut types = TypeTable::new();
    let u8_leaf = path(Some(sized(&mut types, NumericWidth::U8)));
    // `-(a - b)` over `u8` leaves: the signed subtraction is symmetric, so
    // the whole computation fits `i16` with no wider intermediate.
    let symmetric = binary(HirBinOp::Sub, u8_leaf.clone(), u8_leaf);
    proves_interval(&neg(symmetric), &types, -255, 255, true);
}

// ---------------------------------------------------------------------------
// Addition, subtraction, multiplication
// ---------------------------------------------------------------------------

#[test]
fn u8_leaves_add_to_zero_through_five_ten() {
    let mut types = TypeTable::new();
    let lhs = path(Some(sized(&mut types, NumericWidth::U8)));
    let rhs = path(Some(sized(&mut types, NumericWidth::U8)));
    proves_interval(&binary(HirBinOp::Add, lhs, rhs), &types, 0, 510, true);
}

#[test]
fn signed_subtraction_crosses_the_operand_interval() {
    let mut types = TypeTable::new();
    let lhs = path(Some(sized(&mut types, NumericWidth::I8)));
    let rhs = path(Some(sized(&mut types, NumericWidth::I8)));
    proves_interval(&binary(HirBinOp::Sub, lhs, rhs), &types, -255, 255, true);
}

#[test]
fn mixed_sign_multiplication_takes_the_corner_extremes() {
    let mut types = TypeTable::new();
    let lhs = path(Some(sized(&mut types, NumericWidth::I8)));
    let rhs = path(Some(sized(&mut types, NumericWidth::I8)));
    // `i8::MIN * i8::MIN` is the positive extreme, `i8::MIN * i8::MAX` the
    // negative one: the corners decide both ends.
    proves_interval(
        &binary(HirBinOp::Mul, lhs, rhs),
        &types,
        -16256,
        16384,
        true,
    );
}

#[test]
fn nested_product_plus_leaf_stays_inside_one_narrow_width() {
    let mut types = TypeTable::new();
    let u8_leaf = path(Some(sized(&mut types, NumericWidth::U8)));
    let product = binary(HirBinOp::Mul, u8_leaf.clone(), u8_leaf.clone());
    // `a * b + c` computes end to end in `u16`: every intermediate lies in
    // `[0, 65280]`.
    proves_interval(
        &binary(HirBinOp::Add, product, u8_leaf),
        &types,
        0,
        65280,
        true,
    );
}

// ---------------------------------------------------------------------------
// Cap boundaries
// ---------------------------------------------------------------------------

#[test]
fn u64_leaves_subtract_to_the_container_edges() {
    let mut types = TypeTable::new();
    let lhs = path(Some(sized(&mut types, NumericWidth::U64)));
    let rhs = path(Some(sized(&mut types, NumericWidth::U64)));
    let top = i128::from(U64_MAX);
    proves_interval(&binary(HirBinOp::Sub, lhs, rhs), &types, -top, top, true);
}

#[test]
fn interval_beyond_the_container_is_proven_as_mathematics() {
    let mut types = TypeTable::new();
    let u64_leaf = path(Some(sized(&mut types, NumericWidth::U64)));
    // `u64::MAX * 2^32` leaves the runtime cap (ruling 17a) but stays inside
    // `i128`: the interval is proven, with the operands as its only
    // intermediates. The proof reports the mathematics; whether the language
    // traps on the wide value is the emitter's ruling-17a duty, not this
    // fact's.
    proves_interval(
        &binary(HirBinOp::Mul, u64_leaf, literal(4294967296)),
        &types,
        0,
        i128::from(U64_MAX)
            .checked_mul(4294967296)
            .expect("2^96 - 2^32 fits i128"),
        true,
    );
}

// ---------------------------------------------------------------------------
// Nested overflow and cancellation
// ---------------------------------------------------------------------------

#[test]
fn analysis_overflow_is_unknown_even_when_the_result_cancels() {
    let mut types = TypeTable::new();
    let u64_leaf = path(Some(sized(&mut types, NumericWidth::U64)));
    // `u64::MAX * u64::MAX` leaves `i128` checked arithmetic: the analysis
    // itself overflows.
    let overflowing = binary(HirBinOp::Mul, u64_leaf.clone(), u64_leaf.clone());
    assert_eq!(proves(&overflowing, &types), None);
    // Mathematically `X - X` cancels to `[0, 0]`; the analysis refuses, and
    // never rescues a failed sub-proof through the result or the root's
    // range-rule type.
    let cancelled = binary(HirBinOp::Sub, overflowing.clone(), overflowing);
    assert_eq!(proves(&cancelled, &types), None);
}

#[test]
fn nested_overflow_cancelling_to_a_point_proves_the_result_not_the_intermediates() {
    let types = TypeTable::new();
    let a = literal(281474976710656); // 2^48
    let nested = binary(HirBinOp::Mul, a.clone(), a.clone());
    // The nested value `2^96` is beyond the runtime cap: the exact path
    // traps on it, while the whole subtraction cancels to zero. The proof
    // carries both facts separately, and the root's own (tiny) range-rule
    // type proves nothing about the nested value.
    proves_interval(
        &binary(HirBinOp::Sub, nested.clone(), nested),
        &types,
        0,
        0,
        false,
    );
}

// ---------------------------------------------------------------------------
// Floor division and remainder (kernel-clusters p2-d)
// ---------------------------------------------------------------------------

#[test]
fn floor_division_proves_the_corner_interval_over_a_positive_divisor() {
    let mut types = TypeTable::new();
    let dividend = ranged_leaf(&mut types, -5, 5);
    // Floor semantics toward −∞: floor(−5/2) = −3 (one below the truncating
    // −2) and floor(5/2) = 2; the inner corners (−5/3 = −2, 5/3 = 1) lie
    // inside. The dividend's own values escape the quotient, and a division
    // never licenses the intermediate fact (see
    // `division_and_remainder_envelope_needs_a_strictly_positive_divisor`).
    proves_interval(
        &binary(HirBinOp::Div, dividend.clone(), literal(2)),
        &types,
        -3,
        2,
        false,
    );
    // A divisor interval [2, 3] takes the same extremes at its own corners.
    let divisor = ranged_leaf(&mut types, 2, 3);
    proves_interval(
        &binary(HirBinOp::Div, dividend, divisor),
        &types,
        -3,
        2,
        false,
    );
}

#[test]
fn floor_division_over_a_negative_divisor_takes_the_negative_corners() {
    let mut types = TypeTable::new();
    let dividend = ranged_leaf(&mut types, -5, 5);
    // floor(5/−2) = −3 is the minimum (toward −∞ past the truncating −2) and
    // floor(−5/−2) = 2 the maximum; the −3-magnitude corners sit inside.
    let divisor = ranged_leaf(&mut types, -3, -2);
    proves_interval(
        &binary(HirBinOp::Div, dividend, divisor),
        &types,
        -3,
        2,
        false,
    );
    // A point negative divisor over a wider dividend: floor(7/−2) = −4 and
    // floor(−7/−2) = 3.
    let wide = ranged_leaf(&mut types, -7, 7);
    proves_interval(
        &binary(HirBinOp::Div, wide, neg(literal(2))),
        &types,
        -4,
        3,
        false,
    );
}

#[test]
fn stencil_shaped_division_proves_the_i32_cell_exactly() {
    let mut types = TypeTable::new();
    let i32_elem = sized(&mut types, NumericWidth::I32);
    let tensor = tensor_of(&mut types, i32_elem);
    let (a, b, c) = (
        load(tensor, i32_elem),
        load(tensor, i32_elem),
        load(tensor, i32_elem),
    );
    let sum = binary(
        HirBinOp::Add,
        binary(HirBinOp::Add, a, binary(HirBinOp::Mul, literal(2), b)),
        c,
    );
    // The advance kernel's store shape: [−2^33, 2^33 − 4] / 4 proves
    // floor(−2^33/4) = −2^31 = i32::MIN and floor((2^33 − 4)/4) = 2^31 − 1 =
    // i32::MAX — the quotient lands exactly in the i32 cell, so the store's
    // trap check is provably never taken. The 34-bit sum is an intermediate
    // the quotient interval does not hold (ruling 17a): the computation
    // keeps the exact division.
    proves_interval(
        &binary(HirBinOp::Div, sum, literal(4)),
        &types,
        i128::from(i32::MIN),
        i128::from(i32::MAX),
        false,
    );
}

#[test]
fn floor_remainder_takes_the_divisor_sign() {
    let mut types = TypeTable::new();
    // Hand derivation (the initialize kernel's bound): Faber's `%` is the
    // floor remainder `a − 256·floor(a/256)`, which by the division
    // algorithm lies in [0, 255] for EVERY integer `a` — the divisor's
    // sign, never the truncating [−255, 255] a C-style `%` would need
    // (floor semantics put −1 % 256 at 255, not −1).
    let any_i32 = path(Some(sized(&mut types, NumericWidth::I32)));
    proves_interval(
        &binary(HirBinOp::Mod, any_i32, literal(256)),
        &types,
        0,
        255,
        false,
    );
    // A negative divisor mirrors into [divisor.lo + 1, 0]: over [−3, −2]
    // every remainder lies in [−2, 0] (b1 carries the largest magnitude).
    let dividend = ranged_leaf(&mut types, -5, 5);
    let divisor = ranged_leaf(&mut types, -3, -2);
    proves_interval(
        &binary(HirBinOp::Mod, dividend, divisor),
        &types,
        -2,
        0,
        false,
    );
}

#[test]
fn division_by_a_zero_containing_spanning_or_unknown_operand_is_unknown() {
    let mut types = TypeTable::new();
    let dividend = ranged_leaf(&mut types, -5, 5);
    // A divisor interval containing zero — [0, 255] here — may divide by
    // zero: the division traps, and its interval is not worth computing.
    let zero_containing = path(Some(sized(&mut types, NumericWidth::U8)));
    for op in [HirBinOp::Div, HirBinOp::Mod] {
        assert_eq!(
            proves(
                &binary(op, dividend.clone(), zero_containing.clone()),
                &types
            ),
            None,
            "{op:?} by a zero-containing divisor is unknown"
        );
    }
    // A divisor spanning both signs contains zero too — the same refusal.
    let spanning = ranged_leaf(&mut types, -3, 5);
    for op in [HirBinOp::Div, HirBinOp::Mod] {
        assert_eq!(
            proves(&binary(op, dividend.clone(), spanning.clone()), &types),
            None,
            "{op:?} by a sign-spanning divisor is unknown"
        );
    }
    // A point zero divisor, an unknown divisor, an unknown dividend: the
    // analysis never rescues a failed sub-proof through the result.
    for op in [HirBinOp::Div, HirBinOp::Mod] {
        assert_eq!(
            proves(&binary(op, dividend.clone(), literal(0)), &types),
            None,
            "{op:?} by zero is unknown"
        );
        assert_eq!(
            proves(&binary(op, dividend.clone(), call(&types)), &types),
            None,
            "{op:?} by an unknown divisor is unknown"
        );
        assert_eq!(
            proves(&binary(op, call(&types), literal(4)), &types),
            None,
            "{op:?} of an unknown dividend is unknown"
        );
    }
}

#[test]
fn division_and_remainder_envelope_needs_a_strictly_positive_divisor() {
    let mut types = TypeTable::new();
    let dividend = path(Some(sized(&mut types, NumericWidth::U8)));
    // Over a strictly positive divisor — the point [4, 4] or an interval
    // whose low end is positive, [1, 7] — the proof carries an envelope: the
    // hull of the operand envelopes and the result, every value the native
    // division or remainder could produce. The interval still never carries
    // the intermediate fact (need 609bd925), so `native_width` stays None.
    proves_interval_with_envelope(
        &binary(HirBinOp::Div, dividend.clone(), literal(4)),
        &types,
        0,
        63,
        false,
        0,
        255,
    );
    proves_interval_with_envelope(
        &binary(HirBinOp::Mod, dividend.clone(), literal(4)),
        &types,
        0,
        3,
        false,
        0,
        255,
    );
    proves_interval_with_envelope(
        &binary(
            HirBinOp::Div,
            dividend.clone(),
            ranged_leaf(&mut types, 1, 7),
        ),
        &types,
        0,
        255,
        false,
        0,
        255,
    );
    proves_interval_with_envelope(
        &binary(
            HirBinOp::Mod,
            dividend.clone(),
            ranged_leaf(&mut types, 1, 7),
        ),
        &types,
        0,
        6,
        false,
        0,
        255,
    );
    // A negative divisor keeps the `MIN / −1` trap: the interval survives,
    // the envelope does not.
    let negative = binary(
        HirBinOp::Div,
        dividend.clone(),
        ranged_leaf(&mut types, -4, -4),
    );
    let proof = proves(&negative, &types).expect("a sign-definite negative divisor proves");
    assert_eq!(proof.envelope, None, "no envelope over a negative divisor");
    assert_eq!(native_width(&proof), None);
    let negative_mod = binary(
        HirBinOp::Mod,
        dividend.clone(),
        ranged_leaf(&mut types, -4, -4),
    );
    let proof = proves(&negative_mod, &types).expect("the remainder proves too");
    assert_eq!(proof.envelope, None);
    assert_eq!(native_width(&proof), None);
    // A divisor that may be zero — spanning signs or touching zero — proves
    // nothing at all: the division traps and the analysis refuses.
    for divisor in [
        ranged_leaf(&mut types, -1, 3),
        ranged_leaf(&mut types, 0, 5),
    ] {
        for op in [HirBinOp::Div, HirBinOp::Mod] {
            assert_eq!(
                proves(&binary(op, dividend.clone(), divisor.clone()), &types),
                None,
                "{op:?} by a zero-containing divisor is unknown"
            );
        }
    }
    // An unknown divisor is the same refusal.
    for op in [HirBinOp::Div, HirBinOp::Mod] {
        assert_eq!(
            proves(&binary(op, dividend.clone(), call(&types)), &types),
            None,
            "{op:?} by an unknown divisor is unknown"
        );
    }
}

#[test]
fn stencil_division_carries_the_four_load_envelope_and_an_i64_carrier() {
    let mut types = TypeTable::new();
    let i32_elem = sized(&mut types, NumericWidth::I32);
    let tensor = tensor_of(&mut types, i32_elem);
    let (a, b, c, d) = (
        load(tensor, i32_elem),
        load(tensor, i32_elem),
        load(tensor, i32_elem),
        load(tensor, i32_elem),
    );
    // Four i32 loads summed and divided by 4 — the stencil mean: the
    // quotient interval is exactly the i32 range, the envelope is the
    // 34-bit sum [4·i32::MIN, 4·i32::MAX], and the envelope licenses an
    // I64 native carrier while `native_width` stays refused (the division
    // never carries the intermediate fact).
    let sum = binary(
        HirBinOp::Add,
        binary(HirBinOp::Add, a, b),
        binary(HirBinOp::Add, c, d),
    );
    let division = binary(HirBinOp::Div, sum, literal(4));
    let proof = proves(&division, &types).expect("the stencil mean proves");
    assert_eq!(
        proof.interval,
        Interval {
            lo: i128::from(i32::MIN),
            hi: i128::from(i32::MAX),
        }
    );
    assert_eq!(
        proof.envelope,
        Some(Interval {
            lo: 4 * i128::from(i32::MIN),
            hi: 4 * i128::from(i32::MAX),
        })
    );
    assert_eq!(native_width(&proof), None);
    assert_eq!(native_carrier(&proof), Some(NumericWidth::I64));
}

#[test]
fn division_of_a_shifted_leaf_proves_the_operand_envelope_and_an_i16_carrier() {
    let mut types = TypeTable::new();
    let u8_leaf = path(Some(sized(&mut types, NumericWidth::U8)));
    // `(x − 5) / 2` over a u8 leaf: the quotient is [-3, 125] but the
    // computation's values span [−5, 255] — the hull of the subtraction —
    // and the smallest width holding it is I16.
    let shifted = binary(
        HirBinOp::Div,
        binary(HirBinOp::Sub, u8_leaf, literal(5)),
        literal(2),
    );
    proves_interval_with_envelope(&shifted, &types, -3, 125, false, -5, 255);
    let proof = proves(&shifted, &types).expect("the shifted division proves");
    assert_eq!(native_carrier(&proof), Some(NumericWidth::I16));
}

#[test]
fn every_positive_literal_divisor_computes_in_i8_and_matches_euclid() {
    let mut types = TypeTable::new();
    let i8_leaf = path(Some(sized(&mut types, NumericWidth::I8)));
    // Every literal divisor 1..=127 over an i8 leaf: the whole computation —
    // dividend, divisor, quotient or remainder — lands inside i8, so the
    // envelope licenses the I8 native carrier.
    for b in 1_u64..=127 {
        let divisor = literal(b);
        for op in [HirBinOp::Div, HirBinOp::Mod] {
            let proof = proves(&binary(op, i8_leaf.clone(), divisor.clone()), &types)
                .unwrap_or_else(|| panic!("{op:?} by {b} over i8 proves"));
            assert_eq!(
                native_carrier(&proof),
                Some(NumericWidth::I8),
                "{op:?} by {b} computes natively in i8"
            );
            assert_eq!(
                proof.envelope,
                Some(Interval {
                    lo: i128::from(i8::MIN),
                    hi: i128::from(i8::MAX),
                }),
                "{op:?} by {b} envelopes the whole i8 computation"
            );
            assert_eq!(native_width(&proof), None);
        }
    }
    // The floor semantics the prover assumes are exactly i8's euclidean
    // division: `div_euclid` floors toward −∞ and `rem_euclid` is the
    // remainder of that quotient, for every dividend and every positive
    // divisor — so the proven interval bounds the real operation.
    for a in i128::from(i8::MIN)..=i128::from(i8::MAX) {
        for b in 1_i128..=127 {
            let quotient = super::floor_div(a, b).expect("b > 0 cannot trap or overflow");
            let remainder = a - b * quotient;
            let (a, b) = (
                i8::try_from(a).expect("a is an i8"),
                i8::try_from(b).expect("b is an i8"),
            );
            assert_eq!(i128::from(a.div_euclid(b)), quotient);
            assert_eq!(i128::from(a.rem_euclid(b)), remainder);
        }
    }
}

#[test]
fn a_native_width_always_carries_its_own_envelope() {
    let mut types = TypeTable::new();
    let u8_leaf = path(Some(sized(&mut types, NumericWidth::U8)));
    let i8_leaf = path(Some(sized(&mut types, NumericWidth::I8)));
    let i32_slot = sized(&mut types, NumericWidth::I32);
    let cell = ranged(&mut types, IntPolicy::Trapping, NumericWidth::I16, -3, 3);
    let inits = LocalInits::default();
    let env = clamp_env(&inits);
    let contained = ranged_leaf(&mut types, 0, 3);
    // One fixture per covered prover: addition (plain and the additive
    // shift), subtraction, multiplication, negation, clamp, mask, and both
    // conversion outcomes. The contained clamp carries the intermediate
    // fact, so its invariant is not vacuous.
    let fixtures = [
        binary(HirBinOp::Add, u8_leaf.clone(), u8_leaf.clone()),
        binary(HirBinOp::Add, u8_leaf.clone(), literal(1)),
        binary(
            HirBinOp::Add,
            binary(HirBinOp::Add, u8_leaf.clone(), literal(1)),
            literal(1),
        ),
        binary(HirBinOp::Sub, i8_leaf.clone(), i8_leaf.clone()),
        binary(
            HirBinOp::Mul,
            binary(HirBinOp::Sub, i8_leaf.clone(), i8_leaf.clone()),
            binary(HirBinOp::Sub, i8_leaf.clone(), i8_leaf.clone()),
        ),
        neg(binary(HirBinOp::Sub, i8_leaf.clone(), i8_leaf.clone())),
        binary(HirBinOp::BitAnd, u8_leaf.clone(), literal(3)),
        binary(HirBinOp::BitAnd, contained.clone(), literal(3)),
        conversion(i8_leaf.clone(), i32_slot),
        conversion(i8_leaf, cell),
    ];
    let env_fixtures = [
        i32_clamp_chain(path(Some(i32_slot))),
        method_call(contained.clone(), MAXIMUS, literal(0)),
        method_call(contained.clone(), MAXIMUS, ranged_leaf(&mut types, 0, 2)),
        method_call(contained, MINIMUS, ranged_leaf(&mut types, 1, 3)),
    ];
    let proofs = fixtures
        .iter()
        .map(|fixture| proves(fixture, &types))
        .chain(
            env_fixtures
                .iter()
                .map(|fixture| prove_with(Some(&env), fixture, &types)),
        );
    for proof in proofs.flatten() {
        if let Some(width) = native_width(&proof) {
            assert_eq!(
                native_carrier(&proof),
                Some(width),
                "the carrier is the width when it exists"
            );
            let (lo, hi) = width
                .integer_range()
                .expect("every candidate width has a range");
            let envelope = proof
                .envelope
                .expect("an intermediate-contained proof has an envelope");
            assert!(
                lo <= envelope.lo && envelope.hi <= hi,
                "the native width holds the envelope"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Trapping integer conversions (kernel-clusters p2-d)
// ---------------------------------------------------------------------------

#[test]
fn trapping_integer_conversion_intersects_the_source_interval() {
    let mut types = TypeTable::new();
    // The initialize kernel's store source: `(17 * i + 3) % 256 ↦ i32` over
    // a full-range `int`. The rem is provably [0, 255], the trapping `↦ i32`
    // conversion is identity-or-trap, so the intersection keeps [0, 255]
    // (with the rem's refused intermediates).
    let i64_ty = types.primitive(Primitive::Int);
    let rem = binary(
        HirBinOp::Mod,
        binary(
            HirBinOp::Mul,
            literal(17),
            binary(HirBinOp::Add, path(Some(i64_ty)), literal(3)),
        ),
        literal(256),
    );
    let i32_ty = sized(&mut types, NumericWidth::I32);
    proves_interval(&conversion(rem, i32_ty), &types, 0, 255, false);
    // A widening conversion changes nothing: the source interval survives
    // with its contained intermediates.
    let i8_leaf = path(Some(sized(&mut types, NumericWidth::I8)));
    proves_interval(
        &conversion(i8_leaf.clone(), i32_ty),
        &types,
        -128,
        127,
        true,
    );
    // A trapping ranged target cuts what escapes: [−3, 3] over an i8 source
    // keeps the interval but loses the intermediates (the source's own
    // values lie outside the cell).
    let cell = ranged(&mut types, IntPolicy::Trapping, NumericWidth::I16, -3, 3);
    proves_interval(&conversion(i8_leaf, cell), &types, -3, 3, false);
}

#[test]
fn trapping_integer_conversion_failures_are_unknown() {
    let mut types = TypeTable::new();
    let i64_ty = types.primitive(Primitive::Int);
    let i64_leaf = path(Some(i64_ty));
    let u8_ty = sized(&mut types, NumericWidth::U8);
    // An empty intersection always traps: no value exists to prove, so the
    // proof fails closed instead of reporting the empty interval.
    assert_eq!(proves(&conversion(literal(300), u8_ty), &types), None);
    // Words reduce or clamp — the value changes, so no interval survives.
    let word = types.intern(Type::ModularWord(NumericWidth::U8));
    assert_eq!(proves(&conversion(i64_leaf.clone(), word), &types), None);
    let saturating = types.intern(Type::SaturatingWord(NumericWidth::U8));
    assert_eq!(
        proves(&conversion(i64_leaf.clone(), saturating), &types),
        None
    );
    // Ranged cells under a value-changing policy refuse too.
    for policy in [IntPolicy::Wrapping, IntPolicy::Saturating] {
        let cell = ranged(&mut types, policy, NumericWidth::I32, 0, 9);
        assert_eq!(proves(&conversion(i64_leaf.clone(), cell), &types), None);
    }
    // Floats are not integers.
    let float_ty = types.primitive(Primitive::Float);
    assert_eq!(
        proves(&conversion(i64_leaf.clone(), float_ty), &types),
        None
    );
    // An unknown source no longer refuses the whole conversion: the slot
    // alone bounds the identity-or-trap result (increment 1b, pinned by
    // `trapping_conversion_from_an_unknown_source_proves_the_slot`).
}

#[test]
fn trapping_integer_conversion_unions_recovery_with_successful_values() {
    let mut types = TypeTable::new();
    let source = path(Some(ranged(
        &mut types,
        IntPolicy::Trapping,
        NumericWidth::I16,
        -100,
        100,
    )));
    let u8_ty = sized(&mut types, NumericWidth::U8);
    proves_interval(
        &conversion_with_recovery(source, u8_ty, literal(200)),
        &types,
        0,
        200,
        false,
    );
}

#[test]
fn reachable_conversion_recovery_must_have_a_proof() {
    let mut types = TypeTable::new();
    let source = path(Some(ranged(
        &mut types,
        IntPolicy::Trapping,
        NumericWidth::I16,
        -100,
        100,
    )));
    let u8_ty = sized(&mut types, NumericWidth::U8);
    assert_eq!(
        proves(
            &conversion_with_recovery(source, u8_ty, call(&types)),
            &types
        ),
        None
    );
}

#[test]
fn infallible_conversion_keeps_its_proof_without_proving_unreachable_recovery() {
    let mut types = TypeTable::new();
    let source = path(Some(ranged(
        &mut types,
        IntPolicy::Trapping,
        NumericWidth::I16,
        0,
        100,
    )));
    let u8_ty = sized(&mut types, NumericWidth::U8);
    proves_interval(
        &conversion_with_recovery(source, u8_ty, call(&types)),
        &types,
        0,
        100,
        true,
    );
}

#[test]
fn conversion_recovery_proves_even_when_every_source_value_fails() {
    let mut types = TypeTable::new();
    let source = path(Some(ranged(
        &mut types,
        IntPolicy::Trapping,
        NumericWidth::I16,
        -100,
        -1,
    )));
    let u8_ty = sized(&mut types, NumericWidth::U8);
    proves_interval(
        &conversion_with_recovery(source, u8_ty, literal(200)),
        &types,
        200,
        200,
        false,
    );
}

#[test]
fn recovery_proof_uses_the_fallback_computation_not_its_result_type() {
    let mut types = TypeTable::new();
    let source = path(Some(ranged(
        &mut types,
        IntPolicy::Trapping,
        NumericWidth::I16,
        -1,
        0,
    )));
    let u8_ty = sized(&mut types, NumericWidth::U8);
    // The fallback's result type is only a range-rule marker. The exact
    // addition can produce 300 before it reaches any typed slot.
    let fallback = leaf(
        HirExpressionKind::Binary(
            HirBinOp::Add,
            Box::new(literal(100)),
            Box::new(literal(200)),
        ),
        Some(u8_ty),
    );
    proves_interval(
        &conversion_with_recovery(source, u8_ty, fallback),
        &types,
        0,
        300,
        false,
    );
}

// ---------------------------------------------------------------------------
// Operators not started in this unit
// ---------------------------------------------------------------------------

#[test]
fn other_integer_operators_are_unknown() {
    let mut types = TypeTable::new();
    let lhs = path(Some(sized(&mut types, NumericWidth::U8)));
    let rhs = path(Some(sized(&mut types, NumericWidth::U8)));
    // Shifts and bitwise operators are not started in this unit. Division
    // and remainder ARE started (kernel-clusters p2-d): their capability is
    // pinned by the p2-d rows above, and their still-unknown shapes (a
    // divisor containing zero or spanning signs, an unknown operand) by
    // `division_by_a_zero_containing_spanning_or_unknown_operand_is_unknown`.
    for op in [
        HirBinOp::Shl,
        HirBinOp::Shr,
        HirBinOp::BitAnd,
        HirBinOp::BitOr,
        HirBinOp::BitXor,
    ] {
        assert_eq!(
            proves(&binary(op, lhs.clone(), rhs.clone()), &types),
            None,
            "operator {op:?} is not proven in this unit"
        );
    }
    let bit_not = leaf(
        HirExpressionKind::Unary(HirUnOp::BitNot, Box::new(lhs.clone())),
        None,
    );
    assert_eq!(proves(&bit_not, &types), None);
}

// ---------------------------------------------------------------------------
// BitAnd masks (kernel-clusters p3-a)
// ---------------------------------------------------------------------------

#[test]
fn power_of_two_mask_proves_the_low_bits_interval_for_any_operand() {
    let types = TypeTable::new();
    // Two's-complement masking keeps the low k bits of ANY integer: the
    // interval needs no fact about `e` — an unknown, effectful operand is
    // fine (this is the fact that closes the p2-d initialize residual
    // without binder intervals; Cranelift has a `% 2^k` peephole at
    // `crates/radix-mir-clif/src/lower/arith.rs:1059-1067`, while the Rust
    // emitter has none — the mask proof serves that lowering directly).
    for (mask, hi) in [(1, 1), (3, 3), (255, 255), (65535, 65535)] {
        proves_interval(
            &binary(HirBinOp::BitAnd, call(&types), literal(mask)),
            &types,
            0,
            hi,
            false,
        );
    }
    proves_interval(
        &binary(HirBinOp::BitAnd, call(&types), literal(4294967295)),
        &types,
        0,
        4294967295,
        false,
    );
    // The container-top mask `u64::MAX = 2^64 − 1`.
    proves_interval(
        &binary(HirBinOp::BitAnd, call(&types), literal(U64_MAX)),
        &types,
        0,
        i128::from(U64_MAX),
        false,
    );
    // `k = 0`: `e & 0` is the point [0, 0].
    proves_interval(
        &binary(HirBinOp::BitAnd, call(&types), literal(0)),
        &types,
        0,
        0,
        false,
    );
}

#[test]
fn mask_intermediates_follow_the_contained_operand() {
    let mut types = TypeTable::new();
    // A contained operand — a [0, 3] ranged cell against mask 3: every value
    // the computation produces lies in [0, 3].
    proves_interval(
        &binary(HirBinOp::BitAnd, ranged_leaf(&mut types, 0, 3), literal(3)),
        &types,
        0,
        3,
        true,
    );
    // A point operand inside the mask keeps everything contained.
    proves_interval(
        &binary(HirBinOp::BitAnd, literal(2), literal(3)),
        &types,
        0,
        3,
        true,
    );
    // An escaping operand — a u8 leaf against mask 3: the masked value is
    // [0, 3] but the operand's own values escape it.
    let u8_leaf = path(Some(sized(&mut types, NumericWidth::U8)));
    proves_interval(
        &binary(HirBinOp::BitAnd, u8_leaf, literal(3)),
        &types,
        0,
        3,
        false,
    );
}

#[test]
fn mask_intervals_are_negative_safe() {
    let mut types = TypeTable::new();
    // A wholly negative operand still proves [0, mask]: two's-complement
    // masking of a negative value yields the non-negative low bits
    // (`−7 & 3 == 1`), so the divisor-sign caveat of `%` never applies here.
    proves_interval(
        &binary(
            HirBinOp::BitAnd,
            ranged_leaf(&mut types, -128, -1),
            literal(255),
        ),
        &types,
        0,
        255,
        false,
    );
}

#[test]
fn masks_not_one_below_a_power_of_two_or_non_literal_are_unknown() {
    let mut types = TypeTable::new();
    for mask in [2, 5, 6, 9, 12, 100] {
        assert_eq!(
            proves(
                &binary(HirBinOp::BitAnd, call(&types), literal(mask)),
                &types
            ),
            None,
            "mask {mask} is not one below a power of two"
        );
    }
    // A non-literal mask proves nothing, whatever the other operand is.
    let u8_leaf = path(Some(sized(&mut types, NumericWidth::U8)));
    assert_eq!(
        proves(&binary(HirBinOp::BitAnd, u8_leaf.clone(), u8_leaf), &types),
        None,
        "two unknown operands mask to unknown"
    );
    assert_eq!(
        proves(
            &binary(HirBinOp::BitAnd, literal(255), call(&types)),
            &types
        ),
        None,
        "the mask literal must be the right operand in this unit"
    );
}

// ---------------------------------------------------------------------------
// Clamps, slot-bounded conversions, local read-through (fusion receipts
// perf-2026-11-04, increment 1)
// ---------------------------------------------------------------------------

/// The interned `maximus` stem.
const MAXIMUS: Symbol = Symbol(7);
/// The interned `minimus` stem.
const MINIMUS: Symbol = Symbol(8);

/// The interner's role in the emitter for the clamp stems only: every other
/// symbol resolves to an unrelated stem.
fn resolves_clamp_stems(symbol: Symbol) -> &'static str {
    match symbol.0 {
        7 => "maximus",
        8 => "minimus",
        _ => "aliud",
    }
}

/// The proof environment over `inits` with the clamp stems resolved.
fn clamp_env(inits: &LocalInits) -> ProveEnv<'_, 'static> {
    ProveEnv {
        method_name: &resolves_clamp_stems,
        local_inits: inits,
        loop_binders: &[],
    }
}

/// `receiver.stem(arg)`, typed by the receiver's slot at the call site.
fn method_call(receiver: HirExpression, stem: Symbol, arg: HirExpression) -> HirExpression {
    leaf(
        HirExpressionKind::MethodCall(
            Box::new(receiver),
            stem,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: arg,
                span: Span::new(0, 0),
            }],
            None,
        ),
        None,
    )
}

/// A `let`/`mut` local `def` of `slot` initialized to `init`.
fn local(def: u32, slot: TypeId, init: Option<HirExpression>, mutable: bool) -> HirStatement {
    HirStatement {
        id: HirId(def + 100),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(def),
            name: Symbol(1),
            ty: Some(slot),
            init,
            mutable,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::new(0, 0),
    }
}

/// A module of one parameterless function whose body is `statements`.
fn module_of_body(statements: Vec<HirStatement>) -> HirModule {
    let span = Span::new(0, 0);
    HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(0),
            def_id: DefId(9000),
            kind: HirItemKind::Function(Box::new(HirFunction {
                name: Symbol(1),
                type_params: Vec::new(),
                params: Vec::new(),
                cli_args: None,
                ret_ty: None,
                err_ty: None,
                body: Some(HirBlock::simple(statements, None, span)),
                posture: CallablePosture::SyncFinite,
                is_async: false,
                is_generator: false,
                is_kernel: false,
                is_arena: false,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
            })),
            span,
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn proves_env_interval(
    env: &ProveEnv<'_, '_>,
    expr: &HirExpression,
    types: &TypeTable,
    lo: i128,
    hi: i128,
    safe: bool,
) {
    let proof = prove_with(Some(env), expr, types).unwrap_or_else(|| {
        panic!("proof of {expr:?} is None, expected [{lo}, {hi}] with safe={safe}")
    });
    assert_eq!(proof.interval, Interval { lo, hi }, "interval of {expr:?}");
    assert_eq!(
        proof.intermediates_in_interval, safe,
        "intermediate fact of {expr:?}"
    );
}

/// `p.maximus(0).minimus(31)` over an `i32`-typed read: the clamp chain the
/// fusion index arithmetic builds. The clamped interval does not carry the
/// native-intermediate fact on its own — the receiver's full slot range does
/// not fit inside it; the local read-through below restores it.
fn i32_clamp_chain(receiver: HirExpression) -> HirExpression {
    method_call(
        method_call(receiver, MAXIMUS, literal(0)),
        MINIMUS,
        literal(31),
    )
}

#[test]
fn clamp_chain_over_a_slot_proves_the_clamped_interval() {
    let mut types = TypeTable::new();
    let i32_slot = sized(&mut types, NumericWidth::I32);
    let inits = LocalInits::default();
    let env = clamp_env(&inits);
    proves_env_interval(
        &env,
        &i32_clamp_chain(path(Some(i32_slot))),
        &types,
        0,
        31,
        false,
    );
    // An unknown base stays unknown, and the env-free entry recognizes no
    // clamps at all.
    assert_eq!(
        prove_with(
            Some(&env),
            &method_call(call(&types), MAXIMUS, literal(0)),
            &types
        ),
        None,
        "an effectful receiver clamps to unknown"
    );
    assert_eq!(
        prove(&i32_clamp_chain(path(Some(i32_slot))), &types),
        None,
        "the env-free proof recognizes no method calls"
    );
}

#[test]
fn clamp_literals_at_the_edges_and_both_orders_of_the_pair() {
    let mut types = TypeTable::new();
    let cell = ranged(&mut types, IntPolicy::Trapping, NumericWidth::I32, 5, 200);
    let inits = LocalInits::default();
    let env = clamp_env(&inits);
    proves_env_interval(
        &env,
        &method_call(path(Some(cell)), MAXIMUS, literal(200)),
        &types,
        200,
        200,
        false,
    );
    proves_env_interval(
        &env,
        &method_call(path(Some(cell)), MINIMUS, literal(5)),
        &types,
        5,
        5,
        false,
    );
    // Both orders of the pair agree over the same cell.
    let p = path(Some(cell));
    proves_env_interval(
        &env,
        &method_call(
            method_call(p.clone(), MINIMUS, literal(31)),
            MAXIMUS,
            literal(0),
        ),
        &types,
        5,
        31,
        false,
    );
    proves_env_interval(
        &env,
        &method_call(method_call(p, MAXIMUS, literal(0)), MINIMUS, literal(31)),
        &types,
        5,
        31,
        false,
    );
}

#[test]
fn non_literal_maximus_and_minimus_propagate_both_operand_intervals() {
    let mut types = TypeTable::new();
    let i32_slot = sized(&mut types, NumericWidth::I32);
    let inits = LocalInits::default();
    let env = clamp_env(&inits);

    let proves_env_envelope = |expr: &HirExpression,
                               types: &TypeTable,
                               lo: i128,
                               hi: i128,
                               safe: bool,
                               envelope_lo: i128,
                               envelope_hi: i128| {
        assert_eq!(
            prove_with(Some(&env), expr, types),
            Some(RangeProof {
                interval: Interval { lo, hi },
                intermediates_in_interval: safe,
                envelope: Some(Interval {
                    lo: envelope_lo,
                    hi: envelope_hi,
                }),
            }),
            "proof of {expr:?}"
        );
    };

    // Overlapping intervals: max takes the upper pair, min takes the lower pair.
    let a = ranged_leaf(&mut types, -10, 20);
    let b = ranged_leaf(&mut types, 5, 50);
    proves_env_envelope(
        &method_call(a.clone(), MAXIMUS, b.clone()),
        &types,
        5,
        50,
        false,
        -10,
        50,
    );
    proves_env_envelope(&method_call(a, MINIMUS, b), &types, -10, 20, false, -10, 50);

    // Disjoint intervals: the winning interval still carries the hull envelope.
    let low = ranged_leaf(&mut types, 0, 10);
    let high = ranged_leaf(&mut types, 20, 30);
    proves_env_envelope(
        &method_call(low.clone(), MAXIMUS, high.clone()),
        &types,
        20,
        30,
        false,
        0,
        30,
    );
    proves_env_envelope(
        &method_call(low, MINIMUS, high),
        &types,
        0,
        10,
        false,
        0,
        30,
    );

    // When the result holds both safe operands, the intermediate fact survives.
    let outer = ranged_leaf(&mut types, 0, 10);
    let inner = ranged_leaf(&mut types, 3, 10);
    proves_env_envelope(
        &method_call(outer.clone(), MINIMUS, inner.clone()),
        &types,
        0,
        10,
        true,
        0,
        10,
    );
    proves_env_envelope(
        &method_call(outer.clone(), MAXIMUS, inner),
        &types,
        3,
        10,
        false,
        0,
        10,
    );

    // Negative literal arguments (unary `-` over a literal) and proven computed
    // arguments now prove through the same operand rule.
    let sym = ranged_leaf(&mut types, -20, 20);
    proves_env_envelope(
        &method_call(sym.clone(), MAXIMUS, neg(literal(5))),
        &types,
        -5,
        20,
        false,
        -20,
        20,
    );
    proves_env_envelope(
        &method_call(sym, MINIMUS, neg(literal(5))),
        &types,
        -20,
        -5,
        false,
        -20,
        20,
    );
    let computed = binary(HirBinOp::Add, literal(1), literal(2));
    proves_env_envelope(
        &method_call(outer.clone(), MAXIMUS, computed.clone()),
        &types,
        3,
        10,
        false,
        0,
        10,
    );
    proves_env_envelope(
        &method_call(outer, MINIMUS, computed),
        &types,
        0,
        3,
        false,
        0,
        10,
    );

    // Chained non-literal clamp `x.maximus(lo).minimus(hi)` bounds an arbitrary
    // `i32` into `[0, 255]` when `lo ∈ [0, 50]` and `hi ∈ [100, 255]`.
    let lo_bound = ranged_leaf(&mut types, 0, 50);
    let hi_bound = ranged_leaf(&mut types, 100, 255);
    let chained = method_call(
        method_call(path(Some(i32_slot)), MAXIMUS, lo_bound),
        MINIMUS,
        hi_bound,
    );
    proves_env_envelope(
        &chained,
        &types,
        0,
        255,
        false,
        i128::from(i32::MIN),
        i128::from(i32::MAX),
    );
}

#[test]
fn non_literal_clamp_refuses_unknown_float_word_and_spread_arguments() {
    let mut types = TypeTable::new();
    let i32_slot = sized(&mut types, NumericWidth::I32);
    let float_slot = types.primitive(Primitive::Float);
    let inf_slot = sized(&mut types, NumericWidth::Inf);
    let word_slot = types.intern(Type::ModularWord(NumericWidth::U8));
    let inits = LocalInits::default();
    let env = clamp_env(&inits);

    for (label, arg) in [
        ("an effectful call", call(&types)),
        ("a float leaf", path(Some(float_slot))),
        ("an unbounded inf leaf", path(Some(inf_slot))),
        ("a modular word leaf", path(Some(word_slot))),
    ] {
        for (stem_name, stem) in [("maximus", MAXIMUS), ("minimus", MINIMUS)] {
            assert_eq!(
                prove_with(
                    Some(&env),
                    &method_call(path(Some(i32_slot)), stem, arg.clone()),
                    &types
                ),
                None,
                "{stem_name} with {label} argument must fail closed"
            );
            assert_eq!(
                prove_with(
                    Some(&env),
                    &method_call(arg.clone(), stem, path(Some(i32_slot))),
                    &types
                ),
                None,
                "{stem_name} with {label} receiver must fail closed"
            );
        }
    }

    // Spread arguments fail closed even when the inner expression proves.
    let spread_call = leaf(
        HirExpressionKind::MethodCall(
            Box::new(path(Some(i32_slot))),
            MAXIMUS,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: true,
                marker: None,
                expr: literal(0),
                span: Span::new(0, 0),
            }],
            None,
        ),
        None,
    );
    assert_eq!(prove_with(Some(&env), &spread_call, &types), None);

    // An operand with escaping intermediates keeps `intermediates_in_interval`
    // false even when the result interval holds both operand intervals.
    let u8_leaf = path(Some(sized(&mut types, NumericWidth::U8)));
    let neg_u8 = neg(u8_leaf); // [-255, 0], intermediates_in_interval = false
    let wide = ranged_leaf(&mut types, -255, 0);
    let proof = prove_with(Some(&env), &method_call(wide, MINIMUS, neg_u8), &types)
        .expect("clamp over proven operands still proves its interval");
    assert_eq!(proof.interval, Interval { lo: -255, hi: 0 });
    assert!(!proof.intermediates_in_interval);
    assert_eq!(proof.envelope, Some(Interval { lo: -255, hi: 255 }));

    // An operand without an envelope (e.g., unknown-source trapping conversion)
    // still proves the clamp interval while dropping the envelope.
    let unknown_conv = conversion(path(Some(float_slot)), i32_slot);
    let proof = prove_with(
        Some(&env),
        &method_call(ranged_leaf(&mut types, 0, 10), MAXIMUS, unknown_conv),
        &types,
    )
    .expect("slot-bounded conversion operand proves the clamp interval");
    assert_eq!(
        proof.interval,
        Interval {
            lo: 0,
            hi: i128::from(i32::MAX),
        }
    );
    assert!(!proof.intermediates_in_interval);
    assert_eq!(proof.envelope, None);
}

#[test]
fn trapping_conversion_from_an_unknown_source_proves_the_slot() {
    let mut types = TypeTable::new();
    let i32_slot = sized(&mut types, NumericWidth::I32);
    let f32_slot = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let float_leaf = path(Some(f32_slot));
    assert_eq!(
        prove(&float_leaf, &types),
        None,
        "a float leaf proves nothing"
    );
    let (i32_min, i32_max) = (i128::from(i32::MIN), i128::from(i32::MAX));
    // Without recovery the observable result is the slot alone.
    proves_interval(
        &conversion(float_leaf.clone(), i32_slot),
        &types,
        i32_min,
        i32_max,
        false,
    );
    // With recovery the result is the slot unioned with the fallback.
    proves_interval(
        &conversion_with_recovery(float_leaf.clone(), i32_slot, literal(0)),
        &types,
        i32_min,
        i32_max,
        false,
    );
    // The clamped conversion chain the fusion index arithmetic builds.
    let inits = LocalInits::default();
    let env = clamp_env(&inits);
    proves_env_interval(
        &env,
        &i32_clamp_chain(conversion_with_recovery(float_leaf, i32_slot, literal(0))),
        &types,
        0,
        31,
        false,
    );
}

#[test]
fn immutable_local_read_proves_its_initializer_interval() {
    let mut types = TypeTable::new();
    let i32_slot = sized(&mut types, NumericWidth::I32);
    let chain = i32_clamp_chain(path(Some(i32_slot)));
    let module = module_of_body(vec![local(9100, i32_slot, Some(chain.clone()), false)]);
    let inits = LocalInits::collect(&module, Some(&types));
    let env = clamp_env(&inits);
    // The read carries the initializer's interval, and the read is a leaf:
    // the native-intermediate fact holds even though the clamp chain itself
    // never carries it.
    proves_env_interval(
        &env,
        &leaf(HirExpressionKind::Path(DefId(9100)), Some(i32_slot)),
        &types,
        0,
        31,
        true,
    );
    // A `mut` local never enters the map: its read proves only the slot.
    let module = module_of_body(vec![local(9101, i32_slot, Some(chain), true)]);
    let inits = LocalInits::collect(&module, Some(&types));
    let env = clamp_env(&inits);
    proves_env_interval(
        &env,
        &leaf(HirExpressionKind::Path(DefId(9101)), Some(i32_slot)),
        &types,
        i128::from(i32::MIN),
        i128::from(i32::MAX),
        true,
    );
}

#[test]
fn word_slot_local_does_not_read_through() {
    let mut types = TypeTable::new();
    let i32_slot = sized(&mut types, NumericWidth::I32);
    let u8_word = types.intern(Type::ModularWord(NumericWidth::U8));
    // A `wrapping<u8>` slot stores a reduced value at the declaration, so
    // the initializer's interval is not a bound on the read: the read stays
    // slot-typed, and a word slot proves nothing at all.
    let chain = i32_clamp_chain(path(Some(i32_slot)));
    let module = module_of_body(vec![local(9102, u8_word, Some(chain), false)]);
    let inits = LocalInits::collect(&module, Some(&types));
    let env = clamp_env(&inits);
    assert_eq!(
        prove_with(
            Some(&env),
            &leaf(HirExpressionKind::Path(DefId(9102)), Some(u8_word)),
            &types
        ),
        None,
        "a value-changing slot never reads through"
    );
}

#[test]
fn chained_local_plus_one_proves_a_native_width() {
    let mut types = TypeTable::new();
    let i32_slot = sized(&mut types, NumericWidth::I32);
    let chain = i32_clamp_chain(path(Some(i32_slot)));
    let module = module_of_body(vec![local(9100, i32_slot, Some(chain), false)]);
    let inits = LocalInits::collect(&module, Some(&types));
    let env = clamp_env(&inits);
    let sum = binary(
        HirBinOp::Add,
        leaf(HirExpressionKind::Path(DefId(9100)), Some(i32_slot)),
        literal(1),
    );
    let proof = prove_with(Some(&env), &sum, &types).expect("l + 1 proves");
    assert!(proof.intermediates_in_interval, "the read is a leaf");
    assert_eq!(native_width(&proof), Some(NumericWidth::U8));
}

#[test]
fn collector_takes_immutable_initialized_locals_only() {
    let mut types = TypeTable::new();
    let slot = sized(&mut types, NumericWidth::I32);
    let chain = i32_clamp_chain(path(Some(slot)));
    let mut runtime_provided = local(9103, slot, Some(chain.clone()), false);
    if let HirStatementKind::Local(inner) = &mut runtime_provided.kind {
        inner.runtime_provided = true;
    }
    // A local nested inside another local's initializer block is a fact too.
    let nested = local(9104, slot, Some(chain.clone()), false);
    let wrapper_init = leaf(
        HirExpressionKind::Block(HirBlock::simple(
            vec![
                nested,
                HirStatement {
                    id: HirId(120),
                    kind: HirStatementKind::Return(Some(path(Some(slot)))),
                    span: Span::new(0, 0),
                },
            ],
            None,
            Span::new(0, 0),
        )),
        None,
    );
    let module = module_of_body(vec![
        local(9100, slot, Some(chain.clone()), false),
        local(9101, slot, Some(chain.clone()), true),
        local(9102, slot, None, false),
        runtime_provided,
        local(9105, slot, Some(wrapper_init), false),
    ]);
    let inits = LocalInits::collect(&module, Some(&types));
    assert!(
        inits.get(DefId(9100)).is_some(),
        "immutable with initializer"
    );
    assert!(inits.get(DefId(9101)).is_none(), "mutable never enters");
    assert!(
        inits.get(DefId(9102)).is_none(),
        "no initializer never enters"
    );
    assert!(
        inits.get(DefId(9103)).is_none(),
        "runtime-provided never enters"
    );
    assert!(
        inits.get(DefId(9104)).is_some(),
        "a local nested in an initializer block enters"
    );
}

// ---------------------------------------------------------------------------
// Range-loop binder hulls (proven loop bounds)
// ---------------------------------------------------------------------------

#[test]
fn range_binder_hull_covers_both_walk_directions() {
    assert_eq!(
        range_binder_hull(
            Interval::point(0),
            Interval::point(24),
            HirRangeKind::Exclusive
        ),
        Some(Interval { lo: 0, hi: 23 })
    );
    assert_eq!(
        range_binder_hull(
            Interval::point(10),
            Interval::point(0),
            HirRangeKind::Exclusive
        ),
        Some(Interval { lo: 1, hi: 10 })
    );
    assert_eq!(
        range_binder_hull(
            Interval::point(0),
            Interval::point(5),
            HirRangeKind::Inclusive
        ),
        Some(Interval { lo: 0, hi: 5 })
    );
    assert_eq!(
        range_binder_hull(
            Interval::point(5),
            Interval::point(0),
            HirRangeKind::Inclusive
        ),
        Some(Interval { lo: 0, hi: 5 })
    );
}

#[test]
fn range_binder_hull_empty_exclusive_and_singleton_inclusive() {
    for value in [i128::from(i64::MIN), 0, i128::from(i64::MAX)] {
        let endpoint = Interval::point(value);
        assert_eq!(
            range_binder_hull(endpoint, endpoint, HirRangeKind::Exclusive),
            None
        );
        assert_eq!(
            range_binder_hull(endpoint, endpoint, HirRangeKind::Inclusive),
            Some(endpoint)
        );
    }
    // Clamping can also make distinct mathematical endpoints equal.
    assert_eq!(
        range_binder_hull(
            Interval::point(i128::MAX - 1),
            Interval::point(i128::MAX),
            HirRangeKind::Exclusive
        ),
        None
    );
    // Overlapping, non-singleton endpoints can still produce a nonempty walk.
    let endpoints = Interval { lo: 0, hi: 1 };
    assert_eq!(
        range_binder_hull(endpoints, endpoints, HirRangeKind::Exclusive),
        Some(endpoints)
    );
}

#[test]
fn range_binder_hull_handles_carrier_endpoints() {
    let lo = i128::from(i64::MIN);
    let hi = i128::from(i64::MAX);
    for (start, end, exclusive) in [
        (lo, lo + 1, Interval { lo, hi: lo }),
        (
            lo + 1,
            lo,
            Interval {
                lo: lo + 1,
                hi: lo + 1,
            },
        ),
        (
            hi - 1,
            hi,
            Interval {
                lo: hi - 1,
                hi: hi - 1,
            },
        ),
        (hi, hi - 1, Interval { lo: hi, hi }),
    ] {
        assert_eq!(
            range_binder_hull(
                Interval::point(start),
                Interval::point(end),
                HirRangeKind::Exclusive
            ),
            Some(exclusive)
        );
        assert_eq!(
            range_binder_hull(
                Interval::point(start),
                Interval::point(end),
                HirRangeKind::Inclusive
            ),
            Some(Interval {
                lo: start.min(end),
                hi: start.max(end)
            })
        );
    }
}

#[test]
fn nested_literal_range_binders_prove_a_native_index() {
    let mut types = TypeTable::new();
    let slot = sized(&mut types, NumericWidth::I64);
    let row = path_def(9201, Some(slot));
    let col = path_def(9202, Some(slot));
    let binders = [
        (DefId(9201), Interval { lo: 0, hi: 23 }),
        (DefId(9202), Interval { lo: 0, hi: 23 }),
    ];
    let inits = LocalInits::collect(&module_of_body(Vec::new()), Some(&types));
    let env = ProveEnv {
        method_name: &resolves_clamp_stems,
        local_inits: &inits,
        loop_binders: &binders,
    };
    let index = binary(HirBinOp::Add, binary(HirBinOp::Mul, literal(24), row), col);
    let proof = prove_with(Some(&env), &index, &types).expect("24*row + col proves");
    assert_eq!(proof.interval, Interval { lo: 0, hi: 575 });
    assert!(proof.intermediates_in_interval);
    assert_eq!(native_width(&proof), Some(NumericWidth::U16));
}

#[test]
fn an_unbounded_range_end_does_not_prove_a_nonnegative_binder() {
    let mut types = TypeTable::new();
    let slot = sized(&mut types, NumericWidth::I64);
    let (carrier_lo, carrier_hi) = NumericWidth::I64.integer_range().unwrap();
    let unbounded = Interval {
        lo: carrier_lo,
        hi: carrier_hi,
    };
    let hull = range_binder_hull(Interval::point(0), unbounded, HirRangeKind::Exclusive)
        .expect("the walk carrier bounds the hull");
    assert_eq!(hull.lo, carrier_lo + 1);
    assert_eq!(hull.hi, carrier_hi - 1);

    let index = path_def(9203, Some(slot));
    let binders = [(DefId(9203), hull)];
    let inits = LocalInits::collect(&module_of_body(Vec::new()), Some(&types));
    let env = ProveEnv {
        method_name: &resolves_clamp_stems,
        local_inits: &inits,
        loop_binders: &binders,
    };
    let product = binary(HirBinOp::Mul, literal(24), index);
    let proof = prove_with(Some(&env), &product, &types).expect("24*i still proves an interval");
    assert!(proof.interval.lo < 0, "24*i has no lower bound from 0");
    assert_eq!(native_width(&proof), None, "no native carrier holds 24*i");
}

#[test]
fn a_binder_without_an_entry_keeps_its_slot_interval() {
    let mut types = TypeTable::new();
    let slot = sized(&mut types, NumericWidth::I32);
    let read = path_def(9204, Some(slot));
    let inits = LocalInits::collect(&module_of_body(Vec::new()), Some(&types));
    let env = ProveEnv {
        method_name: &resolves_clamp_stems,
        local_inits: &inits,
        loop_binders: &[],
    };
    let proof = prove_with(Some(&env), &read, &types).expect("the slot proves itself");
    assert_eq!(
        proof.interval,
        Interval {
            lo: i128::from(i32::MIN),
            hi: i128::from(i32::MAX)
        }
    );
}

#[test]
fn mutable_literal_stores_form_a_flow_insensitive_hull() {
    let mut types = TypeTable::new();
    let slot = sized(&mut types, NumericWidth::I32);
    let assign = |value| HirStatement {
        id: HirId(42),
        kind: HirStatementKind::Expr(leaf(
            HirExpressionKind::Assign(Box::new(path_def(9100, Some(slot))), Box::new(value)),
            None,
        )),
        span: Span::new(0, 0),
    };
    let module = module_of_body(vec![
        local(9100, slot, Some(literal(3)), true),
        assign(neg(literal(5))),
        assign(literal(9)),
    ]);
    let inits = LocalInits::collect(&module, Some(&types));
    proves_env_interval(
        &clamp_env(&inits),
        &path_def(9100, Some(slot)),
        &types,
        -5,
        9,
        true,
    );
}

#[test]
fn mutable_literal_stores_refuse_self_reference_and_unknown_places() {
    let mut types = TypeTable::new();
    let slot = sized(&mut types, NumericWidth::I32);
    let assignment = |target, value| HirStatement {
        id: HirId(42),
        kind: HirStatementKind::Expr(leaf(
            HirExpressionKind::Assign(Box::new(target), Box::new(value)),
            None,
        )),
        span: Span::new(0, 0),
    };
    let read = || path_def(9100, Some(slot));
    for write in [
        assignment(read(), binary(HirBinOp::Add, read(), literal(1))),
        assignment(
            leaf(
                HirExpressionKind::Index(Box::new(read()), Box::new(literal(0))),
                None,
            ),
            literal(1),
        ),
        HirStatement {
            id: HirId(43),
            kind: HirStatementKind::IncDec(radix_hir::HirIncDec {
                target: read(),
                op: radix_hir::HirIncDecOp::Inc,
            }),
            span: Span::new(0, 0),
        },
        HirStatement {
            id: HirId(44),
            kind: HirStatementKind::Expr(leaf(
                HirExpressionKind::Closure(Vec::new(), None, None, Box::new(read())),
                None,
            )),
            span: Span::new(0, 0),
        },
        HirStatement {
            id: HirId(45),
            kind: HirStatementKind::Expr(leaf(
                HirExpressionKind::Call(
                    Box::new(path(None)),
                    Vec::new(),
                    vec![HirCallArg {
                        name: None,
                        spread: false,
                        marker: Some(radix_hir::HirArgMarker::Mut),
                        expr: read(),
                        span: Span::new(0, 0),
                    }],
                    None,
                ),
                None,
            )),
            span: Span::new(0, 0),
        },
    ] {
        let inits = LocalInits::collect(
            &module_of_body(vec![local(9100, slot, Some(literal(3)), true), write]),
            Some(&types),
        );
        proves_env_interval(
            &clamp_env(&inits),
            &read(),
            &types,
            i128::from(i32::MIN),
            i128::from(i32::MAX),
            true,
        );
    }
}

#[test]
fn mutable_literal_word_slot_stays_unknown() {
    let mut types = TypeTable::new();
    let word = types.intern(Type::ModularWord(NumericWidth::U8));
    let inits = LocalInits::collect(
        &module_of_body(vec![local(9100, word, Some(literal(256)), true)]),
        Some(&types),
    );
    assert_eq!(
        prove_with(
            Some(&clamp_env(&inits)),
            &path_def(9100, Some(word)),
            &types
        ),
        None
    );
}

#[test]
fn mutable_literal_saturating_cell_keeps_slot_bounds() {
    let mut types = TypeTable::new();
    let slot = ranged(&mut types, IntPolicy::Saturating, NumericWidth::I32, 0, 10);
    let inits = LocalInits::collect(
        &module_of_body(vec![local(9100, slot, Some(literal(25)), true)]),
        Some(&types),
    );
    proves_env_interval(
        &clamp_env(&inits),
        &path_def(9100, Some(slot)),
        &types,
        0,
        10,
        true,
    );
}

#[test]
fn mutable_stores_without_a_type_table_stay_literal_only() {
    let mut types = TypeTable::new();
    let slot = sized(&mut types, NumericWidth::I32);
    let read = || path_def(9100, Some(slot));
    let other = path_def(9101, Some(slot));
    let assignment = |value| HirStatement {
        id: HirId(42),
        kind: HirStatementKind::Expr(leaf(
            HirExpressionKind::Assign(Box::new(read()), Box::new(value)),
            None,
        )),
        span: Span::new(0, 0),
    };
    // Without a type table the mutable-local rule stays literal-only: a
    // store or initializer whose value would itself prove still fails
    // closed, because only the literal shape is admitted.
    for (_case_name, statements) in [
        (
            "a provable non-literal store",
            vec![
                local(9100, slot, Some(literal(3)), true),
                assignment(binary(HirBinOp::Add, literal(2), literal(3))),
            ],
        ),
        (
            "a store of another local's value",
            vec![
                local(9100, slot, Some(literal(3)), true),
                assignment(other.clone()),
            ],
        ),
        (
            "a provable non-literal initializer",
            vec![local(
                9100,
                slot,
                Some(binary(HirBinOp::Add, literal(1), literal(2))),
                true,
            )],
        ),
        (
            "an unprovable initializer",
            vec![local(9100, slot, Some(other), true)],
        ),
    ] {
        let inits = LocalInits::collect(&module_of_body(statements), None);
        proves_env_interval(
            &clamp_env(&inits),
            &read(),
            &types,
            i128::from(i32::MIN),
            i128::from(i32::MAX),
            true,
        );
    }
}

#[test]
fn mutable_typed_stores_admit_proven_values() {
    let mut types = TypeTable::new();
    let i32_slot = sized(&mut types, NumericWidth::I32);
    let i64_slot = sized(&mut types, NumericWidth::I64);
    let assignment = |value| HirStatement {
        id: HirId(42),
        kind: HirStatementKind::Expr(leaf(
            HirExpressionKind::Assign(Box::new(path_def(9100, Some(i64_slot))), Box::new(value)),
            None,
        )),
        span: Span::new(0, 0),
    };
    // A cross-local slot-leaf store proves the source's stored slot, never
    // its initializer: `b`'s initializer is [5, 5], the hull is the slot.
    let module = module_of_body(vec![
        local(9100, i64_slot, Some(literal(0)), true),
        local(9101, i32_slot, Some(literal(5)), false),
        assignment(path_def(9101, Some(i32_slot))),
    ]);
    let inits = LocalInits::collect(&module, Some(&types));
    proves_env_interval(
        &clamp_env(&inits),
        &path_def(9100, Some(i64_slot)),
        &types,
        i128::from(i32::MIN),
        i128::from(i32::MAX),
        true,
    );
    // `b + 1` hulled into the wider candidate: [MIN+1, MAX+1].
    let module = module_of_body(vec![
        local(9100, i64_slot, Some(literal(0)), true),
        local(9101, i32_slot, Some(literal(5)), false),
        assignment(binary(
            HirBinOp::Add,
            path_def(9101, Some(i32_slot)),
            literal(1),
        )),
    ]);
    let inits = LocalInits::collect(&module, Some(&types));
    proves_env_interval(
        &clamp_env(&inits),
        &path_def(9100, Some(i64_slot)),
        &types,
        i128::from(i32::MIN) + 1,
        i128::from(i32::MAX) + 1,
        true,
    );
    // A trapping conversion value proves into a same-width candidate.
    let module = module_of_body(vec![
        local(9100, i32_slot, Some(literal(0)), true),
        assignment(conversion(
            binary(HirBinOp::Add, literal(2), literal(3)),
            i32_slot,
        )),
    ]);
    let inits = LocalInits::collect(&module, Some(&types));
    proves_env_interval(
        &clamp_env(&inits),
        &path_def(9100, Some(i32_slot)),
        &types,
        0,
        5,
        true,
    );
}

#[test]
fn mutable_typed_initializer_admits_a_proven_expression() {
    let mut types = TypeTable::new();
    let i32_slot = sized(&mut types, NumericWidth::I32);
    let module = module_of_body(vec![local(
        9100,
        i32_slot,
        Some(binary(HirBinOp::Add, literal(1), literal(2))),
        true,
    )]);
    let inits = LocalInits::collect(&module, Some(&types));
    proves_env_interval(
        &clamp_env(&inits),
        &path_def(9100, Some(i32_slot)),
        &types,
        3,
        3,
        true,
    );
}

#[test]
fn mutable_typed_stores_refuse_unprovable_values() {
    let mut types = TypeTable::new();
    let i32_slot = sized(&mut types, NumericWidth::I32);
    let i64_slot = sized(&mut types, NumericWidth::I64);
    let assignment = |value| HirStatement {
        id: HirId(42),
        kind: HirStatementKind::Expr(leaf(
            HirExpressionKind::Assign(Box::new(path_def(9100, Some(i64_slot))), Box::new(value)),
            None,
        )),
        span: Span::new(0, 0),
    };
    // A clamp needs the proof env and a call is effectful: neither store
    // value proves env-free, so the candidate fails closed.
    for value in [
        i32_clamp_chain(path_def(9101, Some(i32_slot))),
        call(&types),
    ] {
        let module = module_of_body(vec![
            local(9100, i64_slot, Some(literal(0)), true),
            local(9101, i32_slot, Some(literal(5)), false),
            assignment(value),
        ]);
        let inits = LocalInits::collect(&module, Some(&types));
        proves_env_interval(
            &clamp_env(&inits),
            &path_def(9100, Some(i64_slot)),
            &types,
            i128::from(i64::MIN),
            i128::from(i64::MAX),
            true,
        );
    }
}

#[test]
fn comparison_itself_has_no_interval_proof() {
    let mut types = TypeTable::new();
    let slot = sized(&mut types, NumericWidth::I32);
    assert_eq!(
        prove(&binary(HirBinOp::Lt, path(Some(slot)), literal(31)), &types),
        None,
        "a comparison proves nothing in this unit"
    );
}
