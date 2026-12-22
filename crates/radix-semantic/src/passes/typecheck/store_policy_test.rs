#![cfg(feature = "private-tests")]
//! Ruling 51: integer stores are keyed on the destination. A bounded integer
//! of one policy family stores into a bounded integer slot of another family
//! through an implicit store node of the destination type, `inf` stores into a
//! bounded slot through that node, and a bounded word stores into an `inf`
//! slot through a node of type `inf`. Tests read the HIR after typecheck and
//! pin the node's presence and its destination type, never message text.

use super::test_support;
use crate::Primitive;
use crate::types::Type;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{HirConversionTarget, HirExpression, HirExpressionKind, HirStoreKind};
use radix_types::TypeId;

/// One implicit store node found in the analyzed HIR.
struct Store {
    kind: HirStoreKind,
    target: TypeId,
}

#[derive(Default)]
struct Collector {
    stores: Vec<Store>,
}

impl HirVisitor for Collector {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Conversion {
            target: HirConversionTarget::Type(target),
            implicit: Some(site),
            ..
        } = &expr.kind
        {
            self.stores.push(Store {
                kind: site.kind,
                target: *target,
            });
        }
        walk_expr(self, expr);
    }
}

/// Analyze `source` (which must be accepted) and return its implicit stores
/// in source order, with the analyzed table for type inspection.
fn stores_of(source: &str) -> (Vec<Store>, test_support::AnalyzedFixture) {
    let result = test_support::analyze_ok_la(source);
    let hir = result.hir.as_ref().expect("hir");
    let mut collector = Collector::default();
    walk_program(&mut collector, hir);
    (collector.stores, result)
}

/// The store must be accepted and carry exactly one implicit node: a
/// declaration store whose target type satisfies `is`.
fn assert_one_declaration_store(source: &str, is: impl Fn(&Type) -> bool) {
    let (stores, result) = stores_of(source);
    assert_eq!(stores.len(), 1, "expected one implicit store node");
    assert_eq!(stores[0].kind, HirStoreKind::Declaration);
    assert!(
        is(result.types.get(stores[0].target)),
        "the node's target is not the destination type"
    );
}

/// The node's target must be the `inf` type.
fn assert_one_inf_store(source: &str) {
    let (stores, result) = stores_of(source);
    assert_eq!(stores.len(), 1, "expected one implicit store node");
    assert_eq!(stores[0].kind, HirStoreKind::Declaration);
    assert!(
        radix_types::numeric_width::is_unbounded_integer_type(&result.types, stores[0].target),
        "the node's target is not the `inf` type"
    );
}

fn is_modular_u8(ty: &Type) -> bool {
    matches!(ty, Type::ModularWord(radix_types::NumericWidth::U8))
}

fn is_modular_u16(ty: &Type) -> bool {
    matches!(ty, Type::ModularWord(radix_types::NumericWidth::U16))
}

fn is_saturating_u16(ty: &Type) -> bool {
    matches!(ty, Type::SaturatingWord(radix_types::NumericWidth::U16))
}

fn is_plain_uint(ty: &Type, width: radix_types::NumericWidth) -> bool {
    matches!(ty, Type::SizedNumeric(Primitive::Int, w) if *w == width)
}

/// The typed `+`, `∧`, and `^` scalar expressions of a program in visit order.
#[derive(Default)]
struct BinOps {
    ops: Vec<(radix_hir::HirBinOp, TypeId)>,
}

impl HirVisitor for BinOps {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Binary(op, ..) = &expr.kind
            && matches!(
                op,
                radix_hir::HirBinOp::Add
                    | radix_hir::HirBinOp::BitAnd
                    | radix_hir::HirBinOp::BitXor
            )
            && let Some(ty) = expr.ty
        {
            self.ops.push((*op, ty));
        }
        walk_expr(self, expr);
    }
}

/// Analyze `source` (which must be accepted) and return its typed ring and
/// scalar-mixed binary expressions with the analyzed table.
fn bin_ops_of(
    source: &str,
) -> (
    Vec<(radix_hir::HirBinOp, Type)>,
    test_support::AnalyzedFixture,
) {
    let result = test_support::analyze_ok_la(source);
    let hir = result.hir.as_ref().expect("hir");
    let mut collector = BinOps::default();
    walk_program(&mut collector, hir);
    (
        collector
            .ops
            .into_iter()
            .map(|(op, ty)| (op, result.types.get(ty).clone()))
            .collect(),
        result,
    )
}

fn is_saturating_u8(ty: &Type) -> bool {
    matches!(ty, Type::SaturatingWord(radix_types::NumericWidth::U8))
}

fn is_plain_numerus(ty: &Type) -> bool {
    matches!(ty, Type::Primitive(Primitive::Int))
}

#[test]
fn saturating_source_reduces_is_clamped_into_wrapping() {
    // saturating → wrapping: the wrapping destination reduces.
    let source = "incipit {\nsit saturatus<u8> s ← 250\nsit modulus<u8> w ← s\nnota w\n}\n";
    assert_one_declaration_store(source, is_modular_u8);
}

#[test]
fn wrapping_source_stores_into_saturating() {
    // wrapping → saturating: the saturating destination clamps.
    let source = "incipit {\nsit modulus<u8> w ← 200\nsit saturatus<u8> s ← w\nnota s\n}\n";
    assert_one_declaration_store(source, is_saturating_u8);
}

#[test]
fn ranged_source_stores_into_wrapping() {
    // ranged → wrapping: the wrapping destination reduces the ranged value.
    let source = "incipit {\nsit saturatus<u8, 0 ‥ 100> r ← 80\nsit modulus<u8> w ← r\nnota w\n}\n";
    assert_one_declaration_store(source, is_modular_u8);
}

#[test]
fn inf_source_stores_into_wrapping() {
    // inf → wrapping<u8>: the wrapping destination reduces the unbounded value.
    let source = "incipit {\nsit inf x ← 300\nsit modulus<u8> w ← x\nnota w\n}\n";
    assert_one_declaration_store(source, is_modular_u8);
}

#[test]
fn wrapping_source_stores_into_inf() {
    // wrapping<u8> → inf: the total `inf` destination takes the word through
    // an implicit node of type `inf`, without an authored `↦`.
    let source = "incipit {\nsit modulus<u8> w ← 200\nsit inf x ← w\nnota x\n}\n";
    assert_one_inf_store(source);
}

#[test]
fn saturating_source_stores_into_inf() {
    let source = "incipit {\nsit saturatus<u8> s ← 200\nsit inf x ← s\nnota x\n}\n";
    assert_one_inf_store(source);
}

#[test]
fn word_source_stores_into_plain_int() {
    // `int c ← s` (s: saturating<u8>): the plain destination takes the word
    // through the destination-keyed node, like `s + 0`.
    let source = "incipit {\nsit saturatus<u8> s ← 200\nsit signatus c ← s\nnota c\n}\n";
    assert_one_declaration_store(source, is_plain_numerus);
    let plus_zero = "incipit {\nsit saturatus<u8> s ← 200\nsit signatus c ← s + 0\nnota c\n}\n";
    let (stores, _) = stores_of(plus_zero);
    assert!(
        stores.is_empty(),
        "an exact `s + 0` into `signatus` needs no node"
    );
}

#[test]
fn same_word_copy_needs_no_store_node() {
    let source = "incipit {\nsit modulus<u8> a ← 200\nsit modulus<u8> b ← a\nnota b\n}\n";
    let (stores, _) = stores_of(source);
    assert!(
        stores.is_empty(),
        "a copy of the same word needs no store node"
    );
}

#[test]
fn wider_wrapping_word_stores_into_narrower_wrapping_word() {
    let source = "incipit {\nsit modulus<u16> a ← 300\nsit modulus<u8> b ← a\nnota b\n}\n";
    assert_one_declaration_store(source, is_modular_u8);
}

#[test]
fn cross_policy_assignment_uses_destination_store() {
    let source =
        "incipit {\nsit saturatus<u16> s ← 300\nvaria modulus<u8> w ← 0\nw ← s\nnota w\n}\n";
    let (stores, result) = stores_of(source);
    assert_eq!(stores.len(), 1, "expected one implicit assignment store");
    assert_eq!(stores[0].kind, HirStoreKind::Assignment);
    assert!(is_modular_u8(result.types.get(stores[0].target)));
}

#[test]
fn signed_cross_policy_assignment_uses_wrapping_store() {
    let source =
        "incipit {\nsit saturatus<i16> s ← -5\nvaria modulus<u8> w ← 0\nw ← s\nnota w\n}\n";
    let (stores, result) = stores_of(source);
    assert_eq!(stores.len(), 1, "expected one implicit assignment store");
    assert_eq!(stores[0].kind, HirStoreKind::Assignment);
    assert!(is_modular_u8(result.types.get(stores[0].target)));
}

#[test]
fn word_assignment_to_inf_uses_inf_store() {
    let source = "incipit {\nsit modulus<u8> w ← 200\nvaria inf x ← 0\nx ← w\nnota x\n}\n";
    let (stores, result) = stores_of(source);
    assert_eq!(stores.len(), 1, "expected one implicit assignment store");
    assert_eq!(stores[0].kind, HirStoreKind::Assignment);
    assert!(radix_types::numeric_width::is_unbounded_integer_type(
        &result.types,
        stores[0].target
    ));
}

#[test]
fn wide_saturating_source_stores_into_wrapping() {
    let source = "incipit {\nvaria saturatus<u16> s ← 300\nsit modulus<u8> w ← s\nnota w\n}\n";
    assert_one_declaration_store(source, is_modular_u8);
}

#[test]
fn wide_wrapping_source_stores_into_saturating() {
    let source = "incipit {\nvaria modulus<u16> w ← 300\nsit saturatus<u8> s ← w\nnota s\n}\n";
    assert_one_declaration_store(source, is_saturating_u8);
}

#[test]
fn cross_policy_bare_and_arithmetic_stores_typecheck() {
    let _ = test_support::analyze_ok_la(
        "incipit {\nvaria saturatus<u16> high ← 300\nsit modulus<u8> wrapped ← high\nsit modulus<u8> wrapped_sum ← high + 0\nvaria modulus<u16> wide ← 300\nsit saturatus<u8> clamped ← wide\nsit saturatus<u8> clamped_sum ← wide + 0\nvaria saturatus<i16> negative ← -5\nsit modulus<u8> wrapped_negative ← negative\nsit saturatus<u8> clamped_negative ← negative\n}\n",
    );
}

#[test]
fn inf_ranged_and_word_bare_and_arithmetic_stores_typecheck() {
    let _ = test_support::analyze_ok_la(
        "incipit {\nvaria inf unbounded ← 300\nsit modulus<u8> wrapped ← unbounded\nsit modulus<u8> wrapped_sum ← unbounded + 0\nvaria saturatus<u8, 0 ‥ 100> ranged ← 80\nsit modulus<u8> ranged_wrapped ← ranged\nsit modulus<u8> ranged_sum ← ranged + 0\nvaria saturatus<u8> source ← 200\nsit signatus plain ← source\nsit signatus plain_sum ← source + 0\n}\n",
    );
}

#[test]
fn plain_source_bare_and_arithmetic_stores_into_policy_destinations_typecheck() {
    let _ = test_support::analyze_ok_la(
        "incipit {\nvaria u16 source ← 300\nsit modulus<u8> wrapped ← source\nsit modulus<u8> wrapped_sum ← source + 0\nsit saturatus<u8> clamped ← source\nsit saturatus<u8> clamped_sum ← source + 0\nsit saturatus<u16, 0 ‥ 100> ranged ← source\nsit saturatus<u16, 0 ‥ 100> ranged_sum ← source + 0\nsit u16 checked ← source\nsit u16 checked_sum ← source + 0\nsit inf unbounded ← source\nsit inf unbounded_sum ← source + 0\n}\n",
    );
}

#[test]
fn plain_u32_product_into_wrapping_u8_uses_wrapping_store() {
    let source = "incipit {\nvaria u32 a ← 100003\nvaria u32 b ← 100005\nsit modulus<u8> w ← a * b\nnota w\n}\n";
    let (stores, result) = stores_of(source);
    assert_eq!(
        stores.len(),
        2,
        "each dynamic u32 operand reduces into the destination wrapping<u8> ring"
    );
    assert!(
        stores
            .iter()
            .all(|store| store.kind == HirStoreKind::Declaration
                && is_modular_u8(result.types.get(store.target)))
    );
}

#[test]
fn word_source_destination_corpus_programs_typecheck() {
    for fixture in [
        include_str!(
            "../../../../../corpus/behavior/scalar-numeric-width/modular-word-accepts-integer-to-wrapping-assignment/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/scalar-numeric-width/modular-word-accepts-wrapping-to-integer-assignment/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/scalar-numeric-width/modular-word-mixed-integer-arithmetic/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/scalar-numeric-width/integer-method-with-wrapping-argument/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/scalar-numeric-width/modular-word-method-with-integer-argument/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/saturating-word/saturating-word-mixed-family-arithmetic-1/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/saturating-word/saturating-word-mixed-family-arithmetic-2/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/saturating-word/saturating-word-mixed-family-arithmetic-3/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/store-policy/mixed-policy-comparison/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/store-policy/plain-wide-wrapping-multiply/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/store-policy/wrapping-constant-expressions/main.fab"
        ),
        include_str!("../../../../../corpus/behavior/store-policy/mixed-policy-bitwise/main.fab"),
        include_str!(
            "../../../../../corpus/behavior/store-policy/mixed-policy-arithmetic/main.fab"
        ),
        include_str!("../../../../../corpus/behavior/store-policy/word-inf-arithmetic/main.fab"),
        include_str!(
            "../../../../../corpus/behavior/store-policy/plain-source-boundaries/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/store-policy/inf-source-destinations/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/store-policy/signed-trapping-source-destinations/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/store-policy/ranged-source-destinations/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/store-policy/signed-ranged-source-destinations/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/store-policy/wrapping-source-destinations/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/store-policy/saturating-source-destinations/main.fab"
        ),
    ] {
        let source = fixture
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("+++ text stdout\n")
            .unwrap()
            .0;
        let _ = test_support::analyze_ok_la(source);
    }
}

#[test]
fn mixed_policy_same_width_arithmetic_joins_by_exact_value() {
    // Ruling 51: reads are values. Host typing runs exact range math over the
    // two u8 cells, so the mixed-policy add joins at the hull width u16; the
    // destination's policy applies only at its store.
    let source = "incipit {\nvaria saturatus<u8> s ← 200\nvaria modulus<u8> m ← 100\nvaria u16 z ← s + m\nnota z\n}\n";
    let (ops, _) = bin_ops_of(source);
    assert_eq!(ops.len(), 1, "one scalar add");
    assert_eq!(ops[0].0, radix_hir::HirBinOp::Add);
    assert!(
        is_plain_uint(&ops[0].1, radix_types::NumericWidth::U16),
        "mixed-policy add joins at the hull width, got {:?}",
        ops[0].1
    );
}

#[test]
fn word_plus_narrower_plain_joins_by_exact_value() {
    // A wrapping word and a narrower plain integer are values: host typing
    // joins them at the hull width u64, never at an operand's word.
    let source = "incipit {\nvaria modulus<u32> m ← 70000\nvaria u16 v ← 40000\nvaria u64 z ← m + v\nnota z\n}\n";
    let (ops, _) = bin_ops_of(source);
    assert_eq!(ops.len(), 1, "one scalar add");
    assert!(
        is_plain_uint(&ops[0].1, radix_types::NumericWidth::U64),
        "word plus narrower plain joins at the hull width, got {:?}",
        ops[0].1
    );
}

#[test]
fn mixed_policy_bitwise_yields_the_plain_width() {
    // Ruling 51 covers every operator: a saturating and a wrapping cell
    // exclusive-or as values; host range typing types the exact-width join.
    let source = "incipit {\nvaria saturatus<u8> s ← 12\nvaria modulus<u8> m ← 10\nvaria u8 z ← s ⊻ m\nnota z\n}\n";
    let (ops, _) = bin_ops_of(source);
    assert_eq!(ops.len(), 1, "one scalar xor");
    assert_eq!(ops[0].0, radix_hir::HirBinOp::BitXor);
    assert!(
        is_plain_uint(&ops[0].1, radix_types::NumericWidth::U8),
        "mixed-policy xor is the plain width, got {:?}",
        ops[0].1
    );
}

#[test]
fn wrapping_ring_admits_plain_integer_operands() {
    // The destination-keyed ring no longer demands operands equal to the
    // word: a wrapping cell plus a plain u8 reduces the non-matching operand
    // into the destination ring and computes the add in `wrapping<u8>`.
    let source = "incipit {\nvaria modulus<u8> x ← 200\nvaria u8 y ← 100\nsit modulus<u8> w ← x + y\nnota w\n}\n";
    let (ops, _) = bin_ops_of(source);
    assert_eq!(ops.len(), 1, "one ring add");
    assert!(
        is_modular_u8(&ops[0].1),
        "ring add over mixed origins uses the destination wrapping<u8> ring, got {:?}",
        ops[0].1
    );
    assert_one_declaration_store(source, is_modular_u8);
}

#[test]
fn wrapping_ring_keeps_word_arithmetic_for_word_operands() {
    // Equal carriers match the destination, so each step uses that ring.
    let source = "incipit {\nvaria modulus<u8> x ← 200\nvaria modulus<u8> y ← 100\nsit modulus<u8> w ← x + y\nnota w\n}\n";
    let (ops, _) = bin_ops_of(source);
    assert_eq!(ops.len(), 1, "one ring add");
    assert!(
        is_modular_u8(&ops[0].1),
        "matching destination ring keeps the word, got {:?}",
        ops[0].1
    );
    let (stores, _) = stores_of(source);
    assert!(stores.is_empty(), "matching ring needs no reduction store");
}

#[test]
fn equal_word_operands_do_not_choose_a_different_destination_ring() {
    // A wider wrapping destination runs the ring at its own `wrapping<u16>`
    // width (converting both narrower operands), never the source `u8` word.
    let wrapping_dest = "incipit {\nvaria modulus<u8> x ← 200\nvaria modulus<u8> y ← 100\nsit modulus<u16> w ← x + y\nnota w\n}\n";
    let (ops, _) = bin_ops_of(wrapping_dest);
    assert_eq!(ops.len(), 1, "one ring add");
    assert!(
        is_modular_u16(&ops[0].1),
        "a wider wrapping destination must use its own ring, got {:?}",
        ops[0].1
    );
    let (stores, result) = stores_of(wrapping_dest);
    assert_eq!(
        stores.len(),
        2,
        "each narrower operand reduces into the destination wrapping<u16> ring"
    );
    assert!(stores.iter().all(|store| {
        store.kind == HirStoreKind::Declaration && is_modular_u16(result.types.get(store.target))
    }));

    // A non-wrapping destination keeps exact range-rule arithmetic (plain u16)
    // and clamps once at the destination store, never reducing in `u8`.
    let saturating_dest = "incipit {\nvaria modulus<u8> x ← 200\nvaria modulus<u8> y ← 100\nsit saturatus<u16> w ← x + y\nnota w\n}\n";
    let (ops, _) = bin_ops_of(saturating_dest);
    assert_eq!(ops.len(), 1, "one exact add");
    assert!(
        is_plain_uint(&ops[0].1, radix_types::NumericWidth::U16),
        "a saturating destination keeps exact plain range arithmetic, got {:?}",
        ops[0].1
    );
    assert_one_declaration_store(saturating_dest, is_saturating_u16);
}

#[test]
fn wrapping_ring_rejects_decimal_operand_crossing() {
    // Ruling 16 stands under a wrapping destination: decimals are not integers
    // and must not enter the wrapping ring silently.
    let source =
        "incipit {\nvaria d64 d ← 1.5\nvaria u32 x ← 1\nsit modulus<u8> w ← d + x\nnota w\n}\n";
    test_support::assert_rejects_with_id_la(
        source,
        radix_diagnostics::DiagnosticId::NumericFamilyCrossingRequiresConversion,
    );
}

#[test]
fn local_equal_constant_must_fit_each_overflow_policy() {
    for ty in ["saturatus<u8>", "modulus<u8>"] {
        let source = format!("functio f() → {ty} {{\n    fixum {ty} w = 300\n    redde w\n}}\n");
        test_support::assert_rejects_with_id_la(
            &source,
            radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
        );
        let source = format!("functio f() → {ty} {{\n    fixum {ty} w = 255\n    redde w\n}}\n");
        let _ = test_support::analyze_ok_la(&source);
    }
}
