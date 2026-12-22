//! d11-6 U4: every store is checked, at every position of the ruling-21
//! store table (`design topic: faber-language-decisions`
//! §3(a)).
//!
//! A store that may not fit is wrapped in an implicit store node
//! (`Conversio { implicit: Some(site), .. }`) whose target is the slot; a
//! store the range rule proves fits carries no node. Tests read the HIR after
//! typecheck and pin the node's presence (with its store kind) or its absence.

use super::test_support;
use crate::types::Type;
use crate::{NumericWidth, Primitive};
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{
    HirBinOp, HirConversionTarget, HirExpression, HirExpressionKind, HirStoreKind, HirStoreSite,
};
use radix_types::TypeId;

/// One implicit store node found in the analyzed HIR.
struct Store {
    site: HirStoreSite,
    target: TypeId,
}

#[derive(Default)]
struct Collector {
    stores: Vec<Store>,
    binary_ops: Vec<(HirBinOp, Option<TypeId>)>,
}

impl HirVisitor for Collector {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Binary(op, ..) = &expr.kind {
            self.binary_ops.push((*op, expr.ty));
        }
        if let HirExpressionKind::Conversion {
            target: HirConversionTarget::Type(target),
            implicit: Some(site),
            ..
        } = &expr.kind
        {
            self.stores.push(Store {
                site: site.clone(),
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

fn kinds(source: &str) -> Vec<HirStoreKind> {
    stores_of(source)
        .0
        .iter()
        .map(|store| store.site.kind)
        .collect()
}

/// Wrap statements in an entry block that has a wide `n` and two `u8`s.
fn entry(body: &str) -> String {
    format!("incipit {{\nsit signatus n ← 200\nvaria u8 x ← 100\nsit u8 y ← 50\n{body}\n}}\n")
}

fn assert_rejected(source: &str) {
    let result = test_support::analyze_source_la(source);
    assert!(!result.is_ok(), "expected a rejection");
}

fn assert_id(source: &str, expected: radix_diagnostics::DiagnosticId) {
    test_support::assert_rejects_with_id_la(source, expected);
}

#[test]
fn word_ring_reduces_dynamic_wide_arithmetic_in_the_destination_word() {
    let source = "incipit {\nvaria u32 a ← 300\nvaria u32 b ← 300\nsit modulus<u8> r ← (a * b) + a\nnota r\n}\n";
    let result = test_support::analyze_ok_la(source);
    let mut collector = Collector::default();
    walk_program(&mut collector, result.hir.as_ref().expect("hir"));
    assert_eq!(
        collector
            .stores
            .iter()
            .filter(|store| matches!(
                result.types.get(store.target),
                Type::ModularWord(NumericWidth::U8)
            ))
            .count(),
        3,
        "each wide input is reduced before its ring operation"
    );
    for op in [HirBinOp::Mul, HirBinOp::Add] {
        let ty = collector
            .binary_ops
            .iter()
            .find_map(|(found, ty)| (*found == op).then_some(*ty).flatten())
            .expect("arithmetic has a type");
        assert!(matches!(
            result.types.get(ty),
            Type::ModularWord(NumericWidth::U8)
        ));
    }
}

#[test]
fn word_ring_keeps_dynamic_shift_counts_exact() {
    let source = "incipit {\nvaria modulus<u8> a ← 200\nvaria modulus<u8> b ← 100\nvaria modulus<u8> value ← 1\nsit modulus<u8> r ← value ⇐ (a + b)\nnota r\n}\n";
    let result = test_support::analyze_ok_la(source);
    let mut collector = Collector::default();
    walk_program(&mut collector, result.hir.as_ref().expect("hir"));
    let ty = collector
        .binary_ops
        .iter()
        .find_map(|(op, ty)| (*op == HirBinOp::Add).then_some(*ty).flatten())
        .expect("shift count has a type");
    assert!(matches!(
        result.types.get(ty),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16)
    ));
    // The count's own width need not match the word: the shifted value stays in
    // the destination ring, so an oversized count shifts every bit out there
    // instead of trapping in exact integer arithmetic.
    let shift_ty = collector
        .binary_ops
        .iter()
        .find_map(|(op, ty)| (*op == HirBinOp::Shl).then_some(*ty).flatten())
        .expect("left shift has a type");
    assert!(matches!(
        result.types.get(shift_ty),
        Type::ModularWord(NumericWidth::U8)
    ));
}

#[test]
fn word_ring_left_shift_still_rejects_a_negative_constant_count() {
    // The wider exact count is admitted; a negative constant count is not.
    assert_id(
        "incipit {\nsit modulus<u8> one ← 1\nsit modulus<u8> r ← one ⇐ -1\nnota r\n}\n",
        radix_diagnostics::DiagnosticId::ShiftCountNegative,
    );
}

#[test]
fn word_ring_remainder_keeps_its_value_operand_exact() {
    let source = "incipit {\nsit modulus<u8> a ← 200\nsit modulus<u8> b ← 100\nsit modulus<u8> r ← (a + b) % 7\nnota r\n}\n";
    let result = test_support::analyze_ok_la(source);
    let mut collector = Collector::default();
    walk_program(&mut collector, result.hir.as_ref().expect("hir"));
    let sum_ty = collector
        .binary_ops
        .iter()
        .find_map(|(op, ty)| (*op == HirBinOp::Add).then_some(*ty).flatten())
        .expect("sum has a type");
    assert!(matches!(
        result.types.get(sum_ty),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16)
    ));
    assert!(!matches!(result.types.get(sum_ty), Type::ModularWord(_)));
}

#[test]
fn word_ring_right_shift_keeps_a_computed_value_operand_exact() {
    // A kernel right-shift ring never descends into a wider operand tree, and
    // host arithmetic keeps its exact cap: a computed sum stays exact and is
    // not reduced before the shift.
    let source = "incipit {\nvaria modulus<u8> a ← 200\nvaria modulus<u8> b ← 100\nsit modulus<u8> r ← (a + b) ⇒ 1\nnota r\n}\n";
    let result = test_support::analyze_ok_la(source);
    let mut collector = Collector::default();
    walk_program(&mut collector, result.hir.as_ref().expect("hir"));
    let sum_ty = collector
        .binary_ops
        .iter()
        .find_map(|(op, ty)| (*op == HirBinOp::Add).then_some(*ty).flatten())
        .expect("sum has a type");
    assert!(matches!(
        result.types.get(sum_ty),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16)
    ));
    let shift_ty = collector
        .binary_ops
        .iter()
        .find_map(|(op, ty)| (*op == HirBinOp::Shr).then_some(*ty).flatten())
        .expect("right shift has a type");
    assert!(matches!(
        result.types.get(shift_ty),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16)
    ));
    assert!(!matches!(result.types.get(shift_ty), Type::ModularWord(_)));
}

/// One lane probe over a kernel's tensors, with `probe` in the device body.
fn kernel_lane_source(decls: &str, probe: &str) -> String {
    format!(
        "@ nucleum\nfunctio k<magnitudo N>(tensor<u8, [N]> bytes, varia tensor<i32, [N]> out) → vacuum {{\n    {decls}\n    itera ex bytes apud [i] filum lane sit v {{\n        {probe}\n        out[[i]] ← r\n    }}\n}}\n"
    )
}

/// The typed `op` expression of an accepted kernel probe, with its table type.
fn kernel_op_type(source: &str, op: HirBinOp) -> Type {
    let result = test_support::analyze_ok_la(source);
    let mut collector = Collector::default();
    walk_program(&mut collector, result.hir.as_ref().expect("hir"));
    let ty = collector
        .binary_ops
        .iter()
        .find_map(|(found, ty)| (*found == op).then_some(*ty).flatten())
        .unwrap_or_else(|| panic!("{op:?} has a type"));
    result.types.get(ty).clone()
}

#[test]
fn kernel_word_ring_right_shift_keeps_a_computed_value_operand_exact() {
    // The device-only right-shift mark walk marks only the shift's value node
    // and never descends into it: a computed sum stays exact and is not
    // reduced in the destination word before the shift.
    // The u16 peer admits the sum 300 without reducing it to a u8 word.
    let source = kernel_lane_source(
        "sit modulus<u8> a ← 200\n    sit u16 b ← 100",
        "sit modulus<u8> r ← (a + b) ⇒ 1",
    );
    assert_eq!(
        kernel_op_type(&source, HirBinOp::Add),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16),
        "the computed value keeps its exact plain width"
    );
    assert_eq!(
        kernel_op_type(&source, HirBinOp::Shr),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16),
        "a computed value is not the word, so the shift stays exact"
    );
}

#[test]
fn kernel_word_ring_right_shift_does_not_mark_a_nested_sum() {
    let source = kernel_lane_source(
        "sit modulus<u8> a ← 100\n    sit modulus<u8> b ← 20\n    sit u16 c ← 200",
        "sit modulus<u8> r ← ((a + b) + c) ⇒ 1",
    );
    let result = test_support::analyze_ok_la(&source);
    let mut collector = Collector::default();
    walk_program(&mut collector, result.hir.as_ref().expect("hir"));
    let adds: Vec<_> = collector
        .binary_ops
        .iter()
        .filter_map(|(op, ty)| (*op == HirBinOp::Add).then_some(*ty).flatten())
        .map(|ty| result.types.get(ty).clone())
        .collect();
    assert_eq!(
        adds,
        [
            Type::SizedNumeric(Primitive::Int, NumericWidth::U16),
            Type::SizedNumeric(Primitive::Int, NumericWidth::U8),
        ]
    );
}

#[test]
fn kernel_word_ring_right_shift_of_a_word_value_stays_in_the_ring() {
    // A neighbouring case: when the value operand is already the destination
    // word, the device-only mark keeps the shift in the ring.
    let source = kernel_lane_source("sit modulus<u8> a ← 200", "sit modulus<u8> r ← a ⇒ 1");
    assert_eq!(
        kernel_op_type(&source, HirBinOp::Shr),
        Type::ModularWord(NumericWidth::U8)
    );
}

#[test]
fn word_ring_constant_fit_boundary_keeps_out_of_range_values_exact() {
    for (constant, expected_word) in [
        ("255", true),
        ("256", false),
        ("(254 + 1)", true),
        ("(256 - 1)", false),
        ("(255 + 1)", false),
    ] {
        let source = format!(
            "incipit {{\nsit modulus<u8> a ← 200\nsit modulus<u8> r ← a + {constant}\nnota r\n}}\n"
        );
        let result = test_support::analyze_ok_la(&source);
        let mut collector = Collector::default();
        walk_program(&mut collector, result.hir.as_ref().expect("hir"));
        let sum_ty = collector
            .binary_ops
            .iter()
            .find_map(|(op, ty)| (*op == HirBinOp::Add).then_some(*ty).flatten())
            .expect("sum has a type");
        assert_eq!(
            matches!(
                result.types.get(sum_ty),
                Type::ModularWord(NumericWidth::U8)
            ),
            expected_word,
            "constant {constant}"
        );
    }
}

#[test]
fn word_ring_marks_nested_arithmetic_through_bitwise_operators() {
    let source = "incipit {\nsit modulus<u8> a ← 200\nsit modulus<u8> b ← 100\nsit modulus<u8> r ← (a + b) ∧ a\nnota r\n}\n";
    let result = test_support::analyze_ok_la(source);
    let mut collector = Collector::default();
    walk_program(&mut collector, result.hir.as_ref().expect("hir"));
    let sum_ty = collector
        .binary_ops
        .iter()
        .find_map(|(op, ty)| (*op == HirBinOp::Add).then_some(*ty).flatten())
        .expect("sum has a type");
    assert!(matches!(
        result.types.get(sum_ty),
        Type::ModularWord(NumericWidth::U8)
    ));
}

#[test]
fn word_ring_marks_arithmetic_under_complement_and_negation() {
    for operator in ["∼", "-"] {
        let source = format!(
            "incipit {{\nsit modulus<u8> a ← 200\nsit modulus<u8> b ← 100\nsit modulus<u8> r ← {operator}(a + b)\nnota r\n}}\n"
        );
        let result = test_support::analyze_ok_la(&source);
        let mut collector = Collector::default();
        walk_program(&mut collector, result.hir.as_ref().expect("hir"));
        let sum_ty = collector
            .binary_ops
            .iter()
            .find_map(|(op, ty)| (*op == HirBinOp::Add).then_some(*ty).flatten())
            .expect("sum has a type");
        assert!(
            matches!(
                result.types.get(sum_ty),
                Type::ModularWord(NumericWidth::U8)
            ),
            "operator {operator}"
        );
    }
}

#[test]
fn word_ring_skips_the_read_left_operand_of_division_and_right_shift() {
    let division = "incipit {\nsit modulus<u8> a ← 200\nsit modulus<u8> b ← 100\nsit modulus<u8> avg ← (a + b) / 2\nnota avg\n}\n";
    let result = test_support::analyze_ok_la(division);
    let hir = result.hir.as_ref().expect("hir");
    let mut collector = Collector::default();
    walk_program(&mut collector, hir);
    let division_ty = collector
        .binary_ops
        .iter()
        .find_map(|(op, ty)| (*op == HirBinOp::Div).then_some(*ty).flatten())
        .expect("division has a type");
    // Exact range typing widens the sum of two u8 operands before division.
    assert!(matches!(
        result.types.get(division_ty),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16)
    ));
    assert!(!matches!(
        result.types.get(division_ty),
        Type::ModularWord(_)
    ));

    let shift =
        "incipit {\nsit modulus<u8> w2 ← 200\nsit modulus<u8> r ← (w2 ⇐ 1) ⇒ 1\nnota r\n}\n";
    let result = test_support::analyze_ok_la(shift);
    let hir = result.hir.as_ref().expect("hir");
    let mut collector = Collector::default();
    walk_program(&mut collector, hir);
    let shift_ty = collector
        .binary_ops
        .iter()
        .find_map(|(op, ty)| (*op == HirBinOp::Shr).then_some(*ty).flatten())
        .expect("right shift has a type");
    assert!(matches!(
        result.types.get(shift_ty),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16)
    ));
    assert!(!matches!(result.types.get(shift_ty), Type::ModularWord(_)));
    let left_shift_ty = collector
        .binary_ops
        .iter()
        .find_map(|(op, ty)| (*op == HirBinOp::Shl).then_some(*ty).flatten())
        .expect("left shift has a type");
    assert!(matches!(
        result.types.get(left_shift_ty),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16)
    ));

    let multiplication = "incipit {\nsit modulus<u8> a ← 200\nsit modulus<u8> b ← 100\nsit modulus<u8> rot ← (a + b) * 3\nnota rot\n}\n";
    let result = test_support::analyze_ok_la(multiplication);
    let hir = result.hir.as_ref().expect("hir");
    let mut collector = Collector::default();
    walk_program(&mut collector, hir);
    let multiplication_ty = collector
        .binary_ops
        .iter()
        .find_map(|(op, ty)| (*op == HirBinOp::Mul).then_some(*ty).flatten())
        .expect("multiplication has a type");
    assert!(matches!(
        result.types.get(multiplication_ty),
        Type::ModularWord(NumericWidth::U8)
    ));
}

// ---------------------------------------------------------------------------
// Rows 1-3: declaration, assignment, and the absence of a node
// ---------------------------------------------------------------------------

#[test]
fn row_01_declaration_narrowing_is_wrapped() {
    // `x * 3 / 2` is `u16` by the range rule; the store into `u8` is checked.
    let source = entry("sit u8 z ← x * 3 / 2");
    assert_eq!(kinds(&source), vec![HirStoreKind::Declaration]);
}

#[test]
fn row_01_widening_and_equal_stores_carry_no_node() {
    // `u8 - u8` is `i16`; into `i32` it cannot fail (ruling 12), and a `u8`
    // into a `u8` slot is the identity.
    let source = entry("sit i32 d ← x - y\nsit u8 e ← x");
    assert!(kinds(&source).is_empty());
}

#[test]
fn row_01_node_carries_the_slot_type_and_name() {
    let source = entry("sit u8 z ← n");
    let (stores, result) = stores_of(&source);
    assert_eq!(stores.len(), 1);
    let target = result.types.get(stores[0].target);
    assert!(matches!(
        target,
        Type::SizedNumeric(_, radix_types::NumericWidth::U8)
    ));
    assert!(
        stores[0].site.slot.is_some(),
        "the declared name rides the node"
    );
    assert!(stores[0].site.inferred_from.is_none());
}

/// Await-binding stores marked on their locals, in source order.
#[derive(Default)]
struct AwaitStores(Vec<Option<HirStoreSite>>);

impl HirVisitor for AwaitStores {
    fn visit_local(&mut self, local: &radix_hir::HirLocal) {
        if local.is_await {
            self.0.push(local.await_store.clone());
        }
        radix_hir::visit::walk_local(self, local);
    }
}

fn await_stores(source: &str) -> Vec<Option<HirStoreSite>> {
    let result = test_support::analyze_ok_la(source);
    let mut collector = AwaitStores::default();
    walk_program(&mut collector, result.hir.as_ref().expect("hir"));
    collector.0
}

#[test]
fn row_01_decimal_true_division_stores_round_like_division() {
    // The decimal store rule with d11-6 ruling 15: `÷` over decimal
    // operands is `/`, so its store wraps the same implicit rounding node.
    // Without the node an exact quotient above scale 8 survived into the
    // slot and printed at its own scale (0.000000012 where `/` printed
    // 0.00000001).
    let true_div = "incipit {\nsit d64 a ← 0.00000005\nsit d64 b ← 0.7\nsit d64 c ← 3.0\nsit d64 q ← (a * b) ÷ c\nnota q\n}\n";
    let division = "incipit {\nsit d64 a ← 0.00000005\nsit d64 b ← 0.7\nsit d64 c ← 3.0\nsit d64 q ← (a * b) / c\nnota q\n}\n";
    assert_eq!(kinds(true_div), vec![HirStoreKind::Declaration]);
    assert_eq!(kinds(division), vec![HirStoreKind::Declaration]);

    // An integer `÷` is float-typed: no decimal store node.
    let integer =
        "incipit {\nsit signatus a ← 7\nsit signatus b ← 2\nsit fractus f ← a ÷ b\nnota f\n}\n";
    assert!(kinds(integer).is_empty());
}

#[test]
fn row_02_narrowing_await_bind_is_marked() {
    let source = "functio fetch() fiet → signatus {\n    redde 300\n}\n\
                  functio caller() fiet → vacuum {\n    sit u8 v ↢ fetch()\n    nota v\n}\n";
    let stores = await_stores(source);
    assert_eq!(stores.len(), 1);
    let site = stores[0].clone().expect("narrowing await-bind is marked");
    assert_eq!(site.kind, HirStoreKind::AwaitBinding);
    assert!(site.slot.is_some());
}

#[test]
fn row_02_assignable_await_bind_is_not_marked() {
    let source = "functio fetch() fiet → u8 {\n    redde 5\n}\n\
                  functio caller() fiet → vacuum {\n    sit i32 v ↢ fetch()\n    sit u8 w ↢ fetch()\n    nota v\n    nota w\n}\n";
    assert_eq!(await_stores(source), vec![None, None]);
}

#[test]
fn row_02_figendum_form_is_marked() {
    let source = "functio fetch() fiet → signatus {\n    redde 300\n}\n\
                  functio caller() fiet → vacuum {\n    sit u8 v ↢ fetch()\n    nota v\n}\n";
    let stores = await_stores(source);
    assert_eq!(stores.len(), 1);
    assert_eq!(
        stores[0].clone().expect("marked").kind,
        HirStoreKind::AwaitBinding
    );
}

#[test]
fn row_03_assignment_narrowing_is_wrapped() {
    let source = entry("x ← n");
    assert_eq!(kinds(&source), vec![HirStoreKind::Assignment]);
}

#[test]
fn row_03_assignment_into_an_inferred_slot_names_the_source_expression() {
    // ruling 12(c): `_` takes the expression's type (`u16` here), and a later
    // store that does not fit is checked. The node names where the type came
    // from (ruling 19(i)).
    let source = entry("varia _ total ← x + y\ntotal ← n");
    let (stores, _) = stores_of(&source);
    assert_eq!(stores.len(), 1);
    assert_eq!(stores[0].site.kind, HirStoreKind::Assignment);
    assert!(stores[0].site.inferred_from.is_some());
}

#[test]
fn row_04_increment_is_its_own_checked_store() {
    // `x ↑` computes wide and stores back; there is no expression to wrap and
    // the checked add at `u8` is the store.
    let source = entry("x ↑\nx ↓");
    assert!(kinds(&source).is_empty());
}

// ---------------------------------------------------------------------------
// Rows 5-11: arguments, defaults, returns, closures, yields, throws
// ---------------------------------------------------------------------------

#[test]
fn row_05_call_arguments_are_stores() {
    let source = "functio take(u8 v) → vacuum {\n    nota v\n}\n\
                  incipit {\nsit signatus n ← 200\ntake(n)\n}\n";
    assert_eq!(kinds(source), vec![HirStoreKind::Argument]);
}

#[test]
fn row_05_method_arguments_are_stores() {
    let source = entry("varia lista<u8> xs ← [1]\nxs.appende(n)");
    assert_eq!(kinds(&source), vec![HirStoreKind::Argument]);
}

#[test]
fn row_05_a_widening_argument_carries_no_node() {
    let source = "functio take(i32 v) → vacuum {\n    nota v\n}\n\
                  incipit {\nsit u8 a ← 1\nsit u8 b ← 2\ntake(a - b)\n}\n";
    assert!(kinds(source).is_empty());
}

#[test]
fn row_06_parameter_default_is_a_store() {
    let fits = "functio f(u8 v vel 7) → u8 {\n    redde v\n}\n";
    assert!(kinds(fits).is_empty());
    let too_big = "functio f(u8 v vel 300) → u8 {\n    redde v\n}\n";
    assert_id(
        too_big,
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
}

#[test]
fn row_07_return_is_a_store() {
    let source = "functio lata(signatus n) → u8 {\n    redde n\n}\n";
    assert_eq!(kinds(source), vec![HirStoreKind::Return]);
}

#[test]
fn row_08_return_is_a_store_on_resolution() {
    let source = "functio fetch() fiet → signatus {\n    redde 1\n}\n\
                  functio caller() fiet → u8 {\n    redde exspecta fetch()\n}\n";
    assert_eq!(kinds(source), vec![HirStoreKind::Return]);
}

#[test]
fn row_09_closure_with_declared_return_is_a_store() {
    let source = entry("sit (signatus) → u8 f ← functio (signatus v) → u8 { redde v }\nnota f(n)");
    assert_eq!(kinds(&source), vec![HirStoreKind::Return]);
}

#[test]
fn row_10_yield_is_a_store_against_the_element_type() {
    let source = "functio gignit(signatus n) fiunt → u8 {\n    cede n\n}\n";
    assert_eq!(kinds(source), vec![HirStoreKind::Yield]);
}

#[test]
fn row_10_yield_of_a_mismatched_element_is_rejected() {
    // The element type was unchecked before U4; a `textus` yield into a
    // numeric generator is now the ordinary mismatch.
    let source = "functio gignit() fiunt → u8 {\n    cede \"x\"\n}\n";
    assert_rejected(source);
}

#[test]
fn row_11_throw_is_a_store_against_the_declared_error_type() {
    let source = "functio iacit(signatus n) → signatus ⇥ u8 {\n    iace n\n}\n";
    assert_eq!(kinds(source), vec![HirStoreKind::Throw]);
}

// ---------------------------------------------------------------------------
// Rows 12-16: constructors, elements, positions, conversion default
// ---------------------------------------------------------------------------

const ARCA: &str = "genus Arca {\n    sit u8 a\n}\n";

#[test]
fn row_12_typed_constructor_fields_are_stores() {
    let source =
        format!("{ARCA}incipit {{\nsit signatus n ← 200\nsit Arca b ← Arca {{ a = n }}\n}}\n");
    assert_eq!(kinds(&source), vec![HirStoreKind::Field]);
}

#[test]
fn row_13_variant_fields_are_stores() {
    let source = "discretio Forma {\n    Plena { u8 res }\n}\n\
                  incipit {\nsit signatus n ← 200\nsit Forma f ← finge Plena { res = n }\n}\n";
    assert_eq!(kinds(source), vec![HirStoreKind::Field]);
}

#[test]
fn row_14_elements_against_a_declared_element_type_are_stores() {
    let source = entry("sit lista<u8> xs ← [n, 1]");
    assert_eq!(kinds(&source), vec![HirStoreKind::Element]);
}

#[test]
fn row_14_elements_with_no_declared_type_use_the_range_rule() {
    // No slot: `[x, m]` with `u8`, `i16` is typed by the smallest type holding
    // both elements, and nothing is narrowed.
    let source = entry("sit i16 m ← 5\nsit _ xs ← [x, m]");
    assert!(kinds(&source).is_empty());
}

#[test]
fn row_15_tuple_positions_are_stores() {
    let source = entry("sit iuncta<u8, u8> t ← iuncta<u8, u8>[n, y]");
    assert_eq!(kinds(&source), vec![HirStoreKind::TuplePosition]);
}

#[test]
fn row_16_conversion_default_is_a_store_into_the_target() {
    let source = entry("sit u8 r ← n ↦ u8 ⊥ n");
    assert_eq!(kinds(&source), vec![HirStoreKind::ConversionDefault]);
}

// ---------------------------------------------------------------------------
// Rows 17-19a: compile-time stores (`=`)
// ---------------------------------------------------------------------------

#[test]
fn row_17_generis_constant_must_fit() {
    assert!(kinds("fixum u8 W = 200\nincipit {\nnota W\n}\n").is_empty());
    assert_id(
        "fixum u8 W = 300\nincipit {\nnota W\n}\n",
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
}

#[test]
fn row_17_generis_constant_requires_domain_membership() {
    for policy in ["saturatus", "modulus", "exactus"] {
        let source = format!("fixum {policy}<u8> W = 300\nincipit {{ nota W }}\n");
        assert_id(
            &source,
            radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
        );
    }
}

#[test]
fn row_18_field_default_constant_must_fit() {
    let fits = "genus G {\n    sit u8 b = 5\n}\n";
    assert!(kinds(fits).is_empty());
    let too_big = "genus G {\n    sit u8 b = 300\n}\n";
    assert_id(
        too_big,
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
}

// Row 19 (enum member against a representation type) and row 19a
// (`fixum T x = e`) have no typecheck site yet: `ordo` has no representation
// type in the grammar and `fixum_decl` does not accept `=`. The rules for both
// are the `=` rule pinned by rows 17 and 18.

// ---------------------------------------------------------------------------
// Rows 20-22: inferred slots and bindings
// ---------------------------------------------------------------------------

#[test]
fn row_20_inferred_declarations_take_the_expression_type() {
    let source = entry("sit _ a ← x + y\nvaria _ b ← x * y");
    assert!(kinds(&source).is_empty());
}

#[test]
fn row_21_bindings_are_not_stores() {
    let source = entry("sit lista<u8> xs ← [1, 2]\nitera ex xs sit v {\n    nota v\n}");
    assert!(kinds(&source).is_empty());
}

#[test]
fn row_22_type_pattern_bindings_are_not_stores() {
    // The binding takes the tested member's type; the value matches only if it
    // is a `u8`, so nothing is narrowed.
    let source = "functio probe(u8 ∪ textus u) → vacuum {\n    discerne u {\n        casu u8 sit b { nota b }\n        casu textus sit s { nota s }\n    }\n}\n";
    assert!(kinds(source).is_empty());
}

// ---------------------------------------------------------------------------
// Rows 23-25: unions and type arguments
// ---------------------------------------------------------------------------

#[test]
fn row_23_one_numeric_member_narrows_into_that_member() {
    let source = entry("sit u8 ∪ nihil u ← n");
    let (stores, result) = stores_of(&source);
    assert_eq!(stores.len(), 1);
    assert!(matches!(
        result.types.get(stores[0].target),
        Type::SizedNumeric(_, radix_types::NumericWidth::U8)
    ));
}

#[test]
fn row_24_several_numeric_members_take_no_narrowing() {
    assert_rejected(&entry("sit u8 ∪ i16 u ← n"));
}

#[test]
fn row_25_type_arguments_stay_invariant() {
    assert_rejected(&entry(
        "sit lista<signatus> wide ← [n]\nsit lista<u8> narrow ← wide",
    ));
}

// ---------------------------------------------------------------------------
// Rows 26 and 28: proof-only `∷` and slotless positions
// ---------------------------------------------------------------------------

#[test]
fn row_26_ascription_is_proof_only() {
    assert_rejected(&entry("sit u8 z ← n ∷ u8"));
}

#[test]
fn row_28_slotless_positions_never_narrow() {
    let source = entry("nota x + 10\nsit bivalens c ← x + 10 ≻ 255\nnota n");
    assert!(kinds(&source).is_empty());
}

// ---------------------------------------------------------------------------
// Constants and policy families
// ---------------------------------------------------------------------------

#[test]
fn folded_constant_expressions_are_checked_at_compile_time() {
    // `10 - 100` is -90 as an exact constant; it does not fit `u8` (ruling 12a).
    assert_id(
        "incipit {\nsit u8 d ← 10 - 100\nnota d\n}\n",
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
    assert!(kinds("incipit {\nsit u8 d ← 100 + 100\nnota d\n}\n").is_empty());
}

#[test]
fn saturating_constant_follows_the_slot_policy() {
    // ruling 21 (amended): `←` is a runtime store, so a constant clamps.
    let source = "incipit {\nsit saturatus<u8> w ← 300\nnota w\n}\n";
    let (stores, result) = stores_of(source);
    assert_eq!(stores.len(), 1);
    assert_eq!(stores[0].site.kind, HirStoreKind::Declaration);
    assert!(matches!(
        result.types.get(stores[0].target),
        Type::SaturatingWord(radix_types::NumericWidth::U8)
    ));
}

#[test]
fn wrapping_constant_follows_the_slot_policy() {
    let source = "incipit {\nsit modulus<u8> w ← 300\nsit modulus<u8> v ← -1\nnota w\nnota v\n}\n";
    let (stores, result) = stores_of(source);
    assert_eq!(stores.len(), 2);
    for store in &stores {
        assert!(matches!(
            result.types.get(store.target),
            Type::ModularWord(radix_types::NumericWidth::U8)
        ));
    }
}

#[test]
fn a_fitting_word_constant_carries_no_node() {
    let source = "incipit {\nsit saturatus<u8> w ← 200\nsit modulus<u8> v ← 7\nnota w\nnota v\n}\n";
    assert!(kinds(source).is_empty());
}

#[test]
fn narrower_saturating_store_clamps_within_its_family() {
    let source =
        "incipit {\nsit saturatus<u16> big ← 1000\nsit saturatus<u8> small ← big\nnota small\n}\n";
    let (stores, result) = stores_of(source);
    assert_eq!(stores.len(), 1);
    assert!(matches!(
        result.types.get(stores[0].target),
        Type::SaturatingWord(radix_types::NumericWidth::U8)
    ));
}

#[test]
fn narrower_wrapping_store_reduces_within_its_family() {
    let source =
        "incipit {\nsit modulus<u32> big ← 1000\nsit modulus<u8> small ← big\nnota small\n}\n";
    let (stores, result) = stores_of(source);
    assert_eq!(stores.len(), 1);
    assert!(matches!(
        result.types.get(stores[0].target),
        Type::ModularWord(radix_types::NumericWidth::U8)
    ));
}

#[test]
fn word_list_sum_is_exact_and_the_store_reduces_it() {
    // The sum adds exactly (it is not a word), so the store into a
    // `modulus<u8>` slot carries the node that reduces the total.
    let source = "incipit {\nsit lista<modulus<u8>> ws ← [200, 100]\nsit modulus<u8> w ← ws.summa()\nnota w\n}\n";
    let (stores, result) = stores_of(source);
    let declarations: Vec<_> = stores
        .iter()
        .filter(|store| store.site.kind == HirStoreKind::Declaration)
        .collect();
    assert_eq!(declarations.len(), 1);
    assert!(matches!(
        result.types.get(declarations[0].target),
        Type::ModularWord(radix_types::NumericWidth::U8)
    ));
}

#[test]
fn saturating_word_list_sum_is_clamped_by_the_store() {
    let source = "incipit {\nsit lista<saturatus<u8>> ss ← [200, 100]\nsit saturatus<u8> s ← ss.summa()\nnota s\n}\n";
    let (stores, result) = stores_of(source);
    let declarations: Vec<_> = stores
        .iter()
        .filter(|store| store.site.kind == HirStoreKind::Declaration)
        .collect();
    assert_eq!(declarations.len(), 1);
    assert!(matches!(
        result.types.get(declarations[0].target),
        Type::SaturatingWord(radix_types::NumericWidth::U8)
    ));
}

#[test]
fn word_list_sum_clamps_into_the_other_family() {
    // The sum adds exactly; the destination decides, so the store into a
    // `saturatus<u8>` slot carries the node that clamps it.
    let source = "incipit {\nsit lista<modulus<u8>> ws ← [200, 100]\nsit saturatus<u8> s ← ws.summa()\nnota s\n}\n";
    let (stores, result) = stores_of(source);
    let declarations: Vec<_> = stores
        .iter()
        .filter(|store| store.site.kind == HirStoreKind::Declaration)
        .collect();
    assert_eq!(declarations.len(), 1);
    assert!(matches!(
        result.types.get(declarations[0].target),
        Type::SaturatingWord(radix_types::NumericWidth::U8)
    ));
}

#[test]
fn crossing_policy_families_stores_through_the_destination() {
    // The destination applies its own policy: a plain value clamps into a
    // `saturatus` slot, and a `saturatus` value reduces into a `modulus` slot.
    let source = "incipit {\nsit signatus n ← 200\nsit saturatus<u8> w ← n\nnota w\n}\n";
    let (stores, result) = stores_of(source);
    assert_eq!(stores.len(), 1);
    assert!(matches!(
        result.types.get(stores[0].target),
        Type::SaturatingWord(radix_types::NumericWidth::U8)
    ));
    let crossing =
        "incipit {\nsit saturatus<u16> big ← 1000\nsit modulus<u8> small ← big\nnota small\n}\n";
    let (stores, result) = stores_of(crossing);
    assert_eq!(stores.len(), 1);
    assert!(matches!(
        result.types.get(stores[0].target),
        Type::ModularWord(radix_types::NumericWidth::U8)
    ));
}

#[test]
fn an_open_inference_slot_binds_instead_of_narrowing() {
    // A generic parameter bound by the first argument is not a declared slot:
    // the second argument does not silently narrow into it.
    let source = "functio duo<T>(T a, T b) → T {\n    redde a\n}\n\
                  incipit {\nsit u8 a ← 1\nsit i16 b ← 2\nnota duo(a, b)\n}\n";
    assert_rejected(source);
}

// ---------------------------------------------------------------------------
// The 64-bit cap (rulings 17b, 19a)
// ---------------------------------------------------------------------------

#[test]
fn cap_typed_sum_into_int_is_checked_at_every_store_position() {
    // `i64 + i64` is typed `i64` but its value reaches 2^64 - 2: the store
    // into an `i64` slot is a real check and carries a node at every store
    // position, a plain local (`c`) included.
    let source = "functio id(signatus v) → signatus { redde v }\n\
                  functio add(signatus a, signatus b) → signatus { redde a + b }\n\
                  incipit {\nvaria signatus a ← 1\nsit signatus c ← a + a\nnota id(a + a)\n}\n";
    let mut found = kinds(source);
    found.sort_by_key(|kind| format!("{kind:?}"));
    assert_eq!(
        found,
        vec![
            HirStoreKind::Argument,
            HirStoreKind::Declaration,
            HirStoreKind::Return
        ]
    );
}

#[test]
fn reduce_sum_is_range_typed_at_the_integer_cap() {
    // Ruling 21: an integer sum has an unbounded term count, so its result
    // type reaches the signed or unsigned 64-bit cap before the return store.
    for term in ["i64", "i8", "u8"] {
        let source = format!(
            "functio total(tensor<{term}, [2]> a) → signatus {{\n  redde reducta via summa ex a sit s {{\n    redde s\n  }}\n}}\n"
        );
        assert_eq!(kinds(&source), vec![HirStoreKind::Return], "{term}");
    }
}

#[test]
fn provably_fitting_int_stores_carry_no_node() {
    // `i32 * i32` fits `i64`; a bare `int` copy and a literal need no check.
    let source = "incipit {\nvaria i32 p ← 3\nvaria signatus a ← 1\n\
                  sit signatus q ← p * p\nsit signatus r ← a\nsit signatus s ← 7\n}\n";
    assert!(kinds(source).is_empty());
}

// ---------------------------------------------------------------------------
// Indexed containers take their element's scalar store rule
// ---------------------------------------------------------------------------

#[test]
fn container_store_narrowing_tensor_element() {
    // `a + a` over `tensor<i8, [2]>` is `tensor<i16, [2]>` (range rule); the
    // store into the same kind and shape is checked at the element.
    let source = "functio total(tensor<i8, [2]> a) → tensor<i8, [2]> {\n\
                  sit tensor<i8, [2]> s ← a + a\n\
                  redde s\n}\n";
    assert_eq!(kinds(source), vec![HirStoreKind::Declaration]);
}

#[test]
fn container_store_narrowing_vector_and_matrix_elements() {
    // The vector and matrix twins follow the same element scalar rule.
    let vector = "functio lane(vector<i8, magnitudo 2> v) → vector<i8, magnitudo 2> {\n\
                  sit vector<i8, magnitudo 2> s ← v + v\n\
                  redde s\n}\n";
    assert_eq!(kinds(vector), vec![HirStoreKind::Declaration]);
    let matrix = "functio cell(matrix<i8, [2, 2]> m) → matrix<i8, [2, 2]> {\n\
                  sit matrix<i8, [2, 2]> s ← m * 2\n\
                  redde s\n}\n";
    assert_eq!(kinds(matrix), vec![HirStoreKind::Declaration]);
}

#[test]
fn container_store_narrowing_equal_element_carries_no_node() {
    // `a + a` over `tensor<i8, [2]>` is already `tensor<i16, [2]>` (range
    // rule), so the store into the equal `i16` slot is total and carries no
    // check node. (`b + b` over `tensor<i16, [2]>` is `i32`, a real narrowing,
    // so it does carry one — see the tensor case above.)
    let equal = "functio same(tensor<i8, [2]> a) → tensor<i16, [2]> {\n\
                 sit tensor<i16, [2]> w ← a + a\n\
                 redde w\n}\n";
    assert!(kinds(equal).is_empty());
    // The identity container copy is likewise total.
    let identity = "functio copy(tensor<i16, [2]> b) → tensor<i16, [2]> {\n\
                    sit tensor<i16, [2]> w ← b\n\
                    redde w\n}\n";
    assert!(kinds(identity).is_empty());
}

#[test]
fn container_store_narrowing_shape_mismatch_is_rejected() {
    // The element rule does not smuggle a shape change past the store.
    let source = "functio wrong(tensor<i8, [2]> a) → tensor<i8, [2]> {\n\
                  sit tensor<i8, [3]> s ← a + a\n\
                  redde s\n}\n";
    assert_rejected(source);
}

// ---------------------------------------------------------------------------
// Witness-ended ranges: the same witness is free, every other store is checked
// ---------------------------------------------------------------------------

/// Analyze an English source and collect its implicit stores.
fn stores_of_en(source: &str) -> Vec<Store> {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("installed English locale pack"),
    );
    let result = test_support::analyze_source_with_config(source, config);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    let hir = result.hir.as_ref().expect("hir");
    let mut collector = Collector::default();
    walk_program(&mut collector, hir);
    collector.stores
}

fn kinds_en(source: &str) -> Vec<HirStoreKind> {
    stores_of_en(source)
        .iter()
        .map(|store| store.site.kind)
        .collect()
}

#[test]
fn the_same_size_witness_store_is_free() {
    let source = "fn keep<size A>(trapping<i32, 0 ‥ A> row) → trapping<i32, 0 ‥ A> {\n\
                  let trapping<i32, 0 ‥ A> same ← row\n\
                  return same\n}\n\nmain {\n    print 0\n}\n";
    assert!(
        kinds_en(source).is_empty(),
        "the same witness needs no check"
    );
}

#[test]
fn a_different_size_witness_store_is_checked() {
    let source = "fn move<size A, size B>(trapping<i32, 0 ‥ A> row) → trapping<i32, 0 ‥ B> {\n\
                  let trapping<i32, 0 ‥ B> other ← row\n\
                  return other\n}\n\nmain {\n    print 0\n}\n";
    assert_eq!(kinds_en(source), vec![HirStoreKind::Declaration]);
}

#[test]
fn a_plain_value_into_a_size_witness_store_is_checked() {
    let source = "fn put<size A>(signed n) → trapping<i32, 0 ‥ A> {\n\
                  return n\n}\n\nmain {\n    print 0\n}\n";
    assert_eq!(kinds_en(source), vec![HirStoreKind::Return]);
}

#[test]
fn a_size_witness_into_a_covering_plain_store_is_free() {
    let source = "fn widen<size A>(trapping<i32, 0 ‥ A> row) → signed {\n\
                  return row\n}\n\nmain {\n    print 0\n}\n";
    assert!(
        kinds_en(source).is_empty(),
        "the plain slot's width covers the witness width"
    );
}

#[test]
fn a_local_size_witness_shadowing_a_size_parameter_is_a_different_witness() {
    let source = "fn shadow<size A>(trapping<i32, 0 ‥ A> outer, signed n) → void {\n\
                  let size A ← n\n\
                  let trapping<i32, 0 ‥ A> inner ← 2\n\
                  let trapping<i32, 0 ‥ A> copy ← outer\n\
                  print inner\n\
                  print copy\n}\n\nmain {\n    print 0\n}\n";
    assert_eq!(
        kinds_en(source),
        vec![HirStoreKind::Declaration, HirStoreKind::Declaration],
        "the local witness shadows the size parameter, so the copy is checked"
    );
}

#[test]
fn class_field_defaults_and_const_members_apply_destination_store_policy() {
    for source in [
        "class Box { mut saturating<u8> sat = 100 + 200 }",
        "class Box { let wrapping<u8> wrap = 100 + 200 }",
        "class Box { const saturating<u8> K = 100 + 200 }",
        "class Box { const wrapping<u8> K = 100 + 200 }",
        "class Box { mut saturating<f32, 0.0 … 1.0> x = 2.5 }",
    ] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .expect("English locale"),
        );
        let result = test_support::analyze_source_with_config(source, config);
        assert!(
            result.diagnostics.iter().any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::StoreConstantOutOfRange)),
            "{:?}",
            result.diagnostics
        );
    }

    // Trapping/bare defaults and saturating float NaN defaults remain compile errors.
    let bad_trapping = "genus Bad {\n    varia u8 v = 300\n}\n";
    assert_id(
        bad_trapping,
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
    let bad_nan = "genus BadNan {\n    varia saturatus<f32> v = NaN\n}\n";
    assert_id(
        bad_nan,
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
}

#[test]
fn runtime_field_construction_arrows_check_stores_and_conversions() {
    let source = "\
class Box {
    let signed a
    let u8 b
    let u16 c
    let signed d
}

union Res {
    Ok { signed v }
}

main {
    let signed n ← 7
    let list<b8> raw ← |01 02|
    let Box b ← Box { a ← n, b ↤ \"200\" ⊥ 0, c ↤ raw via be, d ↤ 3.9 via floor }
    let Box inferred ← _ { a ← 1, b ↤ \"5\" ⊥ 0, c ← 3, d ← 4 }
    let record<x: signed, y: u8> r ← { x ← 1, y ↤ \"42\" ⊥ 0 }
    let Res ok ← variant Ok { v ↤ \"99\" ⊥ 0 }
    print b.a
    print inferred.b
    print r.y
    print ok
}
";
    let _ = stores_of_en(source);

    // Bare untyped `{ v ↤ "42" ⊥ 0 }` has no concrete destination type for `↤`.
    assert_id(
        "incipit {\n    sit _ r ← { v ↤ \"42\" ⊥ 0 }\n    nota r\n}\n",
        radix_diagnostics::DiagnosticId::ConversionAssignInferenceHoleDestination,
    );

    // Unhandled failable `↤` in a construction field outside `main` requires a handler.
    assert_id(
        "genus Box {\n    sit signatus v\n}\nfunctio f(textus s) → Box {\n    redde Box { v ↤ s }\n}\n",
        radix_diagnostics::DiagnosticId::FailableConversionRequiresHandler,
    );
}

#[test]
fn named_fact_store_checks_and_runtime_local_remains_dynamic() {
    use radix_diagnostics::DiagnosticId;
    for value in ["k", "k + 1", "-k", "∼k"] {
        let source = format!("incipit {{ fixum signatus k = 300\nsit u8 x ← {value}\nnota x\n}}");
        assert_id(&source, DiagnosticId::StoreConstantOutOfRange);
    }
    let _ = test_support::analyze_ok_la("incipit { sit signatus n ← 300\nsit u8 x ← n\nnota x\n}");
    let _ = test_support::analyze_ok_la(
        "incipit { fixum signatus k = 300\nfixum signatus a = 10000000000000\nsit modulus<u8> x ← k\nsit saturatus<u8> y ← k + 1\nsit modulus<u8> z ← a * a * a\nsit saturatus<u8> t ← a * a * a\nnota x\nnota y\nnota z\nnota t\n}",
    );
}

#[test]
fn named_fact_store_folds_intermediate_beyond_i128() {
    assert_id(
        "incipit { fixum signatus a = 10000000000000\nsit u8 x ← a * a * a\nnota x\n}",
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
}

#[test]
fn named_fact_store_does_not_bypass_operand_type_checks() {
    for (a, expression) in [("1", "a + b"), ("10000000000000", "a * a * b")] {
        let source = format!(
            "incipit {{ fixum u64 a = {a}\nfixum i32 b = 2\nsit modulus<u8> x ← {expression}\nnota x\n}}"
        );
        let _ = test_support::analyze_ok_la(&source);
    }
    for (a, expression) in [("1", "a + b"), ("10000000000000", "a * a * b")] {
        let source = format!(
            "incipit {{ fixum u64 a = {a}\nfixum b8 b = 2\nsit modulus<u8> x ← {expression}\nnota x\n}}"
        );
        assert_id(
            &source,
            radix_diagnostics::DiagnosticId::BitsArithmeticRefused,
        );
    }
}

#[test]
fn named_fact_store_follows_module_and_transitive_local_facts() {
    assert_id(
        "fixum signatus base = 200\nincipit { fixum signatus k = base + 100\nsit u8 x ← k + base\nnota x\n}",
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
}

#[test]
fn named_fact_field_defaults_apply_destination_policy() {
    for policy in ["saturatus", "modulus"] {
        let folded = format!("fixum signatus k = 300\ngenus G {{\n sit {policy}<u8> b = k\n}}\n");
        assert_id(
            &folded,
            radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
        );
        let good = format!("fixum signatus k = 200\ngenus G {{\n sit {policy}<u8> b = k\n}}\n");
        assert!(kinds(&good).is_empty(), "fitting {policy} default");
    }
    for trapping in ["u8", "exactus<u8>"] {
        let bad = format!("fixum signatus k = 300\ngenus G {{\n sit {trapping} b = k\n}}\n");
        assert_id(
            &bad,
            radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
        );
    }
}

#[test]
fn f64_value_stored_in_f32_gets_implicit_conversion() {
    let (stores, result) =
        stores_of("incipit {\n sit fractus y ← 16777217.0\n sit f32 x ← y\n nota x\n}\n");
    assert!(stores.iter().any(|store| matches!(
        result.types.get(store.target),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
    )));
    assert_rejected("incipit {\n sit fractus y ← 2.5\n sit i32 x ← y\n nota x\n}\n");
}

#[test]
fn construction_fields_apply_destination_policy_and_reject_trapping_misfit() {
    let prefix = "genus Arca {\n    sit saturatus<u8> a\n}\n";
    let eq_fold = format!("{prefix}incipit {{\nsit Arca b ← Arca {{ a = 250 + 10 }}\n}}\n");
    assert_id(
        &eq_fold,
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
    let huge =
        format!("{prefix}incipit {{\nsit Arca b ← Arca {{ a = 18446744073709551616 }}\n}}\n");
    assert_id(
        &huge,
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
    let arrow = format!("{prefix}incipit {{\nsit Arca b ← Arca {{ a ← 250 + 10 }}\n}}\n");
    assert!(kinds(&arrow).contains(&HirStoreKind::Field));
    let fits = format!("{prefix}incipit {{\nsit Arca b ← Arca {{ a = 250 }}\n}}\n");
    assert!(kinds(&fits).is_empty());
    let runtime = format!(
        "{prefix}incipit {{\nsit signatus n ← 250 + 10\nsit Arca b ← Arca {{ a = n }}\n}}\n"
    );
    assert!(kinds(&runtime).contains(&HirStoreKind::Field));

    let trap_prefix = "genus TrappingArca {\n    sit u8 a\n}\n";
    let trap_eq = format!(
        "{trap_prefix}incipit {{\nsit TrappingArca b ← TrappingArca {{ a = 250 + 10 }}\n}}\n"
    );
    assert_id(
        &trap_eq,
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
}

#[test]
fn variant_fields_apply_destination_policy_and_reject_trapping_misfit() {
    let prefix = "discretio Forma {\n    Plena { saturatus<u8> res }\n}\n";
    let eq_fold = format!("{prefix}incipit {{\nsit Forma f ← finge Plena {{ res = 300 }}\n}}\n");
    assert_id(
        &eq_fold,
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
    let arrow = format!("{prefix}incipit {{\nsit Forma f ← finge Plena {{ res ← 300 }}\n}}\n");
    assert!(kinds(&arrow).contains(&HirStoreKind::Field));

    let trap_prefix = "discretio TrappingForma {\n    Plena { exactus<u8> res }\n}\n";
    let trap_eq =
        format!("{trap_prefix}incipit {{\nsit TrappingForma f ← finge Plena {{ res = 300 }}\n}}\n");
    assert_id(
        &trap_eq,
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
}

#[test]
fn record_fields_apply_destination_policy_and_reject_trapping_misfit() {
    let eq_fold = "main {\n let record<x: saturating<u8>> r ← { x = 300 }\n print r\n}\n";
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let result = test_support::analyze_source_with_config(eq_fold, config);
    assert!(
        result.diagnostics.iter().any(|d| d.is_error()
            && d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::StoreConstantOutOfRange)),
        "{:?}",
        result.diagnostics
    );
    let arrow = "main {\n let record<x: saturating<u8>> r ← { x ← 300 }\n print r\n}\n";
    assert!(kinds_en(arrow).contains(&HirStoreKind::Field));

    let trap_fact = "main {\n let record<x: trapping<u8>> r ← { x = 300 }\n print r\n}\n";
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let result = test_support::analyze_source_with_config(trap_fact, config);
    assert!(
        result.diagnostics.iter().any(|d| d.is_error()
            && d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::StoreConstantOutOfRange)),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn positional_arguments_remain_policy_stores() {
    let source =
        "functio f(saturatus<u8> x) → saturatus<u8> { redde x }\nincipit {\n nota f(300)\n}\n";
    assert_eq!(kinds(source), vec![HirStoreKind::Argument]);
}

#[test]
fn wrapping_construction_field_applies_policy_to_named_constant() {
    let eq_fold = "fixum signatus N = 300\ngenus Arca {\n sit modulus<u8> a\n}\nincipit {\n sit Arca b ← Arca { a = N }\n}\n";
    assert_id(
        eq_fold,
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
    let arrow = "fixum signatus N = 300\ngenus Arca {\n sit modulus<u8> a\n}\nincipit {\n sit Arca b ← Arca { a ← N }\n}\n";
    assert!(kinds(arrow).contains(&HirStoreKind::Field));
    let trap = "fixum signatus N = 300\ngenus Arca {\n sit u8 a\n}\nincipit {\n sit Arca b ← Arca { a = N }\n}\n";
    assert_id(
        trap,
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
}

#[test]
fn saturating_narrow_float_const_and_field_default_reject_overflow_literals() {
    for source in [
        "fixum saturatus<f32> K = 1.0e39",
        "fixum saturatus<f32> K = -1.0e39",
        "fixum saturatus<f16> K = 100000.0",
        "fixum saturatus<f32, 0.0 … 1.0> K = 1.0e39",
        "genus C { sit saturatus<f32> v = 1.0e39 }",
        "genus C { sit saturatus<f16> v = 100000.0 }",
    ] {
        for target in [
            radix_target::Target::HirRust,
            radix_target::Target::HirFaber,
        ] {
            let result = test_support::analyze_source_for_target_la(source, target);
            assert!(
                result.diagnostics.iter().any(|d| d.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::StoreConstantOutOfRange)),
                "{source}: {:?}",
                result.diagnostics
            );
        }
    }
}

#[test]
fn preserves_authored_hir_keeps_named_constants_in_policy_stores() {
    use radix_hir::{HirExpressionKind, HirItemKind, HirStatementKind};

    let source = "\
fixum signatus K = 10
fixum signatus A = 10000000000003
fixum saturatus<u8> S = K
fixum saturatus<u8> BIG_SAT = K + K
fixum modulus<u8> BIG_WRAP = K + K
genus G {
    sit saturatus<u8> sat = K
    sit saturatus<u8> big = K + K
}
incipit {
    sit saturatus<u8> x ← K
    sit saturatus<u8> y ← K + 1
    sit modulus<u8> z ← A * A * A
    nota x
    nota y
    nota z
}
";
    let faber = test_support::analyze_source_for_target_la(source, radix_target::Target::HirFaber);
    assert!(
        faber.is_ok(),
        "HirFaber diagnostics: {:?}",
        faber.diagnostics
    );
    let hir = faber.hir.as_ref().expect("typed HIR");

    fn unwrap_implicit(expr: &radix_hir::HirExpression) -> &radix_hir::HirExpression {
        match &expr.kind {
            HirExpressionKind::Conversion {
                implicit: Some(_),
                source,
                ..
            } => source.as_ref(),
            _ => expr,
        }
    }

    // Module `const S = K` preserves `Path(K)` in `statica.authored` on HirFaber.
    let s_item = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Constant(c) if faber.interner.resolve(c.name) == "S" => Some(c),
            _ => None,
        })
        .expect("const S");
    let s_authored = s_item
        .statica
        .as_ref()
        .and_then(|s| s.authored.as_ref())
        .expect("HirFaber const S statica.authored");
    assert!(
        matches!(unwrap_implicit(s_authored).kind, HirExpressionKind::Path(_)),
        "expected Path(K) in HirFaber const S statica.authored, got {:?}",
        s_authored.kind
    );

    // Class field default `sat = K` preserves `Path(K)` on HirFaber.
    let g_field = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Struct(s) if faber.interner.resolve(s.name) == "G" => {
                s.fields.first().and_then(|f| f.init.as_ref())
            }
            _ => None,
        })
        .expect("G.sat default");
    assert!(
        matches!(unwrap_implicit(g_field).kind, HirExpressionKind::Path(_)),
        "expected Path(K) on HirFaber G.sat, got {:?}",
        g_field.kind
    );

    // Local runtime stores `x ← K`, `y ← K + 1`, `z ← A * A * A` preserve authored HIR on HirFaber.
    let entry_body = hir.entry.as_ref().expect("entry");
    let mut checked = 0;
    for stmt in &entry_body.statements {
        if let HirStatementKind::Local(local) = &stmt.kind
            && let Some(init) = &local.init
        {
            let name = faber.interner.resolve(local.name);
            let inner = unwrap_implicit(init);
            match name {
                "x" => {
                    assert!(
                        matches!(inner.kind, HirExpressionKind::Path(_)),
                        "x must keep Path(K), got {:?}",
                        inner.kind
                    );
                    checked += 1;
                }
                "y" => {
                    assert!(
                        matches!(inner.kind, HirExpressionKind::Binary(..)),
                        "y must keep K + 1, got {:?}",
                        inner.kind
                    );
                    checked += 1;
                }
                "z" => {
                    assert!(
                        matches!(inner.kind, HirExpressionKind::Binary(..)),
                        "z must keep A * A * A, got {:?}",
                        inner.kind
                    );
                    checked += 1;
                }
                _ => {}
            }
        }
    }
    assert_eq!(checked, 3, "expected all three local policy stores checked");

    // On execution targets, the in-domain constants fold while preserving
    // `statica.authored`.
    let exec = test_support::analyze_source_for_target_la(source, radix_target::Target::HirRust);
    assert!(exec.is_ok(), "HirRust diagnostics: {:?}", exec.diagnostics);
    let exec_hir = exec.hir.as_ref().expect("typed HIR");
    let find_exec_const = |name: &str| {
        exec_hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Constant(c) if exec.interner.resolve(c.name) == name => Some(c),
                _ => None,
            })
            .unwrap_or_else(|| panic!("exec const {name}"))
    };
    let exec_s = find_exec_const("S");
    assert!(
        matches!(
            exec_s.value.kind,
            HirExpressionKind::Literal(radix_hir::HirLiteral::Int(10))
        ),
        "expected folded 10, got {:?}",
        exec_s.value.kind
    );
    assert!(
        exec_s
            .statica
            .as_ref()
            .and_then(|s| s.authored.as_deref())
            .is_some_and(|a| matches!(unwrap_implicit(a).kind, HirExpressionKind::Path(_))),
        "const S must preserve Path(K) in statica.authored"
    );
    let exec_big_sat = find_exec_const("BIG_SAT");
    assert!(
        matches!(
            exec_big_sat.value.kind,
            HirExpressionKind::Literal(radix_hir::HirLiteral::Int(20))
        ),
        "expected folded 20, got {:?}",
        exec_big_sat.value.kind
    );
    assert!(
        exec_big_sat
            .statica
            .as_ref()
            .and_then(|s| s.authored.as_deref())
            .is_some_and(|a| matches!(unwrap_implicit(a).kind, HirExpressionKind::Binary(..))),
        "const BIG_SAT must preserve K + K in statica.authored"
    );
    let exec_big_wrap = find_exec_const("BIG_WRAP");
    assert!(
        matches!(
            exec_big_wrap.value.kind,
            HirExpressionKind::Literal(radix_hir::HirLiteral::Int(20))
        ),
        "expected folded 20, got {:?}",
        exec_big_wrap.value.kind
    );
    assert!(
        exec_big_wrap
            .statica
            .as_ref()
            .and_then(|s| s.authored.as_deref())
            .is_some_and(|a| matches!(unwrap_implicit(a).kind, HirExpressionKind::Binary(..))),
        "const BIG_WRAP must preserve K + K in statica.authored"
    );
}

#[test]
fn policy_float_nonfinite_literals_carry_implicit_store_nodes_at_every_store_position() {
    for cell in [
        "trapping<f32>",
        "trapping<f64>",
        "trapping<f16>",
        "trapping<bf16>",
        "trapping<float[4, 3]>",
        "saturating<f32>",
        "saturating<f64>",
        "saturating<f16>",
        "saturating<bf16>",
        "saturating<float[4, 3]>",
    ] {
        for literal in ["∞", "-∞", "NaN"] {
            let dynamic = !cell.starts_with("saturating") || literal == "NaN";
            let value = if dynamic { "input + input" } else { literal };
            let chosen = if dynamic {
                "input + input".to_owned()
            } else {
                format!("when true then {literal} else 1.0")
            };
            let source = format!(
                "\
class Box {{
    let {cell} v
}}

fn take({cell} p, {cell} input) → {cell} {{
    return {value}
}}

main {{
    let {cell} input ← 1.0
    let {cell} init ← {value}
    mut {cell} cell ← 1.0
    cell ← {value}
    let Box b ← Box {{ v ← {value} }}
    let record<v: {cell}> r ← {{ v ← {value} }}
    let {cell} called ← take({value}, input)
    let {cell} chosen ← {chosen}
    let {cell} ∪ none opt ← {value}
    print init
    print cell
    print b.v
    print r.v
    print called
    print chosen
    print opt
}}
"
            );
            let mut found = kinds_en(&source);
            found.sort_by_key(|kind| format!("{kind:?}"));
            assert_eq!(
                found,
                vec![
                    HirStoreKind::Argument,
                    HirStoreKind::Assignment,
                    HirStoreKind::Declaration,
                    HirStoreKind::Declaration,
                    HirStoreKind::Declaration,
                    HirStoreKind::Field,
                    HirStoreKind::Field,
                    HirStoreKind::Return,
                ],
                "missing implicit store node for {cell} ← {value}"
            );
        }
    }
}

#[test]
fn policy_float_in_domain_finite_literals_keep_no_extra_store_node_and_forbidden_domain_gets_one() {
    let finite_ok = "\
main {
    let trapping<f32> a ← 1.5
    let trapping<f32> b ← 0.1
    let trapping<f64> c ← -0.0
    let saturating<f32> d ← 1.5
    let saturating<f32> e ← 0.1
    let saturating<f64> f ← -0.0
    let trapping<float[0, 8, 0]> g ← 8.0
    print a
    print b
    print c
    print d
    print e
    print f
    print g
}
";
    assert!(kinds_en(finite_ok).is_empty());

    let forbidden_domain = "\
main {
    let trapping<float[0, 8, 0]> input ← 8.0
    let trapping<float[0, 8, 0]> z ← input - input
    let trapping<float[0, 8, 0]> n ← -input
    print z
    print n
}
";
    assert_eq!(
        kinds_en(forbidden_domain),
        vec![HirStoreKind::Declaration, HirStoreKind::Declaration]
    );
}

#[test]
fn named_integer_constants_in_float_policy_stores() {
    let config = || {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        config
    };
    for source in [
        "const i64 N = 2\nmain { let trapping<f64, 0.0 … 1.0> x ← N + 0.5 }",
        "const i64 N = 2\nconst trapping<f64, 0.0 … 1.0> X = N + 0.5\nmain {}",
        "const i64 N = 2\nmain { let trapping<f64, 0.0 … 1.0> x ← N }",
    ] {
        let result = test_support::analyze_source_with_config(source, config());
        assert!(
            result.diagnostics.iter().any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::StoreConstantOutOfRange)),
            "{source}: {:?}",
            result.diagnostics
        );
    }
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceConstValue, InterfaceTypeSnapshot,
    };
    use crate::passes::visibility_annotation::VisibilityTier::Public;
    use std::collections::BTreeMap;
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "BAD".to_owned(),
        kind: FileExportKind::Const(
            InterfaceTypeSnapshot::Primitive(crate::Primitive::Float),
            Some(InterfaceConstValue::Float(f64::INFINITY)),
        ),
    });
    for body in [
        "main { let trapping<f32> x ← ns.BAD }",
        "const trapping<f64> X = ns.BAD\nmain {}",
    ] {
        let source = format!("import from \"./ns\" ns\n{body}");
        let mut config = config();
        config.namespace_exports = BTreeMap::from([(
            "ns".to_owned(),
            BTreeMap::from([("BAD".to_owned(), Public)]),
        )]);
        config.file_interfaces = BTreeMap::from([("ns".to_owned(), interface.clone())]);
        let result = test_support::analyze_source_with_config(&source, config);
        assert!(
            result.diagnostics.iter().any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::StoreConstantOutOfRange)),
            "{source}: {:?}",
            result.diagnostics
        );
    }
    for source in [
        "import from \"./ns\" let { BAD as bad }\nmain { let trapping<f32> x ← bad }",
        "import from \"./ns\" let { BAD as bad }\nconst trapping<f64> X = bad\nmain {}",
    ] {
        let mut config = config();
        config.file_interfaces = BTreeMap::from([("./ns".to_owned(), interface.clone())]);
        let result = test_support::analyze_source_with_config(source, config);
        assert!(
            result.diagnostics.iter().any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::StoreConstantOutOfRange)),
            "{source}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn constant_float_policy_stores_reject_invalid_values() {
    let config = || {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        config
    };
    for cell in [
        "trapping<f32>",
        "trapping<f64>",
        "trapping<f32, 0.0 … 1.0>",
        "trapping<f64, -∞ … ∞>",
    ] {
        for value in ["∞", "-∞", "NaN"] {
            for source in [
                format!("const {cell} BAD = {value}\nmain {{}}"),
                format!("main {{ let {cell} bad ← {value} }}"),
            ] {
                let result = test_support::analyze_source_with_config(&source, config());
                assert!(
                    result.diagnostics.iter().any(|d| d.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::StoreConstantOutOfRange)),
                    "{source}: {:?}",
                    result.diagnostics
                );
            }
        }
    }
    for (cell, value) in [
        ("trapping<f32>", "1.0e39"),
        ("trapping<f32, 0.0 … 1.0>", "2.0"),
        ("trapping<f64, 0.0 … 1.0>", "-1.0"),
        ("trapping<f64, 0.0 … 1.0>", "2"),
        ("saturating<f32>", "NaN"),
        ("saturating<f64>", "NaN"),
        ("saturating<f32, 0.0 … 1.0>", "NaN"),
    ] {
        for source in [
            format!("const {cell} BAD = {value}\nmain {{}}"),
            format!("main {{ let {cell} bad ← {value} }}"),
            format!("main {{ mut {cell} x ← 0.5\n x ← {value} }}"),
        ] {
            let result = test_support::analyze_source_with_config(&source, config());
            assert!(
                result.diagnostics.iter().any(|d| d.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::StoreConstantOutOfRange)),
                "{source}: {:?}",
                result.diagnostics
            );
        }
    }
    for source in [
        "main { let trapping<f32> input ← 1.0\n let trapping<f32> x ← input * ∞ }",
        "main { let trapping<f64> input ← 1.0\n let trapping<f64> x ← input * NaN }",
        "main { let saturating<f32> input ← 1.0\n let saturating<f32> x ← input * NaN }",
        "main { let trapping<f64, 0.0 ‥ ∞> x ← 42.0\n let trapping<f64, 0.0 ‥ ∞> y ← x * ∞ }",
        "main { let saturating<f32> x ← 1.0e39 }",
    ] {
        let result = test_support::analyze_source_with_config(source, config());
        assert!(result.is_ok(), "{source}: {:?}", result.diagnostics);
    }
    // Immutable runtime bindings are not compile-time constants, even if their
    // initializer is known. Other type diagnostics do not justify E1069.
    for source in [
        "main { let i64 input ← 2\n let trapping<f64, 0.0 … 1.0> x ← input }",
        "main { let i64 input ← 2\n let trapping<f64, 0.0 … 1.0> x ← input + 0.5 }",
    ] {
        let result = test_support::analyze_source_with_config(source, config());
        assert!(
            !result.diagnostics.iter().any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::StoreConstantOutOfRange)),
            "{source}: {:?}",
            result.diagnostics
        );
    }
    for source in [
        "class Box { let trapping<f32, 0.0 … 1.0> x = 2.0 }\nmain {}",
        "main { let trapping<f32> x ← f32.INFINITY }",
        "main { let saturating<f32> x ← f32.NAN }",
        "const f64 BAD = ∞\nmain { let trapping<f32> x ← BAD }",
        "const f64 BAD = NaN\nmain { let saturating<f64> x ← BAD }",
        "const f64 BAD = 2.0\nmain { let trapping<f64, 0.0 … 1.0> x ← BAD }",
        "main { const f64 bad = ∞\n let trapping<f64> x ← bad }",
        "main { const saturating<f32> bad = ∞\n let trapping<f32, 0.0 … 1.0> x ← bad }",
        "main { const i64 bad = 2\n let trapping<f64, 0.0 … 1.0> x ← bad + 0.5 }",
        "const f64 A = 1.0\nconst f64 BAD = A + 2.0\nmain { let trapping<f64, 0.0 … 1.0> x ← BAD }",
        "const f64 BAD = comptime { return ∞ }\nmain { let trapping<f32> x ← BAD }",
        "main { const f64 bad = comptime { return NaN }\n let saturating<f64> x ← bad }",
    ] {
        let result = test_support::analyze_source_with_config(source, config());
        assert!(
            result.diagnostics.iter().any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::StoreConstantOutOfRange)),
            "{source}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn equal_facts_and_cross_policy_float_stores() {
    for source in [
        "fixum saturatus<u8> K = 300\n",
        "fixum modulus<u8, 0 ‥ 8> K = 9\n",
        "genus B { sit saturatus<u8> x = 300 }\n",
        "genus B { sit modulus<u8, 0 ‥ 8> x = 9 }\n",
        "genus B { sit saturatus<u8> x }\nincipit { sit B b ← B { x = 300 } }\n",
        "incipit { sit record<x: saturatus<u8>> b ← { x = 300 } }\n",
        "fixum saturatus<f32> K = ∞\n",
        "genus B { sit saturatus<f32, 0.0 … 1.0> x = 2.5 }\n",
    ] {
        assert_id(
            source,
            radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
        );
    }
    let _ = test_support::analyze_ok_la(
        "functio f(f32 x) → exactus<f32> { redde x }\nfunctio g(exactus<f32> x) → saturatus<f32, 0.0 … 1.0> { redde x }\nfunctio h(saturatus<f32> x) → f32 { redde x }\nfunctio w(saturatus<f32> x) → f64 { redde x }\nincipit {}\n",
    );
}

#[test]
fn deferred_float_constant_narrowing_preserves_policy_store() {
    for policy in ["trapping", "saturating"] {
        let source = format!(
            "const f64 HUGE = comptime {{ let f64 x ← 1.0e39 return x }}\nmain {{ let {policy}<f32> value ← HUGE }}"
        );
        assert_eq!(kinds_en(&source), vec![HirStoreKind::Declaration]);
    }
}
