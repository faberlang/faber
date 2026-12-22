//! Ruling 51 part 3: generic `T` binds the full type and later arguments store
//! into it while narrowing into a bound `T` stays refused, `let _` drops integer
//! store policy, `mut _` from a policy-typed integer is refused with
//! `InferredMutPolicyValue`, policy/range-only unions are refused with
//! `UnionMembersDifferOnlyInPolicy`, and `saturating<u8> ∪ none` stores into
//! `u8 ∪ none`.

use super::test_support;
use crate::{PassConfig, Primitive, Type};
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{
    HirConversionTarget, HirExpression, HirExpressionKind, HirStatementKind, HirStoreKind,
};
use radix_types::{NumericWidth, TypeId};

#[derive(Default)]
struct ImplicitStores(Vec<(HirStoreKind, TypeId)>);

impl HirVisitor for ImplicitStores {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Conversion {
            target: HirConversionTarget::Type(target),
            implicit: Some(site),
            ..
        } = &expr.kind
        {
            self.0.push((site.kind, *target));
        }
        walk_expr(self, expr);
    }
}

fn en_config() -> PassConfig {
    let mut config = PassConfig::for_checking();
    config.locale_pack = Some(
        crate::LocalePack::from_toml_str(include_str!("../../../../../locale/en/pack.toml"))
            .expect("en pack"),
    );
    config
}

fn analyze_ok_en(source: &str) -> test_support::AnalyzedFixture {
    let fixture = test_support::analyze_source_with_config(source, en_config());
    assert!(
        fixture.is_ok(),
        "expected clean English analysis, got: {:?}",
        fixture.diagnostics
    );
    fixture
}

fn assert_rejects_en(source: &str, expected: DiagnosticId) {
    let fixture = test_support::analyze_source_with_config(source, en_config());
    assert!(
        fixture
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(expected)),
        "expected diagnostic {expected:?}, got: {:?}",
        fixture.diagnostics
    );
}

fn implicit_stores_en(
    source: &str,
) -> (Vec<(HirStoreKind, TypeId)>, test_support::AnalyzedFixture) {
    let fixture = analyze_ok_en(source);
    let hir = fixture.hir.as_ref().expect("analyzed HIR");
    let mut collector = ImplicitStores::default();
    walk_program(&mut collector, hir);
    (collector.0, fixture)
}

fn entry_local_tys(fixture: &test_support::AnalyzedFixture) -> Vec<TypeId> {
    let hir = fixture.hir.as_ref().expect("analyzed HIR");
    let entry = hir.entry.as_ref().expect("entry block");
    entry
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) => local.ty,
            _ => None,
        })
        .collect()
}

#[test]
fn bound_generic_clamps_out_of_range_constant_into_saturating_list() {
    let source = "\
fn put<T>(mut list<T> xs, T v) → void {
    xs.append(v)
}

main {
    mut list<saturating<u8>> xs ← []
    put(mut xs, 300)
}
";
    let (stores, fixture) = implicit_stores_en(source);
    assert!(
        stores.iter().any(|(kind, target)| {
            *kind == HirStoreKind::Argument
                && matches!(
                    fixture.types.get(*target),
                    Type::SaturatingWord(NumericWidth::U8)
                )
        }),
        "expected an implicit Argument store targeting saturating<u8>, got: {:?}",
        stores
            .iter()
            .map(|(k, t)| (*k, fixture.types.get(*t)))
            .collect::<Vec<_>>()
    );
}

#[test]
fn bound_generic_refuses_plain_narrowing_and_wider_runtime_int_and_inf() {
    // Plain u16 into bound T = u8 stays refused with the existing expression mismatch diagnostic.
    assert_rejects_en(
        "\
fn put<T>(mut list<T> xs, T v) → void {
    xs.append(v)
}

main {
    mut list<u8> xs ← []
    let u16 wide ← 5
    put(mut xs, wide)
}
",
        DiagnosticId::ExpressionTypeMismatch,
    );

    // Wider runtime u16 into policy-bound T = saturating<u8> must also stay refused (never clamped).
    assert_rejects_en(
        "\
fn put<T>(mut list<T> xs, T v) → void {
    xs.append(v)
}

main {
    mut list<saturating<u8>> xs ← []
    let u16 wide ← 300
    put(mut xs, wide)
}
",
        DiagnosticId::ExpressionTypeMismatch,
    );

    // Unbounded `inf` into bound T = u8 stays refused rather than falling through to `store_narrowing_target`.
    assert_rejects_en(
        "\
fn put<T>(mut list<T> xs, T v) → void {
    xs.append(v)
}

main {
    mut list<u8> xs ← []
    let inf big ← 5
    put(mut xs, big)
}
",
        DiagnosticId::ExpressionTypeMismatch,
    );
}

#[test]
fn bound_generic_refuses_float_narrowing() {
    assert_rejects_en(
        "\
fn put<T>(mut list<T> xs, T v) → void {
    xs.append(v)
}

main {
    mut list<f32> xs ← []
    let f64 wide ← 16777217.0
    put(mut xs, wide)
}
",
        DiagnosticId::ExpressionTypeMismatch,
    );
    let _ = analyze_ok_en(
        "\
fn put<T>(mut list<T> xs, T v) → void {
    xs.append(v)
}

main {
    mut list<f32> xs ← []
    let f32 exact ← 1.0
    put(mut xs, exact)
    let f64 wide ← 2.5
    mut _ local ← exact
    local ← wide
}
",
    );
}

#[test]
fn bound_generic_admits_fitting_range_and_same_width_policy_twin() {
    // (a) Narrow-ranged wider carrier whose static range fits bound T = u8.
    let (stores, fixture) = implicit_stores_en(
        "\
fn put<T>(mut list<T> xs, T v) → void {
    xs.append(v)
}

main {
    mut list<u8> xs ← []
    let trapping<u16, 1 ‥ 10> narrow ← 5
    put(mut xs, narrow)
}
",
    );
    assert!(stores.iter().any(|(kind, target)| {
        *kind == HirStoreKind::Argument
            && matches!(
                fixture.types.get(*target),
                Type::SizedNumeric(Primitive::Int, NumericWidth::U8)
            )
    }));

    // (b) Same width/range with a different policy: plain u8 into bound T = saturating<u8>.
    let (stores, fixture) = implicit_stores_en(
        "\
fn put<T>(mut list<T> xs, T v) → void {
    xs.append(v)
}

main {
    mut list<saturating<u8>> xs ← []
    let u8 plain ← 200
    put(mut xs, plain)
}
",
    );
    assert!(stores.iter().any(|(kind, target)| {
        *kind == HirStoreKind::Argument
            && matches!(
                fixture.types.get(*target),
                Type::SaturatingWord(NumericWidth::U8)
            )
    }));
}

#[test]
fn unbound_generic_binds_full_policy_type() {
    // List invariance forces T = saturating<u8> (proving the unbound witness does NOT strip policy),
    // and the second argument `300` stores into that bound T = saturating<u8>.
    let (stores, fixture) = implicit_stores_en(
        "\
fn collect<T>(T a, T b) → list<T> {
    return [a, b]
}

main {
    let saturating<u8> s ← 200
    let list<saturating<u8>> xs ← collect(s, 300)
    print xs.length()
}
",
    );
    assert!(stores.iter().any(|(kind, target)| {
        *kind == HirStoreKind::Argument
            && matches!(
                fixture.types.get(*target),
                Type::SaturatingWord(NumericWidth::U8)
            )
    }));
}

#[test]
fn inferred_let_drops_policy_and_interns_plain_width() {
    // Note: `u8` is never written anywhere in this program — proves `plain_int_strip`
    // interns `SizedNumeric(Int, U8)` rather than falling back to the policy word.
    let fixture = analyze_ok_en(
        "\
fn id<T>(T x) → T {
    return x
}

main {
    let saturating<u8> s ← 250
    let _ bare ← s
    let _ sum ← s + 10
    let _ via_id ← id(s)
    mut _ mut_sum ← s + 10
    print bare, sum, via_id, mut_sum
}
",
    );
    let locals = entry_local_tys(&fixture);
    assert!(matches!(
        fixture.types.get(locals[0]),
        Type::SaturatingWord(NumericWidth::U8)
    ));
    assert!(matches!(
        fixture.types.get(locals[1]),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U8)
    ));
    assert!(matches!(
        fixture.types.get(locals[2]),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16)
    ));
    assert!(matches!(
        fixture.types.get(locals[3]),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U8)
    ));
    assert!(matches!(
        fixture.types.get(locals[4]),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16)
    ));
}

#[test]
fn inferred_mut_from_policy_value_is_refused() {
    for source in [
        "main {\n    let saturating<u8> s ← 200\n    mut _ x ← s\n}\n",
        "main {\n    let wrapping<u8> w ← 200\n    mut _ x ← w\n}\n",
        "main {\n    let saturating<u8, 0 ‥ 100> r ← 50\n    mut _ x ← r\n}\n",
        "fn id<T>(T x) → T {\n    return x\n}\nmain {\n    let saturating<u8> s ← 200\n    mut _ x ← id(s)\n}\n",
    ] {
        assert_rejects_en(source, DiagnosticId::InferredMutPolicyValue);
    }
}

#[test]
fn policy_and_range_only_unions_are_refused() {
    for source in [
        "main {\n    let u8 ∪ saturating<u8> x ← 1\n}\n",
        "main {\n    let u8 ∪ string ∪ saturating<u8> x ← 1\n}\n",
        "main {\n    let trapping<u8, 0 ‥ 10> ∪ u8 x ← 1\n}\n",
        "fn f<size N>(trapping<u8, 0 ‥ N> ∪ u8 x) → void {}\n",
        "type Bad = signed ∪ saturating<i64>\n",
        "main {\n    let saturating<u8> ∪ wrapping<u8> x ← 1\n}\n",
    ] {
        assert_rejects_en(source, DiagnosticId::UnionMembersDifferOnlyInPolicy);
    }

    // Latin surface (non-adjacent three-member union).
    test_support::assert_analysis_rejects_with_id_la(
        "incipit {\n    sit u8 ∪ textus ∪ saturatus<u8> x ← 1\n}\n",
        DiagnosticId::UnionMembersDifferOnlyInPolicy,
    );

    // Distinct widths and distinct numeric families remain valid.
    analyze_ok_en(
        "\
main {
    let u8 seed_u8 ← 1
    let i64 seed_i64 ← 1
    let u8 ∪ u16 a ← seed_u8
    let u8 ∪ i8 b ← seed_u8
    let d64 ∪ i64 c ← seed_i64
    let inf ∪ i64 d ← seed_i64
    print a, b, c, d
}
",
    );
}

#[test]
fn optional_int_policy_store_accepts_same_width_and_rejects_unsound() {
    // Accepts present value, null, collection read, argument, and return.
    analyze_ok_en(
        "\
fn accept(u8 ∪ none v) → u8 ∪ none {
    return v
}

fn forward(saturating<u8> ∪ none v) → u8 ∪ none {
    return v
}

main {
    let saturating<u8> ∪ none present ← 200
    let saturating<u8> ∪ none absent ← null
    let u8 ∪ none a ← present
    let u8 ∪ none b ← absent
    let list<saturating<u8>> xs ← [250]
    let u8 ∪ none c ← xs.first()
    let u8 ∪ none d ← accept(present)
    let u8 ∪ none e ← forward(absent)
    print a, b, c, d, e
}
",
    );

    // Rejects narrower static range destination.
    assert_rejects_en(
        "\
main {
    let saturating<u8> ∪ none src ← 200
    let trapping<u8, 0 ‥ 10> ∪ none dst ← src
}
",
        DiagnosticId::ExpressionTypeMismatch,
    );

    // Rejects witness-ranged destination (must not drop runtime witness check).
    assert_rejects_en(
        "\
fn bad<size N>(saturating<u8> ∪ none src) → void {
    let trapping<u8, 0 ‥ N> ∪ none dst ← src
}
",
        DiagnosticId::ExpressionTypeMismatch,
    );

    // Rejects wider carrier even when static range fits (u16 payload != u8 payload).
    assert_rejects_en(
        "\
main {
    let trapping<u16, 0 … 255> ∪ none src ← 100
    let u8 ∪ none dst ← src
}
",
        DiagnosticId::ExpressionTypeMismatch,
    );

    // Rejects non-option union carrying an extra non-none payload member.
    assert_rejects_en(
        "\
main {
    let u8 ∪ string src ← 5
    let u8 ∪ none dst ← src
}
",
        DiagnosticId::ExpressionTypeMismatch,
    );
}

#[test]
fn optional_policy_call_and_await_stores() {
    analyze_ok_en(
        "\
fn get_opt() → saturating<u8> ∪ none { return 200 }
fn id<T>(T x) → T { return x }
class Source {
    fn get() → saturating<u8> ∪ none { return 201 }
}
fn fetch() async → saturating<u8> ∪ none { return 202 }
fn fetch_none() async → saturating<u8> ∪ none { return null }
main async {
    let saturating<u8> ∪ none present ← 200
    let Source source ← Source {}
    let u8 ∪ none a ← get_opt()
    let u8 ∪ none b ← id(present)
    let u8 ∪ none c ← source.get()
    let u8 ∪ none d ↢ fetch()
    let u8 ∪ none e ↢ fetch_none()
    print a, b, c, d, e
}
",
    );
    for source in [
        "fn get() → saturating<u8> ∪ none { return 200 } main { let trapping<u8, 0 ‥ 10> ∪ none x ← get() }",
        "fn get() → trapping<u16, 0 … 255> ∪ none { return 100 } main { let u8 ∪ none x ← get() }",
        "fn get() → u8 ∪ string { return 5 } main { let u8 ∪ none x ← get() }",
        "fn get() → saturating<u8> ∪ none { return 200 } fn bad<size N>() → void { let trapping<u8, 0 ‥ N> ∪ none x ← get() }",
    ] {
        assert_rejects_en(source, DiagnosticId::ExpressionTypeMismatch);
    }
}
