//! A size declaration with a literal value may end a ranged-policy range.
//!
//! `const size N = 8` is pre-scanned to a natural literal before signatures and
//! bodies lower, and a write-once `let size N ← 8` fixes the same snapshot,
//! so an end naming either resolves to that value and enters the ordinary
//! concrete ranged path. Module statics are also snapshotted for the resolve
//! pass, so an alias body may name one even though it lowers before HIR. A
//! witness initialized from a non-literal and every other value name have no
//! compile-time value there and stay refused as non-constant.

use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config, entry_local_tys};
use radix_target::Target;
use radix_types::{IntPolicy, NumericWidth, Type};

fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("installed English locale pack"),
    );
    analyze_source_with_config(source, config)
}

#[test]
fn static_size_ends_lower_to_their_snapshot_for_every_policy() {
    let fixture = analyze_en(
        "const size ROWS = 8\n\nmain {\n    let trapping<i32, 0 ‥ ROWS> row ← 3\n    let wrapping<u32, 0 ‥ ROWS> step ← 2\n    let saturating<u32, 1 … ROWS> band ← 4\n    let saturating<u32, 1 … ROWS - 1> interior ← 5\n    print row\n    print step\n    print band\n    print interior\n}\n",
    );
    assert!(
        fixture.is_ok(),
        "a static size end must check: {:?}",
        fixture.diagnostics
    );
    let parts: Vec<_> = entry_local_tys(&fixture)
        .into_iter()
        .map(|ty| match fixture.result.types.get(ty) {
            Type::RangedInt {
                policy,
                width,
                lo,
                hi,
                ..
            } => (*policy, *width, *lo, *hi),
            other => panic!("expected a ranged integer, got {other:?}"),
        })
        .collect();
    assert_eq!(
        parts,
        [
            (IntPolicy::Trapping, NumericWidth::I32, 0, 7),
            (IntPolicy::Wrapping, NumericWidth::U32, 0, 7),
            (IntPolicy::Saturating, NumericWidth::U32, 1, 8),
            (IntPolicy::Saturating, NumericWidth::U32, 1, 7),
        ]
    );
}

#[test]
fn block_local_static_size_ends_lower_to_their_snapshot() {
    let fixture = analyze_en(
        "main {\n    const size ROWS = 8\n    let trapping<i32, 0 ‥ ROWS> row ← 3\n    let wrapping<u32, 1 ‥ ROWS - 1> band ← 4\n    print row\n    print band\n}\n",
    );
    assert!(
        fixture.is_ok(),
        "a block-local static size end must check: {:?}",
        fixture.diagnostics
    );
    let parts: Vec<_> = entry_local_tys(&fixture)
        .into_iter()
        .filter_map(|ty| fixture.result.types.ranged_int_parts(ty))
        .collect();
    assert_eq!(
        parts,
        [
            (IntPolicy::Trapping, NumericWidth::I32, 0, 7),
            (IntPolicy::Wrapping, NumericWidth::U32, 1, 6),
        ]
    );
}

#[test]
fn literal_let_size_witness_ends_lower_to_their_snapshot() {
    let fixture = analyze_en(
        "main {\n    let size ROWS ← 8\n    let trapping<i32, 0 ‥ ROWS> row ← 3\n    let wrapping<u32, 0 ‥ ROWS> ring ← 11\n    let saturating<u32, 1 … ROWS - 1> interior ← 20\n    print row\n    print ring\n    print interior\n}\n",
    );
    assert!(
        fixture.is_ok(),
        "a write-once witness with a literal value must check: {:?}",
        fixture.diagnostics
    );
    let parts: Vec<_> = entry_local_tys(&fixture)
        .into_iter()
        .filter_map(|ty| match fixture.result.types.get(ty) {
            Type::RangedInt {
                policy,
                width,
                lo,
                hi,
                ..
            } => Some((*policy, *width, *lo, *hi)),
            _ => None,
        })
        .collect();
    assert_eq!(
        parts,
        [
            (IntPolicy::Trapping, NumericWidth::I32, 0, 7),
            (IntPolicy::Wrapping, NumericWidth::U32, 0, 7),
            (IntPolicy::Saturating, NumericWidth::U32, 1, 7),
        ]
    );
}

#[test]
fn value_name_and_runtime_witness_ends_stay_refused() {
    for source in [
        "fn bound(int n) → void {\n    let saturating<u32, 0 ‥ n> x ← 1\n    print x\n}\n\nmain {\n    bound(8)\n}\n",
        "main {\n    let int n ← 8\n    let size N ← n\n    let trapping<i32, 0 ‥ N> x ← 1\n    print x\n}\n",
    ] {
        let fixture = analyze_en(source);
        assert!(
            fixture
                .diagnostics
                .iter()
                .any(|diag| diag.issue() == Some("ranged_policy_bound_not_constant")),
            "a non-literal end must stay refused: {:?}",
            fixture.diagnostics
        );
    }
}

#[test]
fn module_static_size_shadowed_by_a_local_or_generic_stays_refused() {
    for source in [
        // An ordinary parameter shadows the module static.
        "const size ROWS = 8\n\nfn bound(int ROWS) → void {\n    let trapping<i32, 0 ‥ ROWS> x ← 1\n    print x\n}\n\nmain {\n    bound(3)\n}\n",
        // A run-time size witness shadows it.
        "const size ROWS = 8\n\nmain {\n    let int n ← 3\n    let size ROWS ← n\n    let trapping<i32, 0 ‥ ROWS> x ← 1\n    print x\n}\n",
        // A generic size parameter shadows it.
        "const size ROWS = 8\n\nfn bound<size ROWS>(trapping<i32, 0 ‥ ROWS> row) → void {\n    print row\n}\n\nmain {\n    bound(3)\n}\n",
    ] {
        let fixture = analyze_en(source);
        assert!(
            fixture
                .diagnostics
                .iter()
                .any(|diag| diag.issue() == Some("ranged_policy_bound_not_constant")),
            "a shadowing binding must not resolve to the module static: {:?}",
            fixture.diagnostics
        );
    }
}

#[test]
fn bound_not_constant_help_names_the_static_size_form_in_every_pack() {
    let diagnostic = radix_diagnostics::Diagnostic::error("SEM008")
        .with_code("SEM008")
        .with_arg("issue", "ranged_policy_bound_not_constant");
    for locale in ["en", "la", "th-TH", "hi", "vi", "ar", "zh-Hant", "zh-Hans"] {
        let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
            .expect("installed locale pack");
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .expect("diagnostic template")
            .expect("SEM008 row");
        let help = rendered.help.expect("help text");
        assert!(
            help.contains("const size N = 8"),
            "locale {locale} should name the static size form: {help}"
        );
    }
}

#[test]
fn alias_body_size_ends_resolve_against_module_static_sizes() {
    let fixture = analyze_en(
        "const size ROWS = 8\n\ntype Row = trapping<i32, 0 ‥ ROWS>\ntype Ring = wrapping<u32, 0 ‥ ROWS>\ntype Band = saturating<u32, 1 ‥ ROWS - 1>\n\nmain {\n    let Row row ← 3\n    let Ring ring ← 11\n    let Band band ← 20\n    print row\n    print ring\n    print band\n}\n",
    );
    assert!(
        fixture.is_ok(),
        "an alias body may name a module static size: {:?}",
        fixture.diagnostics
    );
    let parts: Vec<_> = entry_local_tys(&fixture)
        .into_iter()
        .filter_map(|ty| match fixture.result.types.get(ty) {
            Type::RangedInt {
                policy,
                width,
                lo,
                hi,
                ..
            } => Some((*policy, *width, *lo, *hi)),
            _ => None,
        })
        .collect();
    assert_eq!(
        parts,
        [
            (IntPolicy::Trapping, NumericWidth::I32, 0, 7),
            (IntPolicy::Wrapping, NumericWidth::U32, 0, 7),
            (IntPolicy::Saturating, NumericWidth::U32, 1, 6),
        ]
    );
}

#[test]
fn alias_size_parameter_shadowing_a_module_static_stays_refused() {
    let fixture = analyze_en(
        "const size ROWS = 8\n\ntype Row<size ROWS> = trapping<i32, 0 ‥ ROWS>\n\nmain {\n    let Row<4> x ← 3\n    print x\n}\n",
    );
    assert!(
        fixture
            .diagnostics
            .iter()
            .any(|diag| diag.issue() == Some("ranged_policy_bound_not_constant")),
        "a generic size parameter must not resolve to the module static: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn alias_body_value_name_end_stays_refused() {
    let fixture = analyze_en(
        "fn bound(int n) → void {\n    let Row x ← 3\n    print x\n}\n\ntype Row = trapping<i32, 0 ‥ n>\n\nmain {\n    bound(8)\n}\n",
    );
    assert!(
        fixture
            .diagnostics
            .iter()
            .any(|diag| diag.issue() == Some("ranged_policy_bound_not_constant")),
        "a value name in an alias body stays refused: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn a_ranged_cell_indexes_a_tensor_coordinate_slot() {
    let fixture = analyze_en(
        "fn fetch(trapping<i32, 0 ‥ 4> row, tensor<f32, [4, 16]> table) → f32 {\n    return table[[row, 1]]\n}\n\nmain {\n    print 0\n}\n",
    );
    assert!(
        fixture.is_ok(),
        "a ranged cell is an integer coordinate slot: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn a_non_integer_coordinate_slot_stays_refused() {
    let fixture = analyze_en(
        "fn fetch(string row, tensor<f32, [4, 16]> table) → f32 {\n    return table[[row, 1]]\n}\n\nmain {\n    print 0\n}\n",
    );
    assert!(
        fixture
            .diagnostics
            .iter()
            .any(|diag| diag.issue() == Some("tensor_bracket_slot_integer_or_range")),
        "a non-integer coordinate must stay refused: {:?}",
        fixture.diagnostics
    );
}
