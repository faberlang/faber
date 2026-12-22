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
fn runtime_size_witness_ends_lower_to_a_witness_range() {
    let fixture = analyze_en(
        "main {\n    let signed n ← 8\n    let size N ← n\n    let trapping<i32, 0 ‥ N> x ← 1\n    print x\n}\n",
    );
    assert!(
        fixture.is_ok(),
        "a run-time size witness may end a range: {:?}",
        fixture.diagnostics
    );
    let witness = entry_local_tys(&fixture)
        .into_iter()
        .find_map(|ty| fixture.result.types.witness_ranged_parts(ty))
        .expect("a witness-ended ranged cell");
    assert_eq!(witness.0, IntPolicy::Trapping);
    assert_eq!(witness.1, NumericWidth::I32);
}

#[test]
fn value_name_end_is_refused_by_name_with_the_size_witness_fix() {
    for source in [
        "fn bound(signed n) → void {\n    let saturating<u32, 0 ‥ n> x ← 1\n    print x\n}\n\nmain {\n    bound(8)\n}\n",
        "fn bound(signed n) → void {\n    let trapping<i32, 0 ‥ n - 1> x ← 1\n    print x\n}\n\nmain {\n    bound(8)\n}\n",
    ] {
        let fixture = analyze_en(source);
        assert!(
            fixture.diagnostics.iter().any(|diag| diag.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::RangedPolicyBoundValueName)),
            "an ordinary value end has its own issue: {:?}",
            fixture.diagnostics
        );
    }
    let diagnostic = radix_diagnostics::Diagnostic::from_id_bridged(
        radix_diagnostics::DiagnosticId::RangedPolicyBoundValueName,
    );
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
            .expect("installed locale pack");
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .expect("diagnostic template")
            .expect("SEM008 row");
        let help = rendered.help.expect("help text");
        assert!(
            help.contains("let size N ← n"),
            "locale {locale} should name the size witness form: {help}"
        );
    }
}

#[test]
fn other_nonconstant_ends_keep_the_not_constant_issue() {
    // A call expression is not a value-name end, and stays refused. The range
    // grammar does not admit a call here, so the refusal is a parse/lowering
    // issue rather than the new did-you-mean.
    let call = analyze_en(
        "fn bound(list<signed> xs) → void {\n    let trapping<i32, 0 ‥ xs.len()> x ← 1\n    print x\n}\n\nmain {\n    bound([1])\n}\n",
    );
    assert!(
        call.is_err(),
        "a call is not a range end: {:?}",
        call.diagnostics
    );
    assert!(
        !call.diagnostics.iter().any(|diag| diag.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::RangedPolicyBoundValueName)),
        "a call is not an ordinary value name: {:?}",
        call.diagnostics
    );

    // A size name that is out of scope is not a declared witness here.
    let out_of_scope = analyze_en(
        "fn pick<size A>() → trapping<i32, 0 ‥ B> {\n    let trapping<i32, 0 ‥ A> x ← 1\n    print x\n    return 0\n}\n\nmain {\n    print 0\n}\n",
    );
    assert!(
        out_of_scope
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::RangedPolicyBoundNotConstant)),
        "an out-of-scope size keeps the not-constant issue: {:?}",
        out_of_scope.diagnostics
    );
    assert!(
        !out_of_scope
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::RangedPolicyBoundValueName)),
        "an out-of-scope size is not an ordinary value name: {:?}",
        out_of_scope.diagnostics
    );
}

#[test]
fn size_parameter_ends_check_in_every_policy() {
    let fixture = analyze_en(
        "fn keep_trapping<size A>(trapping<i32, 0 ‥ A> row, tensor<f32, [A, 16]> table) → f32 {\n    return table[[row, 1]]\n}\n\nfn keep_wrapping<size B>(wrapping<u32, 0 ‥ B> row, tensor<f32, [B, 16]> table) → f32 {\n    return 0.0\n}\n\nfn keep_saturating<size C>(saturating<u32, 1 … C - 1> row, tensor<f32, [C, 16]> table) → f32 {\n    return 0.0\n}\n\nmain {\n    print 0\n}\n",
    );
    assert!(
        fixture.is_ok(),
        "size parameters may end a range in every policy: {:?}",
        fixture.diagnostics
    );
    let hir = fixture.result.hir.as_ref().expect("hir");
    let mut found = Vec::new();
    for item in &hir.items {
        if let radix_hir::HirItemKind::Function(function) = &item.kind {
            if let Some((policy, width, _, _)) = function
                .params
                .first()
                .and_then(|param| fixture.result.types.witness_ranged_parts(param.ty))
            {
                found.push((function.name, policy, width));
            }
        }
    }
    assert_eq!(found.len(), 3, "three witness-ended fetch signatures");
    let policies: Vec<_> = found
        .iter()
        .map(|(_, policy, width)| (*policy, *width))
        .collect();
    assert!(policies.contains(&(IntPolicy::Trapping, NumericWidth::I32)));
    assert!(policies.contains(&(IntPolicy::Wrapping, NumericWidth::U32)));
    assert!(policies.contains(&(IntPolicy::Saturating, NumericWidth::U32)));
}

#[test]
fn module_static_size_shadowed_by_a_value_or_a_witness() {
    // An ordinary parameter shadows the module static and is a value name.
    let value = analyze_en(
        "const size ROWS = 8\n\nfn bound(signed ROWS) → void {\n    let trapping<i32, 0 ‥ ROWS> x ← 1\n    print x\n}\n\nmain {\n    bound(3)\n}\n",
    );
    assert!(
        value.diagnostics.iter().any(|diag| diag.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::RangedPolicyBoundValueName)),
        "an ordinary parameter is a value name, not the module static: {:?}",
        value.diagnostics
    );
    // A run-time size witness shadows it as a witness.
    let witness = analyze_en(
        "const size ROWS = 8\n\nmain {\n    let signed n ← 3\n    let size ROWS ← n\n    let trapping<i32, 0 ‥ ROWS> x ← 1\n    print x\n}\n",
    );
    assert!(
        witness.is_ok(),
        "a run-time witness shadows the module static: {:?}",
        witness.diagnostics
    );
}

#[test]
fn bound_not_constant_help_names_the_static_size_form_in_every_pack() {
    let diagnostic = radix_diagnostics::Diagnostic::from_id_bridged(
        radix_diagnostics::DiagnosticId::RangedPolicyBoundNotConstant,
    );
    for locale in crate::locale::installed_locale_registry().all_ids() {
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
fn alias_size_parameter_resolves_to_its_witness() {
    let fixture = analyze_en(
        "const size ROWS = 8\n\ntype Row<size N> = trapping<i32, 0 ‥ N>\n\nfn keep<size A>(Row<A> row) → Row<A> {\n    return row\n}\n\nmain {\n    print 0\n}\n",
    );
    assert!(
        !fixture.diagnostics.iter().any(|diag| diag.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::RangedPolicyBoundNotConstant)),
        "a generic size parameter is a witness, not the module static: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn alias_body_value_name_end_stays_refused() {
    let fixture = analyze_en(
        "fn bound(signed n) → void {\n    let Row x ← 3\n    print x\n}\n\ntype Row = trapping<i32, 0 ‥ n>\n\nmain {\n    bound(8)\n}\n",
    );
    assert!(
        fixture.diagnostics.iter().any(|diag| diag.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::RangedPolicyBoundNotConstant)),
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
        fixture.diagnostics.iter().any(|diag| diag.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::TensorBracketSlotIntegerOrRange)),
        "a non-integer coordinate must stay refused: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn computed_loop_coordinate_slots_are_integers() {
    let fixture = analyze_en(
        "main {\n    let signed rows ← 3\n    mut tensor<i32, [3, 3]> source ← ti32[3, 3] {}\n    for range 1 ‥ rows - 1 let r {\n        for range 1 ‥ rows - 1 let c {\n            print source[[r - 1, c]]\n        }\n    }\n}\n",
    );
    assert!(
        fixture.is_ok(),
        "computed coordinate: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn explicit_wide_coordinate_is_not_a_computed_range_binder() {
    let fixture = analyze_en(
        "fn fetch(signed[128] row, tensor<i32, [4, 4]> grid) → i32 {\n    return grid[[row, 0]]\n}\n\nmain {\n    print 0\n}\n",
    );
    assert!(
        fixture.diagnostics.iter().any(|diag| diag.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::TensorBracketSlotIntegerOrRange)),
        "wide explicit coordinates stay refused: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn computed_range_product_coordinates_are_integers() {
    let fixture = analyze_en(
        "main {\n    let signed end ← 4\n    mut tensor<i32, [4, 4]> grid ← ti32[4, 4] {}\n    for range 1 ‥ end - 1, range 1 ‥ end - 1 let r, c {\n        grid[[r, c]] ← 1\n    }\n}\n",
    );
    assert!(
        fixture.is_ok(),
        "computed product coordinates: {:?}",
        fixture.diagnostics
    );
}
