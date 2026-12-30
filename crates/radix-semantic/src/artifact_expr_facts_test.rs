//! Companion tests for validated recovery and checking of `scaled_contractions`
//! and `tensor_permutations` from checked HIR.

use super::*;
use crate::test_support::{analyze_source_for_target_la, analyze_source_with_config};
use radix_target::Target;
use radix_types::scaled_contraction::GroupWidth;

fn analyze_la(source: &str) -> crate::test_support::AnalyzedFixture {
    let fixture = analyze_source_for_target_la(source, Target::HirFhir);
    assert!(
        fixture.success(),
        "semantic analysis failed: {:?}",
        fixture.diagnostics
    );
    fixture
}

fn analyze_en(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(Target::HirFhir);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("installed en pack should load"),
    );
    let fixture = analyze_source_with_config(source, config);
    assert!(
        fixture.success(),
        "semantic analysis failed: {:?}",
        fixture.diagnostics
    );
    fixture
}

fn assert_scaled_maps_eq(
    types: &TypeTable,
    actual: &FxHashMap<u32, Box<ScaledContraction>>,
    expected: &FxHashMap<u32, Box<ScaledContraction>>,
) {
    assert_eq!(actual.len(), expected.len());
    for (&id, want) in expected {
        let got = actual.get(&id).expect("missing scaled contraction id");
        assert!(
            scaled_contraction_eq(types, got, want),
            "scaled contraction mismatch for id {id}:\n  got={got:?}\n  want={want:?}"
        );
    }
}

fn assert_restores_exact_expr_facts(fixture: &crate::test_support::AnalyzedFixture) {
    let hir = fixture.hir.as_ref().expect("hir");
    let expected_scaled = fixture.types.scaled_contractions.clone();
    let expected_perms = fixture.types.tensor_permutations.clone();

    let mut restored_types = fixture.types.clone();
    restored_types.scaled_contractions.clear();
    restored_types.tensor_permutations.clear();

    restore_artifact_expr_facts(hir, &mut restored_types, &fixture.interner)
        .expect("restore_artifact_expr_facts should succeed");

    assert_scaled_maps_eq(
        &restored_types,
        &restored_types.scaled_contractions,
        &expected_scaled,
    );
    assert_eq!(restored_types.tensor_permutations, expected_perms);
    validate_artifact_expr_facts(
        hir,
        &fixture.types,
        &fixture.interner,
        &restored_types.scaled_contractions,
        &restored_types.tensor_permutations,
    )
    .expect("reconstructed maps must validate cleanly");
}

#[test]
fn literal_scaled_contraction_all_orientations_restore_exact_maps() {
    let cases = [
        "functio f(ti8[2, 4] w, tf32[2, 2] s, tf32[4] x) → tf32[2] { redde w.scaled(s) ⋅ x }",
        "functio f(ti8[2, 4] w, tf32[2, 2] s, tf32[2, 2] b, tf32[4] x) → tf32[2] { redde w.scaled(s, b) ⋅ x }",
        "functio f(ti8[2, 4] w, tf32[2, 2] s, tf32[2] x) → tf32[4] { redde w.scaled(s).transpose() ⋅ x }",
        "functio f(ti8[2, 4] w, tf32[2, 2] s, tf32[3, 4] x) → tf32[3, 2] { redde x ⋅ w.scaled(s).transpose() }",
        "functio f(ti8[2, 4] w, tf32[2, 2] s, tf32[3, 2] x) → tf32[3, 4] { redde x ⋅ w.scaled(s) }",
    ];
    for source in cases {
        let fixture = analyze_la(source);
        assert_eq!(fixture.types.scaled_contractions.len(), 1, "{source}");
        assert_restores_exact_expr_facts(&fixture);
    }
}

#[test]
fn symbolic_scaled_contraction_with_dominating_assert_restores_and_without_fails() {
    let source = r#"
functio f<magnitudo N, magnitudo K, magnitudo GW>(ti8[N, K] w, tf32[N, 2] s, tf32[K] x) → tf32[N] {
    adfirma K ≡ 2 * GW
    redde w.scaled(s) ⋅ x
}
"#;
    let fixture = analyze_la(source);
    assert_eq!(fixture.types.scaled_contractions.len(), 1);
    assert!(matches!(
        fixture
            .types
            .scaled_contractions
            .values()
            .next()
            .map(|c| &c.evidence.group_width),
        Some(GroupWidth::Quotient(_))
    ));
    assert_restores_exact_expr_facts(&fixture);

    // Removing only the dominating assertion must yield an explicit error rather than guessing.
    let mut hir = fixture.hir.clone().expect("hir");
    if let HirItemKind::Function(func) = &mut hir.items[0].kind
        && let Some(body) = &mut func.body
    {
        body.statements.remove(0);
    }
    let mut types = fixture.types.clone();
    types.scaled_contractions.clear();
    let err = restore_artifact_expr_facts(&hir, &mut types, &fixture.interner)
        .expect_err("missing dominating assert must fail closed");
    assert_eq!(err.issue, "invalid_scaled_contraction");
}

#[test]
fn symbolic_scaled_contraction_in_if_and_logical_guards_restores() {
    let source = r#"
functio f<magnitudo N, magnitudo K, magnitudo GW>(ti8[N, K] w, tf32[N, 2] s, tf32[K] x) → tf32[N] {
    si K ≡ 2 * GW et N ≻ 0 {
        redde w.scaled(s) ⋅ x
    } secus {
        si ¬(K ≢ 2 * GW) {
            redde w.scaled(s) ⋅ x
        }
    }
    redde vacua
}
"#;
    let fixture = analyze_la(source);
    assert_eq!(fixture.types.scaled_contractions.len(), 2);
    assert_restores_exact_expr_facts(&fixture);
}

#[test]
fn symbolic_scaled_contraction_in_struct_method_keeps_owner_size_params() {
    let source = r#"
genus Layer {
    functio run<magnitudo N, magnitudo K, magnitudo GW>(ti8[N, K] w, tf32[N, 2] s, tf32[K] x) → tf32[N] {
        adfirma K ≡ 2 * GW
        redde w.scaled(s) ⋅ x
    }
}
"#;
    let fixture = analyze_la(source);
    assert_eq!(fixture.types.scaled_contractions.len(), 1);
    assert_restores_exact_expr_facts(&fixture);
}

#[test]
fn static_and_generic_tensor_permutations_restore_exact_maps() {
    let la_source = r#"
functio permuta<magnitudo B, magnitudo T, magnitudo D>(tensor<f32, [B, T, D]> x) → tensor<f32, [B, D, T]> {
    redde x.permuta<tf32[B, D, T]>().materialize()
}
functio permuta_statica(tf32[2, 3, 4] x) → tf32[4, 2, 3] {
    redde x.permuta<tf32[4, 2, 3]>().materialize()
}
"#;
    let la_fixture = analyze_la(la_source);
    assert_eq!(la_fixture.types.tensor_permutations.len(), 2);
    assert_restores_exact_expr_facts(&la_fixture);

    let en_source = r#"
fn permute_view(tf32[2, 3] x) → tf32[3, 2] {
    return x.permute<tf32[3, 2]>().materialize()
}
"#;
    let en_fixture = analyze_en(en_source);
    assert_eq!(en_fixture.types.tensor_permutations.len(), 1);
    assert_restores_exact_expr_facts(&en_fixture);
}

#[test]
fn rejects_stale_missing_and_mismatched_expression_ids() {
    let source = r#"
functio f(ti8[2, 4] w, tf32[2, 2] s, tf32[4] x, tf32[2, 3, 4] t) → tf32[2] {
    sit tf32[4, 2, 3] p ← t.permuta<tf32[4, 2, 3]>()
    redde w.scaled(s) ⋅ x
}
"#;
    let fixture = analyze_la(source);
    let hir = fixture.hir.as_ref().expect("hir");
    let valid_scaled = fixture.types.scaled_contractions.clone();
    let valid_perms = fixture.types.tensor_permutations.clone();
    assert_eq!(valid_scaled.len(), 1);
    assert_eq!(valid_perms.len(), 1);

    let (&scaled_id, scaled_contract) = valid_scaled.iter().next().expect("scaled entry");
    let (&perm_id, perm_map) = valid_perms.iter().next().expect("perm entry");

    // Missing scaled ID.
    let err = validate_artifact_expr_facts(
        hir,
        &fixture.types,
        &fixture.interner,
        &FxHashMap::default(),
        &valid_perms,
    )
    .expect_err("missing scaled entry must fail");
    assert_eq!(err.issue, "missing_scaled_contraction");
    assert_eq!(err.anchor, scaled_id);

    // Stale (extra) scaled ID.
    let mut stale_scaled = valid_scaled.clone();
    stale_scaled.insert(scaled_id + 10_000, scaled_contract.clone());
    let err = validate_artifact_expr_facts(
        hir,
        &fixture.types,
        &fixture.interner,
        &stale_scaled,
        &valid_perms,
    )
    .expect_err("stale scaled entry must fail");
    assert_eq!(err.issue, "stale_scaled_contraction");
    assert_eq!(err.anchor, scaled_id + 10_000);

    // Mismatched scaled payload under valid ID.
    let mut mismatched_scaled = valid_scaled.clone();
    let mut bad_contract = scaled_contract.clone();
    bad_contract.orientation = ScaledOrientation::UntransposedRight;
    mismatched_scaled.insert(scaled_id, bad_contract);
    let err = validate_artifact_expr_facts(
        hir,
        &fixture.types,
        &fixture.interner,
        &mismatched_scaled,
        &valid_perms,
    )
    .expect_err("mismatched scaled entry must fail");
    assert_eq!(err.issue, "mismatched_scaled_contraction");
    assert_eq!(err.anchor, scaled_id);

    // Missing permutation ID.
    let err = validate_artifact_expr_facts(
        hir,
        &fixture.types,
        &fixture.interner,
        &valid_scaled,
        &FxHashMap::default(),
    )
    .expect_err("missing permutation entry must fail");
    assert_eq!(err.issue, "missing_tensor_permutation");
    assert_eq!(err.anchor, perm_id);

    // Stale (extra) permutation ID.
    let mut stale_perms = valid_perms.clone();
    stale_perms.insert(perm_id + 10_000, perm_map.clone());
    let err = validate_artifact_expr_facts(
        hir,
        &fixture.types,
        &fixture.interner,
        &valid_scaled,
        &stale_perms,
    )
    .expect_err("stale permutation entry must fail");
    assert_eq!(err.issue, "stale_tensor_permutation");
    assert_eq!(err.anchor, perm_id + 10_000);

    // Mismatched permutation map under valid ID.
    let mut mismatched_perms = valid_perms.clone();
    let mut bad_map = perm_map.clone();
    bad_map.swap(0, 1);
    mismatched_perms.insert(perm_id, bad_map);
    let err = validate_artifact_expr_facts(
        hir,
        &fixture.types,
        &fixture.interner,
        &valid_scaled,
        &mismatched_perms,
    )
    .expect_err("mismatched permutation entry must fail");
    assert_eq!(err.issue, "mismatched_tensor_permutation");
    assert_eq!(err.anchor, perm_id);
}

#[test]
fn rejects_missing_types_and_ambiguous_permutation_without_guessing() {
    // Missing operand type on a scaled contraction.
    let scaled_fixture = analyze_la(
        "functio f(ti8[2, 4] w, tf32[2, 2] s, tf32[4] x) → tf32[2] { redde w.scaled(s) ⋅ x }",
    );
    let mut bad_scaled_hir = scaled_fixture.hir.clone().expect("hir");
    if let HirItemKind::Function(func) = &mut bad_scaled_hir.items[0].kind
        && let Some(body) = &mut func.body
        && let Some(HirStatementKind::Return(Some(expr))) =
            body.statements.first_mut().map(|s| &mut s.kind)
        && let HirExpressionKind::Binary(HirBinOp::Dot, _, rhs) = &mut expr.kind
    {
        rhs.ty = None;
    }
    let mut types = scaled_fixture.types.clone();
    let err = restore_artifact_expr_facts(&bad_scaled_hir, &mut types, &scaled_fixture.interner)
        .expect_err("missing peer type must fail");
    assert_eq!(err.issue, "missing_scaled_operand_type");

    // Ambiguous permutation shape injected into HIR must fail closed instead of guessing identity.
    let perm_fixture = analyze_la(
        "functio f(tf32[2, 2, 3, 3] x) → tf32[2, 2, 3, 3] { redde x.permuta<tf32[2, 2, 3, 3]>().materialize() }",
    );
    let mut bad_perm_hir = perm_fixture.hir.clone().expect("hir");
    let mut bad_types = perm_fixture.types.clone();
    let f32_ty = bad_types.sized_numeric(
        radix_types::Primitive::Float,
        radix_types::NumericWidth::F32,
    );
    let d2 = bad_types.intern_index(IndexExpr::Literal(2));
    let d3 = bad_types.intern_index(IndexExpr::Literal(3));
    let target_shape = bad_types.intern_index(IndexExpr::Tuple(vec![d3, d3, d2, d2]));
    let ambiguous_target = bad_types.tensor_with_shape(f32_ty, target_shape);
    if let HirItemKind::Function(func) = &mut bad_perm_hir.items[0].kind
        && let Some(body) = &mut func.body
        && let Some(HirStatementKind::Return(Some(expr))) =
            body.statements.first_mut().map(|s| &mut s.kind)
        && let HirExpressionKind::MethodCall(permute_call, _, _, _, _) = &mut expr.kind
    {
        permute_call.ty = Some(ambiguous_target);
    }
    let err = restore_artifact_expr_facts(&bad_perm_hir, &mut bad_types, &perm_fixture.interner)
        .expect_err("ambiguous permutation must fail closed");
    assert_eq!(err.issue, "invalid_tensor_permutation");
}

#[test]
fn restore_clears_stale_entries_before_rebuilding() {
    let fixture = analyze_la(
        "functio f(ti8[2, 4] w, tf32[2, 2] s, tf32[4] x) → tf32[2] { redde w.scaled(s) ⋅ x }",
    );
    let hir = fixture.hir.as_ref().expect("hir");
    let mut types = fixture.types.clone();
    let stale_id = 999_999;
    let template = fixture
        .types
        .scaled_contractions
        .values()
        .next()
        .expect("contract")
        .clone();
    types.scaled_contractions.insert(stale_id, template);
    types.tensor_permutations.insert(stale_id, vec![1, 0]);

    restore_artifact_expr_facts(hir, &mut types, &fixture.interner).expect("restore");
    assert!(!types.scaled_contractions.contains_key(&stale_id));
    assert!(!types.tensor_permutations.contains_key(&stale_id));
    assert_scaled_maps_eq(
        &types,
        &types.scaled_contractions,
        &fixture.types.scaled_contractions,
    );
    assert!(types.tensor_permutations.is_empty());
}
