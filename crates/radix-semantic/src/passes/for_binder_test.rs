// Loop-pattern binders reuse binding-position HIR expansion.
// Comma-separated heads lower as nested HIR loops.

use crate::test_support::{self, AnalyzedFixture};
use radix_diagnostics::DiagnosticId;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirForMode, HirItemKind, HirStatementKind,
};

#[test]
fn rejects_de_var_reproduction_at_binding_site() {
    test_support::assert_rejects_with_id_la(
        r"
functio bad(lista<signatus> ys) → vacuum {
    itera de ys varia y {
        y ← y + 5
    }
}
",
        radix_diagnostics::DiagnosticId::ForLoopFromRequiresConst,
    );
}

#[test]
fn accepts_reference_const_bindings_for_array_index_and_map_key() {
    let _ = test_support::analyze_ok_la(
        r"
functio arrays(lista<signatus> ys) → vacuum {
    itera de ys sit index {
        nota index
    }
}

functio maps(tabula<textus, signatus> values) → vacuum {
    itera de values sit key {
        nota key
    }
}
",
    );
}

#[test]
fn accepts_from_var_element_binding() {
    let _ = test_support::analyze_ok_la(
        r"
functio values(lista<signatus> ys) → vacuum {
    itera ex ys varia value {
        value ← value + 5
    }
}
",
    );
}

fn assert_diagnostic_kind(source: &str, kind: crate::SemanticErrorKind, expected: DiagnosticId) {
    let diagnostics = test_support::analyze_and_get_diagnostics_la(source);
    assert!(
        diagnostics
            .iter()
            .any(|diagnostic| diagnostic.kind == kind && diagnostic.diagnostic_id == Some(expected)),
        "expected {kind:?} / {expected:?}, got: {diagnostics:?}"
    );
}

#[test]
fn lockstep_reuses_dominating_length_guards_on_immutable_bindings() {
    let _ = test_support::analyze_ok_la(
        r#"
functio require_guard(lista<signatus> xs, lista<bivalens> keep) → signatus ⇥ textus {
    requirit xs.longitudo() ≡ keep.longitudo() iace "lengths differ"
    varia signatus n ← 0
    itera ex xs cum keep sit x cum k {
        si k { n ← n + 1 }
    }
    redde n
}
functio reject_guard(lista<signatus> xs, lista<signatus> ys) → vacuum ⇥ textus {
    reice xs.longitudo() ≢ ys.longitudo() iace "lengths differ"
    itera ex xs cum ys sit x cum y { nota x, y }
}
"#,
    );
}

#[test]
fn lockstep_guarded_equalities_do_not_survive_list_mutation() {
    assert_diagnostic_kind(
        r#"
functio changed(in lista<signatus> xs, lista<signatus> ys) → vacuum ⇥ textus {
    sit lista<signatus> stable ← xs
    requirit stable.longitudo() ≡ ys.longitudo() iace "lengths differ"
    xs.appende(0)
    itera ex stable cum ys sit x cum y { nota x, y }
}
"#,
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::ForLoopLockstepLengthUnproven,
    );
}

#[test]
fn lockstep_length_guards_must_dominate_the_walk_over_immutable_bindings() {
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r#"
functio mutable_bindings(in lista<signatus> a, in lista<signatus> b) → vacuum ⇥ textus {
    requirit a.longitudo() ≡ b.longitudo() iace "lengths differ"
    itera ex a cum b sit x cum y { nota x, y }
}
functio guarded_branch(lista<signatus> xs, lista<signatus> ys, bivalens gate) → vacuum ⇥ textus {
    si gate {
        requirit xs.longitudo() ≡ ys.longitudo() iace "lengths differ"
    }
    itera ex xs cum ys sit x cum y { nota x, y }
}
"#,
    );
    let unproven = diagnostics
        .iter()
        .filter(|diagnostic| {
            diagnostic.kind == crate::SemanticErrorKind::TypeMismatch
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthUnproven)
        })
        .count();
    assert_eq!(
        unproven, 2,
        "a guard over mutable names and a guard confined to one branch prove nothing: {diagnostics:?}"
    );
}

#[test]
fn lockstep_admits_adjacent_pair_windows_of_one_immutable_list() {
    let _ = test_support::analyze_ok_la(
        r"
functio adjacent(lista<signatus> xs) → vacuum {
    sit signatus n ← xs.longitudo()
    itera ex xs[0 ‥ n - 1] cum xs[1 ‥ n] sit left cum right {
        nota left, right
    }
}
",
    );
}

#[test]
fn lockstep_adjacent_windows_keep_length_refusals() {
    assert_diagnostic_kind(
        r"
functio other_binding(lista<signatus> xs, lista<signatus> ys) → vacuum {
    sit signatus n ← xs.longitudo()
    itera ex xs[0 ‥ n - 1] cum ys[1 ‥ n] sit left cum right {
        nota left, right
    }
}
",
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::ForLoopLockstepLengthUnproven,
    );
    assert_diagnostic_kind(
        r"
functio mutable_binding() → vacuum {
    varia lista<signatus> xs ← [1, 2, 3]
    sit signatus n ← xs.longitudo()
    itera ex xs[0 ‥ n - 1] cum xs[1 ‥ n] sit left cum right {
        nota left, right
    }
}
",
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::ForLoopLockstepLengthUnproven,
    );
    assert_diagnostic_kind(
        r"
functio unequal_ranges(lista<signatus> xs) → vacuum {
    sit signatus n ← xs.longitudo()
    itera ex xs[0 ‥ n - 1] cum xs[2 ‥ n] sit left cum right {
        nota left, right
    }
}
",
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::ForLoopLockstepLengthUnproven,
    );
}

#[test]
fn lockstep_literals_must_have_equal_static_lengths() {
    assert_diagnostic_kind(
        r#"
functio unequal() → vacuum {
    itera ex [1, 2] cum [3] sit x cum y { nota x, y }
}
"#,
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::ForLoopLockstepLengthMismatch,
    );
    let _ = test_support::analyze_ok_la(
        r#"
functio equal() → vacuum {
    itera ex [1, 2] cum [3, 4] sit x cum y { nota x, y }
}
"#,
    );
}

#[test]
fn lockstep_sources_accept_two_and_three_provably_equal_lists() {
    let _ = test_support::analyze_ok_la(
        r#"
functio two() → vacuum {
    sit lista<signatus> xs ← [1, 2]
    sit lista<signatus> ys ← [3, 4]
    itera ex xs cum ys sit x cum y { nota x, y }
}
functio three() → vacuum {
    itera ex [1, 2] cum [3, 4] cum [5, 6] sit x cum y cum z { nota x, y, z }
}
"#,
    );
}

#[test]
fn lockstep_at_names_one_shared_coordinate() {
    let _ = test_support::analyze_ok_la(
        r#"
functio coordinated() → vacuum {
    itera ex [1, 2] cum [3, 4] apud [i] sit x cum y {
        nota i, x, y
    }
}
"#,
    );
}

#[test]
fn lockstep_tensors_keep_the_carrier_refusal_and_named_shape_check() {
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r#"
functio tensors(tensor<signatus, [2]> xs, tensor<signatus, [3]> ys) → vacuum {
    itera ex xs cum ys sit x cum y { nota x, y }
}
"#,
    );
    for expected in [
        DiagnosticId::ForLoopLockstepSourceRequiresList,
        DiagnosticId::ForLoopLockstepLengthMismatch,
        DiagnosticId::ForLoopLockstepTensorShapeUnproven,
    ] {
        assert!(
            diagnostics.iter().any(|diagnostic| {
                diagnostic.kind == crate::SemanticErrorKind::TypeMismatch
                    && diagnostic.diagnostic_id == Some(expected)
            }),
            "expected TypeMismatch / {expected:?}, got: {diagnostics:?}"
        );
    }
}

#[test]
fn lockstep_equal_shape_independent_tensors_are_admitted() {
    for source in [
        r#"
functio tensors(tensor<signatus, [2]> xs, tensor<signatus, [2]> ys) → vacuum {
    itera ex xs cum ys sit x cum y { nota x, y }
}
"#,
        r#"
functio coordinated(tensor<signatus, [2]> xs, tensor<signatus, [2]> ys) → vacuum {
    itera ex xs cum ys apud [i] sit x cum y { nota i, x, y }
}
"#,
        r#"
functio generic<magnitudo N>(tensor<signatus, [N]> xs, tensor<signatus, [N]> ys) → vacuum {
    itera ex xs cum ys sit x cum y { nota x, y }
}
"#,
    ] {
        let _ = test_support::analyze_ok_la(source);
    }
}

#[test]
fn lockstep_mixing_a_tensor_with_a_list_keeps_the_carrier_refusal() {
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r#"
functio mixed(tensor<signatus, [2]> xs, lista<signatus> ys) → vacuum {
    itera ex xs cum ys sit x cum y { nota x, y }
}
"#,
    );
    assert!(
        diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == crate::SemanticErrorKind::TypeMismatch
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepSourceRequiresList)
        }),
        "a head must not mix tensor and list carriers: {diagnostics:?}"
    );
}

#[test]
fn lockstep_admitted_tensor_binders_keep_their_element_type() {
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r#"
functio typed(tensor<signatus, [2]> xs, tensor<signatus, [2]> ys) → vacuum {
    itera ex xs cum ys apud [i] sit x cum y {
        sit textus s ← x
        nota s
    }
}
"#,
    );
    assert!(
        diagnostics
            .iter()
            .any(|diagnostic| diagnostic.kind == crate::SemanticErrorKind::TypeMismatch),
        "expected a type mismatch assigning a signatus tensor binder to textus: {diagnostics:?}"
    );
    assert!(
        !diagnostics.iter().any(|diagnostic| diagnostic.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepSourceRequiresList)),
        "admitted tensor walk must not emit the list-carrier refusal: {diagnostics:?}"
    );
}

#[test]
fn lockstep_tensor_sources_need_independent_storage_not_equal_shape() {
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r#"
functio same_binding(tensor<signatus, [2]> xs) → vacuum {
    itera ex xs cum xs sit x cum y { nota x, y }
}
"#,
    );
    assert!(
        diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == crate::SemanticErrorKind::TypeMismatch
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "reason" && arg.value == "source_alias")
        }),
        "equal shape on one binding is not independence: {diagnostics:?}"
    );
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r#"
functio local_alias(tensor<signatus, [2]> xs) → vacuum {
    sit tensor<signatus, [2]> ys ← xs
    itera ex xs cum ys sit x cum y { nota x, y }
}
"#,
    );
    assert!(
        diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == crate::SemanticErrorKind::TypeMismatch
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "reason" && arg.value == "source_alias")
        }),
        "a local alias shares the source storage: {diagnostics:?}"
    );
}

#[test]
fn lockstep_tensor_body_keeps_neighbour_reads_refused() {
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r#"
functio neighbour(in tensor<signatus, [4]> xs, tensor<signatus, [4]> ys) → vacuum {
    itera ex xs cum ys apud [i] sit x cum y {
        xs[i] ← x
        sit signatus n ← xs[i - 1] + y
        nota n
    }
}
"#,
    );
    assert!(
        diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == crate::SemanticErrorKind::TypeMismatch
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "reason" && arg.value == "written_storage_neighbor_read")
        }),
        "a neighbour read of written source storage is refused: {diagnostics:?}"
    );
}

#[test]
fn lockstep_unknown_lengths_need_proof_and_immutable_identity_is_proof() {
    assert_diagnostic_kind(
        r#"
functio unknown(lista<signatus> xs, lista<signatus> ys) → vacuum {
    itera ex xs cum ys sit x cum y { nota x, y }
}
"#,
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::ForLoopLockstepLengthUnproven,
    );
    let _ = test_support::analyze_ok_la(
        r#"
functio same(lista<signatus> xs) → vacuum {
    itera ex xs cum xs sit x cum y { nota x, y }
}
"#,
    );
    assert_diagnostic_kind(
        r#"
functio mutable_source() → vacuum {
    varia lista<signatus> xs ← [1, 2]
    itera ex xs cum xs sit x cum y { nota x, y }
}
"#,
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::ForLoopLockstepLengthUnproven,
    );
}

#[test]
fn lockstep_dynamic_implied_ranges_admit_mixed_direct_ranges() {
    let _ = test_support::analyze_ok_la(
        r#"
functio implied(signatus n, signatus m) → vacuum {
    itera ante n per 2 cum usque m per 3 sit x cum y { nota x, y }
}
"#,
    );
    let _ = test_support::analyze_ok_la(
        r#"functio explicit(signatus n, signatus m) → vacuum {
    itera ab 0 ‥ n cum 0 ‥ m sit x cum y { nota x, y }
}"#,
    );
    let _ = test_support::analyze_ok_la(
        r#"functio mixed(signatus n, signatus m) → vacuum {
    itera ante n cum 0 ‥ m sit x cum y { nota x, y }
}"#,
    );
    assert_diagnostic_kind(
        r#"functio unequal() → vacuum {
    itera ante 2 cum usque 2 sit x cum y { nota x, y }
}"#,
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::ForLoopLockstepLengthMismatch,
    );
}

#[test]
fn swift_lockstep_admits_dynamic_mixed_sources_in_either_order() {
    for head in ["ex xs cum ante n cum 0 ‥ n", "ante n cum xs cum 0 ‥ n"] {
        let source = format!(
            "functio walk(lista<signatus> xs, signatus n) → vacuum {{ itera {head} sit a cum b cum c {{ nota a, b, c }} }}"
        );
        let result = test_support::analyze_source_with_config_la(
            &source,
            crate::PassConfig::for_target(radix_target::Target::HirSwift),
        );
        assert!(result.success(), "{head}: {:?}", result.diagnostics);
    }
}

#[test]
fn explicit_dynamic_range_admission_preserves_unguarded_target_refusal() {
    let source = r#"functio walk(signatus n, signatus m) → vacuum {
    itera ab 0 ‥ n cum 0 ‥ m sit x cum y { nota x, y }
}"#;
    for target in [
        radix_target::Target::MirClif,
        radix_target::Target::HirRust,
        radix_target::Target::HirSwift,
        radix_target::Target::HirPython,
        radix_target::Target::HirTypeScript,
    ] {
        let result = test_support::analyze_source_with_config_la(
            source,
            crate::PassConfig::for_target(target),
        );
        assert!(result.success(), "{target:?}: {:?}", result.diagnostics);
    }
    let result = test_support::analyze_source_with_config_la(
        source,
        crate::PassConfig::for_target(radix_target::Target::HirGo),
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthUnproven)),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn clif_range_with_scalar_companion_rejects_non_iterable_source() {
    let fixture = include_str!(
        "../../../../corpus/behavior/itera-binder/range-clause-refuses-sources-joined-with-et/main.fab"
    );
    let source = fixture.split_once("+++ faber\n").expect("faber section").1;
    let result = test_support::analyze_source_with_config_la(
        source,
        crate::PassConfig::for_target(radix_target::Target::MirClif),
    );
    assert!(!result.success(), "scalar companion must be rejected");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ForLoopSourceNotIterable)),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn mixed_collection_range_lockstep_keeps_its_named_refusal_on_unguarded_targets() {
    let source = "functio bad(lista<signatus> xs, signatus n) → vacuum { itera ex xs cum 0‥n sit x cum i { } }";
    for target in [radix_target::Target::MirAmd, radix_target::Target::MirMetal] {
        let result = test_support::analyze_source_with_config_la(
            source,
            crate::PassConfig::for_target(target),
        );
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::ForLoopLockstepMixedSourceModes)),
            "{target:?}: {:?}",
            result.diagnostics
        );
        assert!(
            !result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthUnproven)),
            "{target:?}: the named refusal replaces the generic unproven length: {:?}",
            result.diagnostics
        );
    }
    for target in [
        radix_target::Target::MirClif,
        radix_target::Target::MirStepper,
        radix_target::Target::HirRust,
        radix_target::Target::HirPython,
        radix_target::Target::HirTypeScript,
        radix_target::Target::HirSwift,
        radix_target::Target::HirC,
    ] {
        let result = test_support::analyze_source_with_config_la(
            source,
            crate::PassConfig::for_target(target),
        );
        assert!(result.success(), "{target:?}: {:?}", result.diagnostics);
    }
}

/// The C walk holds every source, validates each step and compares lengths
/// before the body, so dynamic mixed heads are admitted in any order.
#[test]
fn c_lockstep_admits_dynamic_mixed_sources_in_any_order() {
    for head in [
        "ex xs cum ante n per s",
        "ante n per s cum xs",
        "ab 0 ‥ n cum xs cum usque m",
        "ex xs cum 0 ‥ n cum ante m per s",
    ] {
        let binders = if head.matches(" cum ").count() == 2 {
            "a cum b cum c"
        } else {
            "a cum b"
        };
        let source = format!(
            "functio walk(lista<signatus> xs, signatus n, signatus m, signatus s) → vacuum {{ itera {head} sit {binders} {{ nota a }} }}"
        );
        let result = test_support::analyze_source_with_config_la(
            &source,
            crate::PassConfig::for_target(radix_target::Target::HirC),
        );
        assert!(result.success(), "{head}: {:?}", result.diagnostics);
    }
}

#[test]
fn lockstep_full_width_literal_lengths_are_compared_before_dynamic_admission() {
    let full = "-9223372036854775808 … 9223372036854775807";
    let reverse = "9223372036854775807 … -9223372036854775808";
    for target in [radix_target::Target::MirClif, radix_target::Target::HirRust] {
        for (head, bindings) in [
            (format!("{full} cum 0 … 0"), "x cum y"),
            (format!("0 … 0 cum {reverse}"), "x cum y"),
            (format!("0 ‥ n cum {full} cum 0 … 0"), "x cum y cum z"),
        ] {
            let source = format!(
                "functio walk(signatus n) → vacuum {{ itera ab {head} sit {bindings} {{ }} }}"
            );
            let result = test_support::analyze_source_with_config_la(
                &source,
                crate::PassConfig::for_target(target),
            );
            assert!(
                result
                    .diagnostics
                    .iter()
                    .any(|d| d.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch)),
                "{target:?}, {head}: {:?}",
                result.diagnostics
            );
        }
        let source = format!(
            "functio walk() → vacuum {{ itera ab {full} cum {reverse} sit x cum y {{ }} }}"
        );
        let result = test_support::analyze_source_with_config_la(
            &source,
            crate::PassConfig::for_target(target),
        );
        assert!(result.success(), "{target:?}: {:?}", result.diagnostics);
    }
}

#[test]
fn lockstep_range_cardinality_admission_preserves_boundaries() {
    let _ = test_support::analyze_ok_la(
        r#"
functio empty() → vacuum {
    itera ante -3 cum usque -1 sit x cum y { nota x, y }
}
functio inclusive_zero() → vacuum {
    itera usque 0 cum 7 … 7 sit x cum y { nota x, y }
}
functio dynamic_steps(signatus n, signatus m, signatus stride) → vacuum {
    itera ante n per stride cum usque m per stride sit x cum y { nota x, y }
}
"#,
    );
    for head in ["ante -1 cum usque 0", "ante 0 cum ante 2"] {
        assert_diagnostic_kind(
            &format!("functio unequal() → vacuum {{ itera {head} sit x cum y {{ nota x, y }} }}"),
            crate::SemanticErrorKind::TypeMismatch,
            DiagnosticId::ForLoopLockstepLengthMismatch,
        );
    }
    assert_diagnostic_kind(
        r#"functio mismatch() → vacuum {
    itera ante 2 cum ante 3 sit x cum y { nota x, y }
}"#,
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::ForLoopLockstepLengthMismatch,
    );
    // Known unequal lengths remain a mismatch even with a dynamic companion.
    assert_diagnostic_kind(
        r#"functio dynamic_mismatch(signatus n) → vacuum {
    itera ante 0 cum usque 2 cum 0 ‥ n sit x cum y cum z { nota x, y, z }
}"#,
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::ForLoopLockstepLengthMismatch,
    );
}

#[test]
fn lockstep_initializer_lengths_are_static_proofs() {
    let _ = test_support::analyze_ok_la(
        r#"
functio known() → vacuum {
    sit lista<signatus> xs ← [1, 2]
    sit lista<signatus> ys ← [3, 4]
    itera ex xs cum ys sit x cum y { nota x, y }
}
"#,
    );
    assert_diagnostic_kind(
        r#"
functio known_unequal() → vacuum {
    sit lista<signatus> xs ← [1, 2]
    sit lista<signatus> ys ← [3]
    itera ex xs cum ys sit x cum y { nota x, y }
}
"#,
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::ForLoopLockstepLengthMismatch,
    );
}

#[test]
fn lockstep_mutation_invalidates_copied_list_length_snapshots() {
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r"
functio matching_after_mutation() → vacuum {
    varia lista<signatus> xs ← [1]
    xs.appende(2)
    sit lista<signatus> ys ← xs
    itera ex ys cum [3, 4] sit y cum z { nota y, z }
}
functio mismatching_after_mutation() → vacuum {
    varia lista<signatus> xs ← [1]
    xs.appende(2)
    sit lista<signatus> ys ← xs
    itera ex ys cum [3] sit y cum z { nota y, z }
}
",
    );
    let unproven_count = diagnostics
        .iter()
        .filter(|diagnostic| {
            diagnostic.kind == crate::SemanticErrorKind::TypeMismatch
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthUnproven)
        })
        .count();
    assert_eq!(unproven_count, 2, "diagnostics: {diagnostics:?}");
    assert!(
        !diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == crate::SemanticErrorKind::TypeMismatch
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch)
        }),
        "stale initializer length must not prove a mismatch: {diagnostics:?}"
    );
}

#[test]
fn lockstep_keeps_immutable_literal_lengths_across_calls() {
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r"
functio pinge() → vacuum { }
functio matching_after_call() → vacuum {
    sit lista<signatus> xs ← [1, 2]
    sit lista<signatus> ys ← xs
    pinge()
    itera ex ys cum [3, 4] sit y cum z { nota y, z }
}
functio mismatching_after_call() → vacuum {
    sit lista<signatus> xs ← [1, 2]
    pinge()
    itera ex xs cum [3] sit x cum z { nota x, z }
}
",
    );
    let ids: Vec<_> = diagnostics
        .iter()
        .filter_map(|diagnostic| diagnostic.diagnostic_id)
        .filter(|id| {
            matches!(
                id,
                DiagnosticId::ForLoopLockstepLengthMismatch
                    | DiagnosticId::ForLoopLockstepLengthUnproven
            )
        })
        .collect();
    assert_eq!(
        ids,
        vec![DiagnosticId::ForLoopLockstepLengthMismatch],
        "a call cannot change an immutable literal list's length: {diagnostics:?}"
    );
}

#[test]
fn lockstep_maps_and_sets_have_their_own_refusal() {
    for source in [
        r#"
functio bad(tabula<textus, signatus> m, lista<signatus> xs) → vacuum {
    itera ex m cum xs sit x cum y { nota x, y }
}
"#,
        r#"
functio bad(copia<signatus> s, lista<signatus> xs) → vacuum {
    itera ex s cum xs sit x cum y { nota x, y }
}
"#,
    ] {
        assert_diagnostic_kind(
            source,
            crate::SemanticErrorKind::TypeMismatch,
            DiagnosticId::ForLoopLockstepMapOrSetUnsupported,
        );
    }
}

#[test]
fn parenthesized_boolean_lockstep_source_is_refused_as_not_iterable() {
    assert_diagnostic_kind(
        r#"
functio bad() → vacuum {
    itera ex (1 ≡ 2) cum [3] sit x cum y { nota x, y }
}
"#,
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::ForLoopSourceNotIterable,
    );
}

#[test]
fn varia_makes_every_lockstep_binder_mutable() {
    let _ = test_support::analyze_ok_la(
        r#"
functio mutate() → vacuum {
    itera ex [1, 2] cum [3, 4] varia x cum y {
        x ← x + 1
        y ← y + 1
    }
}
"#,
    );
    let _ = test_support::analyze_ok_la(
        r#"
functio mutate_range() → vacuum {
    itera ab 0‥4 varia i { i ← i + 1 }
}
"#,
    );
}

#[test]
fn implied_and_explicit_nested_ranges_keep_distinct_origins() {
    let unit = test_support::analyze_ok_la(
        r"
functio grid(signatus m, signatus n) → vacuum {
    itera ante m, ab 0‥n sit i, j { nota i, j }
}
",
    );
    let body = function_body(&unit);
    let HirStatementKind::Expr(outer) = &body.statements[0].kind else {
        panic!("expected outer loop");
    };
    let HirExpressionKind::For { iter, body, .. } = &outer.kind else {
        panic!("expected outer range loop");
    };
    assert!(matches!(
        iter.kind,
        HirExpressionKind::Range {
            implied_start: true,
            ..
        }
    ));
    let HirStatementKind::Expr(inner) = &body.statements[0].kind else {
        panic!("expected inner loop");
    };
    let HirExpressionKind::For { iter, .. } = &inner.kind else {
        panic!("expected inner range loop");
    };
    assert!(matches!(
        iter.kind,
        HirExpressionKind::Range {
            implied_start: false,
            ..
        }
    ));
}

#[test]
fn joined_range_lockstep_head_is_retained_for_checking() {
    let unit = test_support::analyze_ok_la(
        r"
functio walk(signatus m, signatus n) → vacuum {
    itera ante 4 cum usque 3 sit i cum j { nota i, j }
}
",
    );
    let body = function_body(&unit);
    let HirStatementKind::Expr(expr) = &body.statements[0].kind else {
        panic!("expected expression statement");
    };
    let HirExpressionKind::ForLockstep {
        sources, bindings, ..
    } = &expr.kind
    else {
        panic!(
            "joined range head keeps IteraLockstep, got: {:?}",
            expr.kind
        );
    };
    assert_eq!(sources.len(), 2);
    assert_eq!(bindings.len(), 2);
    assert!(
        sources
            .iter()
            .all(|source| matches!(source.kind, HirExpressionKind::Range { .. })),
        "both range sources are retained: {:?}",
        sources
    );
}

#[test]
fn joined_range_source_order_and_binder_alignment() {
    let unit = test_support::analyze_ok_la(
        r"
functio walk() → vacuum {
    itera ante 4 cum usque 3 sit i cum j {
        sit signatus first ← i
        sit signatus second ← j
    }
}
",
    );
    let HirStatementKind::Expr(expr) = &function_body(&unit).statements[0].kind else {
        panic!("expected loop");
    };
    let HirExpressionKind::ForLockstep {
        sources,
        bindings,
        body,
        ..
    } = &expr.kind
    else {
        panic!("expected lockstep");
    };
    assert_eq!(sources.len(), 2);
    assert_eq!(bindings.len(), 2);
    assert_eq!(unit.interner.resolve(bindings[0].1), "i");
    assert_eq!(unit.interner.resolve(bindings[1].1), "j");
    assert!(matches!(
        sources[0].kind,
        HirExpressionKind::Range {
            kind: radix_hir::HirRangeKind::Exclusive,
            ..
        }
    ));
    assert!(matches!(
        sources[1].kind,
        HirExpressionKind::Range {
            kind: radix_hir::HirRangeKind::Inclusive,
            ..
        }
    ));
    for (statement, (binding, _)) in body.statements.iter().zip(bindings) {
        let HirStatementKind::Local(local) = &statement.kind else {
            panic!("expected local")
        };
        assert!(
            matches!(local.init.as_ref().map(|init| &init.kind), Some(HirExpressionKind::Path(id)) if id == binding)
        );
    }
    assert_eq!(body.statements.len(), 2);
    assert_eq!(bindings.len(), 2);
}

#[test]
fn explicit_joined_range_source_order_and_binder_alignment() {
    let unit = test_support::analyze_ok_la(
        r"
functio walk() → vacuum {
    itera ab 3‥0 cum 0‥3 sit i cum j {
        sit signatus first ← i
        sit signatus second ← j
    }
}
",
    );
    let HirStatementKind::Expr(expr) = &function_body(&unit).statements[0].kind else {
        panic!("expected loop");
    };
    let HirExpressionKind::ForLockstep {
        sources,
        bindings,
        body,
        ..
    } = &expr.kind
    else {
        panic!("expected lockstep");
    };
    assert_eq!(sources.len(), 2);
    for (source, expected) in sources.iter().zip([3, 0]) {
        let HirExpressionKind::Range {
            start,
            implied_start: false,
            ..
        } = &source.kind
        else {
            panic!("expected explicit range");
        };
        assert!(
            matches!(start.kind, HirExpressionKind::Literal(radix_hir::HirLiteral::Int(n)) if n == expected)
        );
    }
    assert_eq!(bindings.len(), 2);
    assert_eq!(unit.interner.resolve(bindings[0].1), "i");
    assert_eq!(unit.interner.resolve(bindings[1].1), "j");
    assert_eq!(body.statements.len(), 2);
    for (statement, (binding, _)) in body.statements.iter().zip(bindings) {
        let HirStatementKind::Local(local) = &statement.kind else {
            panic!("expected local")
        };
        assert!(
            matches!(local.init.as_ref().map(|init| &init.kind), Some(HirExpressionKind::Path(id)) if id == binding)
        );
    }
}

#[test]
fn nested_joined_range_sources_capture_outer_binder() {
    let unit = test_support::analyze_ok_la(
        r"
functio walk() → vacuum {
    itera ante 4, ante i cum usque i sit i, j cum k { nota j, k }
}
",
    );
    let HirStatementKind::Expr(outer) = &function_body(&unit).statements[0].kind else {
        panic!("expected outer loop");
    };
    let HirExpressionKind::For { binding, body, .. } = &outer.kind else {
        panic!("expected ordinary outer loop");
    };
    let HirStatementKind::Expr(inner) = &body.statements[0].kind else {
        panic!("expected inner loop");
    };
    let HirExpressionKind::ForLockstep { sources, .. } = &inner.kind else {
        panic!("expected inner lockstep");
    };
    assert_eq!(sources.len(), 2);
    for source in sources {
        let HirExpressionKind::Range { end, .. } = &source.kind else {
            panic!("expected range source");
        };
        assert!(matches!(end.kind, HirExpressionKind::Path(id) if id == *binding));
    }
}

#[test]
fn nested_explicit_joined_ranges_retain_product_scope() {
    let unit = test_support::analyze_ok_la(
        r"
functio walk() → vacuum {
    itera ante 2, ab 3‥1 cum 0‥2 sit outer, x cum y { nota outer, x, y }
}
",
    );
    let HirStatementKind::Expr(outer) = &function_body(&unit).statements[0].kind else {
        panic!("expected outer loop");
    };
    let HirExpressionKind::For { body, .. } = &outer.kind else {
        panic!("expected product outer loop");
    };
    let HirStatementKind::Expr(inner) = &body.statements[0].kind else {
        panic!("expected inner loop");
    };
    let HirExpressionKind::ForLockstep {
        sources, bindings, ..
    } = &inner.kind
    else {
        panic!("expected inner lockstep");
    };
    assert_eq!(bindings.len(), 2);
    assert_eq!(unit.interner.resolve(bindings[0].1), "x");
    assert_eq!(unit.interner.resolve(bindings[1].1), "y");
    assert_eq!(sources.len(), 2);
    let HirExpressionKind::Range {
        start,
        implied_start: false,
        ..
    } = &sources[0].kind
    else {
        panic!("expected explicit range");
    };
    assert!(matches!(
        start.kind,
        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(3))
    ));
    assert!(matches!(
        sources[1].kind,
        HirExpressionKind::Range {
            implied_start: false,
            ..
        }
    ));
}

#[test]
fn joined_range_lockstep_checks_lengths_and_binder_scope() {
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r"
functio bad() → vacuum {
    itera ante 4 cum usque 2 sit i cum j { nota i, j }
}
",
    );
    let mismatch = diagnostics
        .iter()
        .find(|diagnostic| {
            diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch)
        })
        .expect("unequal literal joined ranges name the length law");
    assert!(
        mismatch
            .args
            .iter()
            .any(|arg| arg.name == "expected" && arg.value == "4")
            && mismatch
                .args
                .iter()
                .any(|arg| arg.name == "actual" && arg.value == "3"),
        "length issue carries both counts: {:?}",
        mismatch.args
    );
    let _ = test_support::analyze_ok_la(
        r"
functio dynamic(signatus m, signatus n) → vacuum {
    itera ab 0‥m cum 0‥n sit i cum j { nota i, j }
}
",
    );
}

#[test]
fn joined_range_lockstep_negative_and_descending_lengths() {
    let _ = test_support::analyze_ok_la(
        r"
functio empty() → vacuum {
    itera ante -3 cum usque -1 sit i cum j { nota i, j }
}
functio descending() → vacuum {
    itera ab 3‥0 cum ante 3 sit i cum j { nota i, j }
}
",
    );
    test_support::assert_rejects_with_id_la(
        r"
functio empty_implied_mismatch() → vacuum {
    itera ab 0‥-3 cum ante -3 sit i cum j { nota i, j }
}
",
        radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch,
    );
    test_support::assert_rejects_with_id_la(
        r"
functio unequal() → vacuum {
    itera ab 0‥-3 cum ante 2 sit i cum j { nota i, j }
}
",
        radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch,
    );
}

#[test]
fn joined_range_lockstep_binders_bind_in_the_body_scope_only() {
    test_support::assert_rejects_with_id_la(
        r"
functio leaks() → vacuum {
    itera ante 4 cum usque 3 sit i cum j { nota i, j }
    nota j
}
",
        radix_diagnostics::DiagnosticId::UnknownIdentifier,
    );
}

#[test]
fn joined_range_sources_do_not_see_sibling_binders() {
    test_support::assert_rejects_with_id_la(
        r"
functio sibling() → vacuum {
    itera ante 3 cum ante i sit i cum j { nota i, j }
}
",
        radix_diagnostics::DiagnosticId::UnknownIdentifier,
    );
    // A comma starts a nested clause, whose source can use the outer binder.
    let _ = test_support::analyze_ok_la(
        r"
functio nested() → vacuum {
    itera ante 3, ante i sit i, j { nota i, j }
}
",
    );
}

#[test]
fn nested_joined_range_clause_retains_inner_lockstep_scope() {
    let unit = test_support::analyze_ok_la(
        r"
functio grid() → vacuum {
    itera ab 0‥2, ante 4 cum usque 3 sit i, j cum k { nota i, j, k }
}
",
    );
    let body = function_body(&unit);
    let HirStatementKind::Expr(outer) = &body.statements[0].kind else {
        panic!("expected outer loop");
    };
    let HirExpressionKind::For {
        iter,
        body: inner_block,
        ..
    } = &outer.kind
    else {
        panic!("expected outer unary range loop");
    };
    assert!(matches!(
        iter.kind,
        HirExpressionKind::Range {
            implied_start: false,
            ..
        }
    ));
    let HirStatementKind::Expr(inner) = &inner_block.statements[0].kind else {
        panic!("expected inner loop");
    };
    let HirExpressionKind::ForLockstep {
        sources, bindings, ..
    } = &inner.kind
    else {
        panic!(
            "inner joined clause keeps IteraLockstep, got: {:?}",
            inner.kind
        );
    };
    assert_eq!(sources.len(), 2);
    assert_eq!(bindings.len(), 2);
}

#[test]
fn invalid_joined_range_source_is_checked_without_length_errors() {
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r"
functio bad() → vacuum {
    itera ante 4 cum ante verum sit i cum j { nota i }
}
",
    );
    assert!(
        diagnostics.iter().any(|diagnostic| diagnostic.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::SemanticIntervalBoundRequired011)),
        "nonnumeric source keeps its own diagnostic: {diagnostics:?}"
    );
    assert!(
        !diagnostics.iter().any(|diagnostic| matches!(
            diagnostic.diagnostic_id,
            Some(
                DiagnosticId::ForLoopLockstepLengthMismatch
                    | DiagnosticId::ForLoopLockstepLengthUnproven
            )
        )),
        "no spurious length law after an invalid range: {diagnostics:?}"
    );
}

#[test]
fn collection_first_mixed_lockstep_checks_all_lengths() {
    for head in [
        "ex [1, 2] cum ante 2",
        "ex [1, 2] cum [3, 4] cum 0‥2",
        "ante 2 cum [1, 2] cum 0‥2",
    ] {
        let binders = if head.matches(" cum ").count() == 2 {
            "x cum y cum z"
        } else {
            "x cum y"
        };
        let source = format!("functio good() → vacuum {{ itera {head} sit {binders} {{ }} }}");
        let _ = test_support::analyze_ok_la(&source);
    }
    let _ = test_support::analyze_ok_la(
        "functio empty() → vacuum { sit lista<signatus> xs ← [] itera ex xs cum ante 0 sit x cum i { } }",
    );
    assert_diagnostic_kind(
        "functio bad() → vacuum { itera ex [1, 2] cum ante 0 sit x cum i { } }",
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::ForLoopLockstepLengthMismatch,
    );
    assert_diagnostic_kind(
        "functio bad() → vacuum { itera ex [1, 2] cum ante 2 cum 0‥3 sit x cum i cum j { } }",
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::ForLoopLockstepLengthMismatch,
    );
}

#[test]
fn lockstep_patterns_are_refused_by_name() {
    assert_diagnostic_kind(
        r#"
functio bad() → vacuum {
    itera ex [[1, 2], [3, 4]] cum [[5, 6], [7, 8]] sit [x, y] cum [z, w] {
        nota x, z
    }
}
"#,
        crate::SemanticErrorKind::LoweringError,
        DiagnosticId::ForLoopLockstepBinderPatternUnsupported,
    );
}

#[test]
fn comma_binder_group_mismatch_is_named() {
    assert_diagnostic_kind(
        r#"
functio bad(lista<signatus> xs) → vacuum {
    itera ex xs sit a, b { nota a }
}
"#,
        crate::SemanticErrorKind::LoweringError,
        DiagnosticId::ForLoopBinderClauseShapeMismatch,
    );
}

fn function_body(unit: &AnalyzedFixture) -> &HirBlock {
    unit.hir
        .as_ref()
        .expect("hir")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(function) => function.body.as_ref(),
            _ => None,
        })
        .expect("function body")
}

fn expression_shape(expr: &HirExpression, unit: &AnalyzedFixture) -> String {
    match &expr.kind {
        HirExpressionKind::Path(_) => "path".to_owned(),
        HirExpressionKind::Literal(literal) => format!("literal:{literal:?}"),
        HirExpressionKind::Index(object, index) => {
            format!(
                "index({}, {})",
                expression_shape(object, unit),
                expression_shape(index, unit)
            )
        }
        HirExpressionKind::Field(object, name) => {
            format!(
                "field({}, {})",
                expression_shape(object, unit),
                unit.interner.resolve(*name)
            )
        }
        HirExpressionKind::MethodCall(receiver, name, _, args, _) => {
            let args = args
                .iter()
                .map(|arg| expression_shape(&arg.expr, unit))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "call({}.{}, {args})",
                expression_shape(receiver, unit),
                unit.interner.resolve(*name)
            )
        }
        HirExpressionKind::CallDefault { body, default, .. } => format!(
            "default({}, {})",
            body.expr
                .as_deref()
                .map_or_else(|| "none".to_owned(), |expr| expression_shape(expr, unit)),
            expression_shape(default, unit)
        ),
        HirExpressionKind::Array(elements) => {
            format!("array({})", elements.len())
        }
        HirExpressionKind::Tuple(elements, _) => {
            let elements = elements
                .iter()
                .map(|element| expression_shape(element, unit))
                .collect::<Vec<_>>()
                .join(", ");
            format!("tuple({elements})")
        }
        other => format!("other:{other:?}"),
    }
}

fn local_shapes(block: &HirBlock, unit: &AnalyzedFixture) -> Vec<(bool, String)> {
    block
        .statements
        .iter()
        .filter_map(|statement| {
            let HirStatementKind::Local(local) = &statement.kind else {
                return None;
            };
            Some((
                local.mutable,
                local
                    .init
                    .as_ref()
                    .map_or_else(|| "none".to_owned(), |init| expression_shape(init, unit)),
            ))
        })
        .collect()
}

fn loop_body(unit: &AnalyzedFixture) -> &HirBlock {
    let statement = function_body(unit)
        .statements
        .iter()
        .find(|statement| matches!(&statement.kind, HirStatementKind::Expr(_)))
        .expect("loop statement");
    let HirStatementKind::Expr(expr) = &statement.kind else {
        unreachable!("loop statement is an expression statement");
    };
    let HirExpressionKind::For { body, .. } = &expr.kind else {
        panic!("expected itera HIR, got {:?}", expr.kind);
    };
    body
}

#[test]
fn array_loop_binder_matches_binding_position_reads() {
    let binding = test_support::analyze_ok_la(
        r"
functio bind(lista<signatus> pair) → vacuum {
    sit [a, b] ← pair
    tacet
}
",
    );
    let looping = test_support::analyze_ok_la(
        r"
functio loopum(lista<lista<signatus>> pairs) → vacuum {
    itera ex pairs sit [a, b] {
        tacet
    }
}
",
    );

    assert_eq!(
        local_shapes(function_body(&binding), &binding),
        local_shapes(loop_body(&looping), &looping),
        "array binder must lower to the same per-element index reads",
    );
}

#[test]
fn object_loop_binder_matches_binding_position_fields_and_aliases() {
    let binding = test_support::analyze_ok_la(
        r"
genus Point {
    varia signatus x = 0
    varia signatus y = 0
}

functio bind(Point point) → vacuum {
    sit {x ut left, y} ← point
    tacet
}
",
    );
    let looping = test_support::analyze_ok_la(
        r"
genus Point {
    varia signatus x = 0
    varia signatus y = 0
}

functio loopum(lista<Point> points) → vacuum {
    itera ex points sit {x ut left, y} {
        tacet
    }
}
",
    );

    assert_eq!(
        local_shapes(function_body(&binding), &binding),
        local_shapes(loop_body(&looping), &looping),
        "object binder must lower to the same per-element field reads",
    );
}

#[test]
fn labeled_tuple_loop_binder_binds_by_label() {
    let binding = test_support::analyze_ok_la(
        r"
functio bind(iuncta<gx: signatus, gw: signatus> pair) → vacuum {
    sit {gx} ← pair
    tacet
}
",
    );
    let looping = test_support::analyze_ok_la(
        r"
functio loopum() → vacuum {
    sit lista<iuncta<gx: signatus, gw: signatus>> xs ← [
        iuncta<signatus, signatus> [1, 2],
        iuncta<signatus, signatus> [3, 4]
    ]
    itera ex xs sit {gx} {
        tacet
    }
}
",
    );

    assert_eq!(
        local_shapes(function_body(&binding), &binding),
        local_shapes(loop_body(&looping), &looping),
        "by-label binder over a labeled-tuple list must lower to the same \
         per-element index reads as binding position",
    );
}

#[test]
fn loop_pattern_failure_uses_binding_position_issue() {
    test_support::assert_rejects_with_id_la(
        r"
functio bad(iuncta<signatus> pair) → vacuum {
    sit [a, b] ← pair
    tacet
}
",
        radix_diagnostics::DiagnosticId::TupleIndexOutOfBounds,
    );
    test_support::assert_rejects_with_id_la(
        r"
functio bad(lista<iuncta<signatus>> pairs) → vacuum {
    itera ex pairs sit [a, b] {
        tacet
    }
}
",
        radix_diagnostics::DiagnosticId::TupleIndexOutOfBounds,
    );
}

#[test]
fn mutable_loop_pattern_locals_inherit_binding_mutability() {
    let looping = test_support::analyze_ok_la(
        r"
functio loopum(lista<lista<signatus>> pairs) → vacuum {
    itera ex pairs varia [?, head, ceteri tail] {
        tacet
    }
}
",
    );

    assert_eq!(
        local_shapes(loop_body(&looping), &looping),
        vec![
            (true, "index(path, literal:Int(1))".to_owned()),
            // design note: the rest binds the tail after both authored positions;
            // the generated read carries its own `⊥` empty-tail default.
            (
                true,
                "default(call(path.omissa, literal:Int(2)), array(0))".to_owned()
            ),
        ],
        "array holes and rest must retain binding-form mutability",
    );
}

// ---------------------------------------------------------------------------
// Comma-separated clauses lower as genuinely nested loop nodes.
// ---------------------------------------------------------------------------

#[test]
fn nested_range_clauses_are_accepted_in_outer_to_inner_order() {
    for source in [
        r#"
functio grid(signatus m, signatus n) → vacuum {
    itera ab 0‥m, ab 1‥n sit i, j {
        nota i, j
    }
}
"#,
        r#"
functio cube(signatus m, signatus n, signatus k) → vacuum {
    itera ab 0‥m, ab 1‥n, ab 2‥k sit i, j, p {
        nota i, j, p
    }
}
"#,
    ] {
        let _ = test_support::analyze_ok_la(source);
    }
}

#[test]
fn multi_clause_heads_are_accepted_by_the_checker() {
    for source in [
        r#"
functio list_then_range(lista<signatus> xs, signatus n) → vacuum {
    itera ex xs, ab 0‥n sit x, i { nota x, i }
}
"#,
        r#"
functio range_then_list(signatus n, lista<signatus> xs) → vacuum {
    itera ab 0‥n, ex xs sit i, x { nota i, x }
}
"#,
        r#"
functio range_product(signatus m, signatus n) → vacuum {
    itera ab 0‥m, ab 0‥n sit i, j { nota i, j }
}
"#,
        r#"
functio lockstep_coordinates() → vacuum {
    sit lista<signatus> zs ← [5, 6]
    itera ex [1, 2] cum [3, 4], ex zs apud [i, ii] varia x cum y, z {
        x ← x + 1
        y ← y + 1
        z ← z + 1
        nota i, ii, x, y, z
    }
}
"#,
    ] {
        let _ = test_support::analyze_ok_la(source);
    }
}

#[test]
fn two_clause_range_head_matches_hand_written_nested_loops() {
    let combined = test_support::analyze_ok_la(
        r#"
functio combined(signatus m, signatus n) → vacuum {
    itera ab 0‥m, ab 1‥n sit i, j { nota i, j }
}
"#,
    );
    let written = test_support::analyze_ok_la(
        r#"
functio written(signatus m, signatus n) → vacuum {
    itera ab 0‥m sit i {
        itera ab 1‥n sit j { nota i, j }
    }
}
"#,
    );
    assert_eq!(
        nested_loop_signature(&combined),
        nested_loop_signature(&written)
    );
}

#[test]
fn lockstep_clause_inside_nested_head_matches_hand_written_nesting() {
    let combined = test_support::analyze_ok_la(
        r#"
functio f() → vacuum {
    itera ex [10, 20], ex [1, 2] cum [3, 4] sit outer, x cum y {
        nota outer, x, y
    }
}
"#,
    );
    let written = test_support::analyze_ok_la(
        r#"
functio f() → vacuum {
    itera ex [10, 20] sit outer {
        itera ex [1, 2] cum [3, 4] sit x cum y { nota outer, x, y }
    }
}
"#,
    );
    assert_eq!(
        nested_loop_signature(&combined),
        nested_loop_signature(&written)
    );
}

fn nested_loop_signature(unit: &AnalyzedFixture) -> String {
    fn expression_signature(expression: &HirExpression) -> String {
        let (name, binding_count, count, body) = match &expression.kind {
            HirExpressionKind::For {
                mode, iter, body, ..
            } => (
                format!("Itera({mode:?})"),
                1,
                format!("source={:?}", std::mem::discriminant(&iter.kind)),
                body,
            ),
            HirExpressionKind::ForLockstep {
                sources,
                bindings,
                body,
                ..
            } => (
                "IteraLockstep".to_owned(),
                bindings.len(),
                format!("sources={}", sources.len()),
                body,
            ),
            HirExpressionKind::ForRange {
                ranges,
                bindings,
                body,
                ..
            } => (
                "IteraRange".to_owned(),
                bindings.len(),
                format!("ranges={}", ranges.len()),
                body,
            ),
            other => panic!("expected loop expression, got {other:?}"),
        };
        let nested = body
            .statements
            .iter()
            .find_map(|statement| match &statement.kind {
                HirStatementKind::Expr(expression)
                    if matches!(
                        expression.kind,
                        HirExpressionKind::For { .. }
                            | HirExpressionKind::ForLockstep { .. }
                            | HirExpressionKind::ForRange { .. }
                    ) =>
                {
                    Some(expression_signature(expression))
                }
                _ => None,
            })
            .unwrap_or_else(|| "leaf".to_owned());
        format!("{name}[bindings={binding_count};{count}]({nested})")
    }

    let body = function_body(unit);
    let HirStatementKind::Expr(expression) = &body.statements[0].kind else {
        panic!("expected an outer loop expression");
    };
    expression_signature(expression)
}

#[test]
fn single_range_from_stays_on_shared_iteration_node() {
    let unit = test_support::analyze_ok_la(
        r"
functio line(signatus m) → vacuum {
    itera ab 0‥m sit i {
        nota i
    }
}
",
    );
    let body = function_body(&unit);
    let HirStatementKind::Expr(expr) = &body.statements[0].kind else {
        panic!("expected expression statement");
    };
    let HirExpressionKind::For { mode, iter, .. } = &expr.kind else {
        panic!(
            "N=1 ab must stay HirExpressionKind::Itera, got: {:?}",
            expr.kind
        );
    };
    assert_eq!(*mode, HirForMode::Range);
    assert!(
        matches!(iter.kind, HirExpressionKind::Range { .. }),
        "N=1 keeps its single range source"
    );
}

#[test]
fn range_clause_rejects_source_binder_count_mismatch() {
    test_support::assert_rejects_with_id_la(
        r"
functio short(signatus m) → vacuum {
    itera ab 0‥m sit i cum j {
        nota i
    }
}
",
        radix_diagnostics::DiagnosticId::ForLoopRangeSourceBinderArityMismatch,
    );
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r"
functio short(signatus m) → vacuum {
    itera ab 0‥m sit i cum j {
        nota i
    }
}
",
    );
    let arity = diagnostics
        .iter()
        .find(|err| {
            err.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ForLoopRangeSourceBinderArityMismatch)
        })
        .expect("structured arity issue");
    assert!(
        arity
            .args
            .iter()
            .any(|arg| arg.name == "expected" && arg.value == "1")
            && arity
                .args
                .iter()
                .any(|arg| arg.name == "actual" && arg.value == "2"),
        "arity issue carries the counts: {:?}",
        arity.args
    );
}

#[test]
fn multiple_range_clauses_are_lowered_as_nested_loops() {
    let _ = test_support::analyze_ok_la(
        r"
functio shadow(signatus m, signatus n) → vacuum {
    itera ab 0‥m, ab 0‥n sit i, j {
        nota i, j
    }
}
",
    );
}

#[test]
fn joined_range_head_refuses_non_iterable_companion_source() {
    test_support::assert_rejects_with_id_la(
        r"
functio mixed(signatus m, signatus n) → vacuum {
    itera ab 0‥m cum n sit i cum j {
        nota i
    }
}
",
        radix_diagnostics::DiagnosticId::ForLoopSourceNotIterable,
    );
}

#[test]
fn single_clause_lockstep_retains_its_node_and_checks_arity() {
    test_support::assert_rejects_with_id_la(
        r"
functio zip() → vacuum {
    itera ex [1, 2] cum [3, 4] sit x {
        nota x
    }
}
",
        radix_diagnostics::DiagnosticId::ForLoopLockstepSourceBinderArityMismatch,
    );
    let unit = test_support::analyze_ok_la(
        r"
functio zip() → vacuum {
    itera ex [1, 2] cum [3, 4] sit x cum y {
        nota x
    }
}
",
    );
    let body = function_body(&unit);
    let HirStatementKind::Expr(expr) = &body.statements[0].kind else {
        panic!("expected expression statement");
    };
    assert!(
        matches!(expr.kind, HirExpressionKind::ForLockstep { .. }),
        "ex series keeps IteraLockstep, got: {:?}",
        expr.kind
    );
}

#[test]
fn comma_head_with_range_coords_records_witnesses_and_preserves_nested_signature() {
    let unit = test_support::analyze_ok_la(
        r"
functio grid(signatus m, signatus n) → vacuum {
    itera ab 0‥m, ab 0‥n apud [r, c] sit i, j {
        nota r, c, i, j
    }
}
",
    );
    assert_eq!(
        unit.presentation.loops.range_coordinates.len(),
        2,
        "each range clause in the comma head must record a range_coordinates witness"
    );
    let written = test_support::analyze_ok_la(
        r"
functio grid(signatus m, signatus n) → vacuum {
    itera ab 0‥m apud [r] sit i {
        itera ab 0‥n apud [c] sit j {
            nota r, c, i, j
        }
    }
}
",
    );
    assert_eq!(
        nested_loop_signature(&unit),
        nested_loop_signature(&written),
        "comma-head range apud must match hand-written nested range apud"
    );
}

#[test]
fn accepts_filum_lane_binder_on_single_source_itera() {
    // BUG-4D4D0AE9 (K2): the lane binder lowers as declared metadata on the
    // single-source `Itera` node; the runner keeps plain-loop semantics.
    let _ = test_support::analyze_ok_la(
        r"
functio walk(tensor<signatus, [4]> ys) → vacuum {
    itera ex ys apud [i] filum lane sit y { }
}
",
    );
}

#[test]
fn lockstep_lane_clause_keeps_the_equal_extent_law() {
    // The lane clause now rides the lockstep node instead of being refused by
    // lowering; the equal-extent law still applies to the aligned sources.
    test_support::assert_rejects_with_id_la(
        r"
functio zip_walk(lista<signatus> ks, lista<signatus> vs) → vacuum {
    itera ex ks cum vs apud [i] filum lane sit k cum v {
        nota k, v
    }
}
",
        radix_diagnostics::DiagnosticId::ForLoopLockstepLengthUnproven,
    );
}

#[test]
fn accepts_filum_clause_on_range_clauses() {
    let _ = test_support::analyze_ok_la(
        r"
functio grid_walk(signatus m, signatus n) → vacuum {
    itera ab 0‥m, ab 0‥n filum lane sit r, c { }
}
",
    );
}

#[test]
fn nested_multi_binder_range_still_refuses_filum() {
    // A single range with multiple binders is still a malformed product clause.
    test_support::assert_rejects_with_id_la(
        r"
functio bad() → vacuum {
    itera ab 0‥4, ab 0‥4 filum lane sit i, j cum k {
    }
}
",
        radix_diagnostics::DiagnosticId::ForLoopLaneRequiresSingleSource,
    );
}

#[test]
fn nested_lockstep_lane_keeps_the_equal_extent_law() {
    test_support::assert_rejects_with_id_la(
        r"
functio declined(signatus n, lista<signatus> left, lista<signatus> right) → vacuum {
    itera ante n, ex left cum right filum lane sit i, a cum b { }
}
",
        radix_diagnostics::DiagnosticId::ForLoopLockstepLengthUnproven,
    );
}

#[test]
fn nested_collection_first_mixed_lockstep_checks_lengths() {
    let _ = test_support::analyze_ok_la(
        "functio good() → vacuum { itera ante 2, ex [1, 2] cum ante 2 sit outer, x cum i { nota outer, x, i } }",
    );
    assert_diagnostic_kind(
        "functio bad() → vacuum { itera ante 2, ex [1, 2] cum ante 0 sit outer, x cum i { } }",
        crate::SemanticErrorKind::TypeMismatch,
        DiagnosticId::ForLoopLockstepLengthMismatch,
    );
}

#[test]
fn lockstep_range_compares_wide_tensor_extent() {
    for (head, expected, actual) in [("ante 1 cum a", "1", "18446744073709551616")] {
        let source = format!(
            "functio walk(tensor<signatus, [4294967296, 4294967296]> a) → vacuum {{ itera {head} sit x cum y {{ }} }}"
        );
        let result = test_support::analyze_source_with_config_la(
            &source,
            crate::PassConfig::for_target(radix_target::Target::HirRust),
        );
        let error = result
            .diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch))
            .unwrap_or_else(|| panic!("{head}: {:?}", result.diagnostics));
        let args: Vec<_> = error
            .args
            .iter()
            .map(|arg| (arg.name, arg.value.as_str()))
            .collect();
        assert_eq!(
            args,
            [("expected", expected), ("actual", actual)],
            "{head}: {:?}",
            result.diagnostics
        );
    }
}

/// Faber re-emission and the analyzed artifact carry the authored head
/// unchanged, so a dynamic mixed head of any order is admitted for the
/// artifact targets; the eventual target guards or refuses it by name.
#[test]
fn artifact_targets_admit_dynamic_mixed_sources_in_any_order() {
    for head in [
        "ex xs cum ante n",
        "ante n cum xs",
        "ex xs cum 0 ‥ n cum ante m per s",
        "ante n per s cum 0 ‥ m cum xs",
    ] {
        let binders = if head.matches(" cum ").count() == 2 {
            "a cum b cum c"
        } else {
            "a cum b"
        };
        let source = format!(
            "functio walk(lista<signatus> xs, signatus n, signatus m, signatus s) → vacuum {{ itera {head} sit {binders} {{ nota a }} }}"
        );
        for target in [
            radix_target::Target::HirFaber,
            radix_target::Target::HirFhir,
        ] {
            let result = test_support::analyze_source_with_config_la(
                &source,
                crate::PassConfig::for_target(target),
            );
            assert!(
                result.success(),
                "{target:?} {head}: {:?}",
                result.diagnostics
            );
        }
    }
}

/// Admission on the artifact targets keeps the static unequal-length refusal.
#[test]
fn artifact_targets_refuse_statically_unequal_mixed_sources() {
    for (head, expected, actual) in [
        ("ex [1, 2] cum ante 3", "2", "3"),
        ("ante 3 cum [1, 2]", "3", "2"),
        ("ante -1 cum [1]", "0", "1"),
    ] {
        let source = format!("functio walk() → vacuum {{ itera {head} sit a cum b {{ nota a }} }}");
        for target in [
            radix_target::Target::HirFaber,
            radix_target::Target::HirFhir,
        ] {
            let result = test_support::analyze_source_with_config_la(
                &source,
                crate::PassConfig::for_target(target),
            );
            let error = result
                .diagnostics
                .iter()
                .find(|d| d.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch))
                .unwrap_or_else(|| panic!("{target:?} {head}: {:?}", result.diagnostics));
            let args: Vec<_> = error
                .args
                .iter()
                .map(|arg| (arg.name, arg.value.as_str()))
                .collect();
            assert_eq!(
                args,
                [("expected", expected), ("actual", actual)],
                "{target:?} {head}: {:?}",
                result.diagnostics
            );
            assert!(
                result.diagnostics.iter().all(|d| !d.is_error()
                    || d.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch)),
                "{target:?} {head}: {:?}",
                result.diagnostics
            );
        }
    }
}
