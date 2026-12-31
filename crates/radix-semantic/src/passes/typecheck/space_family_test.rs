//! Typechecking tests for scoped space family witnesses, partial specialization,
//! Revised Ruling 8 equivalence, unknown equality, and escape checking (`#4420`).

use radix_diagnostics::DiagnosticId;

use super::test_support::{AnalyzedFixture, analyze_source_with_config};
use crate::PassConfig;
use crate::locale::LocalePack;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("workspace en locale pack")
}

fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = PassConfig::for_checking();
    config.locale_pack = Some(en_pack());
    analyze_source_with_config(source, config)
}

fn analyze_ok_en(source: &str) -> AnalyzedFixture {
    let fixture = analyze_en(source);
    assert!(
        fixture.success(),
        "expected English source to analyze cleanly, got diagnostics: {:?}",
        fixture.result.diagnostics
    );
    fixture
}

fn expect_error_diag(fixture: &AnalyzedFixture, expected: DiagnosticId) {
    assert!(
        fixture
            .result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(expected)),
        "expected diagnostic {expected:?}, got: {:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn reuse_same_bound_team_and_partial_specialization_accept() {
    analyze_ok_en(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space Worker<size N>(point<Team> team) { axis unsigned slot ∈ exclusive N }
space Staff = Worker<size 8>
fn reuse(point<Team> team, point<Staff(team)> a) → point<Staff(team)> {
    return a
}
fn direct_and_alias(point<Team> team, point<Worker<size 8>(team)> a) → point<Staff(team)> {
    return a
}
fn local_reuse(point<Team> team, point<Staff(team)> a) → void {
    let point<Staff(team)> b ← a
}
"#,
    );
}

#[test]
fn space_and_point_witness_parameters_specialize_and_reject_swaps() {
    analyze_ok_en(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space WorkerSpace<space T, size N>(point<T> team) { axis unsigned slot ∈ exclusive N }
space StaffSpace = WorkerSpace<Team, size 8>
fn use_space(point<Team> team, point<StaffSpace(team)> a) → point<WorkerSpace<Team, size 8>(team)> {
    return a
}
space WorkerPoint<point P, size N>(P team) { axis unsigned slot ∈ exclusive N }
space StaffPoint = WorkerPoint<point<Team>, size 8>
fn use_point(point<Team> team, point<StaffPoint(team)> a) → point<WorkerPoint<point<Team>, size 8>(team)> {
    return a
}
"#,
    );

    let swapped_space = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space WorkerSpace<space T, size N>(point<T> team) { axis unsigned slot ∈ exclusive N }
space Bad = WorkerSpace<point<Team>, size 8>
"#,
    );
    expect_error_diag(&swapped_space, DiagnosticId::SpaceFamilyWitnessMismatch);

    let swapped_point = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space WorkerPoint<point P, size N>(P team) { axis unsigned slot ∈ exclusive N }
space Bad = WorkerPoint<Team, size 8>
"#,
    );
    expect_error_diag(&swapped_point, DiagnosticId::SpaceFamilyWitnessMismatch);
}

#[test]
fn distinct_teams_with_provably_equivalent_constant_domains_accept() {
    analyze_ok_en(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space ConstantSlots(point<Team> team) { axis unsigned slot ∈ exclusive 4 }
space Fixed<size N>(point<Team> team) { axis unsigned slot ∈ exclusive N }
space Four = Fixed<size 4>
space EvenSlots(point<Team> team) {
    axis unsigned slot ∈ exclusive 4
    with slot % 2 ≡ 0
}
fn equiv_constant(point<Team> a, point<Team> b, point<ConstantSlots(a)> p) → point<ConstantSlots(b)> {
    return p
}
fn equiv_spec(point<Team> a, point<Team> b, point<Four(a)> p) → point<Fixed<size 4>(b)> {
    return p
}
fn equiv_pred(point<Team> a, point<Team> b, point<EvenSlots(a)> p) → point<EvenSlots(b)> {
    return p
}
"#,
    );
}

#[test]
fn equal_cardinality_disjoint_members_and_size_mismatch_reject() {
    let disjoint_lists = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space EvenTwo(point<Team> team) { axis unsigned slot ∈ [0, 2] }
space OddTwo(point<Team> team) { axis unsigned slot ∈ [1, 3] }
fn bad(point<Team> a, point<EvenTwo(a)> p) → point<OddTwo(a)> {
    return p
}
"#,
    );
    expect_error_diag(&disjoint_lists, DiagnosticId::ReturnTypeMismatch);

    let disjoint_preds = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space EvenPred(point<Team> team) { axis unsigned slot ∈ [0, 1, 2, 3] with slot % 2 ≡ 0 }
space OddPred(point<Team> team) { axis unsigned slot ∈ [0, 1, 2, 3] with slot % 2 ≡ 1 }
fn bad(point<Team> a, point<EvenPred(a)> p) → point<OddPred(a)> {
    return p
}
"#,
    );
    expect_error_diag(&disjoint_preds, DiagnosticId::ReturnTypeMismatch);

    let size_mismatch = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space Worker<size N>(point<Team> team) { axis unsigned slot ∈ exclusive N }
fn bad(point<Team> a, point<Worker<size 4>(a)> p) → point<Worker<size 8>(a)> {
    return p
}
"#,
    );
    expect_error_diag(&size_mismatch, DiagnosticId::ReturnTypeMismatch);
}

#[test]
fn dependent_family_accepts_same_witness_and_rejects_distinct_or_shadowed_witnesses() {
    analyze_ok_en(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space DisjointSlots(point<Team> team) {
    axis unsigned slot ∈ exclusive 4
    with (team.id ≡ 0 and slot ≺ 2) or (team.id ≡ 1 and slot ≽ 2)
}
fn same_team(point<Team> a, point<DisjointSlots(a)> p) → point<DisjointSlots(a)> {
    return p
}
fn renamed_binder(point<Team> grp, point<DisjointSlots(grp)> p) → point<DisjointSlots(grp)> {
    return p
}
"#,
    );

    let diff_teams = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space DisjointSlots(point<Team> team) {
    axis unsigned slot ∈ exclusive 4
    with (team.id ≡ 0 and slot ≺ 2) or (team.id ≡ 1 and slot ≽ 2)
}
fn bad(point<Team> a, point<Team> b, point<DisjointSlots(a)> p) → point<DisjointSlots(b)> {
    return p
}
"#,
    );
    expect_error_diag(&diff_teams, DiagnosticId::ReturnTypeMismatch);

    let shadowed_spelling = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space DisjointSlots(point<Team> team) {
    axis unsigned slot ∈ exclusive 4
    with (team.id ≡ 0 and slot ≺ 2) or (team.id ≡ 1 and slot ≽ 2)
}
fn bad(point<Team> team, point<DisjointSlots(team)> a) → void {
    if true {
        let point<Team> team ← Team[1]
        let point<DisjointSlots(team)> b ← a
    }
}
"#,
    );
    expect_error_diag(
        &shadowed_spelling,
        DiagnosticId::InitializerAnnotationMismatch,
    );
}

#[test]
fn wrong_input_domain_and_mutable_witness_and_unrelated_ordinals_reject() {
    let wrong_domain = analyze_en(
        r#"
space TeamA { axis unsigned id ∈ exclusive 2 }
space TeamB { axis unsigned id ∈ exclusive 2 }
space Worker<size N>(point<TeamA> team) { axis unsigned slot ∈ exclusive N }
fn bad(point<TeamB> other, point<Worker<size 4>(other)> p) → void {}
"#,
    );
    expect_error_diag(&wrong_domain, DiagnosticId::SpaceFamilyWitnessMismatch);

    let unrelated_ordinals = analyze_en(
        r#"
space TeamA { axis unsigned id ∈ exclusive 2 }
space TeamB { axis unsigned id ∈ exclusive 2 }
fn bad() → point<TeamB> {
    let point<TeamA> a ← TeamA[0]
    return a
}
"#,
    );
    expect_error_diag(&unrelated_ordinals, DiagnosticId::ReturnTypeMismatch);

    let mutable_witness = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space Worker<size N>(point<Team> team) { axis unsigned slot ∈ exclusive N }
fn bad(mut point<Team> team) → void {
    let point<Worker<size 4>(team)> p
}
"#,
    );
    expect_error_diag(&mutable_witness, DiagnosticId::SpaceFamilyWitnessMismatch);
}

#[test]
fn local_witness_escape_is_rejected() {
    let escape_return = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space ConstantSlots(point<Team> team) { axis unsigned slot ∈ exclusive 4 }
fn escape(point<Team> outer, point<ConstantSlots(outer)> seed) → point<ConstantSlots(outer)> {
    let point<Team> local ← Team[0]
    let point<ConstantSlots(local)> p ← seed
    return p
}
"#,
    );
    expect_error_diag(&escape_return, DiagnosticId::SpaceFamilyWitnessEscape);

    let escape_block = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space ConstantSlots(point<Team> team) { axis unsigned slot ∈ exclusive 4 }
fn escape(point<Team> outer, point<ConstantSlots(outer)> seed) → void {
    mut point<ConstantSlots(outer)> saved ← seed
    if true {
        let point<Team> local ← Team[0]
        let point<ConstantSlots(local)> p ← seed
        saved ← p
    }
}
"#,
    );
    expect_error_diag(&escape_block, DiagnosticId::SpaceFamilyWitnessEscape);

    analyze_ok_en(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space DisjointSlots(point<Team> team) {
    axis unsigned slot ∈ exclusive 4
    with (team.id ≡ 0 and slot ≺ 2) or (team.id ≡ 1 and slot ≽ 2)
}
fn caller_owned(point<Team> team, point<DisjointSlots(team)> p) → point<DisjointSlots(team)> {
    return p
}
"#,
    );
}

#[test]
fn partial_family_and_live_point_refusals_remain_enforced() {
    let partial = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space Worker<size N>(point<Team> team) { axis unsigned slot ∈ exclusive N }
space Staff = Worker<size 8>
fn bad(point<Staff> w) → void {}
"#,
    );
    expect_error_diag(&partial, DiagnosticId::SpaceFamilyPartial);

    let live = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space Worker<size N>(point<Team> team) { axis unsigned slot ∈ exclusive N }
space Staff = Worker<size 8>
fn bad(point<Team> team, point<Staff(team)> w) → unsigned {
    return w.ordinal()
}
"#,
    );
    expect_error_diag(&live, DiagnosticId::SpaceFamilyLiveUnsupported);
}
