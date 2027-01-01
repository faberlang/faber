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

#[test]
fn generic_space_and_point_queries_match_concrete_domains_and_refuse_positional_placeholders() {
    // Compare concrete and generic queries across:
    // (1) an ordinary point/space (`Team`),
    // (2) a filtered subdomain (`Senior`), and
    // (3) finite mappings (`Logic = Bit → Bit`, wide `Register = Address → Bit`).
    let fixture = analyze_ok_en(
        r#"
space Team {
    axis unsigned id ∈ [10, 20, 30]
    fn members() → unsigned ∴ id + 1
}
space Senior = Team { without id ≡ 20 }
space Bit { axis bool value ∈ [false, true] }
space Logic = Bit → Bit
space Address { axis size i ∈ 0 ‥ 1024 }
space Register = Address → Bit

fn space_len<space S>() → inf { return S.length() }
fn space_cap<space S>() → inf { return S.capacity() }
fn space_ord<space S>(point<S> p) → inf { return S.ordinal(p) }
fn space_at<space S>(signed i) → point<S> { return S[i] }
fn space_point_ord<space S>(point<S> p) → inf { return p.ordinal() }
fn point_ord<point P>(P p) → inf { return p.ordinal() }

# Distinct numeric generic controls remain unaffected.
fn float_abs<float F>(F x) → F { return x.abs() }
fn int_abs<signed I>(I x) → I { return x.abs() }

# Concrete receiver still resolves its own user-defined `members()` method.
fn concrete_members(point<Team> t) → unsigned { return t.members() }

fn compare_all(
    point<Team> t,
    point<Senior> s,
    point<Logic> f,
    point<Register> r
) → void {
    # Concrete queries
    let signed tlc ← Team.length()
    let signed tcc ← Team.capacity()
    let signed toc ← Team.ordinal(t)
    let signed tpoc ← t.ordinal()
    let signed trc ← Team.rank()
    let list<signed, [1]> tsc ← Team.shape()
    let list<signed, [1]> tic ← Team.indices(t)
    let list<signed, [1]> tpic ← t.indices()
    let unsigned tmem ← concrete_members(t)

    let signed slc ← Senior.length()
    let signed scc ← Senior.capacity()
    let signed soc ← Senior.ordinal(s)
    let signed spoc ← s.ordinal()
    let list<signed, [1]> sic ← Senior.indices(s)
    let list<signed, [1]> spic ← s.indices()
    let signed ssup ← Team.ordinal(s)

    let signed flc ← Logic.length()
    let signed fcc ← Logic.capacity()
    let signed foc ← Logic.ordinal(f)
    let signed fpoc ← f.ordinal()
    let unsigned[1025] rlc ← Register.length()
    let unsigned[1025] rcc ← Register.capacity()
    let unsigned[1024] roc ← Register.ordinal(r)
    let unsigned[1024] rpoc ← r.ordinal()

    # Generic `space S` and `point P` queries (explicit & inferred `point P`)
    let inf tlg ← space_len<Team>()
    let inf tcg ← space_cap<Team>()
    let inf tog ← space_ord<Team>(t)
    let point<Team> tat ← space_at<Team>(0)
    let inf tpog ← space_point_ord<Team>(t)
    let inf tpg ← point_ord<point<Team>>(t)
    let inf tpi ← point_ord(t)

    let inf slg ← space_len<Senior>()
    let inf scg ← space_cap<Senior>()
    let inf sog ← space_ord<Senior>(s)
    let point<Senior> sat ← space_at<Senior>(1)
    let inf spog ← space_point_ord<Senior>(s)
    let inf spg ← point_ord<point<Senior>>(s)
    let inf spi ← point_ord(s)
    let inf ssupg ← space_ord<Team>(s)

    let inf flg ← space_len<Logic>()
    let inf fcg ← space_cap<Logic>()
    let inf fog ← space_ord<Logic>(f)
    let point<Logic> fat ← space_at<Logic>(2)
    let inf fpog ← space_point_ord<Logic>(f)
    let inf fpg ← point_ord<point<Logic>>(f)
    let inf fpi ← point_ord(f)

    let inf rlg ← space_len<Register>()
    let inf rcg ← space_cap<Register>()
    let inf rog ← space_ord<Register>(r)
    let point<Register> rat ← space_at<Register>(0)
    let inf rpog ← space_point_ord<Register>(r)
    let inf rpg ← point_ord<point<Register>>(r)
    let inf rpi ← point_ord(r)

    # Numeric generic controls
    let f32 fa ← float_abs<f32>(-1.5)
    let i32 ia ← int_abs<i32>(-3)
}
"#,
    );

    // Every generic query function returns `inf` (never silently narrowed to `i64`).
    let hir = fixture.result.hir.as_ref().expect("hir");
    for name in [
        "space_len",
        "space_cap",
        "space_ord",
        "space_point_ord",
        "point_ord",
    ] {
        let func = hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                radix_hir::HirItemKind::Function(f) if fixture.interner.resolve(f.name) == name => {
                    Some(f)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing function {name}"));
        let ret_ty = func.ret_ty.expect("return type");
        assert!(
            matches!(
                fixture.result.types.get(ret_ty),
                radix_types::Type::SizedNumeric(
                    radix_types::Primitive::Int,
                    radix_types::NumericWidth::Inf
                )
            ),
            "{name} must return inf, got {:?}",
            fixture.result.types.get(ret_ty)
        );
    }

    // Verify canonical intrinsic rewriting matches concrete forms (`longitudo`, `capacitas`, `ordinalis`).
    let mut seen_methods = std::collections::BTreeSet::new();
    for item in &hir.items {
        if let radix_hir::HirItemKind::Function(func) = &item.kind
            && matches!(
                fixture.interner.resolve(func.name),
                "space_len" | "space_cap" | "space_ord" | "space_point_ord" | "point_ord"
            )
            && let Some(body) = &func.body
            && let Some(radix_hir::HirStatementKind::Return(Some(expr))) =
                body.statements.first().map(|s| &s.kind)
            && let radix_hir::HirExpressionKind::MethodCall(_, method, ..) = &expr.kind
        {
            seen_methods.insert((
                fixture.interner.resolve(func.name).to_owned(),
                fixture.interner.resolve(*method).to_owned(),
            ));
        }
    }
    assert_eq!(
        seen_methods,
        [
            ("space_len", "longitudo"),
            ("space_cap", "capacitas"),
            ("space_ord", "ordinalis"),
            ("space_point_ord", "ordinalis"),
            ("point_ord", "ordinalis"),
        ]
        .into_iter()
        .map(|(f, m)| (f.to_owned(), m.to_owned()))
        .collect(),
        "generic queries must canonicalize to the exact same intrinsic identities as concrete forms"
    );

    // Unsupported positional queries on unconstrained `space S` / `point P` must fail
    // without acquiring a placeholder list/shape type.
    for (label, body) in [
        (
            "space_rank",
            "fn bad<space S>() → signed { return S.rank() }",
        ),
        (
            "space_shape",
            "fn bad<space S>() → list<signed> { return S.shape() }",
        ),
        (
            "space_indices",
            "fn bad<space S>(point<S> p) → list<signed> { return S.indices(p) }",
        ),
        (
            "space_point_indices",
            "fn bad<space S>(point<S> p) → list<signed> { return p.indices() }",
        ),
        (
            "point_param_indices",
            "fn bad<point P>(P p) → list<signed> { return p.indices() }",
        ),
    ] {
        let rejected = analyze_en(body);
        expect_error_diag(&rejected, DiagnosticId::UnknownMethod);
        if let Some(hir) = &rejected.result.hir {
            for item in &hir.items {
                if let radix_hir::HirItemKind::Function(func) = &item.kind
                    && rejected.interner.resolve(func.name) == "bad"
                    && let Some(block) = &func.body
                    && let Some(radix_hir::HirStatementKind::Return(Some(expr))) =
                        block.statements.first().map(|s| &s.kind)
                {
                    let ty = expr.ty.expect("expr ty");
                    assert!(
                        matches!(rejected.result.types.get(ty), radix_types::Type::Error),
                        "{label}: unsupported positional query must not acquire a placeholder shape, got {:?}",
                        rejected.result.types.get(ty)
                    );
                }
            }
        }
    }

    // Concrete mapping positional queries still refuse with SpaceMappingNotImplemented (E2039).
    for (label, body) in [
        ("map_rank", "fn bad() → signed { return Logic.rank() }"),
        (
            "map_shape",
            "fn bad() → list<signed> { return Logic.shape() }",
        ),
        (
            "map_indices",
            "fn bad(point<Logic> f) → list<signed> { return Logic.indices(f) }",
        ),
        (
            "map_point_indices",
            "fn bad(point<Logic> f) → list<signed> { return f.indices() }",
        ),
    ] {
        let rejected = analyze_en(&format!(
            "space Bit {{ axis bool value ∈ [false, true] }}\nspace Logic = Bit → Bit\n{body}"
        ));
        assert!(
            rejected
                .result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::SpaceMappingNotImplemented)),
            "{label}: expected SpaceMappingNotImplemented, got {:?}",
            rejected.result.diagnostics
        );
    }

    // Numeric generic refusal stays unchanged (unsigned U refuses negated()).
    let unsigned_neg = analyze_en("fn bad<unsigned U>(U x) → U { return x.negated() }");
    expect_error_diag(&unsigned_neg, DiagnosticId::UnknownMethod);
}

#[test]
fn unconstrained_point_param_does_not_confer_user_methods_and_rejects_kind_swaps() {
    let prefix = r#"
space Team {
    axis unsigned id ∈ [10, 20, 30]
    fn members() → unsigned ∴ id + 1
}
space Other {
    axis unsigned id ∈ [10, 20, 30]
}
fn space_ord<space S>(point<S> p) → inf { return S.ordinal(p) }
fn point_ord<point P>(P p) → inf { return p.ordinal() }
"#;

    // Concrete receiver resolves its own user-defined `members()` method.
    analyze_ok_en(&format!(
        "{prefix}\nfn ok(point<Team> t) → unsigned {{ return t.members() }}"
    ));

    // Unconstrained `point P` and `point<S>` do NOT confer user-defined `members()`.
    for (label, body) in [
        (
            "point_param_members",
            "fn bad<point P>(P p) → unsigned { return p.members() }",
        ),
        (
            "space_point_members",
            "fn bad<space S>(point<S> p) → unsigned { return p.members() }",
        ),
    ] {
        let rejected = analyze_en(&format!("{prefix}\n{body}"));
        assert!(
            rejected
                .result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::UnknownMethod)),
            "{label}: expected UnknownMethod, got {:?}",
            rejected.result.diagnostics
        );
    }

    // Independent `space S` and `point P` have no implicit link.
    let unlinked = analyze_en(&format!(
        "{prefix}\nfn bad<space S, point P>(P p) → inf {{ return S.ordinal(p) }}"
    ));
    expect_error_diag(&unlinked, DiagnosticId::SemanticArgumentTypeMismatch);

    // Call-site domain mismatch is rejected.
    let wrong_domain = analyze_en(&format!(
        "{prefix}\nfn bad(point<Other> o) → inf {{ return space_ord<Team>(o) }}"
    ));
    expect_error_diag(&wrong_domain, DiagnosticId::SemanticArgumentTypeMismatch);

    // Swapped kinds and non-point witnesses are rejected.
    for (label, body) in [
        (
            "point_in_space_slot",
            "fn bad(point<Team> t) → inf { return space_ord<point<Team>>(t) }",
        ),
        (
            "space_in_point_slot",
            "fn bad(point<Team> t) → inf { return point_ord<Team>(t) }",
        ),
        (
            "non_point_explicit",
            "fn bad() → inf { return point_ord<signed>(1) }",
        ),
        (
            "non_point_inferred",
            "fn bad() → inf { return point_ord(1) }",
        ),
    ] {
        let rejected = analyze_en(&format!("{prefix}\n{body}"));
        assert!(
            rejected
                .result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::GenericArgumentKindMismatch)),
            "{label}: expected GenericArgumentKindMismatch, got {:?}",
            rejected.result.diagnostics
        );
    }

    // Latin locale parity for generic `spatium S` and `punctum P` queries.
    let la_fixture = super::test_support::analyze_ok_la(
        r#"
spatium Turma {
    axis insignatus id ∈ [10, 20, 30]
    functio socii() → insignatus ∴ id + 1
}
functio longitudo_spat<spatium S>() → inf { redde S.longitudo() }
functio capacitas_spat<spatium S>() → inf { redde S.capacitas() }
functio ordinalis_spat<spatium S>(punctum<S> p) → inf { redde S.ordinalis(p) }
functio ordinalis_punct<punctum P>(P p) → inf { redde p.ordinalis() }
functio utere(punctum<Turma> t) → vacuum {
    sit inf ll ← longitudo_spat<Turma>()
    sit inf cc ← capacitas_spat<Turma>()
    sit inf o1 ← ordinalis_spat<Turma>(t)
    sit inf o2 ← ordinalis_punct<punctum<Turma>>(t)
    sit insignatus mm ← t.socii()
}
"#,
    );
    assert!(la_fixture.success(), "{:?}", la_fixture.result.diagnostics);
}

#[test]
fn imported_partial_family_alias_rejected_as_point_domain() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceGenericParam, InterfaceLibraryIdentity,
        InterfaceSpaceExport, InterfaceSpaceValueParam, snapshot_interface_type_with_params,
        snapshot_space_domain_with_identity, snapshot_space_family_with_identity,
    };
    use crate::passes::visibility_annotation::VisibilityTier;
    use crate::test_support::analyze_source_with_import_contract_la;
    use radix_hir::HirItemKind;
    use std::collections::BTreeMap;

    let identity = InterfaceLibraryIdentity {
        provider: "test".to_owned(),
        package: Some("fam".to_owned()),
        module_path: vec!["fam".to_owned()],
    };
    let producer = super::test_support::analyze_ok_la(
        r#"
spatium Turma { axis insignatus id ∈ ante 2 }
spatium Opifex<magnitudo N>(punctum<Turma> turma) { axis insignatus locus ∈ ante N }
spatium Grex = Opifex<magnitudo 8>
"#,
    );
    let mut iface = FileInterface::new().with_identity(identity.clone());
    let types = &producer.result.types;
    let resolver = &producer.result.resolver;
    for item in &producer.result.hir.as_ref().unwrap().items {
        let HirItemKind::Space(space) = &item.kind else {
            continue;
        };
        let name = producer.interner.resolve(space.name).to_owned();
        let domain = types.space_domain(item.def_id).map(|spec| {
            snapshot_space_domain_with_identity(
                spec,
                types,
                &producer.interner,
                resolver,
                Some(&identity),
            )
            .unwrap()
        });
        let space_param_defs: Vec<_> = space.type_params.iter().map(|p| p.def_id).collect();
        let value_params = space
            .value_params
            .iter()
            .map(|vp| InterfaceSpaceValueParam {
                name: producer.interner.resolve(vp.name).to_owned(),
                ty: snapshot_interface_type_with_params(
                    vp.ty,
                    types,
                    &producer.interner,
                    resolver,
                    Some(&identity),
                    &space_param_defs,
                )
                .unwrap(),
                used: types
                    .space_family(item.def_id)
                    .and_then(|fam| fam.value_params.iter().find(|p| p.def_id == vp.def_id))
                    .is_some_and(|p| p.used),
            })
            .collect();
        let family = types.space_family(item.def_id).map(|spec| {
            snapshot_space_family_with_identity(
                spec,
                types,
                &producer.interner,
                resolver,
                Some(&identity),
            )
            .unwrap()
        });
        let params = space
            .type_params
            .iter()
            .map(|tp| InterfaceGenericParam::new(producer.interner.resolve(tp.name), tp.kind))
            .collect();
        iface.insert(FileExport {
            name: name.clone(),
            kind: FileExportKind::Space(InterfaceSpaceExport {
                name,
                params,
                witness_kinds: space.witness_kinds.clone(),
                value_params,
                axes: vec![],
                methods: vec![],
                is_derived: space.derived.is_some(),
                domain,
                mapping: None,
                relation: None,
                family,
                binder: None,
            }),
        });
    }

    let exports = BTreeMap::from([(
        "g".to_owned(),
        BTreeMap::from([
            ("Turma".to_owned(), VisibilityTier::Public),
            ("Opifex".to_owned(), VisibilityTier::Public),
            ("Grex".to_owned(), VisibilityTier::Public),
        ]),
    )]);
    let interfaces = BTreeMap::from([("g".to_owned(), iface)]);

    for shape in [
        "g.Grex",
        "g.Grex × g.Turma",
        "g.Grex → g.Turma",
        "g.Grex { cum verum }",
    ] {
        let consumer = analyze_source_with_import_contract_la(
            &format!("importa ex \"./fam\" g\nfunctio mala(punctum<{shape}> w) → vacuum {{}}\n"),
            exports.clone(),
            interfaces.clone(),
        );
        expect_error_diag(&consumer, DiagnosticId::SpaceFamilyPartial);
    }

    let applied = analyze_source_with_import_contract_la(
        "importa ex \"./fam\" g\nfunctio bona(punctum<g.Turma> turma, punctum<g.Grex(turma)> w) → vacuum {}\n",
        exports,
        interfaces,
    );
    assert!(applied.success(), "{:?}", applied.result.diagnostics);
}
