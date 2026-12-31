//! Typechecking, Revised Ruling 8 fiber identity, and bounded count tests for
//! dependent sums (`∑`) and dependent products / sections (`∏`) (`#4425`).

use radix_diagnostics::DiagnosticId;
use radix_hir::HirItemKind;
use radix_types::space_count::SpaceCount;
use radix_types::space_expr::{SpaceExprArena, SpaceMemberCount};
use radix_types::space_mapping::{
    MappingCountError, MappingNumericError, member_count, numeric_count,
};
use radix_types::{DefId, SpaceRef};

use super::test_support::{AnalyzedFixture, analyze_source_with_config};
use crate::PassConfig;
use crate::locale::LocalePack;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("workspace en locale pack")
}

fn la_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
        .expect("workspace la locale pack")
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

fn analyze_ok_la(source: &str) -> AnalyzedFixture {
    let mut config = PassConfig::for_checking();
    config.locale_pack = Some(la_pack());
    let fixture = analyze_source_with_config(source, config);
    assert!(
        fixture.success(),
        "expected Latin source to analyze cleanly, got diagnostics: {:?}",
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
            .any(|diag| diag.is_error() && diag.diagnostic_id == Some(expected)),
        "expected diagnostic {expected:?}, got: {:?}",
        fixture.result.diagnostics
    );
}

fn space_def_id(fixture: &AnalyzedFixture, name: &str) -> DefId {
    fixture
        .hir
        .as_ref()
        .expect("hir")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(space) if fixture.interner.resolve(space.name) == name => {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("space `{name}` not found in HIR"))
}

fn count_space(
    fixture: &mut AnalyzedFixture,
    name: &str,
) -> Result<SpaceCount, MappingNumericError> {
    let id = space_def_id(fixture, name);
    numeric_count(&SpaceRef::Named(id), &mut fixture.result.types)
}

#[test]
fn dependent_sum_and_product_counts_234_empty_204_singleton_and_constant() {
    let mut fixture = analyze_ok_en(
        r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Empty { axis unsigned id ∈ exclusive 0 }
space Slot { axis unsigned s ∈ exclusive 4 }

space Roster234(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
    without t.id ≡ 1 and slot ≽ 3
}
space Sum234 = ∑ t ∈ Team { Roster234(t) }
space Prod234 = ∏ t ∈ Team { Roster234(t) }

space EmptyRoster(point<Empty> t) {
    axis unsigned slot ∈ exclusive 4
}
space EmptySum = ∑ t ∈ Empty { EmptyRoster(t) }
space EmptyProd = ∏ t ∈ Empty { EmptyRoster(t) }

space FilteredEmpty {
    axis unsigned id ∈ exclusive 2
    without id ≽ 0
}
space FilteredEmptyRoster(point<FilteredEmpty> t) {
    axis unsigned slot ∈ exclusive 4
}
space FilteredEmptySum = ∑ t ∈ FilteredEmpty { FilteredEmptyRoster(t) }
space FilteredEmptyProd = ∏ t ∈ FilteredEmpty { FilteredEmptyRoster(t) }

space Roster204(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
    without t.id ≡ 1
}
space Sum204 = ∑ t ∈ Team { Roster204(t) }
space Prod204 = ∏ t ∈ Team { Roster204(t) }

space Single(point<Team> t) {
    axis unsigned slot ∈ exclusive 1
}
space SumSingle = ∑ t ∈ Team { Single(t) }
space ProdSingle = ∏ t ∈ Team { Single(t) }

space ConstFamily(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
}
space ConstSpaceSum = ∑ t ∈ Team { Slot }
space ConstSpaceProd = ∏ t ∈ Team { Slot }
space ConstFamSum = ∑ t ∈ Team { ConstFamily(t) }
space ConstFamProd = ∏ t ∈ Team { ConstFamily(t) }

fn check_lengths() → void {
    let signed s1 ← Sum234.length()
    let signed p1 ← Prod234.length()
    let signed s2 ← EmptySum.length()
    let signed p2 ← EmptyProd.length()
    let signed s3 ← Sum204.length()
    let signed p3 ← Prod204.length()
    let signed s4 ← SumSingle.length()
    let signed p4 ← ProdSingle.length()
    let signed s5 ← ConstFamSum.length()
    let signed p5 ← ConstFamProd.length()
}
"#,
    );

    assert_eq!(count_space(&mut fixture, "Sum234"), Ok(SpaceCount::from(9)));
    assert_eq!(
        count_space(&mut fixture, "Prod234"),
        Ok(SpaceCount::from(24))
    );
    assert_eq!(count_space(&mut fixture, "EmptySum"), Ok(SpaceCount::ZERO));
    assert_eq!(count_space(&mut fixture, "EmptyProd"), Ok(SpaceCount::ONE));
    assert_eq!(
        count_space(&mut fixture, "FilteredEmptySum"),
        Ok(SpaceCount::ZERO)
    );
    assert_eq!(
        count_space(&mut fixture, "FilteredEmptyProd"),
        Ok(SpaceCount::ONE)
    );
    assert_eq!(count_space(&mut fixture, "Sum204"), Ok(SpaceCount::from(6)));
    assert_eq!(count_space(&mut fixture, "Prod204"), Ok(SpaceCount::ZERO));
    assert_eq!(
        count_space(&mut fixture, "SumSingle"),
        Ok(SpaceCount::from(3))
    );
    assert_eq!(count_space(&mut fixture, "ProdSingle"), Ok(SpaceCount::ONE));
    assert_eq!(
        count_space(&mut fixture, "ConstSpaceSum"),
        Ok(SpaceCount::from(12))
    );
    assert_eq!(
        count_space(&mut fixture, "ConstSpaceProd"),
        Ok(SpaceCount::from(64))
    );
    assert_eq!(
        count_space(&mut fixture, "ConstFamSum"),
        Ok(SpaceCount::from(12))
    );
    assert_eq!(
        count_space(&mut fixture, "ConstFamProd"),
        Ok(SpaceCount::from(64))
    );
}

#[test]
fn unaffordable_dependent_and_constant_counts_stay_factored_or_report_budget() {
    let mut fixture = analyze_ok_en(
        r#"
space Big { axis size i ∈ exclusive 1000000 }
space Bit { axis bool b ∈ [false, true] }
space BigDep(point<Big> t) {
    axis unsigned slot ∈ exclusive 4
    with slot ≺ t.i
}
space UnaffordableDepSum = ∑ t ∈ Big { BigDep(t) }
space UnaffordableDepProd = ∏ t ∈ Big { BigDep(t) }
space HugeConstProd = ∏ t ∈ Big { Bit }
"#,
    );

    let dep_sum_id = space_def_id(&fixture, "UnaffordableDepSum");
    let dep_prod_id = space_def_id(&fixture, "UnaffordableDepProd");
    let mut arena = SpaceExprArena::default();
    assert_eq!(
        member_count(
            &SpaceRef::Named(dep_sum_id),
            &mut fixture.result.types,
            &mut arena
        ),
        Err(MappingCountError::BudgetExceeded)
    );
    assert_eq!(
        member_count(
            &SpaceRef::Named(dep_prod_id),
            &mut fixture.result.types,
            &mut arena
        ),
        Err(MappingCountError::BudgetExceeded)
    );
    assert_eq!(
        count_space(&mut fixture, "UnaffordableDepSum"),
        Err(MappingNumericError::BudgetExceeded)
    );
    assert_eq!(
        count_space(&mut fixture, "UnaffordableDepProd"),
        Err(MappingNumericError::BudgetExceeded)
    );

    // Constant product stays factored as (2 ^ 1000000) without allocating.
    let huge_const_id = space_def_id(&fixture, "HugeConstProd");
    let mut arena = SpaceExprArena::default();
    let Ok(Some(SpaceMemberCount::Exact(expr))) = member_count(
        &SpaceRef::Named(huge_const_id),
        &mut fixture.result.types,
        &mut arena,
    ) else {
        panic!("expected factored exact count for HugeConstProd");
    };
    assert_eq!(arena.render(expr, 64).unwrap(), "(2 ^ 1000000)");
    assert_eq!(
        count_space(&mut fixture, "HugeConstProd"),
        Err(MappingNumericError::BudgetExceeded)
    );

    let length_budget_err = analyze_en(
        r#"
space Big { axis size i ∈ exclusive 1000000 }
space BigDep(point<Big> t) {
    axis unsigned slot ∈ exclusive 4
    with slot ≺ t.i
}
space UnaffordableDepSum = ∑ t ∈ Big { BigDep(t) }
fn bad() → signed { return UnaffordableDepSum.length() }
"#,
    );
    expect_error_diag(&length_budget_err, DiagnosticId::SpaceCountBudgetExceeded);
}

#[test]
fn section_application_checks_required_fiber_and_ruling_8_equivalence() {
    analyze_ok_en(
        r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Slot { axis unsigned s ∈ exclusive 4 }
space Roster(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
    without t.id ≡ 1 and slot ≽ 3
}
space ConstantSlots(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
}
space Schedules = ∏ t ∈ Team { Roster(t) }
space ConstSchedules = ∏ t ∈ Team { ConstantSlots(t) }
space ConstSpaceSchedules = ∏ t ∈ Team { Slot }

fn pick_matching(point<Team> t, point<Schedules> s) → point<Roster(t)> {
    return s(t)
}
fn pick_constant_family(point<Team> a, point<Team> b, point<ConstSchedules> s) → point<ConstantSlots(b)> {
    return s(a)
}
fn pick_constant_space(point<Team> t, point<ConstSpaceSchedules> s) → point<Slot> {
    return s(t)
}
"#,
    );

    // Reject applying a section at `a` when required return type is fiber at `b`.
    let wrong_tag = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Roster(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
}
space Schedules = ∏ t ∈ Team { Roster(t) }
fn bad(point<Team> a, point<Team> b, point<Schedules> s) → point<Roster(b)> {
    return s(a)
}
"#,
    );
    expect_error_diag(&wrong_tag, DiagnosticId::ReturnTypeMismatch);

    // Equal cardinality (2 vs 2) disjoint fibers are NOT interchangeable (Revised Ruling 8).
    let disjoint_equal_card = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 2 }
space DisjointSlots(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    with (t.id ≡ 0 and slot ≺ 2) or (t.id ≢ 0 and slot ≽ 2)
}
space Schedules = ∏ t ∈ Team { DisjointSlots(t) }
fn bad(point<Team> a, point<Team> b, point<Schedules> s) → point<DisjointSlots(b)> {
    return s(a)
}
"#,
    );
    expect_error_diag(&disjoint_equal_card, DiagnosticId::ReturnTypeMismatch);

    // Do NOT treat a dependent product as an unrestricted map into the disjoint union.
    let product_as_sum = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Roster(point<Team> t) { axis unsigned slot ∈ exclusive 4 }
space All = ∑ t ∈ Team { Roster(t) }
space Schedules = ∏ t ∈ Team { Roster(t) }
fn bad(point<Team> t, point<Schedules> s) → point<All> {
    return s(t)
}
"#,
    );
    expect_error_diag(&product_as_sum, DiagnosticId::ReturnTypeMismatch);

    let product_as_map = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Slot { axis unsigned slot ∈ exclusive 4 }
space Roster(point<Team> t) { axis unsigned slot ∈ exclusive 4 }
space Schedules = ∏ t ∈ Team { Roster(t) }
space PlainMap = Team → Slot
fn bad(point<Schedules> s) → point<PlainMap> {
    return s
}
"#,
    );
    expect_error_diag(&product_as_map, DiagnosticId::ReturnTypeMismatch);
}

#[test]
fn tagged_sum_projections_retain_base_tag_and_reject_ragged_queries() {
    analyze_ok_en(
        r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Roster(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
}
space ConstantSlots(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
}
space All = ∑ t ∈ Team { Roster(t) }
space ConstAll = ∑ t ∈ Team { ConstantSlots(t) }

fn get_tag(point<All> p) → point<Team> {
    return p.base
}
fn const_member_equiv(point<ConstAll> p, point<Team> other) → point<ConstantSlots(other)> {
    return p.member
}
fn same_sum_member_type(point<All> p) → bool {
    return p.base ≡ p.base
}
"#,
    );

    // Reject projecting a dependent sum member into a different base tag's fiber.
    let cross_tag = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Roster(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
}
space All = ∑ t ∈ Team { Roster(t) }
fn bad(point<All> p, point<Team> other) → point<Roster(other)> {
    return p.member
}
"#,
    );
    expect_error_diag(&cross_tag, DiagnosticId::ReturnTypeMismatch);

    // Reject calling a tagged sum point as if it were a section.
    let call_sum = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Roster(point<Team> t) { axis unsigned slot ∈ exclusive 4 }
space All = ∑ t ∈ Team { Roster(t) }
fn bad(point<Team> t, point<All> p) → void {
    p(t)
}
"#,
    );
    expect_error_diag(&call_sum, DiagnosticId::SpaceBinderLiveUnsupported);

    // Reject `.base` / `.member` on a section point.
    let field_on_product = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Roster(point<Team> t) { axis unsigned slot ∈ exclusive 4 }
space Schedules = ∏ t ∈ Team { Roster(t) }
fn bad(point<Schedules> s) → point<Team> {
    return s.base
}
"#,
    );
    expect_error_diag(&field_on_product, DiagnosticId::SpacePointUnknownAxis);

    // Reject ragged rectangular queries (no silent padding).
    for query in ["shape()", "rank()", "capacity()"] {
        let fixture = analyze_en(&format!(
            r#"
space Team {{ axis unsigned id ∈ exclusive 3 }}
space Roster(point<Team> t) {{
    axis unsigned slot ∈ exclusive 4
    without t.id ≡ 0 and slot ≽ 2
}}
space All = ∑ t ∈ Team {{ Roster(t) }}
fn bad() → void {{ All.{query} }}
"#
        ));
        expect_error_diag(&fixture, DiagnosticId::SpaceBinderLiveUnsupported);
    }

    // Reject mutating tagged sum projections.
    let assign_tag = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Roster(point<Team> t) { axis unsigned slot ∈ exclusive 4 }
space All = ∑ t ∈ Team { Roster(t) }
fn bad(mut point<All> p, point<Team> t) → void {
    p.base ← t
}
"#,
    );
    expect_error_diag(&assign_tag, DiagnosticId::SpacePointCoordinateImmutable);

    // Reject partial family alias inside binder body or domain.
    let partial_body = analyze_en(
        r#"
space Team { axis unsigned id ∈ exclusive 3 }
space Roster(point<Team> t) { axis unsigned slot ∈ exclusive 4 }
space Bad = ∑ t ∈ Team { Roster }
"#,
    );
    expect_error_diag(&partial_body, DiagnosticId::SpaceFamilyPartial);
}

#[test]
fn latin_locale_dependent_binders_count_cleanly() {
    let mut fixture = analyze_ok_la(
        r#"
spatium Team { axis insignatus id ∈ ante 3 }
spatium Roster(punctum<Team> t) {
    axis insignatus slot ∈ ante 4
    sine t.id ≡ 0 et slot ≽ 2
    sine t.id ≡ 1 et slot ≽ 3
}
spatium AllAssignments = ∑ t ∈ Team { Roster(t) }
spatium CompleteSchedules = ∏ t ∈ Team { Roster(t) }
"#,
    );
    assert_eq!(
        count_space(&mut fixture, "AllAssignments"),
        Ok(SpaceCount::from(9))
    );
    assert_eq!(
        count_space(&mut fixture, "CompleteSchedules"),
        Ok(SpaceCount::from(24))
    );
}

#[test]
fn large_filtered_fibers_exhaust_cumulative_enumeration_budget() {
    // 100 base points × filtered fiber of capacity 1000 (admitting only 1 element each):
    // charging admitted cardinality (100) would falsely succeed, whereas charging
    // enumerated candidate steps (100 × 1000 = 100_000 > EXACT_COUNT_BUDGET = 65_536)
    // must fail cleanly with BudgetExceeded.
    let mut fixture = analyze_ok_en(
        r#"
space Base100 { axis unsigned i ∈ exclusive 100 }
space SparseFiber(point<Base100> t) {
    axis unsigned slot ∈ exclusive 1000
    with slot ≡ t.i
}
space SparseSum = ∑ t ∈ Base100 { SparseFiber(t) }
space SparseProd = ∏ t ∈ Base100 { SparseFiber(t) }
"#,
    );

    for name in ["SparseSum", "SparseProd"] {
        let id = space_def_id(&fixture, name);
        let mut arena = SpaceExprArena::default();
        assert_eq!(
            member_count(&SpaceRef::Named(id), &mut fixture.result.types, &mut arena),
            Err(MappingCountError::BudgetExceeded),
            "expected BudgetExceeded for {name}"
        );
        assert_eq!(
            count_space(&mut fixture, name),
            Err(MappingNumericError::BudgetExceeded),
            "expected numeric BudgetExceeded for {name}"
        );
    }

    let length_err = analyze_en(
        r#"
space Base100 { axis unsigned i ∈ exclusive 100 }
space SparseFiber(point<Base100> t) {
    axis unsigned slot ∈ exclusive 1000
    with slot ≡ t.i
}
space SparseSum = ∑ t ∈ Base100 { SparseFiber(t) }
fn bad() → signed { return SparseSum.length() }
"#,
    );
    expect_error_diag(&length_err, DiagnosticId::SpaceCountBudgetExceeded);
}

#[test]
fn cyclic_binder_domains_in_space_refs_equal_return_false() {
    let mut types = radix_types::TypeTable::new();
    let d_a = DefId(9001);
    let d_b = DefId(9002);
    let d_c = DefId(9003);
    let d_d = DefId(9004);
    let sym = radix_lexer::Symbol(0);

    let make_binder =
        |domain: SpaceRef, body: SpaceRef, span: (u32, u32)| radix_types::SpaceBinderSpec {
            op: radix_syntax::SpaceBinderOp::Sum,
            domain,
            binder_def_id: DefId(9100),
            binder_name: sym,
            body: body.clone(),
            body_fiber: Some(radix_types::SpaceBinderFiber::Constant(body)),
            span,
        };

    // Mutually cyclic binder pair: A -> B -> A vs C -> D -> C.
    types.register_space_binder(
        d_a,
        make_binder(SpaceRef::Named(d_b), SpaceRef::Named(d_b), (1, 2)),
    );
    types.register_space_binder(
        d_b,
        make_binder(SpaceRef::Named(d_a), SpaceRef::Named(d_a), (3, 4)),
    );
    types.register_space_binder(
        d_c,
        make_binder(SpaceRef::Named(d_d), SpaceRef::Named(d_d), (5, 6)),
    );
    types.register_space_binder(
        d_d,
        make_binder(SpaceRef::Named(d_c), SpaceRef::Named(d_c), (7, 8)),
    );

    assert!(!types.space_refs_equal(&SpaceRef::Named(d_a), &SpaceRef::Named(d_c)));
    assert!(!types.space_refs_equal(&SpaceRef::Named(d_a), &SpaceRef::Named(d_b)));
    // Identical DefId remains equal via the fast path.
    assert!(types.space_refs_equal(&SpaceRef::Named(d_a), &SpaceRef::Named(d_a)));
}
