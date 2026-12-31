//! Typechecking, normalization, and evaluation tests for finite dependent space bounds
//! and cyclic/forward axis reference rejection (`#4421`).

use handroll::FxHashMap;
use radix_diagnostics::DiagnosticId;
use radix_hir::HirItemKind;
use radix_types::{
    DefId, DependentSpaceSpec, SpaceAxisValue, SpaceCardinality, SpaceDependentEvalError,
    SpacePointValue, SpaceRef,
};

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

fn expect_error_diag_at_snippet(
    fixture: &AnalyzedFixture,
    source: &str,
    expected: DiagnosticId,
    snippet: &str,
) {
    let expected_start = source
        .rfind(snippet)
        .unwrap_or_else(|| panic!("snippet {snippet:?} not found in source:\n{source}"))
        as u32;
    let expected_end = expected_start + snippet.len() as u32;
    let matching: Vec<_> = fixture
        .result
        .diagnostics
        .iter()
        .filter(|diag| diag.is_error() && diag.diagnostic_id == Some(expected))
        .collect();
    assert!(
        matching
            .iter()
            .any(|diag| diag.span.start == expected_start && diag.span.end == expected_end),
        "expected {expected:?} at {expected_start}..{expected_end} ({snippet:?}), got diagnostics: {:?}",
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

fn family_dep_spec(fixture: &AnalyzedFixture, name: &str) -> (DefId, DependentSpaceSpec) {
    let id = space_def_id(fixture, name);
    let spec = fixture
        .result
        .types
        .space_family(id)
        .and_then(|fam| fam.dependent_domain.clone())
        .unwrap_or_else(|| panic!("dependent_domain missing for family `{name}`"));
    (id, spec)
}

fn nonfamily_dep_spec(fixture: &AnalyzedFixture, name: &str) -> (DefId, DependentSpaceSpec) {
    let id = space_def_id(fixture, name);
    let spec = fixture
        .result
        .types
        .space_dependent_domain(id)
        .cloned()
        .unwrap_or_else(|| panic!("space_dependent_domain missing for `{name}`"));
    (id, spec)
}

fn value_param_def_id(fixture: &AnalyzedFixture, space_name: &str, param_name: &str) -> DefId {
    fixture
        .hir
        .as_ref()
        .expect("hir")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(space) if fixture.interner.resolve(space.name) == space_name => {
                space.value_params.iter().find_map(|p| {
                    (fixture.interner.resolve(p.name) == param_name).then_some(p.def_id)
                })
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("param `{param_name}` not found on `{space_name}`"))
}

#[test]
fn filtered_envelope_and_direct_extent_match_m8_for_n10_n2_and_zero() {
    let mut fixture = analyze_ok_en(
        r#"
space FilteredSlots(unsigned n) {
    axis unsigned slot ∈ exclusive 8
    with slot ≺ n
}
space DirectSlots(unsigned n) {
    axis unsigned slot ∈ exclusive n
}
space Window<size M>(unsigned n) {
    axis unsigned slot ∈ exclusive M
    with slot ≺ n
}
space Window8 = Window<size 8>
"#,
    );

    let (_, filtered) = family_dep_spec(&fixture, "FilteredSlots");
    let (_, direct) = family_dep_spec(&fixture, "DirectSlots");
    let (_, window8) = family_dep_spec(&fixture, "Window8");
    let filtered_n = value_param_def_id(&fixture, "FilteredSlots", "n");
    let direct_n = value_param_def_id(&fixture, "DirectSlots", "n");
    let window_n = value_param_def_id(&fixture, "Window", "n");

    assert_eq!(filtered.value_param_deps, vec![filtered_n]);
    assert_eq!(direct.value_param_deps, vec![direct_n]);
    assert_eq!(window8.value_param_deps, vec![window_n]);

    // Fixed M = 8 filtered by index < n vs direct extent n across n = 10, 2, 0.
    for (n, filt_cap, filt_len, dir_cap, dir_len) in [
        (10_i128, 8_u128, 8_u128, 10_u128, 10_u128),
        (2, 8, 2, 2, 2),
        (0, 8, 0, 0, 0),
    ] {
        let mut f_env = FxHashMap::default();
        f_env.insert(filtered_n, SpaceAxisValue::Int(n));
        let f_metrics = filtered
            .metrics_with_values(&f_env, &mut fixture.result.types)
            .expect("filtered metrics");
        assert_eq!(f_metrics.capacity.and_then(|c| c.to_u128()), Some(filt_cap));
        assert_eq!(
            f_metrics.cardinality,
            SpaceCardinality::Exact(filt_len.into())
        );

        let mut w_env = FxHashMap::default();
        w_env.insert(window_n, SpaceAxisValue::Int(n));
        let w_metrics = window8
            .metrics_with_values(&w_env, &mut fixture.result.types)
            .expect("window8 metrics");
        assert_eq!(w_metrics.capacity.and_then(|c| c.to_u128()), Some(filt_cap));
        assert_eq!(
            w_metrics.cardinality,
            SpaceCardinality::Exact(filt_len.into())
        );

        let mut d_env = FxHashMap::default();
        d_env.insert(direct_n, SpaceAxisValue::Int(n));
        let d_metrics = direct
            .metrics_with_values(&d_env, &mut fixture.result.types)
            .expect("direct metrics");
        assert_eq!(d_metrics.capacity.and_then(|c| c.to_u128()), Some(dir_cap));
        assert_eq!(
            d_metrics.cardinality,
            SpaceCardinality::Exact(dir_len.into())
        );
    }

    // Invalid application values are still rejected at instantiation.
    let mut neg_env = FxHashMap::default();
    neg_env.insert(direct_n, SpaceAxisValue::Int(-1));
    assert_eq!(
        direct.instantiate(&neg_env, &mut fixture.result.types),
        Err(SpaceDependentEvalError::NegativeBound(-1))
    );
    let empty_env = FxHashMap::default();
    assert_eq!(
        direct.instantiate(&empty_env, &mut fixture.result.types),
        Err(SpaceDependentEvalError::MissingBinder(direct_n))
    );
}

#[test]
fn method_based_extent_and_arithmetic_normalize_and_evaluate() {
    let mut fixture = analyze_ok_en(
        r#"
space Team {
    axis unsigned id ∈ exclusive 3
    fn max_slots() → unsigned ∴ id * 2 + 2
}
space MethodSlots(point<Team> t) {
    axis unsigned slot ∈ exclusive t.max_slots()
}
space PaddedSlots(unsigned n) {
    axis unsigned slot ∈ exclusive (n + 2)
}
space FilteredByMethod(point<Team> t) {
    axis unsigned slot ∈ exclusive 8
    with slot ≺ t.max_slots() + 1
}
"#,
    );

    let team_id = space_def_id(&fixture, "Team");
    let (_, method_slots) = family_dep_spec(&fixture, "MethodSlots");
    let method_t = value_param_def_id(&fixture, "MethodSlots", "t");
    assert_eq!(method_slots.value_param_deps, vec![method_t]);
    assert_eq!(method_slots.axes[0].deps, vec![method_t]);

    for (team_coord, expected_len) in [(0_i128, 2_u128), (1, 4), (2, 6)] {
        let mut env = FxHashMap::default();
        env.insert(
            method_t,
            SpaceAxisValue::Point(SpacePointValue {
                space: SpaceRef::Named(team_id),
                coordinates: vec![SpaceAxisValue::Int(team_coord)],
            }),
        );
        let metrics = method_slots
            .metrics_with_values(&env, &mut fixture.result.types)
            .expect("method extent metrics");
        assert_eq!(
            metrics.capacity.and_then(|c| c.to_u128()),
            Some(expected_len)
        );
        assert_eq!(
            metrics.cardinality,
            SpaceCardinality::Exact(expected_len.into())
        );
    }

    let (_, padded) = family_dep_spec(&fixture, "PaddedSlots");
    let padded_n = value_param_def_id(&fixture, "PaddedSlots", "n");
    let mut p_env = FxHashMap::default();
    p_env.insert(padded_n, SpaceAxisValue::Int(0));
    let p_metrics = padded
        .metrics_with_values(&p_env, &mut fixture.result.types)
        .expect("padded metrics");
    assert_eq!(p_metrics.capacity.and_then(|c| c.to_u128()), Some(2));
    assert_eq!(
        p_metrics.cardinality,
        SpaceCardinality::Exact(2_u128.into())
    );

    let (_, filt_method) = family_dep_spec(&fixture, "FilteredByMethod");
    let filt_t = value_param_def_id(&fixture, "FilteredByMethod", "t");
    let mut fm_env = FxHashMap::default();
    fm_env.insert(
        filt_t,
        SpaceAxisValue::Point(SpacePointValue {
            space: SpaceRef::Named(team_id),
            coordinates: vec![SpaceAxisValue::Int(1)],
        }),
    );
    let fm_metrics = filt_method
        .metrics_with_values(&fm_env, &mut fixture.result.types)
        .expect("filtered by method metrics");
    assert_eq!(fm_metrics.capacity.and_then(|c| c.to_u128()), Some(8));
    assert_eq!(
        fm_metrics.cardinality,
        SpaceCardinality::Exact(5_u128.into())
    );
}

#[test]
fn inner_filtered_source_and_earlier_axis_dependencies_track_def_ids() {
    let mut fixture = analyze_ok_en(
        r#"
space FilteredBase {
    axis unsigned x ∈ exclusive 6
    with x % 2 ≡ 0
}
space OuterRagged {
    axis point<FilteredBase> b ∈ FilteredBase
    axis unsigned slot ∈ exclusive b.x
}
space OuterFilteredEnvelope {
    axis point<FilteredBase> b ∈ FilteredBase
    axis unsigned slot ∈ exclusive 4
    with slot ≺ b.x
}
space Triangle {
    axis unsigned row ∈ exclusive 4
    axis unsigned col ∈ exclusive row
}
const unsigned outer_n = 4
space NoFalseForwardRef {
    axis unsigned a ∈ exclusive outer_n
    axis unsigned outer_n ∈ exclusive 8
}
"#,
    );

    // FilteredBase admits {0, 2, 4} (length 3, capacity 6).
    let (_, ragged) = nonfamily_dep_spec(&fixture, "OuterRagged");
    assert!(ragged.has_axis_domain_dependency());
    assert_eq!(ragged.axes[1].deps, vec![ragged.axes[0].def_id]);
    let r_metrics = ragged
        .metrics_with_values(&FxHashMap::default(), &mut fixture.result.types)
        .expect("ragged metrics");
    assert_eq!(r_metrics.capacity, None);
    // 0 + 2 + 4 = 6 admitted pairs.
    assert_eq!(
        r_metrics.cardinality,
        SpaceCardinality::Exact(6_u128.into())
    );

    let (_, tri) = nonfamily_dep_spec(&fixture, "Triangle");
    assert_eq!(tri.axes[1].deps, vec![tri.axes[0].def_id]);
    let t_metrics = tri
        .metrics_with_values(&FxHashMap::default(), &mut fixture.result.types)
        .expect("triangle metrics");
    assert_eq!(t_metrics.capacity, None);
    // 0 + 1 + 2 + 3 = 6 admitted pairs.
    assert_eq!(
        t_metrics.cardinality,
        SpaceCardinality::Exact(6_u128.into())
    );

    // OuterFilteredEnvelope is static rectangular 3 x 4 filtered by slot < b.x.
    let env_id = space_def_id(&fixture, "OuterFilteredEnvelope");
    let env_spec = fixture
        .result
        .types
        .space_domain(env_id)
        .expect("OuterFilteredEnvelope static domain")
        .clone();
    assert_eq!(
        radix_types::evaluate_index_dimension(env_spec.axes[0].extent, &fixture.result.types),
        Ok(Some(3))
    );
    assert_eq!(
        env_spec
            .capacity(&fixture.result.types)
            .expect("capacity")
            .and_then(|c| c.to_u128()),
        Some(12)
    );
    assert_eq!(
        env_spec
            .cardinality(&fixture.result.types)
            .expect("cardinality"),
        SpaceCardinality::Exact(6_u128.into())
    );

    // `NoFalseForwardRef.a` refers to the outer const `outer_n`, not the later axis `outer_n`.
    let no_false_id = space_def_id(&fixture, "NoFalseForwardRef");
    let no_false = fixture
        .result
        .types
        .space_domain(no_false_id)
        .expect("NoFalseForwardRef static domain");
    assert_eq!(
        no_false
            .capacity(&fixture.result.types)
            .expect("capacity")
            .and_then(|c| c.to_u128()),
        Some(32)
    );
}

#[test]
fn rejects_forward_ref_cycles_mutable_capture_nonfinite_and_unsupported_calls_at_span() {
    let forward = r#"
space S {
    axis unsigned a ∈ exclusive b
    axis unsigned b ∈ exclusive 4
}
"#;
    let res = analyze_en(forward);
    let forward_b = forward.find('b').expect("first b");
    assert!(
        res.result.diagnostics.iter().any(|d| {
            d.is_error()
                && d.diagnostic_id == Some(DiagnosticId::SpaceDerivedCycle)
                && d.span.start == forward_b as u32
                && d.span.end == (forward_b + 1) as u32
        }),
        "expected SpaceDerivedCycle at forward ref `b`, got: {:?}",
        res.result.diagnostics
    );

    let self_cycle = r#"
space S {
    axis unsigned a ∈ exclusive a
}
"#;
    let res = analyze_en(self_cycle);
    let second_a = self_cycle.rfind('a').expect("second a");
    assert!(
        res.result.diagnostics.iter().any(|d| {
            d.is_error()
                && d.diagnostic_id == Some(DiagnosticId::SpaceDerivedCycle)
                && d.span.start == second_a as u32
                && d.span.end == (second_a + 1) as u32
        }),
        "expected SpaceDerivedCycle at self reference `a`, got: {:?}",
        res.result.diagnostics
    );

    let mutual_cycle = r#"
space S {
    axis unsigned a ∈ exclusive b
    axis unsigned b ∈ exclusive a
}
"#;
    let res = analyze_en(mutual_cycle);
    let mutual_b = mutual_cycle.find('b').expect("first b");
    assert!(
        res.result.diagnostics.iter().any(|d| {
            d.is_error()
                && d.diagnostic_id == Some(DiagnosticId::SpaceDerivedCycle)
                && d.span.start == mutual_b as u32
                && d.span.end == (mutual_b + 1) as u32
        }),
        "expected SpaceDerivedCycle at mutual cycle ref `b`, got: {:?}",
        res.result.diagnostics
    );

    let mutable_capture_domain = r#"
mut unsigned cap ← 4
space S(unsigned n) {
    axis unsigned slot ∈ exclusive (cap + n)
}
"#;
    let res = analyze_en(mutable_capture_domain);
    expect_error_diag_at_snippet(
        &res,
        mutable_capture_domain,
        DiagnosticId::SpaceAxisDomainRuntimeDependent,
        "cap",
    );

    let mutable_capture_pred = r#"
mut unsigned cap ← 4
space S(unsigned n) {
    axis unsigned slot ∈ exclusive 8
    with slot ≺ cap
}
"#;
    let res = analyze_en(mutable_capture_pred);
    expect_error_diag_at_snippet(
        &res,
        mutable_capture_pred,
        DiagnosticId::SpacePredicateRuntimeInput,
        "cap",
    );

    let nonfinite_domain = r#"
space S(unsigned n) {
    axis unsigned slot ∈ 0 ‥ ∞
}
"#;
    let res = analyze_en(nonfinite_domain);
    expect_error_diag_at_snippet(
        &res,
        nonfinite_domain,
        DiagnosticId::SpaceAxisDomainUnbounded,
        "0 ‥ ∞",
    );

    let nonfinite_pred = r#"
space S(unsigned n) {
    axis unsigned slot ∈ exclusive 8
    with slot ≺ ∞
}
"#;
    let res = analyze_en(nonfinite_pred);
    expect_error_diag_at_snippet(
        &res,
        nonfinite_pred,
        DiagnosticId::SpacePredicateUnsupportedExpr,
        "∞",
    );

    let unsupported_call_domain = r#"
fn dyn_bound() → unsigned { return 4 }
space S(unsigned n) {
    axis unsigned slot ∈ exclusive dyn_bound()
}
"#;
    let res = analyze_en(unsupported_call_domain);
    expect_error_diag_at_snippet(
        &res,
        unsupported_call_domain,
        DiagnosticId::SpaceAxisDomainRuntimeDependent,
        "dyn_bound()",
    );

    let unsupported_call_pred = r#"
fn ok_slot(unsigned s) pure static → bool { return s ≺ 4 }
space S(unsigned n) {
    axis unsigned slot ∈ exclusive 8
    with ok_slot(slot)
}
"#;
    let res = analyze_en(unsupported_call_pred);
    expect_error_diag_at_snippet(
        &res,
        unsupported_call_pred,
        DiagnosticId::SpacePredicateCallForbidden,
        "ok_slot(slot)",
    );

    // Impure/invalid space method is excluded from Team.methods and cannot be used in a bound.
    let impure_method = r#"
mut unsigned ext ← 2
space Team {
    axis unsigned id ∈ exclusive 2
    fn bad() → unsigned ∴ ext
}
space S(point<Team> t) {
    axis unsigned slot ∈ exclusive t.bad()
}
"#;
    let res = analyze_en(impure_method);
    assert!(
        res.result
            .diagnostics
            .iter()
            .any(|d| d.is_error()
                && d.diagnostic_id == Some(DiagnosticId::SpaceMethodExternalCapture)),
        "expected impure method error, got: {:?}",
        res.result.diagnostics
    );
    assert!(
        res.result
            .types
            .space_family(space_def_id(&res, "S"))
            .and_then(|f| f.dependent_domain.as_ref())
            .is_none(),
        "impure method bound must not produce a valid dependent_domain"
    );
}

#[test]
fn preserves_scalar_range_diagnostics_and_live_family_refusal() {
    let non_int = analyze_en(
        r#"
space S(unsigned n) {
    axis float slot ∈ 0 ‥ n
}
"#,
    );
    assert!(
        non_int
            .result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::SpaceAxisRangeRequiresInteger)),
        "got: {:?}",
        non_int.result.diagnostics
    );

    let zero_step = analyze_en(
        r#"
space S(unsigned n) {
    axis unsigned slot ∈ 0 ‥ n step 0
}
"#,
    );
    assert!(
        zero_step
            .result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::RangeStepNotPositive)),
        "got: {:?}",
        zero_step.result.diagnostics
    );

    let duplicate_values = r#"
space S(unsigned n) {
    axis unsigned slot ∈ [0, n]
}
"#;
    let mut fixture = analyze_ok_en(duplicate_values);
    let (_, spec) = family_dep_spec(&fixture, "S");
    let n_id = value_param_def_id(&fixture, "S", "n");
    let mut env = FxHashMap::default();
    env.insert(n_id, SpaceAxisValue::Int(0));
    assert!(matches!(
        spec.instantiate(&env, &mut fixture.result.types),
        Err(SpaceDependentEvalError::DuplicateCoordinate { .. })
    ));

    // Ragged dependent axis with duplicate evaluated coordinates `[r, r]` must fail cleanly.
    let ragged_duplicate = r#"
space RaggedDup {
    axis unsigned r ∈ exclusive 2
    axis unsigned c ∈ [r, r]
}
"#;
    let mut ragged_fixture = analyze_ok_en(ragged_duplicate);
    let (_, ragged_spec) = nonfamily_dep_spec(&ragged_fixture, "RaggedDup");
    assert!(matches!(
        ragged_spec.metrics_with_values(&FxHashMap::default(), &mut ragged_fixture.result.types),
        Err(SpaceDependentEvalError::DuplicateCoordinate { .. })
    ));

    // Outer axis over a dependent-only inner space must report SpaceAxisDomainShapeUnsupported.
    let dependent_inner = r#"
space Triangle {
    axis unsigned row ∈ exclusive 4
    axis unsigned col ∈ exclusive row
}
space OuterOverTriangle {
    axis point<Triangle> t ∈ Triangle
}
"#;
    let dep_inner_res = analyze_en(dependent_inner);
    expect_error_diag_at_snippet(
        &dep_inner_res,
        dependent_inner,
        DiagnosticId::SpaceAxisDomainShapeUnsupported,
        "Triangle",
    );

    let live = analyze_en(
        r#"
space DirectSlots(unsigned n) {
    axis unsigned slot ∈ exclusive n
}
fn bad(unsigned n, point<DirectSlots(n)> p) → unsigned {
    return p.ordinal()
}
"#,
    );
    assert!(
        live.result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::SpaceFamilyLiveUnsupported)),
        "got: {:?}",
        live.result.diagnostics
    );
}
