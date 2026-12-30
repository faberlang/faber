//! Domain metrics (rank, shape, checked capacity, and exact/deferred cardinality)
//! tests for computational spaces (`spatium` / `space`).
//!
//! Covers issue #3035 requirements:
//! - `#3018` reference grid (`Patch<size 16>`) has rank 2, shape `[3, 3]`, capacity 9,
//!   and cardinality 8; empty restrictions (`with false`, `without true`) retain bounding
//!   shape `[3, 3]` and capacity 9 with cardinality 0.
//! - 12-axis × 10-choice domain computes capacity `10^12` (`1_000_000_000_000`) in
//!   `O(rank)` without a point table or a trillion compiler iterations.
//! - Exactness guarantee: never substitutes bounding capacity when a constrained count
//!   exceeds `EXACT_COUNT_BUDGET` or depends on unbound symbolic `size` parameters.
//! - Wide concrete products retain exact capacity without point enumeration.
//! - Small constrained-domain enumeration oracles match streaming odometer counts.

use std::time::Instant;

use radix_hir::{DefId, HirItemKind};
use radix_types::{
    EXACT_COUNT_BUDGET, IndexExpr, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue,
    SpaceCardinality, SpaceCardinalityUnknownReason, SpaceDomainSpec, SpacePredicateEvalError,
    SpacePredicateExpr, TypeTable,
};

use super::test_support::{
    AnalyzedFixture, analyze_ok_la, analyze_source_la, analyze_source_with_config,
};
use crate::PassConfig;
use crate::locale::LocalePack;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("workspace en locale pack")
}

fn analyze_source_en(source: &str) -> AnalyzedFixture {
    let mut config = PassConfig::for_checking();
    config.locale_pack = Some(en_pack());
    analyze_source_with_config(source, config)
}

fn analyze_ok_en(source: &str) -> AnalyzedFixture {
    let fixture = analyze_source_en(source);
    assert!(
        fixture.success(),
        "expected English source to analyze cleanly, got diagnostics: {:?}",
        fixture.result.diagnostics
    );
    fixture
}

fn space_def_id(fixture: &AnalyzedFixture, name: &str) -> DefId {
    let hir = fixture.result.hir.as_ref().expect("expected HIR");
    hir.items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(space) if fixture.interner.resolve(space.name) == name => {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("space `{name}` not found in HIR"))
}

fn space_spec<'a>(fixture: &'a AnalyzedFixture, name: &str) -> &'a SpaceDomainSpec {
    let def_id = space_def_id(fixture, name);
    fixture
        .result
        .types
        .space_domain(def_id)
        .unwrap_or_else(|| panic!("space domain spec `{name}` not found"))
}

#[test]
fn reference_patch_and_empty_restrictions_preserve_shape_and_capacity() {
    let fixture = analyze_ok_en(
        r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 2, 4]

    without edge ≡ 4 and channels ≡ 2
    with edge * 2 ≼ Side
}

space Patch16 = Patch<size 16>
space Patch6 = Patch<size 6>

space PatchWithFalse<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 2, 4]

    without edge ≡ 4 and channels ≡ 2
    with false
}

space PatchWithoutTrue {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 2, 4]

    without true
}

space PatchStackedEmpty {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 2, 4]

    with edge ≼ 8
    without true
}

space PatchConstFalse {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 2, 4]

    with 2 ≻ 3
}
"#,
    );

    let types = &fixture.result.types;

    // #3018 reference grid at Side = 16: rank 2, shape [3, 3], capacity 9, cardinality 8.
    let patch16_def = space_def_id(&fixture, "Patch16");
    let patch16_metrics = types
        .space_domain_metrics(patch16_def)
        .expect("Patch16 metrics registered")
        .expect("Patch16 metrics valid");
    assert_eq!(patch16_metrics.rank, 2);
    assert_eq!(patch16_metrics.shape, vec![Some(3), Some(3)]);
    assert_eq!(patch16_metrics.concrete_shape(), Some(vec![3, 3]));
    assert_eq!(patch16_metrics.capacity, Some(9.into()));
    assert_eq!(
        patch16_metrics.cardinality,
        SpaceCardinality::Exact(8.into())
    );

    // At Side = 6: only edge = 2 survives across all 3 channels => cardinality 3.
    let patch6 = space_spec(&fixture, "Patch6");
    let patch6_metrics = patch6.metrics(types).expect("Patch6 metrics");
    assert_eq!(patch6_metrics.rank, 2);
    assert_eq!(patch6_metrics.concrete_shape(), Some(vec![3, 3]));
    assert_eq!(patch6_metrics.capacity, Some(9.into()));
    assert_eq!(
        patch6_metrics.cardinality,
        SpaceCardinality::Exact(3.into())
    );

    // Unspecialized Patch<size Side>: bounding shape [3, 3] and capacity 9 are known,
    // while cardinality is explicitly Unknown(Symbolic) rather than substituting 9.
    let patch_sym = space_spec(&fixture, "Patch");
    let patch_sym_metrics = patch_sym.metrics(types).expect("Patch<Side> metrics");
    assert_eq!(patch_sym_metrics.rank, 2);
    assert_eq!(patch_sym_metrics.concrete_shape(), Some(vec![3, 3]));
    assert_eq!(patch_sym_metrics.capacity, Some(9.into()));
    assert_eq!(
        patch_sym_metrics.cardinality,
        SpaceCardinality::Unknown {
            reason: SpaceCardinalityUnknownReason::Symbolic,
        }
    );

    // Empty restrictions (`with false`, `without true`, stacked `without true`, `with 2 > 3`)
    // retain bounding shape [3, 3] and capacity 9, with cardinality 0.
    for empty_name in [
        "PatchWithFalse",
        "PatchWithoutTrue",
        "PatchStackedEmpty",
        "PatchConstFalse",
    ] {
        let spec = space_spec(&fixture, empty_name);
        let metrics = spec.metrics(types).expect("empty restriction metrics");
        assert_eq!(metrics.rank, 2, "{empty_name} rank");
        assert_eq!(
            metrics.concrete_shape(),
            Some(vec![3, 3]),
            "{empty_name} shape"
        );
        assert_eq!(metrics.capacity, Some(9.into()), "{empty_name} capacity");
        assert_eq!(
            metrics.cardinality,
            SpaceCardinality::Exact(0.into()),
            "{empty_name} cardinality"
        );
    }
}

#[test]
fn small_enumeration_oracles_match_streaming_cardinality() {
    let fixture = analyze_ok_la(
        r#"
spatium RangeGrid {
    axis magnitudo x ∈ 0 ‥ 5
    axis magnitudo y ∈ 1 … 7 per 2
    axis i32 z ∈ -2 … 2 per 2

    cum x + y ≻ 3 et z ≢ 0
    sine x ≡ 4 aut y ≡ 7
}

spatium EmptyAxis {
    axis magnitudo x ∈ 0 ‥ 0
    axis magnitudo y ∈ [1, 2, 3]
}

spatium EmptyAxisConstrained {
    axis magnitudo x ∈ 0 ‥ 0
    axis magnitudo y ∈ [1, 2, 3]
    cum y ≡ 2
}

spatium ZeroRank {
}

spatium ZeroRankFalse {
    cum falsum
}
"#,
    );

    let types = &fixture.result.types;

    // RangeGrid: x in [0,1,2,3,4] (5), y in [1,3,5,7] (4), z in [-2,0,2] (3) => capacity 60.
    let range_grid = space_spec(&fixture, "RangeGrid");
    let metrics = range_grid.metrics(types).expect("RangeGrid metrics");
    assert_eq!(metrics.rank, 3);
    assert_eq!(metrics.concrete_shape(), Some(vec![5, 4, 3]));
    assert_eq!(metrics.capacity, Some(60.into()));

    let mut oracle_count = 0_u128;
    for x in 0_i128..5 {
        for y in [1_i128, 3, 5, 7] {
            for z in [-2_i128, 0, 2] {
                let expected = (x + y > 3 && z != 0) && !(x == 4 || y == 7);
                let actual = range_grid
                    .eval_predicate_with_types(
                        &[
                            SpaceAxisValue::Int(x),
                            SpaceAxisValue::Int(y),
                            SpaceAxisValue::Int(z),
                        ],
                        types,
                    )
                    .expect("eval RangeGrid");
                assert_eq!(actual, expected);
                if expected {
                    oracle_count += 1;
                }
            }
        }
    }
    assert_eq!(
        metrics.cardinality,
        SpaceCardinality::Exact(oracle_count.into())
    );

    for name in ["EmptyAxis", "EmptyAxisConstrained"] {
        let m = space_spec(&fixture, name).metrics(types).expect(name);
        assert_eq!(m.rank, 2);
        assert_eq!(m.concrete_shape(), Some(vec![0, 3]));
        assert_eq!(m.capacity, Some(0.into()));
        assert_eq!(m.cardinality, SpaceCardinality::Exact(0.into()));
    }

    let zero_rank = space_spec(&fixture, "ZeroRank")
        .metrics(types)
        .expect("ZeroRank");
    assert_eq!(zero_rank.rank, 0);
    assert_eq!(zero_rank.concrete_shape(), Some(vec![]));
    assert_eq!(zero_rank.capacity, Some(1.into()));
    assert_eq!(zero_rank.cardinality, SpaceCardinality::Exact(1.into()));

    let zero_rank_false = space_spec(&fixture, "ZeroRankFalse")
        .metrics(types)
        .expect("ZeroRankFalse");
    assert_eq!(zero_rank_false.rank, 0);
    assert_eq!(zero_rank_false.concrete_shape(), Some(vec![]));
    assert_eq!(zero_rank_false.capacity, Some(1.into()));
    assert_eq!(
        zero_rank_false.cardinality,
        SpaceCardinality::Exact(0.into())
    );
}

#[test]
fn twelve_axis_ten_choices_computes_trillion_capacity_without_enumeration() {
    let source = r#"
space TwelveByTenRange {
    axis size a0 ∈ 0 ‥ 10
    axis size a1 ∈ 0 ‥ 10
    axis size a2 ∈ 0 ‥ 10
    axis size a3 ∈ 0 ‥ 10
    axis size a4 ∈ 0 ‥ 10
    axis size a5 ∈ 0 ‥ 10
    axis size a6 ∈ 0 ‥ 10
    axis size a7 ∈ 0 ‥ 10
    axis size a8 ∈ 0 ‥ 10
    axis size a9 ∈ 0 ‥ 10
    axis size a10 ∈ 0 ‥ 10
    axis size a11 ∈ 0 ‥ 10
}

space TwelveByTenList {
    axis size a0 ∈ [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    axis size a1 ∈ [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    axis size a2 ∈ [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    axis size a3 ∈ [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    axis size a4 ∈ [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    axis size a5 ∈ [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    axis size a6 ∈ [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    axis size a7 ∈ [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    axis size a8 ∈ [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    axis size a9 ∈ [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    axis size a10 ∈ [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    axis size a11 ∈ [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
}

space TwelveByTenEmpty {
    axis size a0 ∈ 0 ‥ 10
    axis size a1 ∈ 0 ‥ 10
    axis size a2 ∈ 0 ‥ 10
    axis size a3 ∈ 0 ‥ 10
    axis size a4 ∈ 0 ‥ 10
    axis size a5 ∈ 0 ‥ 10
    axis size a6 ∈ 0 ‥ 10
    axis size a7 ∈ 0 ‥ 10
    axis size a8 ∈ 0 ‥ 10
    axis size a9 ∈ 0 ‥ 10
    axis size a10 ∈ 0 ‥ 10
    axis size a11 ∈ 0 ‥ 10

    with a0 ≡ 0
    without true
}
"#;

    let compile_start = Instant::now();
    let fixture = analyze_ok_en(source);
    let compile_elapsed = compile_start.elapsed();
    let types = &fixture.result.types;

    let expected_cap = 1_000_000_000_000_u128;

    for name in ["TwelveByTenRange", "TwelveByTenList"] {
        let spec = space_spec(&fixture, name);
        let eval_start = Instant::now();
        let metrics = spec.metrics(types).expect("10^12 metrics");
        let eval_elapsed = eval_start.elapsed();

        assert_eq!(metrics.rank, 12);
        assert_eq!(metrics.concrete_shape(), Some(vec![10; 12]));
        assert_eq!(metrics.capacity, Some(expected_cap.into()));
        assert_eq!(
            metrics.cardinality,
            SpaceCardinality::Exact(expected_cap.into())
        );

        // Representation size stays O(rank), not O(10^12).
        let repr_bytes = std::mem::size_of_val(spec)
            + spec.axes.capacity() * std::mem::size_of::<SpaceAxisSpec>();
        assert!(
            repr_bytes < 4096,
            "{name} representation unexpectedly large: {repr_bytes} bytes"
        );
        assert!(
            eval_elapsed.as_secs_f64() < 1.0,
            "{name} metrics evaluation took too long: {eval_elapsed:?} (compile: {compile_elapsed:?})"
        );
    }

    // Stacked empty restriction on 10^12 space still resolves in O(1) to Exact(0).
    let empty_spec = space_spec(&fixture, "TwelveByTenEmpty");
    let empty_metrics = empty_spec.metrics(types).expect("TwelveByTenEmpty metrics");
    assert_eq!(empty_metrics.rank, 12);
    assert_eq!(empty_metrics.capacity, Some(expected_cap.into()));
    assert_eq!(empty_metrics.cardinality, SpaceCardinality::Exact(0.into()));
}

#[test]
fn constrained_over_budget_and_symbolic_domains_never_substitute_capacity() {
    let fixture = analyze_ok_en(
        r#"
space TwelveByTenConstrained {
    axis size a0 ∈ 0 ‥ 10
    axis size a1 ∈ 0 ‥ 10
    axis size a2 ∈ 0 ‥ 10
    axis size a3 ∈ 0 ‥ 10
    axis size a4 ∈ 0 ‥ 10
    axis size a5 ∈ 0 ‥ 10
    axis size a6 ∈ 0 ‥ 10
    axis size a7 ∈ 0 ‥ 10
    axis size a8 ∈ 0 ‥ 10
    axis size a9 ∈ 0 ‥ 10
    axis size a10 ∈ 0 ‥ 10
    axis size a11 ∈ 0 ‥ 10

    with a0 ≡ 0
}

space AtBudgetBoundary {
    axis size x ∈ 0 ‥ 256
    axis size y ∈ 0 ‥ 256
    with x ≡ y
}

space OverBudgetByOne {
    axis size x ∈ 0 ‥ 65537
    with x ≺ 10
}

space SymbolicRange<size N> {
    axis size row ∈ 0 ‥ N
    axis size col ∈ [1, 2, 3]
}

space SymbolicRangeConstrained<size N> {
    axis size row ∈ 0 ‥ N
    axis size col ∈ [1, 2, 3]
    with row ≺ col
}

space SymbolicGrid10 = SymbolicRange<size 10>
"#,
    );

    let types = &fixture.result.types;

    // 10^12 constrained space: capacity is 10^12, cardinality is Unknown(BudgetExceeded),
    // NEVER substituted with 10^12!
    let constrained = space_spec(&fixture, "TwelveByTenConstrained");
    let constrained_metrics = constrained.metrics(types).expect("constrained metrics");
    assert_eq!(constrained_metrics.capacity, Some(1_000_000_000_000.into()));
    assert_eq!(
        constrained_metrics.cardinality,
        SpaceCardinality::Unknown {
            reason: SpaceCardinalityUnknownReason::BudgetExceeded {
                bound: 1_000_000_000_000_u128.into(),
                limit: EXACT_COUNT_BUDGET,
            },
        }
    );
    assert_eq!(constrained_metrics.cardinality.exact(), None);

    // Exactly at EXACT_COUNT_BUDGET (256 * 256 = 65_536): exact diagonal count 256.
    let at_budget = space_spec(&fixture, "AtBudgetBoundary")
        .metrics(types)
        .expect("AtBudgetBoundary");
    assert_eq!(at_budget.capacity, Some(EXACT_COUNT_BUDGET.into()));
    assert_eq!(at_budget.cardinality, SpaceCardinality::Exact(256.into()));

    // Exceeds default budget by 1 (65_537): explicitly deferred unless caller raises budget.
    let over_by_one_spec = space_spec(&fixture, "OverBudgetByOne");
    let over_by_one = over_by_one_spec.metrics(types).expect("OverBudgetByOne");
    assert_eq!(over_by_one.capacity, Some((EXACT_COUNT_BUDGET + 1).into()));
    assert_eq!(
        over_by_one.cardinality,
        SpaceCardinality::Unknown {
            reason: SpaceCardinalityUnknownReason::BudgetExceeded {
                bound: (EXACT_COUNT_BUDGET + 1).into(),
                limit: EXACT_COUNT_BUDGET,
            },
        }
    );
    let raised_budget = over_by_one_spec
        .metrics_with_budget(types, EXACT_COUNT_BUDGET + 1)
        .expect("raised budget");
    assert_eq!(
        raised_budget.cardinality,
        SpaceCardinality::Exact(10.into())
    );

    // Symbolic range axes keep shape/capacity symbolic and return Unknown(Symbolic).
    for sym_name in ["SymbolicRange", "SymbolicRangeConstrained"] {
        let m = space_spec(&fixture, sym_name)
            .metrics(types)
            .expect(sym_name);
        assert_eq!(m.rank, 2);
        assert_eq!(m.shape, vec![None, Some(3)]);
        assert_eq!(m.concrete_shape(), None);
        assert_eq!(m.capacity, None);
        assert_eq!(
            m.cardinality,
            SpaceCardinality::Unknown {
                reason: SpaceCardinalityUnknownReason::Symbolic,
            }
        );
    }

    // Once specialized with concrete size, SymbolicGrid10 yields exact shape/capacity/cardinality.
    let concrete_grid = space_spec(&fixture, "SymbolicGrid10")
        .metrics(types)
        .expect("SymbolicGrid10");
    assert_eq!(concrete_grid.concrete_shape(), Some(vec![10, 3]));
    assert_eq!(concrete_grid.capacity, Some(30.into()));
    assert_eq!(
        concrete_grid.cardinality,
        SpaceCardinality::Exact(30.into())
    );
}

#[test]
fn checked_capacity_overflow_and_predicate_errors_report_cleanly() {
    // 1. Direct SpaceDomainSpec checked multiplication overflow (u64::MAX^3 > u128::MAX).
    let mut types = TypeTable::new();
    let interner = radix_lexer::Interner::new();
    let huge_extent = types.intern_index(IndexExpr::Literal(u64::MAX));
    let mut axes = Vec::new();
    for order in 0..3_u32 {
        axes.push(SpaceAxisSpec {
            def_id: radix_hir::DefId(100 + order),
            origin: None,
            name: radix_lexer::Symbol(order + 1),
            order,
            ty: types.primitive(radix_types::Primitive::Unsigned),
            domain: SpaceAxisDomain::IntRange {
                start: SpaceAxisValue::Int(0),
                end: SpaceAxisValue::Int(i128::from(u64::MAX)),
                inclusive: false,
                step: 1,
            },
            extent: huge_extent,
            requires_runtime_uniqueness_check: false,
        });
    }
    let overflow_spec = SpaceDomainSpec {
        space_def_id: radix_hir::DefId(1),
        type_param_names: Vec::new(),
        axes: axes.clone(),
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    let metrics = overflow_spec.metrics(&types).expect("wide metrics");
    let expected = "6277101735386680762814942322444851025767571854389858533375";
    assert_eq!(metrics.capacity.as_ref().unwrap().to_string(), expected);
    assert_eq!(metrics.cardinality.exact().unwrap().to_string(), expected);

    // Adding a zero-extent fourth axis makes the concrete bounding box empty (0), not overflow.
    let zero_extent = types.intern_index(IndexExpr::Literal(0));
    axes.push(SpaceAxisSpec {
        def_id: radix_hir::DefId(103),
        origin: None,
        name: radix_lexer::Symbol(4),
        order: 3,
        ty: types.primitive(radix_types::Primitive::Unsigned),
        domain: SpaceAxisDomain::IntRange {
            start: SpaceAxisValue::Int(0),
            end: SpaceAxisValue::Int(0),
            inclusive: false,
            step: 1,
        },
        extent: zero_extent,
        requires_runtime_uniqueness_check: false,
    });
    let zero_box_spec = SpaceDomainSpec {
        space_def_id: radix_hir::DefId(2),
        type_param_names: Vec::new(),
        axes,
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    assert_eq!(zero_box_spec.capacity(&types), Ok(Some(0_u128.into())));
    assert_eq!(
        zero_box_spec.cardinality(&types),
        Ok(SpaceCardinality::Exact(0.into()))
    );
    drop(interner);

    // 2. Semantic checking admits concrete wide base spaces.
    let base_overflow_en = analyze_source_en(
        r#"
space OverflowBase {
    axis size a ∈ 0 ‥ 18446744073709551615
    axis size b ∈ 0 ‥ 18446744073709551615
    axis size c ∈ 0 ‥ 18446744073709551615
}
"#,
    );
    assert!(
        base_overflow_en.success(),
        "{:?}",
        base_overflow_en.result.diagnostics
    );

    let base_overflow_la = analyze_source_la(
        r#"
spatium OverflowBase {
    axis magnitudo a ∈ 0 ‥ 18446744073709551615
    axis magnitudo b ∈ 0 ‥ 18446744073709551615
    axis magnitudo c ∈ 0 ‥ 18446744073709551615
}
"#,
    );
    assert!(
        base_overflow_la.success(),
        "{:?}",
        base_overflow_la.result.diagnostics
    );

    // 3. Semantic checking admits wide specializations.
    let spec_overflow_en = analyze_source_en(
        r#"
space Huge<size A, size B, size C> {
    axis size a ∈ 0 ‥ A
    axis size b ∈ 0 ‥ B
    axis size c ∈ 0 ‥ C
}

space OverflowDerived = Huge<size 18446744073709551615, size 18446744073709551615, size 18446744073709551615>
"#,
    );
    assert!(
        spec_overflow_en.success(),
        "{:?}",
        spec_overflow_en.result.diagnostics
    );

    let point_overflow_en = analyze_source_en(
        r#"
space Huge<size A, size B, size C> {
    axis size a ∈ 0 ‥ A
    axis size b ∈ 0 ‥ B
    axis size c ∈ 0 ‥ C
}

fn accept(point<Huge<size 18446744073709551615, size 18446744073709551615, size 18446744073709551615>> p) → void {}
"#,
    );
    assert!(
        point_overflow_en.success(),
        "{:?}",
        point_overflow_en.result.diagnostics
    );

    // 4. Predicate evaluation failure inside a small constrained space returns Unknown(PredicateError)
    // rather than crashing or substituting bounding capacity.
    let div_zero_fixture = analyze_ok_en(
        r#"
space DivByZeroPred {
    axis size edge ∈ [0, 2, 4]
    with 8 % edge ≡ 0
}
"#,
    );
    let div_zero_metrics = space_spec(&div_zero_fixture, "DivByZeroPred")
        .metrics(&div_zero_fixture.result.types)
        .expect("metrics should return Unknown(PredicateError)");
    assert_eq!(div_zero_metrics.capacity, Some(3.into()));
    assert_eq!(
        div_zero_metrics.cardinality,
        SpaceCardinality::Unknown {
            reason: SpaceCardinalityUnknownReason::PredicateError(
                SpacePredicateEvalError::DivideByZero,
            ),
        }
    );
}

#[test]
fn wide_spaces_keep_exact_capacity_and_defer_membership_without_enumeration() {
    let axes = |n: usize| {
        (0..n)
            .map(|i| format!("    axis size a{i} ∈ 0 ‥ 4294967296\n"))
            .collect::<String>()
    };
    let source = format!(
        r#"
space Four {{
{four}}}
space ThirtyTwo {{
{thirty_two}}}
space Empty = Four {{ with false }}
space Constrained = Four {{ with a0 ≡ 1 }}
space Left {{
    axis size left0 ∈ 0 ‥ 3
    axis size left1 ∈ 0 ‥ 100000000000000
    axis size left2 ∈ 0 ‥ 100000000000000
}}
space Right {{
    axis size right0 ∈ 0 ‥ 10000000000
    axis size right1 ∈ 0 ‥ 10000000000
    axis size right2 ∈ 0 ‥ 10000000000
}}
space Product = Left × Right
"#,
        four = axes(4),
        thirty_two = axes(32)
    );
    let fixture = analyze_ok_en(&source);
    let types = &fixture.result.types;
    for (name, rank, bits) in [("Four", 4, 129), ("ThirtyTwo", 32, 1025)] {
        let metrics = space_spec(&fixture, name).metrics(types).unwrap();
        assert_eq!(metrics.rank, rank);
        assert_eq!(metrics.concrete_shape(), Some(vec![1_u64 << 32; rank]));
        assert_eq!(metrics.capacity.as_ref().unwrap().bit_len(), bits);
        assert_eq!(metrics.cardinality.exact(), metrics.capacity.as_ref());
    }
    let empty = space_spec(&fixture, "Empty").metrics(types).unwrap();
    assert_eq!(empty.cardinality.exact().unwrap().to_u128(), Some(0));
    assert_eq!(empty.capacity.unwrap().bit_len(), 129);
    let constrained = space_spec(&fixture, "Constrained").metrics(types).unwrap();
    match constrained.cardinality {
        SpaceCardinality::Unknown {
            reason: SpaceCardinalityUnknownReason::BudgetExceeded { bound, limit },
        } => {
            assert_eq!(Some(bound), constrained.capacity);
            assert_eq!(limit, EXACT_COUNT_BUDGET);
        }
        other => panic!("expected deferred membership, got {other:?}"),
    }
    let product = space_spec(&fixture, "Product").metrics(types).unwrap();
    assert_eq!(product.rank, 6);
    assert_eq!(
        product.capacity.unwrap().to_string(),
        format!("3{}", "0".repeat(58))
    );
}

#[test]
fn wide_space_query_types_reject_narrow_destinations() {
    let axes = (0..32)
        .map(|i| format!("    axis size a{i} ∈ 0 ‥ 4294967296\n"))
        .collect::<String>();
    let prefix = format!("space Huge {{\n{axes}}}\n");
    analyze_ok_en(&format!(
        "{prefix} main {{\n let unsigned[1025] a ← Huge.capacity()\n let unsigned[1025] b ← Huge.length()\n }}"
    ));
    for method in ["capacity", "length"] {
        let narrow = analyze_source_en(&format!(
            "{prefix} main {{ let unsigned[1024] a ← Huge.{method}() }}"
        ));
        assert!(
            narrow
                .result
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::IntLiteralOutOfRange)),
            "2^1024 must not fit unsigned[1024]: {:?}",
            narrow.result.diagnostics
        );
    }
}
