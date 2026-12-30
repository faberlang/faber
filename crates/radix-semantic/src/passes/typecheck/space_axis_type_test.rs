//! Typechecking and specialization tests for finite space axes (`spatium` / `space`).
//!
//! Covers issue #3032 requirements:
//! - Finite typed literal domains (`[2, 4, 8]`) and bounded integer ranges (`0 ‥ Side`, `1 … N`),
//!   including `size` (`magnitudo`) axes, checked with ordinary numeric and type rules.
//! - Specializing the `Patch<size Side>` fixture at side lengths `8` and `16`, plus `0 ‥ Side`.
//! - Rejecting duplicate axis coordinates immediately when statically known (both at declaration
//!   and at specialization), and marking dynamic symbolic list domains as requiring runtime checks.
//! - Rejecting incompatible element types, unsupported unbounded (`∞`) ranges, and runtime-dependent
//!   definitions with specific localized diagnostics (`E2001`–`E2007`).
//! - Distinguishing statically declared axis domains from runtime value bounds in `HirVisitor` and
//!   `HirVisitorMut`.

use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirItemKind};
use radix_types::{
    IndexExpr, Primitive, SpaceAxisDomain, SpaceAxisValue, SpaceDomainSpec, SpaceRef, Type,
};

use super::test_support::{
    AnalyzedFixture, analyze_ok_la, analyze_source_la, analyze_source_with_config,
    args_have_no_legacy_message,
};
use crate::PassConfig;
use crate::locale::LocalePack;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("workspace en locale pack")
}

fn analyze_ok_en(source: &str) -> AnalyzedFixture {
    let mut config = PassConfig::for_checking();
    config.locale_pack = Some(en_pack());
    let fixture = analyze_source_with_config(source, config);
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

fn expect_error_diag<'a>(
    fixture: &'a AnalyzedFixture,
    id: DiagnosticId,
) -> &'a crate::SemanticError {
    let diag = fixture
        .result
        .diagnostics
        .iter()
        .find(|d| d.is_error() && d.diagnostic_id == Some(id))
        .unwrap_or_else(|| {
            panic!(
                "expected error diagnostic {id:?}, got: {:?}",
                fixture.result.diagnostics
            )
        });
    assert!(
        args_have_no_legacy_message(&diag.args),
        "space diagnostic should use structured args without legacy prose: {:?}",
        diag.args
    );
    diag
}

fn assert_patch_domain(fixture: &AnalyzedFixture, spec: &SpaceDomainSpec) {
    assert_eq!(spec.rank(), 2);
    assert_eq!(fixture.interner.resolve(spec.axes[0].name), "edge");
    assert_eq!(spec.axes[0].order, 0);
    assert_eq!(
        *fixture.result.types.get(spec.axes[0].ty),
        Type::Primitive(Primitive::Unsigned)
    );
    assert_eq!(
        spec.axes[0].domain,
        SpaceAxisDomain::Values(vec![
            SpaceAxisValue::Int(2),
            SpaceAxisValue::Int(4),
            SpaceAxisValue::Int(8),
        ])
    );
    assert_eq!(
        *fixture.result.types.get_index(spec.axes[0].extent),
        IndexExpr::Literal(3)
    );
    assert!(!spec.axes[0].requires_runtime_uniqueness_check);

    assert_eq!(fixture.interner.resolve(spec.axes[1].name), "channels");
    assert_eq!(spec.axes[1].order, 1);
    assert_eq!(
        *fixture.result.types.get(spec.axes[1].ty),
        Type::Primitive(Primitive::Unsigned)
    );
    assert_eq!(
        spec.axes[1].domain,
        SpaceAxisDomain::Values(vec![
            SpaceAxisValue::Int(1),
            SpaceAxisValue::Int(3),
            SpaceAxisValue::Int(4),
        ])
    );
    assert_eq!(
        *fixture.result.types.get_index(spec.axes[1].extent),
        IndexExpr::Literal(3)
    );
    assert!(!spec.axes[1].requires_runtime_uniqueness_check);
}

#[test]
fn patch_fixture_specializes_at_side_8_and_16_preserving_axis_order_and_extents() {
    let mut fixture = analyze_ok_en(
        r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]

    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3

    fn samples() → size ∴ edge * edge * channels
}

space Patch8 = Patch<size 8>
space Patch16 = Patch<size 16>

fn accept(point<Patch<size 8>> a, point<Patch<size 16>> b) → point<Patch<size 8>> {
    return point<Patch<size 8>> { edge ← 4, channels ← 1 }
}
"#,
    );

    let patch_def = space_def_id(&fixture, "Patch");
    let patch8_def = space_def_id(&fixture, "Patch8");
    let patch16_def = space_def_id(&fixture, "Patch16");

    let patch_spec = fixture
        .result
        .types
        .space_domain(patch_def)
        .expect("Patch spec")
        .clone();
    assert_eq!(patch_spec.type_param_names.len(), 1);
    assert_eq!(
        fixture.interner.resolve(patch_spec.type_param_names[0]),
        "Side"
    );
    assert_patch_domain(&fixture, &patch_spec);

    let patch8_spec = fixture
        .result
        .types
        .space_domain(patch8_def)
        .expect("Patch8 spec")
        .clone();
    assert!(patch8_spec.type_param_names.is_empty());
    assert_patch_domain(&fixture, &patch8_spec);

    let patch16_spec = fixture
        .result
        .types
        .space_domain(patch16_def)
        .expect("Patch16 spec")
        .clone();
    assert!(patch16_spec.type_param_names.is_empty());
    assert_patch_domain(&fixture, &patch16_spec);

    // Also resolve `SpaceRef::Specialize` directly from `point<Patch<size 8>>` and `point<Patch<size 16>>`.
    let hir = fixture.result.hir.as_ref().expect("hir");
    let accept_fn = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if fixture.interner.resolve(f.name) == "accept" => Some(f),
            _ => None,
        })
        .expect("accept fn");
    let p8_ref = match fixture.result.types.get(accept_fn.params[0].ty) {
        Type::Point(sr) => sr.clone(),
        other => panic!("expected Type::Point, got {other:?}"),
    };
    let p16_ref = match fixture.result.types.get(accept_fn.params[1].ty) {
        Type::Point(sr) => sr.clone(),
        other => panic!("expected Type::Point, got {other:?}"),
    };
    assert!(matches!(p8_ref, SpaceRef::Specialize { .. }));
    assert!(matches!(p16_ref, SpaceRef::Specialize { .. }));

    let resolved8 = fixture
        .result
        .types
        .resolve_space_ref_domain(&p8_ref)
        .expect("Patch<size 8> specialization")
        .expect("Patch<size 8> domain");
    assert_patch_domain(&fixture, &resolved8);

    let resolved16 = fixture
        .result
        .types
        .resolve_space_ref_domain(&p16_ref)
        .expect("Patch<size 16> specialization")
        .expect("Patch<size 16> domain");
    assert_patch_domain(&fixture, &resolved16);
}

#[test]
fn zero_based_and_inclusive_ranges_specialize_with_size_parameter() {
    let fixture = analyze_ok_en(
        r#"
space Grid<size Side> {
    axis size row ∈ 0 ‥ Side
    axis size col ∈ 1 … Side
    axis size half ∈ [0, Side / 2]
}

space Grid8 = Grid<size 8>
space Grid16 = Grid<size 16>
"#,
    );

    let grid_def = space_def_id(&fixture, "Grid");
    let grid8_def = space_def_id(&fixture, "Grid8");
    let grid16_def = space_def_id(&fixture, "Grid16");

    let grid_spec = fixture
        .result
        .types
        .space_domain(grid_def)
        .expect("Grid spec");
    assert_eq!(grid_spec.rank(), 3);
    assert_eq!(fixture.interner.resolve(grid_spec.axes[0].name), "row");
    assert_eq!(fixture.interner.resolve(grid_spec.axes[1].name), "col");
    assert_eq!(fixture.interner.resolve(grid_spec.axes[2].name), "half");

    let side_sym = grid_spec.type_param_names[0];
    assert_eq!(
        *fixture.result.types.get_index(grid_spec.axes[0].extent),
        IndexExpr::Param(side_sym)
    );
    assert_eq!(
        *fixture.result.types.get_index(grid_spec.axes[1].extent),
        IndexExpr::Param(side_sym)
    );
    assert_eq!(
        *fixture.result.types.get_index(grid_spec.axes[2].extent),
        IndexExpr::Literal(2)
    );
    assert!(!grid_spec.axes[0].requires_runtime_uniqueness_check);
    assert!(!grid_spec.axes[1].requires_runtime_uniqueness_check);
    assert!(
        grid_spec.axes[2].requires_runtime_uniqueness_check,
        "[0, Side / 2] has symbolic Side / 2 and must flag runtime uniqueness check until specialized"
    );

    let grid8_spec = fixture
        .result
        .types
        .space_domain(grid8_def)
        .expect("Grid8 spec");
    assert_eq!(
        *fixture.result.types.get_index(grid8_spec.axes[0].extent),
        IndexExpr::Literal(8)
    );
    assert_eq!(
        *fixture.result.types.get_index(grid8_spec.axes[1].extent),
        IndexExpr::Literal(8)
    );
    assert_eq!(
        grid8_spec.axes[2].domain,
        SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(4)])
    );
    assert!(!grid8_spec.axes[2].requires_runtime_uniqueness_check);

    let grid16_spec = fixture
        .result
        .types
        .space_domain(grid16_def)
        .expect("Grid16 spec");
    assert_eq!(
        *fixture.result.types.get_index(grid16_spec.axes[0].extent),
        IndexExpr::Literal(16)
    );
    assert_eq!(
        *fixture.result.types.get_index(grid16_spec.axes[1].extent),
        IndexExpr::Literal(16)
    );
    assert_eq!(
        grid16_spec.axes[2].domain,
        SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(8)])
    );
    assert!(!grid16_spec.axes[2].requires_runtime_uniqueness_check);
}

#[test]
fn supports_signed_stepped_constant_ranges_and_typed_finite_lists() {
    let fixture = analyze_ok_la(
        r#"
fixum magnitudo K = 6

spatium Mixed {
    axis i32 offset ∈ -2 … 2
    axis magnitudo even ∈ 0 ‥ 10 per 2
    axis magnitudo const_bound ∈ 0 ‥ K
    axis u8 small ∈ [1, 2, 255]
    axis textus tag ∈ ["a", "b"]
    axis bivalens flag ∈ [falsum, verum]
    axis fractus scale ∈ [0.5, 1.5]
    axis i32 empty_range ∈ 5 ‥ 2
}
"#,
    );

    let mixed_def = space_def_id(&fixture, "Mixed");
    let spec = fixture
        .result
        .types
        .space_domain(mixed_def)
        .expect("Mixed spec");
    assert_eq!(spec.rank(), 8);
    let extents: Vec<IndexExpr> = spec
        .extents()
        .into_iter()
        .map(|id| fixture.result.types.get_index(id).clone())
        .collect();
    assert_eq!(
        extents,
        vec![
            IndexExpr::Literal(5),
            IndexExpr::Literal(5),
            IndexExpr::Literal(6),
            IndexExpr::Literal(3),
            IndexExpr::Literal(2),
            IndexExpr::Literal(2),
            IndexExpr::Literal(2),
            IndexExpr::Literal(0),
        ]
    );
}

#[test]
fn rejects_duplicate_axis_coordinates_statically_and_at_specialization() {
    let dup_int = analyze_source_la(
        r#"
spatium S {
    axis magnitudo edge ∈ [2, 4, 2]
}
"#,
    );
    expect_error_diag(&dup_int, DiagnosticId::SpaceAxisDuplicateCoordinate);

    let dup_folded = analyze_source_la(
        r#"
spatium S {
    axis magnitudo edge ∈ [2, 1 + 1]
}
"#,
    );
    expect_error_diag(&dup_folded, DiagnosticId::SpaceAxisDuplicateCoordinate);

    let dup_symbolic = analyze_source_la(
        r#"
spatium S<magnitudo Side> {
    axis magnitudo edge ∈ [Side, Side]
}
"#,
    );
    expect_error_diag(&dup_symbolic, DiagnosticId::SpaceAxisDuplicateCoordinate);

    let dup_text = analyze_source_la(
        r#"
spatium S {
    axis textus tag ∈ ["alpha", "alpha"]
}
"#,
    );
    expect_error_diag(&dup_text, DiagnosticId::SpaceAxisDuplicateCoordinate);

    let dup_float_zero = analyze_source_la(
        r#"
spatium S {
    axis fractus scale ∈ [-0.0, 0.0]
}
"#,
    );
    expect_error_diag(&dup_float_zero, DiagnosticId::SpaceAxisDuplicateCoordinate);

    // Dynamic parameter specialization that avoids collision succeeds.
    let spec_ok = analyze_ok_la(
        r#"
spatium Dyn<magnitudo Side> {
    axis magnitudo edge ∈ [4, Side]
}
spatium Good = Dyn<magnitudo 8>
"#,
    );
    let good_def = space_def_id(&spec_ok, "Good");
    let good_spec = spec_ok.result.types.space_domain(good_def).expect("Good");
    assert!(!good_spec.axes[0].requires_runtime_uniqueness_check);

    // Specialization that collapses [4, Side] to [4, 4] is rejected at compile time.
    let spec_dup_derived = analyze_source_la(
        r#"
spatium Dyn<magnitudo Side> {
    axis magnitudo edge ∈ [4, Side]
}
spatium Bad = Dyn<magnitudo 4>
"#,
    );
    expect_error_diag(
        &spec_dup_derived,
        DiagnosticId::SpaceAxisDuplicateCoordinate,
    );

    // Same collision via point<Dyn<magnitudo 4>> signature.
    let spec_dup_point = analyze_source_la(
        r#"
spatium Dyn<magnitudo Side> {
    axis magnitudo edge ∈ [4, Side]
}
functio f(punctum<Dyn<magnitudo 4>> p) → vacuum {}
"#,
    );
    expect_error_diag(&spec_dup_point, DiagnosticId::SpaceAxisDuplicateCoordinate);

    // Specialization collision via arithmetic expression [0, Side / 2] at Side = 0.
    let spec_dup_arith = analyze_source_la(
        r#"
spatium ZeroHalf<magnitudo Side> {
    axis magnitudo edge ∈ [0, Side / 2]
}
spatium BadZero = ZeroHalf<magnitudo 0>
"#,
    );
    expect_error_diag(&spec_dup_arith, DiagnosticId::SpaceAxisDuplicateCoordinate);
}

#[test]
fn rejects_incompatible_element_types_numeric_bounds_and_invalid_specializations() {
    let bad_list_elem = analyze_source_la(
        r#"
spatium S {
    axis magnitudo edge ∈ [2, "four", 8]
}
"#,
    );
    expect_error_diag(&bad_list_elem, DiagnosticId::SpaceAxisElementTypeMismatch);

    let bad_text_elem = analyze_source_la(
        r#"
spatium S {
    axis textus tag ∈ ["a", 1]
}
"#,
    );
    expect_error_diag(&bad_text_elem, DiagnosticId::SpaceAxisElementTypeMismatch);

    let negative_in_size = analyze_source_la(
        r#"
spatium S {
    axis magnitudo edge ∈ [-1, 2]
}
"#,
    );
    expect_error_diag(&negative_in_size, DiagnosticId::StoreConstantOutOfRange);

    let overflow_u8 = analyze_source_la(
        r#"
spatium S {
    axis u8 edge ∈ [2, 300]
}
"#,
    );
    expect_error_diag(&overflow_u8, DiagnosticId::StoreConstantOutOfRange);

    let bad_range_bound = analyze_source_la(
        r#"
spatium S {
    axis magnitudo edge ∈ 0 ‥ "ten"
}
"#,
    );
    expect_error_diag(&bad_range_bound, DiagnosticId::SpaceAxisElementTypeMismatch);

    let non_int_range = analyze_source_la(
        r#"
spatium S {
    axis textus tag ∈ 0 ‥ 4
}
"#,
    );
    expect_error_diag(&non_int_range, DiagnosticId::SpaceAxisRangeRequiresInteger);

    let float_range = analyze_source_la(
        r#"
spatium S {
    axis fractus f ∈ 0.0 ‥ 4.0
}
"#,
    );
    expect_error_diag(&float_range, DiagnosticId::SpaceAxisRangeRequiresInteger);

    let u8_spec_overflow = analyze_source_la(
        r#"
spatium ByteGrid<magnitudo Side> {
    axis u8 col ∈ 0 ‥ Side
}
spatium Bad = ByteGrid<magnitudo 300>
"#,
    );
    expect_error_diag(&u8_spec_overflow, DiagnosticId::SpaceSpecializationInvalid);

    let non_integral_spec = analyze_source_la(
        r#"
spatium Half<magnitudo Side> {
    axis magnitudo h ∈ [Side / 2]
}
spatium Bad = Half<magnitudo 3>
"#,
    );
    expect_error_diag(&non_integral_spec, DiagnosticId::SpaceSpecializationInvalid);
}

#[test]
fn rejects_unbounded_infinity_and_runtime_dependent_axis_domains() {
    let inf_excl = analyze_source_la(
        r#"
spatium S {
    axis magnitudo x ∈ 0 ‥ ∞
}
"#,
    );
    expect_error_diag(&inf_excl, DiagnosticId::SpaceAxisDomainUnbounded);

    let inf_incl = analyze_source_la(
        r#"
spatium S {
    axis magnitudo x ∈ 0 … ∞
}
"#,
    );
    expect_error_diag(&inf_incl, DiagnosticId::SpaceAxisDomainUnbounded);

    let neg_inf = analyze_source_la(
        r#"
spatium S {
    axis i32 x ∈ 10 ‥ -∞
}
"#,
    );
    expect_error_diag(&neg_inf, DiagnosticId::SpaceAxisDomainUnbounded);

    let inf_in_float_list = analyze_source_la(
        r#"
spatium S {
    axis fractus x ∈ [0.0, ∞]
}
"#,
    );
    expect_error_diag(&inf_in_float_list, DiagnosticId::SpaceAxisDomainUnbounded);

    let runtime_var_range = analyze_source_la(
        r#"
functio dyn_n() → u64 { redde 4 }
spatium S {
    axis magnitudo x ∈ 0 ‥ dyn_n()
}
"#,
    );
    expect_error_diag(
        &runtime_var_range,
        DiagnosticId::SpaceAxisDomainRuntimeDependent,
    );

    let runtime_call_list = analyze_source_la(
        r#"
functio pick() → u64 { redde 4 }
spatium S {
    axis magnitudo x ∈ [2, pick()]
}
"#,
    );
    expect_error_diag(
        &runtime_call_list,
        DiagnosticId::SpaceAxisDomainRuntimeDependent,
    );

    let runtime_step = analyze_source_la(
        r#"
functio dyn_s() → u64 { redde 2 }
spatium S {
    axis magnitudo x ∈ 0 ‥ 8 per dyn_s()
}
"#,
    );
    expect_error_diag(&runtime_step, DiagnosticId::SpaceAxisDomainRuntimeDependent);

    let nonpositive_step = analyze_source_la(
        r#"
spatium S {
    axis magnitudo x ∈ 0 ‥ 8 per 0
}
"#,
    );
    expect_error_diag(&nonpositive_step, DiagnosticId::RangeStepNotPositive);

    let spread_in_list = analyze_source_la(
        r#"
functio make_xs() → lista<u64> { redde [1, 2] }
spatium S {
    axis magnitudo x ∈ [0, sparge make_xs()]
}
"#,
    );
    expect_error_diag(
        &spread_in_list,
        DiagnosticId::SpaceAxisDomainRuntimeDependent,
    );

    let scalar_domain = analyze_source_la(
        r#"
spatium S {
    axis magnitudo x ∈ 42
}
"#,
    );
    expect_error_diag(
        &scalar_domain,
        DiagnosticId::SpaceAxisDomainShapeUnsupported,
    );
}

#[test]
fn distinguishes_static_axis_domain_from_runtime_value_bound_when_visiting() {
    let fixture = analyze_ok_en(
        r#"
space Grid<size Side> {
    axis size row ∈ 0 ‥ Side
    axis size edge ∈ [2, 4, 8]
}

fn runtime_bounds(u64 n) {
    let _ runtime_range ← 0 ‥ n
    let _ runtime_list ← [2, 4, 8]
}
"#,
    );
    let hir = fixture.result.hir.as_ref().expect("hir");

    struct ReadVisitor {
        static_axis_domains: usize,
        runtime_ranges: usize,
        runtime_arrays: usize,
    }
    impl HirVisitor for ReadVisitor {
        fn visit_space_axis_domain(&mut self, _domain: &HirExpression) {
            self.static_axis_domains += 1;
            // Deliberately do not delegate to `visit_expr`, proving static axis domains
            // are separated from runtime expression/bound visits.
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Range { .. } => self.runtime_ranges += 1,
                HirExpressionKind::Array(_) => self.runtime_arrays += 1,
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    let mut read = ReadVisitor {
        static_axis_domains: 0,
        runtime_ranges: 0,
        runtime_arrays: 0,
    };
    read.visit_program(hir);
    assert_eq!(read.static_axis_domains, 2);
    assert_eq!(read.runtime_ranges, 1);
    assert_eq!(read.runtime_arrays, 1);

    struct MutVisitor {
        static_axis_domains: usize,
        runtime_ranges: usize,
        runtime_arrays: usize,
    }
    impl HirVisitorMut for MutVisitor {
        fn visit_space_axis_domain_mut(&mut self, _domain: &mut HirExpression) {
            self.static_axis_domains += 1;
        }

        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            match &expr.kind {
                HirExpressionKind::Range { .. } => self.runtime_ranges += 1,
                HirExpressionKind::Array(_) => self.runtime_arrays += 1,
                _ => {}
            }
            walk_expr_mut(self, expr);
        }
    }

    let mut hir_mut = hir.clone();
    let mut mut_visit = MutVisitor {
        static_axis_domains: 0,
        runtime_ranges: 0,
        runtime_arrays: 0,
    };
    mut_visit.visit_program_mut(&mut hir_mut);
    assert_eq!(mut_visit.static_axis_domains, 2);
    assert_eq!(mut_visit.runtime_ranges, 1);
    assert_eq!(mut_visit.runtime_arrays, 1);
}

#[test]
fn const_list_axis_domain_reports_unsupported_shape() {
    let fixture = analyze_source_la(
        r#"
fixum lista<signatus> XS = [1, 2]
spatium S {
    axis magnitudo x ∈ XS
}
"#,
    );
    expect_error_diag(&fixture, DiagnosticId::SpaceAxisDomainShapeUnsupported);
    assert!(
        !fixture
            .result
            .diagnostics
            .iter()
            .any(|d| { d.diagnostic_id == Some(DiagnosticId::SpaceAxisDomainRuntimeDependent) })
    );
}

#[test]
fn named_point_axes_same_domain_distinct_binders_and_metrics() {
    let fixture = analyze_ok_en(
        r#"
space Worker {
    axis unsigned team ∈ 0 ‥ 4
    axis unsigned slot ∈ 0 ‥ 8
}
space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
}
"#,
    );
    let worker_id = space_def_id(&fixture, "Worker");
    let link_id = space_def_id(&fixture, "Link");
    let types = &fixture.result.types;

    // Scalar Worker axes stay completely unchanged.
    let worker_spec = types.space_domain(worker_id).expect("Worker domain");
    assert_eq!(worker_spec.rank(), 2);
    assert!(matches!(
        worker_spec.axes[0].domain,
        SpaceAxisDomain::IntRange { .. }
    ));
    assert!(matches!(
        worker_spec.axes[1].domain,
        SpaceAxisDomain::IntRange { .. }
    ));

    let link_spec = types.space_domain(link_id).expect("Link domain");
    assert_eq!(link_spec.rank(), 2);
    assert_eq!(fixture.interner.resolve(link_spec.axes[0].name), "sender");
    assert_eq!(fixture.interner.resolve(link_spec.axes[1].name), "receiver");
    assert_ne!(link_spec.axes[0].def_id, link_spec.axes[1].def_id);
    assert_eq!(link_spec.axes[0].order, 0);
    assert_eq!(link_spec.axes[1].order, 1);
    for axis in &link_spec.axes {
        assert_eq!(*types.get(axis.ty), Type::Point(SpaceRef::Named(worker_id)));
        assert_eq!(
            axis.domain,
            SpaceAxisDomain::Space(SpaceRef::Named(worker_id))
        );
        assert_eq!(*types.get_index(axis.extent), IndexExpr::Literal(32));
        assert!(!axis.requires_runtime_uniqueness_check);
    }

    let metrics = link_spec.metrics(types).expect("Link metrics");
    assert_eq!(metrics.shape, vec![Some(32), Some(32)]);
    assert_eq!(
        metrics.capacity,
        Some(radix_types::space_count::SpaceCount::from(1024_u128))
    );
    assert_eq!(
        metrics.cardinality,
        radix_types::SpaceCardinality::Exact(radix_types::space_count::SpaceCount::from(1024_u128))
    );
}

#[test]
fn named_point_axis_preserves_filtered_source_and_ruling_5() {
    // Declare dependent spaces before Worker and Senior to exercise dependency ordering.
    let fixture = analyze_ok_en(
        r#"
space SupervisorLink {
    axis point<Worker> supervisor ∈ Senior
}
space SeniorOnly {
    axis point<Senior> supervisor ∈ Senior
}
space Worker {
    axis unsigned id ∈ 0 ‥ 8
}
space Senior = Worker {
    with id ≽ 4
}
"#,
    );
    let worker_id = space_def_id(&fixture, "Worker");
    let senior_id = space_def_id(&fixture, "Senior");
    let types = &fixture.result.types;

    // Widened coordinate type with filtered source domain retains point<Worker> and extent 4.
    let sup_spec = types
        .space_domain(space_def_id(&fixture, "SupervisorLink"))
        .expect("SupervisorLink domain");
    assert_eq!(sup_spec.rank(), 1);
    assert_eq!(
        *types.get(sup_spec.axes[0].ty),
        Type::Point(SpaceRef::Named(worker_id))
    );
    assert_eq!(
        sup_spec.axes[0].domain,
        SpaceAxisDomain::Space(SpaceRef::Named(senior_id))
    );
    assert_eq!(
        *types.get_index(sup_spec.axes[0].extent),
        IndexExpr::Literal(4)
    );
    let sup_metrics = sup_spec.metrics(types).expect("SupervisorLink metrics");
    assert_eq!(sup_metrics.shape, vec![Some(4)]);
    assert_eq!(
        sup_metrics.cardinality,
        radix_types::SpaceCardinality::Exact(radix_types::space_count::SpaceCount::from(4_u128))
    );

    // Exact coordinate type with filtered source domain retains point<Senior> and extent 4.
    let senior_only = types
        .space_domain(space_def_id(&fixture, "SeniorOnly"))
        .expect("SeniorOnly domain");
    assert_eq!(
        *types.get(senior_only.axes[0].ty),
        Type::Point(SpaceRef::Named(senior_id))
    );
    assert_eq!(
        senior_only.axes[0].domain,
        SpaceAxisDomain::Space(SpaceRef::Named(senior_id))
    );
    assert_eq!(
        *types.get_index(senior_only.axes[0].extent),
        IndexExpr::Literal(4)
    );

    // Reverse declaration (point<Senior> drawn from Worker) must fail at Worker's authored span.
    let reverse_src = r#"
space Worker {
    axis unsigned id ∈ 0 ‥ 8
}
space Senior = Worker {
    with id ≽ 4
}
space Bad {
    axis point<Senior> supervisor ∈ Worker
}
"#;
    let reverse = analyze_source_with_config(reverse_src, {
        let mut config = PassConfig::for_checking();
        config.locale_pack = Some(en_pack());
        config
    });
    let diag = expect_error_diag(&reverse, DiagnosticId::SpaceAxisElementTypeMismatch);
    let expected_start = reverse_src.rfind("Worker").expect("Worker domain span") as u32;
    assert_eq!(diag.span.start, expected_start);

    // Outer constraint cannot repair an invalid axis declaration (Ruling 5 rule 4).
    let repaired_src = r#"
space Worker {
    axis unsigned id ∈ 0 ‥ 8
}
space Senior = Worker {
    with id ≽ 4
}
space StillBad {
    axis point<Senior> supervisor ∈ Worker
    with supervisor.id ≽ 4
}
"#;
    let repaired = analyze_source_with_config(repaired_src, {
        let mut config = PassConfig::for_checking();
        config.locale_pack = Some(en_pack());
        config
    });
    let diag = expect_error_diag(&repaired, DiagnosticId::SpaceAxisElementTypeMismatch);
    let expected_start = repaired_src.rfind("Worker").expect("Worker domain span") as u32;
    assert_eq!(diag.span.start, expected_start);

    // Unrelated domain is incompatible.
    let unrelated_src = r#"
space Worker { axis unsigned id ∈ 0 ‥ 8 }
space Other { axis unsigned id ∈ 0 ‥ 8 }
space Bad { axis point<Other> x ∈ Worker }
"#;
    let unrelated = analyze_source_with_config(unrelated_src, {
        let mut config = PassConfig::for_checking();
        config.locale_pack = Some(en_pack());
        config
    });
    let diag = expect_error_diag(&unrelated, DiagnosticId::SpaceAxisElementTypeMismatch);
    assert_eq!(
        diag.span.start,
        unrelated_src.rfind("Worker").expect("Worker span") as u32
    );

    // Mapping space with compatible point type is now admitted (#4412) as 1 dimension.
    let mapping = analyze_ok_en(
        r#"
space Bit { axis bool b ∈ [false, true] }
space Map = Bit → Bit
space Config { axis point<Map> m ∈ Map }
"#,
    );
    let map_id = space_def_id(&mapping, "Map");
    let config_spec = mapping
        .result
        .types
        .space_domain(space_def_id(&mapping, "Config"))
        .expect("Config domain");
    assert_eq!(config_spec.rank(), 1);
    assert_eq!(
        config_spec.axes[0].domain,
        SpaceAxisDomain::Space(SpaceRef::Named(map_id))
    );
    assert_eq!(
        *mapping.result.types.get_index(config_spec.axes[0].extent),
        IndexExpr::Literal(4)
    );
}

#[test]
fn named_point_axis_absent_non_space_and_cycles_report_authored_spans() {
    let en = || {
        let mut config = PassConfig::for_checking();
        config.locale_pack = Some(en_pack());
        config
    };

    let absent_src = r#"
space Worker { axis unsigned id ∈ 0 ‥ 8 }
space Bad { axis point<Worker> w ∈ Missing }
"#;
    let absent = analyze_source_with_config(absent_src, en());
    let diag = expect_error_diag(&absent, DiagnosticId::SpaceUnknown);
    assert_eq!(
        diag.span.start,
        absent_src.rfind("Missing").expect("Missing span") as u32
    );

    let non_space_src = r#"
class Foo {}
space Worker { axis unsigned id ∈ 0 ‥ 8 }
space Bad { axis point<Worker> w ∈ Foo }
"#;
    let non_space = analyze_source_with_config(non_space_src, en());
    let diag = expect_error_diag(&non_space, DiagnosticId::SpaceNameNotSpace);
    assert_eq!(
        diag.span.start,
        non_space_src.rfind("Foo").expect("Foo span") as u32
    );

    let self_cycle_src = "space A {\n    axis point<A> x ∈ A\n}\n";
    let self_cycle = analyze_source_with_config(self_cycle_src, en());
    let diag = expect_error_diag(&self_cycle, DiagnosticId::SpaceDerivedCycle);
    assert_eq!(
        diag.span.start,
        self_cycle_src.rfind('A').expect("self-cycle domain span") as u32
    );

    let mutual_src = r#"
space A { axis point<B> x ∈ B }
space B { axis point<A> y ∈ A }
"#;
    let mutual = analyze_source_with_config(mutual_src, en());
    let cycle_diags: Vec<_> = mutual
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::SpaceDerivedCycle))
        .collect();
    assert_eq!(cycle_diags.len(), 2, "{cycle_diags:?}");
    let starts: Vec<u32> = cycle_diags.iter().map(|d| d.span.start).collect();
    assert!(starts.contains(&(mutual_src.find("∈ B").unwrap() as u32 + "∈ ".len() as u32)));
    assert!(starts.contains(&(mutual_src.find("∈ A").unwrap() as u32 + "∈ ".len() as u32)));

    let mixed_src = r#"
space A { axis point<B> x ∈ B }
space B = A
"#;
    let mixed = analyze_source_with_config(mixed_src, en());
    expect_error_diag(&mixed, DiagnosticId::SpaceDerivedCycle);

    // Scalar axis given a space domain is rejected.
    let scalar_src = r#"
space Worker { axis unsigned id ∈ 0 ‥ 8 }
space Bad { axis unsigned x ∈ Worker }
"#;
    let scalar = analyze_source_with_config(scalar_src, en());
    expect_error_diag(&scalar, DiagnosticId::SpaceAxisElementTypeMismatch);
}

#[test]
fn named_point_axis_count_query_does_not_expand_large_or_empty_domain() {
    let fixture = analyze_ok_en(
        r#"
space Big {
    axis unsigned a ∈ 0 ‥ 1000000
    axis unsigned b ∈ 0 ‥ 1000000
}
space BigPairs {
    axis point<Big> first ∈ Big
    axis point<Big> second ∈ Big
}
space Small {
    axis unsigned id ∈ 0 ‥ 4
}
space Empty = Small {
    without id ≽ 0
}
space OverEmpty {
    axis point<Empty> e ∈ Empty
    axis bool b ∈ [false, true]
}
"#,
    );
    let types = &fixture.result.types;
    let big_id = space_def_id(&fixture, "Big");
    let big_pairs = types
        .space_domain(space_def_id(&fixture, "BigPairs"))
        .expect("BigPairs domain");
    assert_eq!(
        big_pairs.axes[0].domain,
        SpaceAxisDomain::Space(SpaceRef::Named(big_id))
    );
    assert_eq!(
        *types.get_index(big_pairs.axes[0].extent),
        IndexExpr::Literal(1_000_000_000_000)
    );
    let expected =
        radix_types::space_count::SpaceCount::from(1_000_000_000_000_u128 * 1_000_000_000_000_u128);
    let metrics = big_pairs.metrics(types).expect("BigPairs metrics");
    assert_eq!(metrics.capacity, Some(expected.clone()));
    assert_eq!(
        metrics.cardinality,
        radix_types::SpaceCardinality::Exact(expected)
    );

    let over_empty = types
        .space_domain(space_def_id(&fixture, "OverEmpty"))
        .expect("OverEmpty domain");
    assert_eq!(
        *types.get_index(over_empty.axes[0].extent),
        IndexExpr::Literal(0)
    );
    let empty_metrics = over_empty.metrics(types).expect("OverEmpty metrics");
    assert_eq!(empty_metrics.shape, vec![Some(0), Some(2)]);
    assert_eq!(
        empty_metrics.capacity,
        Some(radix_types::space_count::SpaceCount::ZERO)
    );
    assert_eq!(
        empty_metrics.cardinality,
        radix_types::SpaceCardinality::Exact(radix_types::space_count::SpaceCount::ZERO)
    );

    // Rehydration from HIR preserves named point-axis domains and extents.
    let hir = fixture.result.hir.as_ref().expect("HIR");
    let mut rebuilt = types.clone();
    rebuilt.remove_space_domain(space_def_id(&fixture, "BigPairs"));
    rebuilt.remove_space_domain(space_def_id(&fixture, "OverEmpty"));
    super::space::reconstruct_space_domains_from_hir(hir, &mut rebuilt, &fixture.result.resolver);
    let rebuilt_pairs = rebuilt
        .space_domain(space_def_id(&fixture, "BigPairs"))
        .expect("rebuilt BigPairs");
    assert_eq!(
        rebuilt_pairs.axes[0].domain,
        SpaceAxisDomain::Space(SpaceRef::Named(big_id))
    );
    let rebuilt_empty = rebuilt
        .space_domain(space_def_id(&fixture, "OverEmpty"))
        .expect("rebuilt OverEmpty");
    assert_eq!(
        *rebuilt.get_index(rebuilt_empty.axes[0].extent),
        IndexExpr::Literal(0)
    );
}

#[test]
fn mapping_axes_admit_placement_topology_and_nested_outputs_with_projection_calls() {
    let fixture = analyze_ok_en(
        r#"
space Bit { axis bool value ∈ [false, true] }
space Worker { axis unsigned id ∈ 0 ‥ 2 }
space Slot { axis unsigned s ∈ 0 ‥ 3 }
space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
}
space Placement = Worker → Slot
space Topology = Link → Bit
space Nested = Worker → (Slot → Bit)
space Inner = Slot → Bit
space Outer = Worker → Inner
space Config {
    axis point<Placement> placement ∈ Placement
    axis point<Topology> topology ∈ Topology
    axis point<Nested> table ∈ Nested
    axis point<Outer> curried ∈ Outer
}

fn direct_placement(point<Config> cfg, point<Worker> w) → point<Slot> {
    return cfg.placement(w)
}
fn bound_placement(point<Config> cfg, point<Worker> w) → point<Slot> {
    let point<Placement> p ← cfg.placement
    return p(w)
}
fn direct_topology(point<Config> cfg, point<Link> l) → point<Bit> {
    return cfg.topology(l)
}
fn bound_topology(point<Config> cfg, point<Link> l) → point<Bit> {
    let point<Topology> t ← cfg.topology
    return t(l)
}
fn nested_mid(point<Config> cfg, point<Worker> w) → point<Slot → Bit> {
    return cfg.table(w)
}
fn nested_call(point<Config> cfg, point<Worker> w, point<Slot> s) → point<Bit> {
    return cfg.table(w)(s)
}
fn curried_mid(point<Config> cfg, point<Worker> w) → point<Inner> {
    return cfg.curried(w)
}
fn curried_call(point<Config> cfg, point<Worker> w, point<Slot> s) → point<Bit> {
    return cfg.curried(w)(s)
}
"#,
    );
    let types = &fixture.result.types;
    let placement_id = space_def_id(&fixture, "Placement");
    let topology_id = space_def_id(&fixture, "Topology");
    let nested_id = space_def_id(&fixture, "Nested");
    let outer_id = space_def_id(&fixture, "Outer");
    let config_id = space_def_id(&fixture, "Config");
    let config_spec = types.space_domain(config_id).expect("Config domain");

    // Ruling 2: each named mapping axis contributes exactly 1 logical dimension.
    assert_eq!(config_spec.rank(), 4);
    assert_eq!(
        fixture.interner.resolve(config_spec.axes[0].name),
        "placement"
    );
    assert_eq!(
        fixture.interner.resolve(config_spec.axes[1].name),
        "topology"
    );
    assert_eq!(fixture.interner.resolve(config_spec.axes[2].name), "table");
    assert_eq!(
        fixture.interner.resolve(config_spec.axes[3].name),
        "curried"
    );
    assert_eq!(
        config_spec.axes[0].domain,
        SpaceAxisDomain::Space(SpaceRef::Named(placement_id))
    );
    assert_eq!(
        config_spec.axes[1].domain,
        SpaceAxisDomain::Space(SpaceRef::Named(topology_id))
    );
    assert_eq!(
        config_spec.axes[2].domain,
        SpaceAxisDomain::Space(SpaceRef::Named(nested_id))
    );
    assert_eq!(
        config_spec.axes[3].domain,
        SpaceAxisDomain::Space(SpaceRef::Named(outer_id))
    );
    // Slot^Worker = 3^2 = 9; Bit^Link = 2^(2*2) = 16; (Bit^Slot)^Worker = (2^3)^2 = 64.
    let metrics = config_spec.metrics(types).expect("Config metrics");
    assert_eq!(metrics.shape, vec![Some(9), Some(16), Some(64), Some(64)]);
    assert_eq!(
        metrics.capacity,
        Some(radix_types::space_count::SpaceCount::from(
            9_u128 * 16 * 64 * 64
        ))
    );
    assert_eq!(
        metrics.cardinality,
        radix_types::SpaceCardinality::Exact(radix_types::space_count::SpaceCount::from(
            9_u128 * 16 * 64 * 64
        ))
    );

    // Rehydration from HIR preserves mapping axis domains and extents.
    let hir = fixture.result.hir.as_ref().expect("HIR");
    let mut rebuilt = types.clone();
    rebuilt.remove_space_domain(config_id);
    super::space::reconstruct_space_domains_from_hir(hir, &mut rebuilt, &fixture.result.resolver);
    let rebuilt_cfg = rebuilt.space_domain(config_id).expect("rebuilt Config");
    assert_eq!(rebuilt_cfg.rank(), 4);
    assert_eq!(
        rebuilt_cfg.axes[0].domain,
        SpaceAxisDomain::Space(SpaceRef::Named(placement_id))
    );
    assert_eq!(
        rebuilt_cfg.axes[1].domain,
        SpaceAxisDomain::Space(SpaceRef::Named(topology_id))
    );
    assert_eq!(
        *rebuilt.get_index(rebuilt_cfg.axes[0].extent),
        IndexExpr::Literal(9)
    );
    assert_eq!(
        *rebuilt.get_index(rebuilt_cfg.axes[1].extent),
        IndexExpr::Literal(16)
    );
}

#[test]
fn mapping_axes_wide_topology_stays_one_dimension_without_expanding() {
    let fixture = analyze_ok_en(
        r#"
space Bit { axis bool value ∈ [false, true] }
space Worker {
    axis unsigned team ∈ 0 ‥ 4
    axis unsigned slot ∈ 0 ‥ 8
}
space Slot { axis unsigned s ∈ 0 ‥ 3 }
space AllPairs {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
}
space Placement = Worker → Slot
space Topology = AllPairs → Bit
space Config {
    axis point<Placement> placement ∈ Placement
    axis point<Topology> topology ∈ Topology
}
fn read_bit(point<Config> cfg, point<AllPairs> link) → point<Bit> {
    return cfg.topology(link)
}
fn read_slot(point<Config> cfg, point<Worker> w) → point<Slot> {
    return cfg.placement(w)
}
"#,
    );
    let types = &fixture.result.types;
    let config_spec = types
        .space_domain(space_def_id(&fixture, "Config"))
        .expect("Config domain");
    assert_eq!(config_spec.rank(), 2);
    // 3^32 fits in u64; 2^1024 exceeds u64 and remains Unspecified without expanding.
    let expected_placement = 3_u64.pow(32);
    let metrics = config_spec.metrics(types).expect("Config metrics");
    assert_eq!(metrics.shape, vec![Some(expected_placement), None]);
    assert_eq!(metrics.capacity, None);
    assert_eq!(
        metrics.cardinality,
        radix_types::SpaceCardinality::Unknown {
            reason: radix_types::SpaceCardinalityUnknownReason::Symbolic,
        }
    );
}

#[test]
fn mapping_axes_reject_wrong_keys_codomains_cycles_and_preserve_flat_product() {
    let en = || {
        let mut config = PassConfig::for_checking();
        config.locale_pack = Some(en_pack());
        config
    };
    let prefix = r#"
space Bit { axis bool value ∈ [false, true] }
space Worker { axis unsigned id ∈ 0 ‥ 2 }
space Slot { axis unsigned s ∈ 0 ‥ 3 }
space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
}
space Placement = Worker → Slot
space Topology = Link → Bit
space WrongCodomain = Worker → Bit
space Nested = Worker → (Slot → Bit)
space Config {
    axis point<Placement> placement ∈ Placement
    axis point<Topology> topology ∈ Topology
    axis point<Nested> table ∈ Nested
}
"#;

    // Wrong key types and arity on projected mapping calls.
    for body in [
        "fn bad(point<Config> cfg, point<Link> l) → point<Slot> { return cfg.placement(l) }",
        "fn bad(point<Config> cfg, point<Worker> w) → point<Bit> { return cfg.topology(w) }",
        "fn bad(point<Config> cfg) → point<Slot> { return cfg.placement() }",
        "fn bad(point<Config> cfg, point<Worker> w) → point<Slot> { return cfg.placement(w, w) }",
        "fn bad(point<Config> cfg, point<Slot> s) → point<Slot → Bit> { return cfg.table(s) }",
        "fn bad(point<Config> cfg, point<Worker> w) → point<Bit> { return cfg.table(w)(w) }",
        "fn bad(point<Config> cfg, point<Link> l) → point<Slot> { let point<Placement> p ← cfg.placement\n return p(l) }",
    ] {
        let unit = analyze_source_with_config(&format!("{prefix}\n{body}"), en());
        assert!(!unit.success(), "must reject: {body}");
    }

    // Incompatible codomain / domain / scalar axis declarations (Ruling 5).
    for decl in [
        "space Bad { axis point<Worker → Bit> p ∈ Placement }",
        "space Bad { axis point<WrongCodomain> p ∈ Placement }",
        "space Bad { axis point<Placement> t ∈ Topology }",
        "space Bad { axis point<Topology> p ∈ Placement }",
        "space Bad { axis unsigned p ∈ Placement }",
    ] {
        let unit = analyze_source_with_config(&format!("{prefix}\n{decl}"), en());
        expect_error_diag(&unit, DiagnosticId::SpaceAxisElementTypeMismatch);
    }

    // Generic unspecialized mapping space as axis domain is rejected.
    let generic = analyze_source_with_config(
        r#"
space Bit { axis bool value ∈ [false, true] }
space Axis<size N> { axis size x ∈ 0 ‥ N }
space GenMap<size N> = Axis<size N> → Bit
space Bad { axis point<GenMap<size 2>> m ∈ GenMap }
"#,
        en(),
    );
    expect_error_diag(&generic, DiagnosticId::SpaceAxisDomainShapeUnsupported);

    // Specialized mapping refinement as axis domain fails closed with SpaceMappingNotImplemented.
    let refined = analyze_source_with_config(
        r#"
space Axis<size N> { axis size x ∈ 0 ‥ 3 }
space Bit { axis bool value ∈ [false, true] }
space Map<size N> = (Axis<size N> { with x ≺ N }) → Bit
space Bound = Map<size 2>
space Bad { axis point<Bound> m ∈ Bound }
"#,
        en(),
    );
    expect_error_diag(&refined, DiagnosticId::SpaceMappingNotImplemented);

    // Recursive / cyclic references through mapping axes report SpaceDerivedCycle (E1999).
    let direct_cycle = analyze_source_with_config(
        r#"
space Bit { axis bool value ∈ [false, true] }
space A = B → Bit
space B { axis point<A> x ∈ A }
"#,
        en(),
    );
    expect_error_diag(&direct_cycle, DiagnosticId::SpaceDerivedCycle);

    let nested_cycle = analyze_source_with_config(
        r#"
space Bit { axis bool value ∈ [false, true] }
space M = Bit → A
space A { axis point<M> x ∈ M }
"#,
        en(),
    );
    expect_error_diag(&nested_cycle, DiagnosticId::SpaceDerivedCycle);

    let alias_cycle = analyze_source_with_config(
        r#"
space Bit { axis bool value ∈ [false, true] }
space N = A → Bit
space M = N
space A { axis point<M> x ∈ M }
"#,
        en(),
    );
    expect_error_diag(&alias_cycle, DiagnosticId::SpaceDerivedCycle);

    // Flat Cartesian product contract stays intact: duplicate axis names still emit E1997,
    // while disjoint axis names compose cleanly preserving mapping axis descriptors.
    let dup_product =
        analyze_source_with_config(&format!("{prefix}\nspace Dup = Config × Config\n"), en());
    expect_error_diag(&dup_product, DiagnosticId::SpaceDuplicateAxis);

    let ok_product = analyze_ok_en(&format!(
        "{prefix}\nspace Extra {{ axis bool flag ∈ [false, true] }}\nspace Combined = Config × Extra\n"
    ));
    let combined_spec = ok_product
        .result
        .types
        .space_domain(space_def_id(&ok_product, "Combined"))
        .expect("Combined domain");
    assert_eq!(combined_spec.rank(), 4);
    assert_eq!(
        combined_spec.axes[0].domain,
        SpaceAxisDomain::Space(SpaceRef::Named(space_def_id(&ok_product, "Placement")))
    );
    assert_eq!(
        combined_spec.axes[1].domain,
        SpaceAxisDomain::Space(SpaceRef::Named(space_def_id(&ok_product, "Topology")))
    );
    assert_eq!(
        combined_spec.axes[2].domain,
        SpaceAxisDomain::Space(SpaceRef::Named(space_def_id(&ok_product, "Nested")))
    );
}

#[test]
fn mapping_axis_configuration_counts_cover_automaton_topology_nested_empty_and_deferred() {
    use radix_types::space_count::SpaceCount;
    use radix_types::space_expr::{SpaceExprArena, SpaceMemberCount};
    use radix_types::space_mapping::{MappingNumericError, member_count, numeric_count};

    let mut fixture = analyze_ok_en(
        r#"
space Bit { axis bool value ∈ [false, true] }
space Triple {
    axis bool a ∈ [false, true]
    axis bool b ∈ [false, true]
    axis bool c ∈ [false, true]
}
space Cell { axis unsigned i ∈ 0 ‥ 8 }
space Rule = Triple → Bit
space Board = Cell → Bit
space Automaton {
    axis point<Rule> rule ∈ Rule
    axis point<Board> board ∈ Board
}

space Worker {
    axis unsigned team ∈ 0 ‥ 4
    axis unsigned slot ∈ 0 ‥ 8
}
space Link {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
    with sender.team ≡ receiver.team
    without sender.slot ≡ receiver.slot
}
space Topology = Link → Bit
space Config {
    axis point<Worker> lead ∈ Worker
    axis point<Topology> topology ∈ Topology
}

space AllPairs {
    axis point<Worker> sender ∈ Worker
    axis point<Worker> receiver ∈ Worker
}
space BigTopo = AllPairs → Bit
space HyperTopo = BigTopo → Bit
space HyperConfig {
    axis point<Worker> lead ∈ Worker
    axis point<HyperTopo> topo ∈ HyperTopo
}

space Empty { axis unsigned id ∈ 0 ‥ 0 }
space EmptyMap = Empty → Bit
space NoMap = Worker → Empty
space WithEmptyMap {
    axis point<Worker> lead ∈ Worker
    axis point<EmptyMap> m ∈ EmptyMap
}
space WithNoMap {
    axis point<Worker> lead ∈ Worker
    axis point<NoMap> m ∈ NoMap
}
space WithEmptyAxis {
    axis point<Empty> e ∈ Empty
    axis point<Topology> topo ∈ Topology
}

space FilteredConfig {
    axis point<Worker> lead ∈ Worker
    axis point<Topology> topology ∈ Topology
    with lead.team ≡ 0
}
space Large {
    axis unsigned i ∈ 0 ‥ 1000000
    with i ≡ 2
}
space DeferredMap = Large → Bit
space WithDeferredMap {
    axis point<Worker> lead ∈ Worker
    axis point<DeferredMap> m ∈ DeferredMap
}
"#,
    );
    let auto_id = space_def_id(&fixture, "Automaton");
    let cfg_id = space_def_id(&fixture, "Config");
    let hyper_id = space_def_id(&fixture, "HyperConfig");
    let empty_map_id = space_def_id(&fixture, "WithEmptyMap");
    let no_map_id = space_def_id(&fixture, "WithNoMap");
    let empty_axis_id = space_def_id(&fixture, "WithEmptyAxis");
    let filtered_id = space_def_id(&fixture, "FilteredConfig");
    let deferred_id = space_def_id(&fixture, "WithDeferredMap");

    let auto_metrics = fixture
        .result
        .types
        .space_domain(auto_id)
        .expect("Automaton")
        .metrics(&fixture.result.types)
        .expect("Automaton metrics");
    assert_eq!(auto_metrics.rank, 2);
    assert_eq!(auto_metrics.shape, vec![Some(256), Some(256)]);
    assert_eq!(auto_metrics.capacity, Some(SpaceCount::from(65_536)));
    assert_eq!(
        auto_metrics.cardinality,
        radix_types::SpaceCardinality::Exact(SpaceCount::from(65_536))
    );

    let cfg_metrics = fixture
        .result
        .types
        .space_domain(cfg_id)
        .expect("Config")
        .metrics(&fixture.result.types)
        .expect("Config metrics");
    assert_eq!(cfg_metrics.rank, 2);
    assert_eq!(cfg_metrics.shape, vec![Some(32), None]);
    assert_eq!(cfg_metrics.capacity, None);

    let types = &mut fixture.result.types;
    let mut arena = SpaceExprArena::default();
    let expected_cfg = SpaceCount::from_magnus(handroll::Magnus::one().shl(229).unwrap()).unwrap();
    assert_eq!(
        numeric_count(&SpaceRef::Named(cfg_id), types),
        Ok(expected_cfg)
    );
    assert_eq!(
        numeric_count(&SpaceRef::Named(auto_id), types),
        Ok(SpaceCount::from(65_536))
    );
    let Some(SpaceMemberCount::Exact(hyper_expr)) =
        member_count(&SpaceRef::Named(hyper_id), types, &mut arena).unwrap()
    else {
        panic!("expected exact factored expression for HyperConfig");
    };
    assert!(arena.is_concrete(hyper_expr));
    assert!(
        arena
            .render(hyper_expr, 4096)
            .unwrap()
            .starts_with("(32 × (2 ^ ")
    );
    assert_eq!(
        numeric_count(&SpaceRef::Named(hyper_id), types),
        Err(MappingNumericError::BudgetExceeded)
    );
    assert_eq!(
        numeric_count(&SpaceRef::Named(empty_map_id), types),
        Ok(SpaceCount::from(32))
    );
    assert_eq!(
        numeric_count(&SpaceRef::Named(no_map_id), types),
        Ok(SpaceCount::ZERO)
    );
    assert_eq!(
        numeric_count(&SpaceRef::Named(empty_axis_id), types),
        Ok(SpaceCount::ZERO)
    );
    assert_eq!(
        member_count(&SpaceRef::Named(filtered_id), types, &mut arena).unwrap(),
        Some(SpaceMemberCount::UnknownPredicate)
    );
    assert_eq!(
        numeric_count(&SpaceRef::Named(filtered_id), types),
        Err(MappingNumericError::DeferredPredicate)
    );
    assert_eq!(
        member_count(&SpaceRef::Named(deferred_id), types, &mut arena).unwrap(),
        Some(SpaceMemberCount::UnknownPredicate)
    );
    assert_eq!(
        numeric_count(&SpaceRef::Named(deferred_id), types),
        Err(MappingNumericError::DeferredPredicate)
    );
}
