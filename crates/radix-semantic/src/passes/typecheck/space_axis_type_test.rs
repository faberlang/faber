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
