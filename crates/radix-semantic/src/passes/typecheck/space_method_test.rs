//! Typechecking, restriction, and axis-dependency tests for expression-only `spatium` methods.
//!
//! Covers issue #3034 requirements:
//! - Resolving and typechecking zero-argument expression-only space methods against enclosing
//!   axes and `size` generic parameters.
//! - Recording minimal, declaration-ordered, deduplicated axis dependencies (`axis_deps`) on
//!   both [`SpaceDomainSpec`] and [`HirSpaceMethod`] (e.g. `{edge}` vs `{edge, channels}`),
//!   including transitive dependencies across acyclic sibling method calls.
//! - Ensuring adding methods leaves rank, cardinality/extents, and point storage unchanged, and
//!   that methods are never writable fields or axis binders.
//! - Rejecting invalid result types, direct/mutual recursion cycles, arbitrary calls, external
//!   captures, mutation, allocation, statement/control-flow forms, and axis/method collisions.

use radix_diagnostics::DiagnosticId;
use radix_hir::{DefId, HirItemKind, HirSpaceDecl};
use radix_types::{IndexExpr, Primitive, Type};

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

fn analyze_source_en(source: &str) -> AnalyzedFixture {
    let mut config = PassConfig::for_checking();
    config.locale_pack = Some(en_pack());
    analyze_source_with_config(source, config)
}

#[test]
fn mapping_closure_totality_admission() {
    let fixture = analyze_source_en(
        r#"
space Bit { axis bool value ∈ [false, true] }
space Logic = Bit → Bit
space Alias = Logic
main {
    let point<Logic> flip ← fn (point<Bit> x) ∴ when x.value then Bit[0] else Bit[1]
    let point<Alias> block ← fn (point<Bit> x) { return when x.value then Bit[0] else Bit[1] }
    let point<Logic> identity ← fn (point<Bit> x) ∴ x
    let point<Logic> constant ← fn (point<Bit> x) ∴ Bit[0]
    let point<Logic> disciplined ← fn (point<Bit> x) pure static ∴ x
    let list<point<Logic>> fs ← [fn (point<Bit> x) ∴ x]
    let tuple<point<Logic>, signed> pair ← [fn (point<Bit> x) ∴ x, 1]
}
"#,
    );
    assert!(
        fixture.success(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn mapping_closure_rejects_unproved_bodies() {
    for expression in [
        "fn (point<Other> x) ∴ Bit[0]",
        "fn (point<Bit> x) ∴ Other[0]",
        "fn (point<Bit> x) ∴ Bit[2]",
        "fn (point<Bit> x) ∴ external(x)",
        "fn (point<Bit> x) ∴ captured",
        "fn (point<Bit> x) ∴ Bit[x.value]",
        "fn (point<Bit> x) capture ∴ x",
        "fn (point<Bit> x) pure ∴ external(x)",
        "fn (point<Bit> x) async ∴ x",
        "fn (point<Bit> x) generator ∴ x",
    ] {
        let source = format!(
            r#"
space Bit {{ axis bool value ∈ [false, true] }}
space Other {{ axis bool value ∈ [false, true] }}
space Logic = Bit → Bit
fn external(point<Bit> x) → point<Bit> ∴ x
main {{
    mut point<Bit> captured ← Bit[0]
    let point<Logic> f ← {expression}
}}
"#
        );
        let fixture = analyze_source_en(&source);
        assert!(!fixture.success(), "accepted {expression}");
    }
}

#[test]
fn mapping_closure_rejects_unsafe_values_in_aggregate_and_conversion_slots() {
    for (declaration, needs_proof_diagnostic) in [
        (
            "let list<point<Logic>> fs ← [fn (point<Bit> x) ∴ external(x)]",
            true,
        ),
        (
            "let tuple<point<Logic>, signed> pair ← [fn (point<Bit> x) ∴ external(x), 1]",
            true,
        ),
        (
            "let point<Logic> f ← (fn (point<Bit> x) ∴ external(x)) ↦ point<Logic>",
            false,
        ),
    ] {
        let source = format!(
            r#"
space Bit {{ axis bool value ∈ [false, true] }}
space Logic = Bit → Bit
fn external(point<Bit> x) → point<Bit> ∴ x
main {{ {declaration} }}
"#
        );
        let fixture = analyze_source_en(&source);
        assert!(!fixture.success(), "accepted {declaration}");
        if needs_proof_diagnostic {
            expect_error_diag(&fixture, DiagnosticId::SpaceMappingClosureUnproven);
        }
    }
}

#[test]
fn mapping_closure_rejects_unproven_refined_codomain() {
    let fixture = analyze_source_en(
        r#"
space Bit { axis bool value ∈ [false, true] }
space TrueBit = Bit { without value ≡ false }
space Logic = Bit → TrueBit
main {
    let point<Logic> bad ← fn (point<Bit> x) ∴ Bit[0]
}
"#,
    );
    assert!(!fixture.success());
}

#[test]
fn mapping_closure_refuses_subset_constant_without_ordinal_conversion() {
    let fixture = analyze_source_en(
        r#"
space Bit { axis bool value ∈ [false, true] }
space TrueBit = Bit { with value ≡ true }
space Logic = Bit → Bit
main { let point<Logic> f ← fn (point<Bit> x) ∴ TrueBit[0] }
"#,
    );
    expect_error_diag(&fixture, DiagnosticId::SpaceMappingClosureUnproven);
}

#[test]
fn mapping_closure_refuses_narrower_explicit_return_signature() {
    let fixture = analyze_source_en(
        r#"
space Bit { axis bool value ∈ [false, true] }
space TrueBit = Bit { with value ≡ true }
space Logic = TrueBit → Bit
main { let point<Logic> f ← fn (point<TrueBit> x) → point<TrueBit> ∴ x }
"#,
    );
    expect_error_diag(&fixture, DiagnosticId::SpaceMappingClosureUnproven);
}

fn find_space<'a>(fixture: &'a AnalyzedFixture, name: &str) -> (DefId, &'a HirSpaceDecl) {
    let hir = fixture.result.hir.as_ref().expect("expected HIR");
    hir.items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(space) if fixture.interner.resolve(space.name) == name => {
                Some((item.def_id, space))
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("space `{name}` not found in HIR"))
}

fn dep_names<'a>(
    fixture: &'a AnalyzedFixture,
    space: &HirSpaceDecl,
    deps: &[DefId],
) -> Vec<&'a str> {
    deps.iter()
        .map(|dep_id| {
            let axis = space
                .axes
                .iter()
                .find(|a| a.def_id == *dep_id)
                .unwrap_or_else(|| panic!("dep {dep_id:?} not found in space axes"));
            fixture.interner.resolve(axis.name)
        })
        .collect()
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

#[test]
fn two_axis_space_tracks_per_method_axis_dependencies_and_size_params() {
    let mut fixture = analyze_ok_en(
        r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]

    fn edge_area() → size ∴ edge * edge
    fn samples() → size ∴ edge * edge * channels
    fn channel_count() → size ∴ channels
    fn scaled_edge() → size ∴ Side * edge
    fn side_twice() → size ∴ Side * 2
    fn composed() → size ∴ edge_area() * channels
    fn bounded_edge() → size ∴ when edge ≻ 4 then edge else channels
}

space Patch8 = Patch<size 8>
"#,
    );

    let (patch_def, patch_hir) = find_space(&fixture, "Patch");
    let patch_spec = fixture
        .result
        .types
        .space_domain(patch_def)
        .expect("Patch spec")
        .clone();

    assert_eq!(patch_spec.methods.len(), 7);
    assert_eq!(patch_hir.methods.len(), 7);

    let expected = [
        ("edge_area", vec!["edge"]),
        ("samples", vec!["edge", "channels"]),
        ("channel_count", vec!["channels"]),
        ("scaled_edge", vec!["edge"]),
        ("side_twice", vec![]),
        ("composed", vec!["edge", "channels"]),
        ("bounded_edge", vec!["edge", "channels"]),
    ];

    for (idx, (name, expected_deps)) in expected.iter().enumerate() {
        let method_spec = &patch_spec.methods[idx];
        let method_hir = &patch_hir.methods[idx];
        assert_eq!(fixture.interner.resolve(method_spec.name), *name);
        assert_eq!(fixture.interner.resolve(method_hir.name), *name);
        assert_eq!(method_spec.def_id, method_hir.def_id);
        assert_eq!(method_spec.order, idx as u32);
        assert_eq!(
            *fixture.result.types.get(method_spec.return_ty),
            Type::Primitive(Primitive::Unsigned)
        );
        assert_eq!(method_spec.axis_deps, method_hir.axis_deps);
        assert_eq!(
            dep_names(&fixture, patch_hir, &method_spec.axis_deps),
            *expected_deps
        );
    }

    // Specialization preserves method identities and dependencies while binding Side.
    let (patch8_def, _) = find_space(&fixture, "Patch8");
    let patch8_spec = fixture
        .result
        .types
        .space_domain(patch8_def)
        .expect("Patch8 spec")
        .clone();
    fn assert_specialized_methods(
        original: &[radix_types::SpaceMethodSpec],
        actual: &[radix_types::SpaceMethodSpec],
        types: &radix_types::TypeTable,
        expected: u64,
    ) {
        assert_eq!(actual.len(), original.len());
        for (before, after) in original.iter().zip(actual) {
            assert_eq!(after.def_id, before.def_id);
            assert_eq!(after.origin, before.origin);
            assert_eq!(after.name, before.name);
            assert_eq!(after.order, before.order);
            assert_eq!(after.return_ty, before.return_ty);
            assert_eq!(after.axis_deps, before.axis_deps);
            assert_eq!(before.size_bindings.len(), 1);
            assert_eq!(after.size_bindings.len(), 1);
            let (name, original_index) = before.size_bindings[0];
            let (actual_name, actual_index) = after.size_bindings[0];
            assert_eq!(name, actual_name);
            assert_eq!(types.get_index(original_index), &IndexExpr::Param(name));
            assert_eq!(types.get_index(actual_index), &IndexExpr::Literal(expected));
        }
    }
    assert_specialized_methods(
        &patch_spec.methods,
        &patch8_spec.methods,
        &fixture.result.types,
        8,
    );
    let mut point_ref = radix_types::SpaceRef::Specialize {
        base: Box::new(radix_types::SpaceRef::Named(patch_def)),
        args: vec![radix_types::AppliedArg::Size(
            fixture.result.types.intern_index(IndexExpr::Literal(16)),
        )],
    };
    let specialized = fixture
        .result
        .types
        .resolve_space_ref_domain(&mut point_ref)
        .expect("specialization ok")
        .expect("specialized domain");
    assert_specialized_methods(
        &patch_spec.methods,
        &specialized.methods,
        &fixture.result.types,
        16,
    );
}

#[test]
fn adding_methods_preserves_rank_cardinality_and_axis_storage() {
    let bare = analyze_ok_la(
        r#"
spatium Grid<magnitudo Side> {
    axis magnitudo edge ∈ [2, 4, 8]
    axis magnitudo channels ∈ [1, 3, 4]
}
"#,
    );
    let with_methods = analyze_ok_la(
        r#"
spatium Grid<magnitudo Side> {
    axis magnitudo edge ∈ [2, 4, 8]
    axis magnitudo channels ∈ [1, 3, 4]

    functio edge_area() → magnitudo ∴ edge * edge
    functio samples() → magnitudo ∴ edge * edge * channels
    functio is_wide() → bivalens ∴ edge ≻ 4
}
"#,
    );

    let (bare_def, bare_hir) = find_space(&bare, "Grid");
    let (meth_def, meth_hir) = find_space(&with_methods, "Grid");

    let bare_spec = bare.result.types.space_domain(bare_def).expect("bare spec");
    let meth_spec = with_methods
        .result
        .types
        .space_domain(meth_def)
        .expect("method spec");

    assert_eq!(bare_spec.rank(), 2);
    assert_eq!(meth_spec.rank(), bare_spec.rank());

    let bare_extents: Vec<_> = bare_spec
        .extents()
        .into_iter()
        .map(|id| bare.result.types.get_index(id).clone())
        .collect();
    let meth_extents: Vec<_> = meth_spec
        .extents()
        .into_iter()
        .map(|id| with_methods.result.types.get_index(id).clone())
        .collect();
    assert_eq!(meth_extents, bare_extents);
    assert_eq!(bare_hir.axes.len(), meth_hir.axes.len());

    // Resolver axis lists never include methods.
    let resolver_axes: Vec<&str> = with_methods
        .result
        .resolver
        .space_axes_for_def_id(meth_def)
        .into_iter()
        .map(|(_, sym)| with_methods.interner.resolve(sym))
        .collect();
    assert_eq!(resolver_axes, vec!["edge", "channels"]);
}

#[test]
fn point_method_constant_size_is_not_yet_folded() {
    let fixture = analyze_source_en(
        r#"
space Patch { axis size edge ∈ [4, 8] fn samples() → size ∴ edge * edge }
const size N = point<Patch> { edge ← 4 }.samples()
"#,
    );
    expect_error_diag(&fixture, DiagnosticId::SizeStaticRequiresLiteral);
}

#[test]
fn point_method_calls_reject_arguments_and_type_arguments() {
    let args = analyze_source_en(
        r#"
space Patch { axis size edge ∈ [4, 8] fn samples() → size ∴ edge * edge }
fn bad(point<Patch> p) → unsigned { return p.samples(1) }
"#,
    );
    expect_error_diag(&args, DiagnosticId::MethodAcceptsNoArguments);
    let generics = analyze_source_en(
        r#"
space Patch { axis size edge ∈ [4, 8] fn samples() → size ∴ edge * edge }
fn bad(point<Patch> p) → unsigned { return p.samples<u32>() }
"#,
    );
    expect_error_diag(&generics, DiagnosticId::MethodCallTypeArgs);
}

#[test]
fn rejects_methods_as_writable_fields_or_point_constructor_coordinates() {
    let write_point_field = analyze_source_en(
        r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]

    fn samples() → size ∴ edge * edge * channels
}

fn mutate_point(mut point<Patch<size 8>> p) {
    p.samples ← 16
}
"#,
    );
    expect_error_diag(
        &write_point_field,
        DiagnosticId::SpaceMethodNotWritableField,
    );

    let construct_with_method = analyze_source_en(
        r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]

    fn samples() → size ∴ edge * edge * channels
}

fn make_point() → point<Patch<size 8>> {
    return point<Patch<size 8>> { edge ← 4, channels ← 1, samples ← 16 }
}
"#,
    );
    expect_error_diag(
        &construct_with_method,
        DiagnosticId::SpaceMethodNotWritableField,
    );
}

#[test]
fn rejects_invalid_and_mismatched_space_method_result_types() {
    let void_ret = analyze_source_la(
        r#"
spatium S {
    axis magnitudo edge ∈ [2, 4]
    functio bad() → vacuum ∴ edge
}
"#,
    );
    expect_error_diag(&void_ret, DiagnosticId::SpaceMethodInvalidReturnType);

    let never_ret = analyze_source_la(
        r#"
spatium S {
    axis magnitudo edge ∈ [2, 4]
    functio bad() → numquam ∴ edge
}
"#,
    );
    expect_error_diag(&never_ret, DiagnosticId::SpaceMethodInvalidReturnType);

    let hole_ret = analyze_source_en(
        r#"
space S {
    axis size edge ∈ [2, 4]
    fn bad() → _ ∴ edge
}
"#,
    );
    expect_error_diag(&hole_ret, DiagnosticId::SpaceMethodInvalidReturnType);

    let func_ret = analyze_source_en(
        r#"
space S {
    axis u64 edge ∈ [2, 4]
    fn bad() → () → u64 ∴ edge
}
"#,
    );
    expect_error_diag(&func_ret, DiagnosticId::SpaceMethodInvalidReturnType);

    let async_ret = analyze_source_la(
        r#"
spatium S {
    axis magnitudo edge ∈ [2, 4]
    functio bad() → fiet<u64> ∴ edge
}
"#,
    );
    expect_error_diag(&async_ret, DiagnosticId::SpaceMethodInvalidReturnType);

    let bool_mismatch = analyze_source_la(
        r#"
spatium S {
    axis magnitudo edge ∈ [2, 4]
    functio bad() → bivalens ∴ edge * edge
}
"#,
    );
    expect_error_diag(&bool_mismatch, DiagnosticId::SpaceMethodReturnTypeMismatch);

    let size_mismatch = analyze_source_en(
        r#"
space S {
    axis size edge ∈ [2, 4]
    fn bad() → size ∴ edge ≡ 2
}
"#,
    );
    expect_error_diag(&size_mismatch, DiagnosticId::SpaceMethodReturnTypeMismatch);

    let const_overflow = analyze_source_en(
        r#"
space S {
    axis size edge ∈ [2, 4]
    fn bad() → u8 ∴ 300
}
"#,
    );
    expect_error_diag(&const_overflow, DiagnosticId::StoreConstantOutOfRange);
}

#[test]
fn rejects_direct_and_mutual_cycles_between_space_methods() {
    let direct_cycle = analyze_source_en(
        r#"
space S {
    axis size edge ∈ [2, 4]
    fn self_rec() → size ∴ self_rec() + 1
}
"#,
    );
    expect_error_diag(&direct_cycle, DiagnosticId::SpaceMethodCycle);

    let mutual_cycle = analyze_source_en(
        r#"
space S {
    axis size edge ∈ [2, 4]
    fn a() → size ∴ b()
    fn b() → size ∴ a()
}
"#,
    );
    expect_error_diag(&mutual_cycle, DiagnosticId::SpaceMethodCycle);

    let three_way_cycle = analyze_source_la(
        r#"
spatium S {
    axis magnitudo edge ∈ [2, 4]
    functio a() → magnitudo ∴ b()
    functio b() → magnitudo ∴ c()
    functio c() → magnitudo ∴ a()
}
"#,
    );
    expect_error_diag(&three_way_cycle, DiagnosticId::SpaceMethodCycle);
}

#[test]
fn rejects_arbitrary_calls_external_captures_mutation_allocation_and_control_flow() {
    let free_call = analyze_source_en(
        r#"
fn helper(u64 x) → u64 {
    return x * 2
}

space S {
    axis u64 edge ∈ [2, 4]
    fn bad() → u64 ∴ helper(edge)
}
"#,
    );
    expect_error_diag(&free_call, DiagnosticId::SpaceMethodCallDisallowed);

    let method_call = analyze_source_la(
        r#"
spatium S {
    axis textus tag ∈ ["a", "b"]
    functio bad() → magnitudo ∴ tag.longitudo()
}
"#,
    );
    expect_error_diag(&method_call, DiagnosticId::SpaceMethodCallDisallowed);

    let bare_method_value = analyze_source_en(
        r#"
space S {
    axis size edge ∈ [2, 4]
    fn area() → size ∴ edge * edge
    fn bad() → size ∴ area + 1
}
"#,
    );
    expect_error_diag(&bare_method_value, DiagnosticId::SpaceMethodCallDisallowed);

    let sibling_with_args = analyze_source_en(
        r#"
space S {
    axis size edge ∈ [2, 4]
    fn area() → size ∴ edge * edge
    fn bad() → size ∴ area(edge)
}
"#,
    );
    expect_error_diag(&sibling_with_args, DiagnosticId::SpaceMethodCallDisallowed);

    let external_let = analyze_source_en(
        r#"
let u64 ext ← 4

space S {
    axis u64 edge ∈ [2, 4]
    fn bad() → u64 ∴ edge * ext
}
"#,
    );
    expect_error_diag(&external_let, DiagnosticId::SpaceMethodExternalCapture);

    let external_const = analyze_source_la(
        r#"
fixum u64 EXT = 4

spatium S {
    axis u64 edge ∈ [2, 4]
    functio bad() → u64 ∴ edge * EXT
}
"#,
    );
    expect_error_diag(&external_const, DiagnosticId::SpaceMethodExternalCapture);

    let assign_mutation = analyze_source_en(
        r#"
space S {
    axis size edge ∈ [2, 4]
    fn bad() → size ∴ edge ← 4
}
"#,
    );
    expect_error_diag(
        &assign_mutation,
        DiagnosticId::SpaceMethodMutationDisallowed,
    );

    let copy_into_mutation = analyze_source_en(
        r#"
space S {
    axis size edge ∈ [2, 4]
    fn bad() → size ∴ edge ⇇ 4
}
"#,
    );
    expect_error_diag(
        &copy_into_mutation,
        DiagnosticId::SpaceMethodMutationDisallowed,
    );

    let array_alloc = analyze_source_la(
        r#"
spatium S {
    axis u64 edge ∈ [2, 4]
    axis u64 channels ∈ [1, 3]
    functio bad() → lista<u64> ∴ [edge, channels]
}
"#,
    );
    expect_error_diag(&array_alloc, DiagnosticId::SpaceMethodAllocationDisallowed);

    let format_alloc = analyze_source_la(
        r#"
spatium S {
    axis magnitudo edge ∈ [2, 4]
    functio bad() → textus ∴ scriptum("§", edge)
}
"#,
    );
    expect_error_diag(&format_alloc, DiagnosticId::SpaceMethodAllocationDisallowed);

    let closure_alloc = analyze_source_en(
        r#"
space S {
    axis size edge ∈ [2, 4]
    fn bad() → size ∴ fn() ∴ edge
}
"#,
    );
    expect_error_diag(
        &closure_alloc,
        DiagnosticId::SpaceMethodAllocationDisallowed,
    );

    let loop_expr = analyze_source_la(
        r#"
spatium S {
    axis magnitudo edge ∈ [2, 4]
    functio bad() → magnitudo ∴ reducta via summa ex 0 ‥ edge
}
"#,
    );
    expect_error_diag(&loop_expr, DiagnosticId::SpaceMethodControlFlowDisallowed);
}

#[test]
fn rejects_axis_method_name_collisions_in_either_declaration_order() {
    let axis_then_method = analyze_source_en(
        r#"
space S {
    axis size edge ∈ [2, 4]
    fn edge() → size ∴ 1
}
"#,
    );
    expect_error_diag(&axis_then_method, DiagnosticId::SpaceDuplicateMethod);

    let method_then_axis = analyze_source_en(
        r#"
space S {
    fn edge() → size ∴ 1
    axis size edge ∈ [2, 4]
}
"#,
    );
    expect_error_diag(&method_then_axis, DiagnosticId::SpaceDuplicateMethod);
}

#[test]
fn latin_space_methods_track_axis_dependencies() {
    let fixture = analyze_ok_la(
        r#"
spatium Patch<magnitudo Side> {
    axis magnitudo edge ∈ [2, 4, 8]
    axis magnitudo channels ∈ [1, 3, 4]

    functio area() → magnitudo ∴ edge * edge
    functio samples() → magnitudo ∴ area() * channels
}
"#,
    );

    let (patch_def, patch_hir) = find_space(&fixture, "Patch");
    let patch_spec = fixture
        .result
        .types
        .space_domain(patch_def)
        .expect("Patch spec");
    assert_eq!(patch_spec.methods.len(), 2);
    assert_eq!(
        dep_names(&fixture, patch_hir, &patch_spec.methods[0].axis_deps),
        vec!["edge"]
    );
    assert_eq!(
        dep_names(&fixture, patch_hir, &patch_spec.methods[1].axis_deps),
        vec!["edge", "channels"]
    );
}

#[test]
fn rejects_space_methods_colliding_with_reserved_intrinsics_en_and_la() {
    for name in ["ordinal", "indices", "length", "capacity", "rank", "shape"] {
        let source = format!(
            r#"
space S {{
    axis unsigned id ∈ [10, 20, 30]
    fn {name}() → unsigned ∴ 99
}}
"#
        );
        let fixture = analyze_source_en(&source);
        let diag = expect_error_diag(&fixture, DiagnosticId::SpaceIntrinsicMethodCollision);
        assert!(
            diag.args
                .iter()
                .any(|arg| arg.name == "name" && arg.value == name),
            "expected name={name} in diagnostic args, got {:?}",
            diag.args
        );
    }

    // Recovery: conflicting declaration emits E2044 while `p.ordinal()` still
    // resolves to the compiler-owned intrinsic (returns signed, not unsigned).
    let recovery = analyze_source_en(
        r#"
space S {
    axis unsigned id ∈ [10, 20, 30]
    without id ≡ 20
    fn ordinal() → unsigned ∴ 99
}
fn check(point<S> p) → signed {
    return p.ordinal()
}
"#,
    );
    let collision_count = recovery
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .count();
    assert_eq!(
        collision_count, 1,
        "expected only E2044 without cascading call-site error: {:?}",
        recovery.result.diagnostics
    );
    expect_error_diag(&recovery, DiagnosticId::SpaceIntrinsicMethodCollision);

    for name in [
        "ordinalis",
        "indices",
        "longitudo",
        "capacitas",
        "rank",
        "shape",
    ] {
        let source = format!(
            r#"
spatium S {{
    axis insignatus id ∈ [10, 20, 30]
    functio {name}() → insignatus ∴ 99
}}
"#
        );
        let fixture = analyze_source_la(&source);
        let diag = expect_error_diag(&fixture, DiagnosticId::SpaceIntrinsicMethodCollision);
        assert!(
            diag.args
                .iter()
                .any(|arg| arg.name == "name" && arg.value == name),
            "expected Latin name={name} in diagnostic args, got {:?}",
            diag.args
        );
    }

    // Positive control: unrelated class declaring reserved space/point names compiles cleanly.
    analyze_ok_en(
        r#"
class Custom {
    fn ordinal() → unsigned { return 1 }
    fn indices() → unsigned { return 2 }
    fn length() → unsigned { return 3 }
    fn capacity() → unsigned { return 4 }
    fn rank() → unsigned { return 5 }
    fn shape() → unsigned { return 6 }
}
"#,
    );
}
