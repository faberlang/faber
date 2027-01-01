//! Typechecking tests for typed space point construction, member reads, spread updates,
//! domain/predicate validation, and coordinate immutability (`#3038`).

use radix_diagnostics::DiagnosticId;
use radix_types::{Primitive, Type};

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

#[test]
fn field_domain_specialization_checks_axis_bounds() {
    let good = analyze_source_en(
        "space Small<size Side> { axis u8 row ∈ 0 … Side }\nfn f(field<Small<size 3>, f32> x) {}\n",
    );
    assert!(good.success(), "{:?}", good.result.diagnostics);
    let bad = analyze_source_en(
        "space Small<size Side> { axis u8 row ∈ 0 … Side }\nfn f(field<Small<size 300>, f32> x) {}\n",
    );
    expect_error_diag(&bad, DiagnosticId::SpaceSpecializationInvalid);
}

#[test]
fn mapping_point_application_types_and_inverse() {
    analyze_ok_en(
        r#"
space Bit { axis bool value ∈ [false, true] }
space Logic = Bit → Bit
space Nested = Bit → Logic
space Empty { axis size i ∈ 0 ‥ 0 }
space EmptyMap = Empty → Bit
space Inputs { axis size x ∈ [0, 1, 2] }
space Valid = Inputs { without x ≡ 1 }
space Mask = Valid → Bit
space Address { axis size i ∈ 0 ‥ 1024 }
space Register = Address → Bit
space HugeAddress { axis size i ∈ 0 ‥ 131072 }
space Huge = HugeAddress → Bit
fn select() → point<Logic> { return Logic[2] }
fn apply(point<Logic> f, point<Bit> x) → point<Bit> { return f(x) }
fn apply_inline(point<Bit → Bit> f, point<Bit> x) → point<Bit> { return f(x) }
fn nested(point<Nested> f, point<Bit> x) → point<Bit> { return f(x)(x) }
fn nested_inline(point<Bit → Bit → Bit> f, point<Bit> x) → point<Bit> { return f(x)(x) }
fn inverse(point<Logic> f) → inf { return Logic.ordinal(f) }
fn small_inverse(point<Logic> f) → signed { return Logic.ordinal(f) }
fn empty_map() → point<EmptyMap> { return EmptyMap[0] }
fn masked(point<Mask> f, point<Valid> x) → point<Bit> { return f(x) }
fn wide(unsigned[1024] n) → point<Register> { return Register[n] }
fn wide_inverse(point<Register> f) → unsigned[1024] { return Register.ordinal(f) }
fn huge() → point<Huge> { return Huge[1] }
fn huge_inverse(point<Huge> f) → inf { return Huge.ordinal(f) }
"#,
    );
}

#[test]
fn mapping_point_application_rejects_wrong_keys_and_operations() {
    let prefix = r#"
space Bit { axis bool value ∈ [false, true] }
space Other { axis bool value ∈ [false, true] }
space Logic = Bit → Bit
"#;
    for body in [
        "fn wrong(point<Logic> f, point<Other> x) → point<Bit> { return f(x) }",
        "fn wrong(point<Logic> f) → point<Bit> { return f() }",
        "fn wrong(point<Logic> f, point<Bit> x) → point<Bit> { return f(x, x) }",
        "fn wrong(point<Other> x) → inf { return Logic.ordinal(x) }",
        "fn wrong() → point<Logic> { return Logic[true] }",
        "fn wrong() → list<int> { return Logic.shape() }",
    ] {
        let unit = analyze_source_en(&format!("{prefix}\n{body}"));
        assert!(!unit.success(), "accepted {body}");
    }
}

#[test]
fn mapping_point_specialized_refinement_operations_fail_closed() {
    let prefix = r#"
space Axis<size N> { axis size x ∈ 0 ‥ 3 }
space Bit { axis bool value ∈ [false, true] }
space Map<size N> = (Axis<size N> { with x ≺ N }) → Bit
space Bound = Map<size 2>
"#;
    for body in [
        "fn select() → point<Bound> { return Bound[0] }",
        "fn apply(point<Bound> f, point<Axis<size 2>> x) → point<Bit> { return f(x) }",
        "fn ordinal(point<Bound> f) → inf { return Bound.ordinal(f) }",
    ] {
        let unit = analyze_source_en(&format!("{prefix}\n{body}"));
        expect_error_diag(&unit, DiagnosticId::SpaceMappingNotImplemented);
    }
}

#[test]
fn mapping_point_parameter_interns_ordinal_carrier() {
    let fixture = analyze_ok_en(
        r#"
space Bit { axis bool value ∈ [false, true] }
space Logic = Bit → Bit
fn identity(point<Logic> f) → point<Logic> { return f }
"#,
    );
    assert!(fixture.result.types.types().iter().any(|ty| matches!(
        ty,
        Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::Inf)
    )));
}

#[test]
fn for_from_specialized_space_checks_identity_arity_and_bounds() {
    // Valid distinct parameter name (space uses Side, kernel uses N)
    // and verify `out[[i, j]]` is proven in bounds (zero UnprovenKernelIndex).
    let distinct = analyze_ok_en(
        r#"
space Pixels<size Side> {
    axis size row ∈ 0 ‥ Side
    axis size col ∈ 0 ‥ 3
}
@ public
kernel fill<size N>(mut tensor<u32, [N, 3]> out) → void {
    for from Pixels<size N> at [i, j] thread lane let [row, col] {
        out[[i, j]] ← row
    }
}
"#,
    );
    assert!(
        !distinct
            .result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::UnprovenKernelIndex)),
        "specialized loop source must prove out[[i, j]] bounds: {:?}",
        distinct.result.diagnostics
    );

    // Valid swapped parameter names preserve distinct argument identity
    let swapped = analyze_ok_en(
        r#"
space Pixels<size A, size B> {
    axis size row ∈ 0 ‥ A
    axis size col ∈ 0 ‥ B
}
@ public
kernel fill<size H, size W>(mut tensor<u32, [W, H]> out) → void {
    for from Pixels<size W, size H> at [i, j] thread lane let [row, col] {
        out[[i, j]] ← row
    }
}
"#,
    );
    assert!(
        !swapped
            .result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::UnprovenKernelIndex)),
        "swapped specialized loop source must prove out[[i, j]] bounds: {:?}",
        swapped.result.diagnostics
    );

    // Missing binding: space parameter `Side` is NOT captured from its own spelling!
    let missing = analyze_source_en(
        r#"
space Pixels<size Side> {
    axis size row ∈ 0 ‥ Side
    axis size col ∈ 0 ‥ 3
}
@ public
kernel fill<size N>(mut tensor<u32, [N, 3]> out) → void {
    for from Pixels<size Side> at [i, j] thread lane let [row, col] {
        out[[i, j]] ← row + col
    }
}
"#,
    );
    assert!(!missing.success(), "missing size binding must fail");

    // Missing `size` marker on loop specialization argument
    let bare_arg = analyze_source_en(
        r#"
space Pixels<size Side> {
    axis size row ∈ 0 ‥ Side
    axis size col ∈ 0 ‥ 3
}
@ public
kernel fill<size N>(mut tensor<u32, [N, 3]> out) → void {
    for from Pixels<N> at [i, j] thread lane let [row, col] {
        out[[i, j]] ← row + col
    }
}
"#,
    );
    assert!(
        !bare_arg.success(),
        "bare size arg without `size` marker must fail"
    );

    // Wrong arity
    let bad_arity = analyze_source_en(
        r#"
space Pixels<size A, size B> {
    axis size row ∈ 0 ‥ A
    axis size col ∈ 0 ‥ B
}
@ public
kernel fill<size N>(mut tensor<u32, [N, 3]> out) → void {
    for from Pixels<size N> at [i, j] thread lane let [row, col] {
        out[[i, j]] ← row + col
    }
}
"#,
    );
    expect_error_diag(&bad_arity, DiagnosticId::GenericArgumentArityMismatch);

    // Out-of-range concrete specialization for bounded axis type (`u8`)
    let out_of_range = analyze_source_en(
        r#"
space Small<size Side> {
    axis u8 row ∈ 0 … Side
    axis u8 col ∈ 0 ‥ 3
}
@ public
kernel fill(mut tensor<u32, [1, 3]> out) → void {
    for from Small<size 300> at [i, j] thread lane let [row, col] {
        out[[i, j]] ← row + col
    }
}
"#,
    );
    assert!(
        !out_of_range.success(),
        "out-of-range u8 specialization must fail"
    );

    // Element binding carries the specialized SpaceRef (not bare SpaceRef::Named)
    let fixture = analyze_ok_en(
        r#"
space Pixels<size Side> {
    axis size row ∈ 0 ‥ Side
    axis size col ∈ 0 ‥ 3
}
fn use_specialized() → void {
    for from Pixels<size 2> let p {
        let point<Pixels<size 2>> copy_p ← p
        let _ ? ← copy_p.row
    }
}
"#,
    );
    assert!(fixture.success());

    // Distinct-name 0 … N inclusive axis preserves substituted affine extent (Affine(N, 1), NOT Side)
    let inclusive = analyze_ok_en(
        r#"
space Span<size Side> {
    axis size row ∈ 0 … Side
    axis size col ∈ 0 ‥ 3
}
@ public
kernel fill<size N>(mut tensor<u32, [N + 1, 3]> out) → void {
    for from Span<size N> at [i, j] thread lane let [row, col] {
        out[[i, j]] ← row
    }
}
"#,
    );
    assert!(
        !inclusive
            .result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::UnprovenKernelIndex)),
        "distinct-name 0 … N axis must prove out[[i, j]] bounds: {:?}",
        inclusive.result.diagnostics
    );
    let span_def = inclusive
        .result
        .resolver
        .lookup_type(inclusive.interner.lookup("Span").expect("Span symbol"))
        .expect("Span def");
    let n_sym = inclusive.interner.lookup("N").expect("N symbol");
    let span_spec = inclusive
        .result
        .types
        .space_domain(span_def)
        .expect("Span spec");
    let n_id = (0..inclusive.result.types.index_count())
        .find_map(|i| {
            let id = radix_types::IndexId(u32::try_from(i).ok()?);
            matches!(inclusive.result.types.get_index(id), radix_types::IndexExpr::Param(sym) if *sym == n_sym)
                .then_some(id)
        })
        .expect("Param(N) index");
    let specialized = span_spec
        .specialize_readonly(
            &[radix_types::AppliedArg::Size(n_id)],
            &inclusive.result.types,
        )
        .expect("specialize_readonly for 0 … N");
    match inclusive.result.types.get_index(specialized.axes[0].extent) {
        radix_types::IndexExpr::Affine { base, offset: 1 } => {
            assert!(
                matches!(inclusive.result.types.get_index(*base), radix_types::IndexExpr::Param(sym) if *sym == n_sym),
                "expected Affine(Param(N), 1), got {:?}",
                inclusive.result.types.get_index(specialized.axes[0].extent)
            );
        }
        other => panic!("expected Affine(Param(N), 1), got {other:?}"),
    }
}

#[test]
fn point_widening_requires_proven_containment() {
    let prefix = r#"
space Grid { axis size x ∈ [1, 2, 3, 4] }
space Small = Grid { with x ≼ 2 }
space Tiny = Small { with x ≡ 1 }
space Other = Grid { with x ≻ 2 }
fn accepts_parent(point<Grid> p) → unsigned ∴ p.x
"#;
    let accepted = analyze_source_en(&format!(
        "{prefix}\nfn use_tiny(point<Tiny> p) → unsigned ∴ accepts_parent(p)"
    ));
    assert!(accepted.success(), "{:?}", accepted.result.diagnostics);
    assert!(
        accepted
            .result
            .shape_obligations
            .point_membership_checks
            .is_empty(),
        "proven subset widening must record no runtime membership obligation"
    );
    // Ruling 4: compatible reverse store is unresolved compatible (records obligation for #4479).
    let reverse = analyze_source_en(&format!(
        "{prefix}\nfn reverse(point<Grid> p) → point<Tiny> ∴ p"
    ));
    assert!(reverse.success(), "{:?}", reverse.result.diagnostics);
    assert_eq!(
        reverse
            .result
            .shape_obligations
            .point_membership_checks
            .len(),
        1,
        "compatible reverse store must record one runtime membership obligation"
    );
    // Compatible disjoint spaces have no common member: proven violation (E2027).
    let disjoint = analyze_source_en(&format!(
        "{prefix}\nfn disjoint(point<Other> p) → point<Small> ∴ p"
    ));
    expect_error_diag(&disjoint, DiagnosticId::SpacePointExcludedByPredicate);
    // Failed global containment proof (budget exceeded) must remain unresolved compatible,
    // never proving an individual value invalid while keeping `space_ref_subset == None`.
    let unknown = analyze_source_en(
        r#"
space Huge { axis size x ∈ 0 ‥ 100000 }
space A = Huge { with x ≺ 1 }
space B = Huge { with x ≺ 2 }
fn uncertain(point<A> p) → point<B> ∴ p
"#,
    );
    assert!(
        unknown.success(),
        "budget-exceeded containment must be unresolved compatible under Ruling 4: {:?}",
        unknown.result.diagnostics
    );
    assert_eq!(
        unknown
            .result
            .shape_obligations
            .point_membership_checks
            .len(),
        1,
        "budget-exceeded compatible store must record a runtime membership obligation"
    );
    let hir = unknown.result.hir.as_ref().expect("partial HIR");
    let id = |name| {
        hir.items
            .iter()
            .find_map(|item| match &item.kind {
                radix_hir::HirItemKind::Space(space)
                    if unknown.interner.resolve(space.name) == name =>
                {
                    Some(item.def_id)
                }
                _ => None,
            })
            .expect("named space")
    };
    assert_eq!(
        unknown.result.types.space_ref_subset(
            &radix_types::SpaceRef::Named(id("A")),
            &radix_types::SpaceRef::Named(id("B"))
        ),
        None
    );
}

#[test]
fn ruling4_worker_senior_individual_point_stores() {
    let prefix = r#"
space Worker { axis unsigned id ∈ 0 ‥ 8 }
space Senior = Worker { with id ≽ 4 }
space Other { axis unsigned id ∈ 0 ‥ 8 }
fn take_senior(point<Senior> s) → unsigned ∴ s.id
fn take_worker(point<Worker> w) → unsigned ∴ w.id
"#;
    // 1. Proven fit: known Worker ID 6, Senior -> Worker widening, and immutable let binding.
    let proven_fit = analyze_ok_en(&format!(
        r#"{prefix}
fn fit() → unsigned {{
    let point<Senior> s1 ← point<Worker> {{ id ← 6 }}
    let point<Senior> s2 ← Worker[6]
    let point<Worker> w6 ← point<Worker> {{ id ← 6 }}
    let point<Senior> s3 ← w6
    let point<Worker> w6b ← Worker[6]
    let point<Senior> s4 ← w6b
    mut point<Senior> sm ← s1
    sm ← Worker[6]
    let unsigned a ← take_senior(Worker[6])
    let unsigned b ← take_worker(s1)
    return a + b + s2.id + s3.id + s4.id + sm.id
}}
fn ret_fit() → point<Senior> {{ return Worker[6] }}
"#
    ));
    assert!(
        proven_fit
            .result
            .shape_obligations
            .point_membership_checks
            .is_empty(),
        "proven-fit stores must not record runtime obligations: {:?}",
        proven_fit.result.shape_obligations.point_membership_checks
    );

    // 2. Proven violation: known Worker ID 2 rejected at compile time, including with `←`,
    //    without emitting a duplicate generic type-mismatch cascade.
    for body in [
        "fn bad_let() → point<Senior> { let point<Senior> s ← point<Worker> { id ← 2 } return s }",
        "fn bad_idx() → point<Senior> { let point<Senior> s ← Worker[2] return s }",
        "fn bad_bind() → point<Senior> { let point<Worker> w ← Worker[2] let point<Senior> s ← w return s }",
        "fn bad_assign() → point<Senior> { mut point<Senior> s ← Worker[6] s ← Worker[2] return s }",
        "fn bad_assign_lit() → point<Senior> { mut point<Senior> s ← Worker[6] s ← point<Worker> { id ← 2 } return s }",
        "fn bad_arg() → unsigned { return take_senior(Worker[2]) }",
        "fn bad_ret() → point<Senior> { return Worker[2] }",
    ] {
        let rejected = analyze_source_en(&format!("{prefix}\n{body}"));
        expect_error_diag(&rejected, DiagnosticId::SpacePointExcludedByPredicate);
        assert!(
            !rejected.result.diagnostics.iter().any(|d| {
                d.is_error()
                    && matches!(
                        d.diagnostic_id,
                        Some(
                            DiagnosticId::InitializerAnnotationMismatch
                                | DiagnosticId::AssignmentTypeMismatch
                                | DiagnosticId::ReturnTypeMismatch
                                | DiagnosticId::SemanticArgumentTypeMismatch
                        )
                    )
            }),
            "proven violation must not emit duplicate mismatch cascade for `{body}`: {:?}",
            rejected.result.diagnostics
        );
    }

    // 3. Unresolved compatible: arbitrary point<Worker> -> point<Senior> typechecks and records
    //    checked destination-membership obligations for #4479.
    let unresolved = analyze_ok_en(&format!(
        r#"{prefix}
fn checked_all(point<Worker> w) → point<Senior> {{
    let point<Senior> s1 ← w
    mut point<Senior> s2 ← Worker[6]
    s2 ← w
    let unsigned _a ← take_senior(w)
    let unsigned _b ← s1.id + s2.id
    return w
}}
"#
    ));
    assert_eq!(
        unresolved
            .result
            .shape_obligations
            .point_membership_checks
            .len(),
        4,
        "expected 4 unresolved compatible obligations (let, assign, arg, return), got: {:?}",
        unresolved.result.shape_obligations.point_membership_checks
    );

    // 4. Incompatible origins stay rejected with the existing TypeMismatch error.
    let unrelated = analyze_source_en(&format!(
        "{prefix}\nfn bad(point<Other> o) → point<Worker> ∴ o"
    ));
    assert!(
        unrelated
            .result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.kind == crate::SemanticErrorKind::TypeMismatch),
        "unrelated domains must stay rejected: {:?}",
        unrelated.result.diagnostics
    );

    // 5. Ruling 5 whole-axis requirement remains unchanged.
    let bad_axis = analyze_source_en(&format!(
        r#"{prefix}
space Bad {{
    axis point<Senior> supervisor ∈ Worker
}}
"#
    ));
    expect_error_diag(&bad_axis, DiagnosticId::SpaceAxisElementTypeMismatch);
}

#[test]
fn ruling4_dominating_membership_guard_and_invalidation() {
    let prefix = r#"
space Worker { axis unsigned id ∈ 0 ‥ 8 }
space Senior = Worker { with id ≽ 4 }
"#;
    // Dominating positive guard proves membership with zero obligations.
    let guarded = analyze_ok_en(&format!(
        r#"{prefix}
fn guarded(point<Worker> worker) → unsigned {{
    if worker ∈ Senior {{
        let point<Senior> s ← worker
        return s.id
    }}
    return 0
}}
"#
    ));
    assert!(
        guarded
            .result
            .shape_obligations
            .point_membership_checks
            .is_empty(),
        "dominating `if worker ∈ Senior` must eliminate runtime check obligation: {:?}",
        guarded.result.shape_obligations.point_membership_checks
    );

    // Negated guard fallthrough also proves membership with zero obligations.
    let negated = analyze_ok_en(&format!(
        r#"{prefix}
fn negated(point<Worker> worker) → unsigned {{
    if worker ∉ Senior {{
        return 0
    }}
    let point<Senior> s ← worker
    return s.id
}}
"#
    ));
    assert!(
        negated
            .result
            .shape_obligations
            .point_membership_checks
            .is_empty(),
        "dominating `if worker ∉ Senior {{ return }}` fallthrough must eliminate obligation: {:?}",
        negated.result.shape_obligations.point_membership_checks
    );

    // Mutating `worker` invalidates the dominating guard fact; the store before mutation
    // has no obligation, and the store after mutation records exactly one obligation.
    let invalidated = analyze_ok_en(&format!(
        r#"{prefix}
fn mutated(mut point<Worker> worker, point<Worker> other) → unsigned {{
    if worker ∈ Senior {{
        let point<Senior> before ← worker
        worker ← other
        let point<Senior> after ← worker
        return before.id + after.id
    }}
    return 0
}}
"#
    ));
    assert_eq!(
        invalidated
            .result
            .shape_obligations
            .point_membership_checks
            .len(),
        1,
        "mutation must invalidate the guard fact so only `after` requires a check: {:?}",
        invalidated.result.shape_obligations.point_membership_checks
    );

    // After the `if` exits without returning, the guard fact no longer dominates.
    let after_if = analyze_ok_en(&format!(
        r#"{prefix}
fn after_if(point<Worker> worker) → unsigned {{
    if worker ∈ Senior {{
        let point<Senior> inside ← worker
        let unsigned _n ← inside.id
    }}
    let point<Senior> outside ← worker
    return outside.id
}}
"#
    ));
    assert_eq!(
        after_if
            .result
            .shape_obligations
            .point_membership_checks
            .len(),
        1,
        "only the post-if store should require a runtime check: {:?}",
        after_if.result.shape_obligations.point_membership_checks
    );
}

#[test]
fn space_relations_reject_unrelated_axes_and_bare_values() {
    let prefix = r#"
space A { axis size x ∈ [1, 2] }
space B { axis size x ∈ [1, 2] }
"#;
    for body in [
        "fn member(point<A> p) → bool ∴ p ∈ B",
        "fn subset() → bool ∴ A ⊆ B",
        "fn equal() → bool ∴ A ≡ B",
    ] {
        let unit = analyze_source_en(&format!("{prefix}\n{body}"));
        expect_error_diag(&unit, DiagnosticId::SpaceSetIncompatible);
    }
    let bare = analyze_source_en(&format!("{prefix}\nfn f() {{ let _ x ← A }}"));
    expect_error_diag(&bare, DiagnosticId::NameNotValue);
}

#[test]
fn space_relations_report_inconclusive_relations_at_typecheck() {
    let prefix = r#"
space Huge { axis size x ∈ 0 ‥ 100000 }
space A = Huge { with x ≺ 1 }
space B = Huge { with x ≺ 2 }
"#;
    for (expr, expected_op) in [
        ("A ≡ B", "≡"),
        ("A ≢ B", "≢"),
        ("A ⊂ B", "⊂"),
        ("A ⊆ B", "⊆"),
        ("A ⊃ B", "⊃"),
        ("A ⊇ B", "⊇"),
    ] {
        let unit = analyze_source_en(&format!("{prefix}\nfn rel() → bool ∴ {expr}"));
        let diag = expect_error_diag(&unit, DiagnosticId::SpaceRelationNotProvable);
        assert_eq!(
            diag.args
                .iter()
                .find(|arg| arg.name == "op")
                .map(|arg| arg.value.as_str()),
            Some(expected_op),
            "expected op={expected_op:?} for {expr}, got: {:?}",
            diag.args
        );
        assert!(
            !unit
                .result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::SpaceSetIncompatible)),
            "compatible pair {expr} must not emit SpaceSetIncompatible: {:?}",
            unit.result.diagnostics
        );
    }
    // Provably true and provably false relations on small compatible spaces must still pass.
    analyze_ok_en(
        r#"
space Grid { axis size x ∈ [1, 2, 3, 4] }
space Small = Grid { with x ≼ 2 }
fn eq_false() → bool ∴ Small ≡ Grid
fn neq_true() → bool ∴ Small ≢ Grid
fn sub_true() → bool ∴ Small ⊂ Grid
fn subeq_false() → bool ∴ Grid ⊆ Small
fn sup_true() → bool ∴ Grid ⊃ Small
fn supeq_false() → bool ∴ Small ⊇ Grid
"#,
    );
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
        "space point diagnostic should use structured args without legacy prose: {:?}",
        diag.args
    );
    diag
}

#[test]
fn space_reduction_accepts_whole_and_positional_points() {
    analyze_ok_en(
        r#"
space Grid { axis size x ∈ [2, 4, 8] axis size y ∈ [1, 2] }
fn whole() → unsigned { return ∑ from Grid let p ∴ p.x * p.y }
fn positional() → unsigned { return reduce via sum from Grid let [x, y] if x ≻ 2 ∴ x * y }
fn mutable() → unsigned { return ∑ from Grid mut [x, y] { x ← x + 1 return x * y } }
fn rows() → tensor<unsigned, [3]> {
    return ∑ from Grid at [i, j] per i let [x, y] ∴ x * y
}
"#,
    );
}

#[test]
fn space_arg_extrema_return_typed_points_without_changing_tensor_positions() {
    analyze_ok_en(
        r#"
space Grid { axis size x ∈ [2, 4] axis size y ∈ [1, 3] fn total() → size ∴ x * y }
space Empty { axis size x ∈ 0 ‥ 0 }
fn high() → point<Grid> { return reduce via argmax from Grid let p ∴ p.total() }
fn low() → point<Grid> { return reduce via argmin from Grid let [x, y] ∴ x * y }
fn absent() → point<Grid> ∪ none { return reduce via argmax from Grid let p if false ∴ p.total() }
fn empty() → point<Empty> ∪ none { return reduce via argmin from Empty let p ∴ p.x }
fn tensor_index(tensor<f32, [2]> t) → signed { return reduce via argmax from t let x ∴ x }
"#,
    );
}

#[test]
fn space_reduction_rejects_bad_patterns_and_effects() {
    let prefix = "space Grid { axis size x ∈ [2, 4] axis size y ∈ [1, 2] }\n";
    for (body, expected) in [
        (
            "∑ from Grid let [x] ∴ x",
            DiagnosticId::SpaceReductionBinderArity,
        ),
        (
            "∑ from Grid let [x, x] ∴ x",
            DiagnosticId::DuplicateDefinition,
        ),
        (
            "∑ from Grid at [i] let [x, y] ∴ x",
            DiagnosticId::ForLoopApudArityMismatch,
        ),
        (
            "∑ from Grid let [x, y] { print x return y }",
            DiagnosticId::ReductionBodyEffect,
        ),
    ] {
        let fixture = analyze_source_en(&format!(
            "{prefix} fn test() → unsigned {{ return {body} }}"
        ));
        expect_error_diag(&fixture, expected);
    }
    let joined = analyze_source_en(&format!(
        "{prefix} fn test(tensor<unsigned, [2, 2]> xs) → unsigned {{ return ∑ from Grid with xs let p with x ∴ x }}"
    ));
    expect_error_diag(&joined, DiagnosticId::ReductionLockstepUnsupported);
    let invalid_group = analyze_source_en(&format!(
        "{prefix} fn test() → tensor<unsigned, [2]> {{ return ∑ from Grid at [i, j] per [i + 1] let [x, y] ∴ x * y }}"
    ));
    expect_error_diag(&invalid_group, DiagnosticId::ReductionGroupOpUnsupported);
}

#[test]
fn grouped_space_arg_extrema_need_exactly_one_unkeyed_axis() {
    let prefix =
        "space Cube { axis signed x ∈ [1, 2] axis signed y ∈ [1, 2] axis signed z ∈ [1, 2] }\n";
    let _ = analyze_ok_en(&format!(
        "{prefix} fn valid() → tensor<signed ∪ none, [2, 2]> {{ return reduce via argmax from Cube at [i, j, k] per [i, j] let [x, y, z] ∴ x + y + z }}"
    ));
    let ambiguous = analyze_source_en(&format!(
        "{prefix} fn invalid() → tensor<signed ∪ none, [2]> {{ return reduce via argmax from Cube at [i, j, k] per i let [x, y, z] ∴ x + y + z }}"
    ));
    expect_error_diag(&ambiguous, DiagnosticId::ReductionGroupOpUnsupported);
    let no_free_axis = analyze_source_en(
        "space Line { axis signed x ∈ [1, 2] } fn invalid() → tensor<signed ∪ none, [2]> { return reduce via argmin from Line at [i] per i let p ∴ p.x }",
    );
    expect_error_diag(&no_free_axis, DiagnosticId::ReductionGroupOpUnsupported);
}

#[test]
fn space_domain_queries_do_not_make_class_names_value_receivers() {
    let prefix = r#"
genus Tab {
    fixum signatus Z = 3
    functio f() → signatus { redde 1 }
}
spatium S { axis magnitudo x ∈ [1, 2] }
functio good(Tab t) → signatus { redde t.f() + Tab.Z + S.longitudo() }
"#;
    let _ = analyze_ok_la(prefix);
    let bad = analyze_source_la(&format!(
        "{prefix}\nfunctio bad() → signatus {{ redde Tab.f() }}"
    ));
    expect_error_diag(&bad, DiagnosticId::NameNotValue);
}

#[test]
fn domain_point_queries_reject_unrelated_points() {
    let bad = analyze_source_en(
        r#"
space A { axis size x ∈ [1, 2] }
space B { axis size x ∈ [1, 2] }
fn bad(point<B> p) → signed { return A.ordinal(p) }
"#,
    );
    expect_error_diag(&bad, DiagnosticId::SemanticArgumentTypeMismatch);
}

#[test]
fn domain_point_queries_admit_proven_widening_only() {
    let prefix = r#"
space Grid { axis size x ∈ [1, 2, 3] }
space Small = Grid { with x ≼ 2 }
fn wide(point<Small> p) → signed { return Grid.ordinal(p) }
"#;
    let _ = analyze_ok_en(prefix);
    let bad = analyze_source_en(&format!(
        "{prefix}\nfn narrow(point<Grid> p) → signed {{ return Small.ordinal(p) }}"
    ));
    expect_error_diag(&bad, DiagnosticId::SemanticArgumentTypeMismatch);
    let bad_indices = analyze_source_en(&format!(
        "{prefix}\nfn narrow_indices(point<Grid> p) → list<signed, [1]> {{ return Small.indices(p) }}"
    ));
    expect_error_diag(&bad_indices, DiagnosticId::SemanticArgumentTypeMismatch);
}

#[test]
fn tensor_values_do_not_acquire_space_queries() {
    let prefix = r#"
space A { axis size x ∈ [1, 2] }
fn rank(tensor<f32, [2]> t) → signed { return t.rank() }
"#;
    let _ = analyze_ok_en(prefix);
    let bad = analyze_source_en(&format!(
        "{prefix}\nfn invalid(tensor<f32, [2]> t, point<A> p) → signed {{ return t.ordinal(p) }}"
    ));
    assert!(
        !bad.success(),
        "tensor values are not implicitly space domains"
    );
}

#[test]
fn point_method_admission_does_not_broaden_tensor_reductions() {
    let fixture = analyze_source_en(
        r#"
space S { axis signed x ∈ [1, 2] fn value() → signed ∴ x }
fn test(point<S> p, tensor<signed, [2]> xs) → signed {
    return ∑ from xs let x ∴ x + p.value()
}
"#,
    );
    expect_error_diag(&fixture, DiagnosticId::ReductionBodyContext);
}

#[test]
fn space_loop_whole_point_with_and_without_positions() {
    analyze_ok_en(
        r#"
space Grid {
    axis u32 edge ∈ [2, 4, 8]
    axis bool enabled ∈ [true, false]
}

fn visit() → void {
    for from Grid { pass }
    for from Grid at [i, j] { pass }
    for from Grid let p {
        let u32 e ← p.edge
        let bool b ← p.enabled
    }
    for from Grid at [i, j] let p {
        let u32 e ← p.edge
        let bool b ← p.enabled
    }
    for from Grid let [edge, enabled] {
        let u32 e ← edge
        let bool b ← enabled
    }
    for from Grid at [i, j] let [edge, enabled] {
        let u32 e ← edge
        let bool b ← enabled
    }
    for from Grid let [?, enabled] {
        let bool b ← enabled
        let list<u32> xs ← [1, 2]
        let u32 first ← xs[0]
    }
}
"#,
    );
}

#[test]
fn space_loop_rejects_wrong_binder_and_position_arity() {
    let prefix = "space Grid {\n axis u32 x ∈ [2, 4]\n axis bool y ∈ [true, false]\n}\n";
    for (body, expected) in [
        (
            "for from Grid let [x] { pass }",
            DiagnosticId::SpaceLoopBinderArity,
        ),
        (
            "for from Grid at [i] let p { pass }",
            DiagnosticId::ForLoopApudArityMismatch,
        ),
        (
            "for from Grid let [x, x] { pass }",
            DiagnosticId::DuplicateDefinition,
        ),
        (
            "for from Grid at [i, i] let p { pass }",
            DiagnosticId::DuplicateDefinition,
        ),
    ] {
        let fixture = analyze_source_en(&format!("{prefix} fn visit() → void {{ {body} }}"));
        expect_error_diag(&fixture, expected);
    }
}

#[test]
fn space_loop_positions_prove_extents_not_axis_values() {
    let fixture = analyze_ok_en(
        r#"
space Grid {
    axis u32 x ∈ [2, 4, 8]
    axis bool y ∈ [true, false]
}
fn visit(tensor<u32, [3, 2]> values, mut tensor<u32, [3, 2]> out) → void {
    for from Grid at [i, j] let [x, y] {
        out[[i, j]] ← values[[i, j]]
    }
}
"#,
    );
    assert!(
        !fixture.result.shape_obligations.proven_indexes.is_empty(),
        "the tensor read should be proven by axis extents"
    );
}

#[test]
fn valid_point_construction_pass_return_storage_and_typed_reads() {
    let fixture = analyze_ok_en(
        r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis u32 channels ∈ [1, 2, 4]
    without edge ≡ 4 and channels ≡ 2
}

fn make_patch() → point<Patch<size 8>> {
    let point<Patch<size 8>> p ← point<Patch<size 8>> { edge ← 4, channels ← 1 }
    return p
}

fn read_edge(point<Patch<size 8>> p) → unsigned {
    return p.edge
}

fn read_channels(point<Patch<size 8>> p) → u32 {
    return p.channels
}

fn roundtrip() → unsigned {
    let point<Patch<size 8>> q ← make_patch()
    let unsigned e ← read_edge(q)
    let u32 c ← read_channels(q)
    let point<Patch<size 8>> updated ← point<Patch<size 8>> { edge ← 8 } from q
    return (updated.channels ↦ unsigned) + (c ↦ unsigned) + e
}
"#,
    );

    let hir = fixture.result.hir.as_ref().expect("HIR present");
    let roundtrip = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(func)
                if fixture.interner.resolve(func.name) == "roundtrip" =>
            {
                Some(func)
            }
            _ => None,
        })
        .expect("roundtrip function");
    let body = roundtrip.body.as_ref().expect("body");
    assert!(body.statements.iter().any(|stmt| {
        if let radix_hir::HirStatementKind::Local(local) = &stmt.kind
            && let Some(init) = &local.init
        {
            matches!(
                fixture.types.get(init.ty.unwrap()),
                Type::Point(radix_types::SpaceRef::Specialize { .. })
            )
        } else {
            false
        }
    }));

    // Also verify Latin syntax (`spatium` / `punctum` / `ex`).
    let _la = analyze_ok_la(
        r#"
spatium Patch {
    axis u32 edge ∈ [2, 4, 8]
    axis bivalens active ∈ [verum, falsum]
}

functio make() → punctum<Patch> {
    sit punctum<Patch> p ← punctum<Patch> { edge ← 4, active ← verum }
    redde punctum<Patch> { edge ← 8 } ex p
}

functio main() → u32 {
    sit punctum<Patch> p ← make()
    si p.active {
        redde p.edge
    }
    redde 0
}
"#,
    );
}

#[test]
fn runtime_coordinates_always_have_point_type_and_defer_to_runtime() {
    let fixture = analyze_ok_en(
        r#"
space Grid {
    axis u32 x ∈ 0 ‥ 10 step 2
    axis u32 y ∈ [1, 2, 4]
    with x + y ≺ 12
}

fn from_runtime(u32 a, u32 b) → point<Grid> {
    let point<Grid> p ← point<Grid> { x ← a, y ← b }
    return p
}
"#,
    );
    let hir = fixture.result.hir.as_ref().expect("HIR");
    let f = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(func)
                if fixture.interner.resolve(func.name) == "from_runtime" =>
            {
                Some(func)
            }
            _ => None,
        })
        .expect("from_runtime");
    assert!(matches!(
        fixture.types.get(f.ret_ty.expect("return type")),
        Type::Point(_)
    ));
    assert!(!matches!(
        fixture.types.get(f.ret_ty.expect("return type")),
        Type::Option(_) | Type::Union(_)
    ));
    let _ = Primitive::Bool;
}

#[test]
fn rejects_missing_unknown_and_duplicate_coordinates() {
    let missing = analyze_source_en(
        r#"
space Patch {
    axis size edge ∈ [2, 4, 8]
    axis u32 channels ∈ [1, 2, 4]
}

fn bad() → point<Patch> {
    return point<Patch> { edge ← 4 }
}
"#,
    );
    expect_error_diag(&missing, DiagnosticId::SpacePointMissingCoordinate);

    let unknown_literal = analyze_source_en(
        r#"
space Patch {
    axis size edge ∈ [2, 4, 8]
    axis u32 channels ∈ [1, 2, 4]
}

fn bad() → point<Patch> {
    return point<Patch> { edge ← 4, channels ← 2, extra ← 1 }
}
"#,
    );
    expect_error_diag(&unknown_literal, DiagnosticId::SpacePointUnknownAxis);

    let unknown_read = analyze_source_en(
        r#"
space Patch {
    axis size edge ∈ [2, 4, 8]
}

fn bad(point<Patch> p) → unsigned {
    return p.missing_axis
}
"#,
    );
    expect_error_diag(&unknown_read, DiagnosticId::SpacePointUnknownAxis);

    let duplicate = analyze_source_en(
        r#"
space Patch {
    axis size edge ∈ [2, 4, 8]
    axis u32 channels ∈ [1, 2, 4]
}

fn bad() → point<Patch> {
    return point<Patch> { edge ← 4, edge ← 8, channels ← 2 }
}
"#,
    );
    expect_error_diag(&duplicate, DiagnosticId::SpacePointDuplicateCoordinate);
}

#[test]
fn rejects_out_of_domain_and_predicate_excluded_constant_coordinates() {
    let out_of_list = analyze_source_en(
        r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis u32 channels ∈ [1, 2, 4]
}

fn bad() → point<Patch<size 8>> {
    return point<Patch<size 8>> { edge ← 3, channels ← 2 }
}
"#,
    );
    expect_error_diag(&out_of_list, DiagnosticId::SpacePointCoordinateOutOfDomain);

    let out_of_step_range = analyze_source_en(
        r#"
space EvenRange {
    axis i32 x ∈ 0 ‥ 10 step 2
}

fn bad() → point<EvenRange> {
    return point<EvenRange> { x ← 5 }
}
"#,
    );
    expect_error_diag(
        &out_of_step_range,
        DiagnosticId::SpacePointCoordinateOutOfDomain,
    );

    let excluded_full = analyze_source_en(
        r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis u32 channels ∈ [1, 2, 4]
    without edge ≡ 4 and channels ≡ 2
}

fn bad() → point<Patch<size 8>> {
    return point<Patch<size 8>> { edge ← 4, channels ← 2 }
}
"#,
    );
    expect_error_diag(&excluded_full, DiagnosticId::SpacePointExcludedByPredicate);

    // Partial constant evaluation: `edge ≡ 4` violates `without edge ≡ 4` even when `channels`
    // comes from runtime or a spread.
    let excluded_partial = analyze_source_en(
        r#"
space Constrained {
    axis u32 edge ∈ [2, 4, 8]
    axis u32 channels ∈ [1, 2, 4]
    without edge ≡ 4
}

fn bad_runtime(u32 c) → point<Constrained> {
    return point<Constrained> { edge ← 4, channels ← c }
}

fn bad_spread(point<Constrained> p) → point<Constrained> {
    return point<Constrained> { edge ← 4 } from p
}
"#,
    );
    let count = excluded_partial
        .result
        .diagnostics
        .iter()
        .filter(|d| {
            d.is_error() && d.diagnostic_id == Some(DiagnosticId::SpacePointExcludedByPredicate)
        })
        .count();
    assert_eq!(
        count, 2,
        "expected 2 E2027 diagnostics, got: {:?}",
        excluded_partial.result.diagnostics
    );

    // Kleene 3-valued short-circuiting: unknown LHS (`channels` from spread) must not
    // suppress a statically false RHS (`And(None, Some(false))` / `Or(None, Some(true))`).
    let excluded_kleene_spread = analyze_source_en(
        r#"
space MultiClause {
    axis u32 channels ∈ [1, 2, 4]
    axis u32 edge ∈ [2, 4, 8]
    with channels ≻ 0
    without edge ≡ 4
}

space DisjunctiveExclude {
    axis u32 channels ∈ [1, 2, 4]
    axis u32 edge ∈ [2, 4, 8]
    without channels ≡ 2 or edge ≡ 4
}

fn bad_and_rhs(point<MultiClause> p) → point<MultiClause> {
    return point<MultiClause> { edge ← 4 } from p
}

fn bad_or_rhs(point<DisjunctiveExclude> p) → point<DisjunctiveExclude> {
    return point<DisjunctiveExclude> { edge ← 4 } from p
}
"#,
    );
    let kleene_count = excluded_kleene_spread
        .result
        .diagnostics
        .iter()
        .filter(|d| {
            d.is_error() && d.diagnostic_id == Some(DiagnosticId::SpacePointExcludedByPredicate)
        })
        .count();
    assert_eq!(
        kleene_count, 2,
        "expected 2 E2027 diagnostics for Kleene RHS falsification, got: {:?}",
        excluded_kleene_spread.result.diagnostics
    );

    // Inline `with` refinement checked statically when constant.
    let excluded_inline_refine = analyze_source_en(
        r#"
space Patch {
    axis u32 edge ∈ [2, 4, 8]
    axis u32 channels ∈ [1, 2, 4]
}

fn bad() → point<Patch { with edge ≢ 2 }> {
    return point<Patch { with edge ≢ 2 }> { edge ← 2, channels ← 1 }
}
"#,
    );
    expect_error_diag(
        &excluded_inline_refine,
        DiagnosticId::SpacePointExcludedByPredicate,
    );

    // Latin diagnostic check on E2026.
    let bad_la = analyze_source_la(
        r#"
spatium S {
    axis u32 x ∈ [1, 2]
}

functio f() → punctum<S> {
    redde punctum<S> { x ← 3 }
}
"#,
    );
    expect_error_diag(&bad_la, DiagnosticId::SpacePointCoordinateOutOfDomain);
}

#[test]
fn rejects_mutating_point_coordinate_fields_and_bad_spread_source() {
    let mutate_assign = analyze_source_en(
        r#"
space Patch {
    axis size edge ∈ [2, 4, 8]
    axis u32 channels ∈ [1, 2, 4]
}

fn mutate_param(mut point<Patch> p) {
    p.edge ← 8
}
"#,
    );
    expect_error_diag(&mutate_assign, DiagnosticId::SpacePointCoordinateImmutable);

    let mutate_local = analyze_source_en(
        r#"
space Patch {
    axis size edge ∈ [2, 4, 8]
    axis u32 channels ∈ [1, 2, 4]
}

fn mutate_local() {
    mut point<Patch> p ← point<Patch> { edge ← 4, channels ← 2 }
    p.edge ← 8
}
"#,
    );
    expect_error_diag(&mutate_local, DiagnosticId::SpacePointCoordinateImmutable);

    let mutate_inc = analyze_source_en(
        r#"
space Counter {
    axis u32 idx ∈ 0 ‥ 10
}

fn inc_coord() {
    mut point<Counter> p ← point<Counter> { idx ← 1 }
    p.idx↑
}
"#,
    );
    expect_error_diag(&mutate_inc, DiagnosticId::SpacePointCoordinateImmutable);

    let bad_spread_src = analyze_source_en(
        r#"
space A { axis u32 x ∈ [1, 2] }
space B { axis u32 x ∈ [1, 2] }

fn bad(point<B> b) → point<A> {
    return point<A> { x ← 1 } from b
}
"#,
    );
    expect_error_diag(
        &bad_spread_src,
        DiagnosticId::ConstructionSourceTypeMismatch,
    );
}

#[test]
fn point_receiver_ordinal_and_indices_match_domain_queries() {
    analyze_ok_en(
        r#"
space Filtered {
    axis unsigned id ∈ [10, 20, 30]
    without id ≡ 20
}
space Bit { axis bool value ∈ [false, true] }
space Logic = Bit → Bit
space Address { axis size i ∈ 0 ‥ 1024 }
space Register = Address → Bit

fn filtered_ord(point<Filtered> p) → signed { return p.ordinal() }
fn filtered_idx(point<Filtered> p) → list<signed, [1]> { return p.indices() }
fn mapping_ord(point<Logic> f) → inf { return f.ordinal() }
fn mapping_ord_small(point<Logic> f) → signed { return f.ordinal() }
fn inline_mapping_ord(point<Bit → Bit> f) → inf { return f.ordinal() }
fn wide_mapping_ord(point<Register> f) → unsigned[1024] { return f.ordinal() }
"#,
    );

    let _ = analyze_ok_la(
        r#"
spatium Filtratum {
    axis insignatus id ∈ [10, 20, 30]
    sine id ≡ 20
}
spatium Bit { axis bivalens valor ∈ [falsum, verum] }
spatium Logica = Bit → Bit

functio ord(punctum<Filtratum> p) → signatus { redde p.ordinalis() }
functio idx(punctum<Filtratum> p) → lista<signatus, [1]> { redde p.indices() }
functio map_ord(punctum<Logica> f) → inf { redde f.ordinalis() }
"#,
    );

    let mapping_indices = analyze_source_en(
        r#"
space Bit { axis bool value ∈ [false, true] }
space Logic = Bit → Bit
fn bad(point<Logic> f) → list<signed> { return f.indices() }
"#,
    );
    expect_error_diag(&mapping_indices, DiagnosticId::SpaceMappingNotImplemented);

    let refined_mapping_ord = analyze_source_en(
        r#"
space Axis<size N> { axis size x ∈ 0 ‥ 3 }
space Bit { axis bool value ∈ [false, true] }
space Map<size N> = (Axis<size N> { with x ≺ N }) → Bit
space Bound = Map<size 2>
fn bad(point<Bound> f) → inf { return f.ordinal() }
"#,
    );
    expect_error_diag(
        &refined_mapping_ord,
        DiagnosticId::SpaceMappingNotImplemented,
    );

    let extra_arg = analyze_source_en(
        r#"
space Filtered { axis unsigned id ∈ [10, 20, 30] }
fn bad(point<Filtered> p) → signed { return p.ordinal(1) }
"#,
    );
    assert!(
        !extra_arg.success(),
        "p.ordinal(1) must be rejected: {:?}",
        extra_arg.result.diagnostics
    );

    let unknown_method = analyze_source_en(
        r#"
space Filtered { axis unsigned id ∈ [10, 20, 30] }
fn bad(point<Filtered> p) → signed { return p.nonexistent() }
"#,
    );
    expect_error_diag(&unknown_method, DiagnosticId::UnknownMethod);
}

#[test]
fn relation_application_types_ordered_keys_and_rejects_mismatches() {
    analyze_ok_en(
        r#"
space Left { axis size i ∈ 0 ‥ 3 }
space Right { axis size j ∈ 0 ‥ 2 }
space SameLen { axis size i ∈ 0 ‥ 3 }
space Filtered = Left { without i ≡ 1 }
space Rel = Left ↔ Right
space RelAlias = Rel
space FilteredSelf = Filtered ↔ Filtered
space InlineFilteredSelf = Left { without i ≡ 1 } ↔ Left { without i ≡ 1 }

fn holds_named(point<Rel> r, point<Left> a, point<Right> b) → bool {
    return r(a, b)
}

fn holds_alias(point<RelAlias> r, point<Left> a, point<Right> b) → bool {
    return r(a, b)
}

fn holds_inline(point<Left ↔ Right> r, point<Left> a, point<Right> b) → bool {
    return r(a, b)
}

fn holds_filtered_self(point<FilteredSelf> r, point<Filtered> a, point<Filtered> b) → bool {
    return r(a, b)
}

fn holds_subset_key(point<Rel> r, point<Filtered> a, point<Right> b) → bool {
    return r(a, b)
}

fn holds_inline_filtered(point<InlineFilteredSelf> r, point<Filtered> a, point<Filtered> b) → bool {
    return r(a, b)
}

fn holds_bool_expr(point<Rel> r, point<Left> a, point<Right> b) → bool {
    return r(a, b) and ¬r(a, b)
}

fn set_comparisons_unchanged() → bool {
    return (Filtered ⊂ Left) and (Left ≡ Left)
}
"#,
    );

    let prefix = r#"
space Left { axis size i ∈ 0 ‥ 3 }
space Right { axis size j ∈ 0 ‥ 2 }
space SameLen { axis size i ∈ 0 ‥ 3 }
space Filtered = Left { without i ≡ 1 }
space Rel = Left ↔ Right
space Rev = Right ↔ Left
space MapToRel = Left → (Left ↔ Right)
"#;

    // Reversed wrong keys.
    let reversed = analyze_source_en(&format!(
        "{prefix}\nfn bad(point<Rel> r, point<Left> a, point<Right> b) → bool {{ return r(b, a) }}"
    ));
    assert!(
        !reversed.success(),
        "reversed relation keys must be rejected: {:?}",
        reversed.result.diagnostics
    );

    // Unrelated domain of identical length (|SameLen| == |Left| == 3).
    let unrelated = analyze_source_en(&format!(
        "{prefix}\nfn bad(point<Rel> r, point<SameLen> c, point<Right> b) → bool {{ return r(c, b) }}"
    ));
    assert!(
        !unrelated.success(),
        "unrelated equal-length key domain must be rejected: {:?}",
        unrelated.result.diagnostics
    );

    // Wrong arity (0, 1, 3 args).
    for call in ["r()", "r(a)", "r(a, b, a)"] {
        let bad_arity = analyze_source_en(&format!(
            "{prefix}\nfn bad(point<Rel> r, point<Left> a, point<Right> b) → bool {{ return {call} }}"
        ));
        assert!(
            !bad_arity.success(),
            "wrong arity call `{call}` must be rejected: {:?}",
            bad_arity.result.diagnostics
        );
    }

    // Wrong return type expectation (not bool).
    let bad_ret = analyze_source_en(&format!(
        "{prefix}\nfn bad(point<Rel> r, point<Left> a, point<Right> b) → signed {{ return r(a, b) }}"
    ));
    assert!(
        !bad_ret.success(),
        "relation application must return bool, not signed: {:?}",
        bad_ret.result.diagnostics
    );

    // Explicit type arguments rejected.
    let bad_targs = analyze_source_en(&format!(
        "{prefix}\nfn bad(point<Rel> r, point<Left> a, point<Right> b) → bool {{ return r<bool>(a, b) }}"
    ));
    expect_error_diag(&bad_targs, DiagnosticId::CalleeTypeArgsUnsupported);

    // Nested relation inside mapping stays refused with SpaceRelationNotImplemented.
    let nested = analyze_source_en(&format!(
        "{prefix}\nfn bad(point<MapToRel> m, point<Left> a) → point<Rel> {{ return m(a) }}"
    ));
    expect_error_diag(&nested, DiagnosticId::SpaceRelationNotImplemented);

    // Relation space set comparison stays refused with SpaceRelationNotImplemented.
    let rel_cmp = analyze_source_en(&format!("{prefix}\nfn bad() → bool ∴ Rel ≡ Rev"));
    expect_error_diag(&rel_cmp, DiagnosticId::SpaceRelationNotImplemented);

    // Unimplemented relation intrinsics and space set comparisons stay refused.
    let rel_rank = analyze_source_en(&format!("{prefix}\nfn bad() → signed ∴ Rel.rank()"));
    expect_error_diag(&rel_rank, DiagnosticId::SpaceRelationNotImplemented);
    let rel_indices = analyze_source_en(&format!(
        "{prefix}\nfn bad(point<Rel> r) → list<signed> ∴ r.indices()"
    ));
    expect_error_diag(&rel_indices, DiagnosticId::SpaceRelationNotImplemented);
    let rel_for = analyze_source_en(&format!(
        "{prefix}\nfn bad() {{ for from Rel let r {{ }} }}"
    ));
    expect_error_diag(&rel_for, DiagnosticId::SpaceRelationNotImplemented);

    // Compact relation operations (#4432) typecheck cleanly.
    let rel_ops = analyze_source_en(&format!(
        r#"{prefix}
space Bit {{ axis bool value ∈ [false, true] }}
space Curried = Left → (Right → Bit)
space HugeA {{
    axis size a ∈ 0 ‥ 100000000000000
    axis size b ∈ 0 ‥ 100000000000000
}}
space HugeB {{
    axis size c ∈ 0 ‥ 100000000000000
    axis size d ∈ 0 ‥ 100000000000000
}}
space HugeRel = HugeA ↔ HugeB
fn ok(point<Rel> r1, point<Rel> r2, point<Left> a, point<Right> b) → bool {{
    let unsigned n ← Rel.length()
    let point<Rel> picked ← Rel[38]
    let unsigned o1 ← Rel.ordinal(picked)
    let unsigned o2 ← r1.ordinal()
    return n ≡ 64 and o1 ≡ 38 and o2 ≽ 0 and r1 ≡ r2 and r1 ≢ picked and picked(a, b)
}}
"#
    ));
    assert!(rel_ops.success(), "{:?}", rel_ops.result.diagnostics);

    // Equal-size distinct domains, swapped endpoints, and curried maps cannot be compared as equal.
    for (label, expr) in [
        (
            "swapped",
            "fn bad(point<Rel> a, point<Rev> b) → bool ∴ a ≡ b",
        ),
        (
            "equal_size_distinct",
            "fn bad(point<Left ↔ Right> a, point<SameLen ↔ Right> b) → bool ∴ a ≡ b",
        ),
        (
            "curried_map",
            "space Bit { axis bool value ∈ [false, true] }\nspace Curried = Left → (Right → Bit)\nfn bad(point<Rel> a, point<Curried> b) → bool ∴ a ≡ b",
        ),
    ] {
        let diag = analyze_source_en(&format!("{prefix}\n{expr}"));
        expect_error_diag(&diag, DiagnosticId::EqualityExactTypesRequired);
        assert!(!diag.success(), "{label} must reject equality");
    }

    // Nested relation endpoint remains refused.
    let nested_ep = analyze_source_en(&format!(
        "{prefix}\nspace NestedRel = Rel ↔ Right\nfn bad(point<NestedRel> r) → unsigned ∴ r.ordinal()"
    ));
    expect_error_diag(&nested_ep, DiagnosticId::SpaceRelationNotImplemented);

    // Huge unmaterializable relation count reports SpaceCountBudgetExceeded.
    let huge_len = analyze_source_en(
        r#"
space HugeA {
    axis size a ∈ 0 ‥ 100000000000000
    axis size b ∈ 0 ‥ 100000000000000
}
space HugeB {
    axis size c ∈ 0 ‥ 100000000000000
    axis size d ∈ 0 ‥ 100000000000000
}
space HugeRel = HugeA ↔ HugeB
fn bad() → unsigned ∴ HugeRel.length()
"#,
    );
    expect_error_diag(&huge_len, DiagnosticId::SpaceCountBudgetExceeded);
}

#[test]
fn relation_converse_and_pointwise_ops_check_endpoint_identity() {
    analyze_ok_en(
        r#"
space Left { axis size i ∈ 0 ‥ 3 }
space Right { axis size j ∈ 0 ‥ 2 }
space Filtered = Left { without i ≡ 1 }
space Rel = Left ↔ Right
space Rev = Right ↔ Left
space RelAlias = Rel
space FilteredSelf = Filtered ↔ Filtered
space InlineFilteredSelf = Left { without i ≡ 1 } ↔ Left { without i ≡ 1 }

fn ops_ok(
    point<Rel> r,
    point<RelAlias> alias_r,
    point<Left ↔ Right> inline_r,
    point<FilteredSelf> fs,
    point<InlineFilteredSelf> ifs
) → bool {
    let point<Rev> rt ← r.converse()
    let point<Rel> back ← rt.converse()
    let point<Rel> u ← r.union(alias_r).union(inline_r)
    let point<Rel> i ← r.intersection(alias_r)
    let point<Rel> d ← r.difference(alias_r)
    let point<FilteredSelf> fu ← fs.union(ifs)
    return back ≡ r and u ≡ r and i ≡ r and d ≡ Rel[0] and fu ≡ fs
}

class Dialogue {
    let string topic
    fn converse() → string { return self.topic }
}
"#,
    );

    let _ = analyze_ok_la(
        r#"
spatium Sinister { axis magnitudo i ∈ 0 ‥ 3 }
spatium Dexter { axis magnitudo j ∈ 0 ‥ 2 }
spatium Rel = Sinister ↔ Dexter
spatium Rev = Dexter ↔ Sinister

functio probat(punctum<Rel> r, punctum<Rel> s) → bivalens {
    sit punctum<Rev> rt ← r.conversa()
    sit punctum<Rel> u ← r.unio(s)
    sit punctum<Rel> i ← r.intersectio(s)
    sit punctum<Rel> d ← r.differentia(s)
    redde rt.conversa() ≡ r et u ≡ r.unio(s) et i ≡ r.intersectio(s) et d ≡ r.differentia(s)
}
"#,
    );

    let prefix = r#"
space Bit { axis bool value ∈ [false, true] }
space Left { axis size i ∈ 0 ‥ 3 }
space Right { axis size j ∈ 0 ‥ 2 }
space SameLen { axis size i ∈ 0 ‥ 3 }
space Rel = Left ↔ Right
space Rev = Right ↔ Left
space SameLenRel = SameLen ↔ Right
space Curried = Left → (Right → Bit)
space NestedRel = Rel ↔ Right
"#;

    // Swapped, equal-size distinct, curried map, and non-point operands must be refused.
    for (label, body) in [
        (
            "union_swapped",
            "fn bad(point<Rel> r, point<Rev> s) → point<Rel> { return r.union(s) }",
        ),
        (
            "inter_swapped",
            "fn bad(point<Rel> r, point<Rev> s) → point<Rel> { return r.intersection(s) }",
        ),
        (
            "diff_swapped",
            "fn bad(point<Rel> r, point<Rev> s) → point<Rel> { return r.difference(s) }",
        ),
        (
            "union_equal_size_distinct",
            "fn bad(point<Rel> r, point<SameLenRel> s) → point<Rel> { return r.union(s) }",
        ),
        (
            "union_curried_map",
            "fn bad(point<Rel> r, point<Curried> s) → point<Rel> { return r.union(s) }",
        ),
        (
            "union_scalar",
            "fn bad(point<Rel> r) → point<Rel> { return r.union(0) }",
        ),
    ] {
        let unit = analyze_source_en(&format!("{prefix}\n{body}"));
        expect_error_diag(&unit, DiagnosticId::TypeMismatch);
        assert!(!unit.success(), "{label} must be rejected");
    }

    // Explicit type args rejected.
    let targs = analyze_source_en(&format!(
        "{prefix}\nfn bad(point<Rel> r) → point<Rel> {{ return r.union<bool>(r) }}"
    ));
    expect_error_diag(&targs, DiagnosticId::IntrinsicMethodTypeArgs);

    // Ordinary space points and nested relations refuse relation-only intrinsics.
    for body in [
        "fn bad(point<Left> p) → point<Left> { return p.converse() }",
        "fn bad(point<Left> p) → point<Left> { return p.union(p) }",
        "fn bad(point<NestedRel> r) → point<Right ↔ Rel> { return r.converse() }",
    ] {
        let unit = analyze_source_en(&format!("{prefix}\n{body}"));
        expect_error_diag(&unit, DiagnosticId::SpaceRelationNotImplemented);
    }

    // Mapping points refuse relation-only intrinsics with SpaceMappingNotImplemented.
    let map_bad = analyze_source_en(&format!(
        "{prefix}\nfn bad(point<Curried> c) → point<Curried> {{ return c.converse() }}"
    ));
    expect_error_diag(&map_bad, DiagnosticId::SpaceMappingNotImplemented);

    // Tensor transpose glyph on relation point stays refused (never hijacks tensor transpose).
    let transpose_glyph = analyze_source_en(&format!(
        "{prefix}\nfn bad(point<Rel> r) → point<Rev> {{ return r⊺ }}"
    ));
    expect_error_diag(
        &transpose_glyph,
        DiagnosticId::GlyphTransposeOperandsUnsupported,
    );
}

#[test]
fn relation_pairs_typecheck_ruling7_and_source_target_refusals() {
    let prefix = r#"
space Left { axis unsigned i ∈ 0 ‥ 3 }
space SameLen { axis unsigned i ∈ 0 ‥ 3 }
space Right { axis unsigned j ∈ 0 ‥ 2 }
space Rel = Left ↔ Right
space SelfRel = Left ↔ Left
space OtherRel = SameLen ↔ Right
space NestedRel = Rel ↔ Right
"#;

    // Distinct left/right projections, endpoint identities, self-relations, and bounded queries.
    let ok = analyze_source_en(&format!(
        r#"{prefix}
fn ok(point<Rel> r, point<SelfRel> s, point<OtherRel> o) → bool {{
    let _ ps ← r.pairs()
    let _ sp ← s.pairs()
    let _ op ← o.pairs()
    let point<Left> l ← ps[0].left
    let point<Right> ri ← ps[0].right
    let point<Left> sl ← sp[0].left
    let point<Left> sr ← sp[0].right
    let point<SameLen> ol ← op[0].left
    return ps.length() ≽ 0 and l.ordinal() ≽ 0 and ri.ordinal() ≽ 0 and sl.ordinal() ≢ sr.ordinal() and ol.ordinal() ≽ 0
}}
"#
    ));
    assert!(ok.success(), "{:?}", ok.result.diagnostics);

    // Endpoint identities stay distinct: SameLen cannot compare against Left.
    let bad_endpoint = analyze_source_en(&format!(
        r#"{prefix}
fn bad(point<Rel> r, point<OtherRel> o) → bool {{
    return r.pairs()[0].left ≡ o.pairs()[0].left
}}
"#
    ));
    expect_error_diag(&bad_endpoint, DiagnosticId::EqualityExactTypesRequired);

    // Non-relation point rejects .pairs() with UnknownMethod.
    let non_rel = analyze_source_en(&format!(
        "{prefix}\nfn bad(point<Left> a) → signed ∴ a.pairs().length()"
    ));
    expect_error_diag(&non_rel, DiagnosticId::UnknownMethod);

    // Wrong arity on .pairs() rejected.
    let bad_arity = analyze_source_en(&format!(
        "{prefix}\nfn bad(point<Rel> r, point<Left> a) → signed ∴ r.pairs(a).length()"
    ));
    assert!(!bad_arity.success(), "{:?}", bad_arity.result.diagnostics);

    // Nested relation endpoint remains refused.
    let nested = analyze_source_en(&format!(
        "{prefix}\nfn bad(point<NestedRel> r) → signed ∴ r.pairs().length()"
    ));
    expect_error_diag(&nested, DiagnosticId::SpaceRelationNotImplemented);

    // Ruling 7: space method colliding with `pairs` is rejected; ordinary class retains it.
    let reserved = analyze_source_en(
        r#"
space S {
    axis unsigned x ∈ 0 ‥ 2
    fn pairs() → signed ∴ 0
}
"#,
    );
    expect_error_diag(&reserved, DiagnosticId::SpaceIntrinsicMethodCollision);
    let class_ok = analyze_source_en(
        r#"
class Dialogue {
    let string topic
    fn pairs() → string { return self.topic }
}
"#,
    );
    assert!(class_ok.success(), "{:?}", class_ok.result.diagnostics);

    // Latin spelling `paria()` typechecks identically.
    let la_ok = analyze_source_la(
        r#"
spatium Sinistra { axis insignatus i ∈ 0 ‥ 3 }
spatium Dextra { axis insignatus j ∈ 0 ‥ 2 }
spatium Rel = Sinistra ↔ Dextra
functio ok(punctum<Rel> r) → signatus {
    sit _ ps ← r.paria()
    redde ps.longitudo()
}
"#,
    );
    assert!(la_ok.success(), "{:?}", la_ok.result.diagnostics);
}

#[test]
fn relation_compose_typecheck_and_rulings() {
    let prefix = r#"
space A { axis unsigned i ∈ 0 ‥ 3 }
space B { axis unsigned j ∈ 0 ‥ 2 }
space C { axis unsigned k ∈ 0 ‥ 4 }
space BSameAxis { axis unsigned j ∈ 0 ‥ 2 }
space BDiffAxis { axis unsigned m ∈ 0 ‥ 2 }
space BSub = B { without j ≡ 1 }
space BCopy = B { with j ≼ 1 }
space AB = A ↔ B
space BC = B ↔ C
space AC = A ↔ C
space BDiffC = BDiffAxis ↔ C
space BSameC = BSameAxis ↔ C
space BSubC = BSub ↔ C
space BCopyC = BCopy ↔ C
space Bit { axis bool value ∈ [false, true] }
space MapAB = A → (B → Bit)
"#;

    // Positive: inferred, inline relation, named alias, equivalent filtered middle, chaining.
    let ok = analyze_source_en(&format!(
        r#"{prefix}
space CA = C ↔ A
fn check_ok(
    point<AB> r,
    point<BC> s,
    point<BCopyC> s_copy,
    point<CA> u,
    point<A> a,
    point<C> c
) → bool {{
    let _ inferred ← r.compose(s)
    let point<A ↔ C> inline_out ← r.compose(s)
    let point<AC> named_out ← r.compose(s)
    let point<AC> equiv_mid ← r.compose(s_copy)
    let point<A ↔ A> chained ← r.compose(s).compose(u)
    return inferred(a, c) and inline_out(a, c) and named_out(a, c) and equiv_mid(a, c) and chained(a, a)
}}
"#
    ));
    assert!(ok.success(), "{:?}", ok.result.diagnostics);

    // Negative: equal-size unrelated middle domains (different axis name AND same axis name).
    for (label, rhs_ty) in [
        ("diff_axis", "point<BDiffC>"),
        ("same_axis", "point<BSameC>"),
        ("strict_subset", "point<BSubC>"),
    ] {
        let bad = analyze_source_en(&format!(
            "{prefix}\nfn bad(point<AB> r, {rhs_ty} s) → bool {{ return r.compose(s).ordinal() ≡ 0 }}"
        ));
        expect_error_diag(&bad, DiagnosticId::SpaceRelationNotProvable);
        assert!(!bad.success(), "{label} must reject middle domain");
    }

    // Negative: wrong argument types, arities, explicit type args, non-relation receivers.
    for (label, body, expected_diag) in [
        (
            "scalar_arg",
            "fn bad(point<AB> r) → bool { return r.compose(1).ordinal() ≡ 0 }",
            DiagnosticId::SemanticArgumentTypeMismatch011,
        ),
        (
            "non_rel_point_arg",
            "fn bad(point<AB> r, point<B> b) → bool { return r.compose(b).ordinal() ≡ 0 }",
            DiagnosticId::SemanticArgumentTypeMismatch011,
        ),
        (
            "mapping_point_arg",
            "fn bad(point<AB> r, point<MapAB> m) → bool { return r.compose(m).ordinal() ≡ 0 }",
            DiagnosticId::SemanticArgumentTypeMismatch011,
        ),
        (
            "explicit_type_arg",
            "fn bad(point<AB> r, point<BC> s) → bool { return r.compose<bool>(s).ordinal() ≡ 0 }",
            DiagnosticId::IntrinsicMethodTypeArgs,
        ),
        (
            "ordinary_point_receiver",
            "fn bad(point<A> a, point<AB> r) → bool { return a.compose(r).ordinal() ≡ 0 }",
            DiagnosticId::SpaceRelationNotImplemented,
        ),
        (
            "mapping_point_receiver",
            "fn bad(point<MapAB> m, point<BC> s) → bool { return m.compose(s).ordinal() ≡ 0 }",
            DiagnosticId::SpaceMappingNotImplemented,
        ),
        (
            "space_receiver",
            "fn bad(point<BC> s) → bool { return AB.compose(s).ordinal() ≡ 0 }",
            DiagnosticId::UnknownMethod,
        ),
    ] {
        let bad = analyze_source_en(&format!("{prefix}\n{body}"));
        expect_error_diag(&bad, expected_diag);
        assert!(!bad.success(), "{label} must fail");
    }

    // Wrong arity (0, 2 args).
    for call in ["r.compose()", "r.compose(s, s)"] {
        let bad = analyze_source_en(&format!(
            "{prefix}\nfn bad(point<AB> r, point<BC> s) → bool {{ return {call}.ordinal() ≡ 0 }}"
        ));
        assert!(!bad.success(), "wrong arity `{call}` must fail");
    }

    // Ruling 7: `compose` is reserved on spaces/relations, free on unrelated classes.
    let collision = analyze_source_en(
        r#"
space S {
    axis unsigned i ∈ 0 ‥ 2
    fn compose() → signed ∴ 0
}
"#,
    );
    expect_error_diag(&collision, DiagnosticId::SpaceIntrinsicMethodCollision);
    let dialogue_ok = analyze_source_en(
        r#"
class Dialogue {
    let string topic
    fn compose() → string { return self.topic }
}
"#,
    );
    assert!(
        dialogue_ok.success(),
        "{:?}",
        dialogue_ok.result.diagnostics
    );

    // Latin spelling `compone` parses and typechecks cleanly with equivalent proof rules.
    let la_src = r#"
spatium A { axis u64 i ∈ 0 ‥ 3 }
spatium B { axis u64 j ∈ 0 ‥ 2 }
spatium C { axis u64 k ∈ 0 ‥ 4 }
spatium AB = A ↔ B
spatium BC = B ↔ C
spatium AC = A ↔ C
functio proba(punctum<AB> r, punctum<BC> s, punctum<A> a, punctum<C> c) → bivalens {
    sit punctum<AC> t ← r.compone(s)
    redde t(a, c)
}
"#;
    let res = crate::test_support::analyze_source_la(la_src);
    assert!(
        res.success(),
        "la compose failed: {:?}",
        res.result.diagnostics
    );

    // Numeric dot product remains unchanged.
    let dot_ok = analyze_source_en(
        r#"
fn dot_check(vector<f64, size 3> x, vector<f64, size 3> y) → f64 ∴ x ⋅ y
"#,
    );
    assert!(dot_ok.success(), "{:?}", dot_ok.result.diagnostics);
}

#[test]
fn relation_and_mapping_fibers_typecheck_subdomains_and_reject_mismatches() {
    let prefix = r#"
space A { axis u64 i ∈ 0 ‥ 3 }
space SubA = A { without i ≡ 1 }
space SameSizeA { axis u64 i ∈ 0 ‥ 3 }
space B { axis u64 j ∈ 0 ‥ 2 }
space SubB = B { without j ≡ 0 }
space SameSizeB { axis u64 j ∈ 0 ‥ 2 }
space AB = A ↔ B
space SubAB = SubA ↔ B
space MapAB = A → B
"#;
    // Positive: exact keys, subdomain witnesses, and mapping right_fiber.
    let ok = analyze_ok_en(&format!(
        r#"{prefix}
fn ok(
    point<AB> r,
    point<SubAB> sr,
    point<MapAB> f,
    point<A> a,
    point<SubA> sa,
    point<B> b,
    point<SubB> sb
) → signed {{
    let list<point<B>> lf ← r.left_fiber(a)
    let list<point<B>> slf ← r.left_fiber(sa)
    let list<point<A>> rf ← r.right_fiber(b)
    let list<point<A>> srf ← r.right_fiber(sb)
    let list<point<A>> mrf ← f.right_fiber(b)
    let list<point<A>> msrf ← f.right_fiber(sb)
    let list<point<B>> sub_lf ← sr.left_fiber(sa)
    return lf.length() + slf.length() + rf.length() + srf.length() + mrf.length() + msrf.length() + sub_lf.length()
}}
"#
    ));
    assert!(ok.success(), "{:?}", ok.result.diagnostics);

    // Negative: equal-size distinct domains, swapped endpoints, superdomain keys,
    // non-point keys, explicit type args, left_fiber on mapping, ordinary points.
    for (label, body, expected_diag) in [
        (
            "left_fiber_swapped_endpoint",
            "fn bad(point<AB> r, point<B> b) → signed { return r.left_fiber(b).length() }",
            DiagnosticId::SpaceRelationNotProvable,
        ),
        (
            "right_fiber_swapped_endpoint",
            "fn bad(point<AB> r, point<A> a) → signed { return r.right_fiber(a).length() }",
            DiagnosticId::SpaceRelationNotProvable,
        ),
        (
            "left_fiber_same_size_distinct",
            "fn bad(point<AB> r, point<SameSizeA> x) → signed { return r.left_fiber(x).length() }",
            DiagnosticId::SpaceRelationNotProvable,
        ),
        (
            "right_fiber_same_size_distinct",
            "fn bad(point<AB> r, point<SameSizeB> y) → signed { return r.right_fiber(y).length() }",
            DiagnosticId::SpaceRelationNotProvable,
        ),
        (
            "left_fiber_superdomain",
            "fn bad(point<SubAB> sr, point<A> a) → signed { return sr.left_fiber(a).length() }",
            DiagnosticId::SpaceRelationNotProvable,
        ),
        (
            "mapping_right_fiber_same_size_distinct",
            "fn bad(point<MapAB> f, point<SameSizeB> y) → signed { return f.right_fiber(y).length() }",
            DiagnosticId::SpaceRelationNotProvable,
        ),
        (
            "mapping_right_fiber_domain_key",
            "fn bad(point<MapAB> f, point<A> a) → signed { return f.right_fiber(a).length() }",
            DiagnosticId::SpaceRelationNotProvable,
        ),
        (
            "mapping_left_fiber_rejected",
            "fn bad(point<MapAB> f, point<A> a) → signed { return f.left_fiber(a).length() }",
            DiagnosticId::SpaceMappingNotImplemented,
        ),
        (
            "scalar_key",
            "fn bad(point<AB> r) → signed { return r.left_fiber(0).length() }",
            DiagnosticId::SemanticArgumentTypeMismatch011,
        ),
        (
            "explicit_type_arg",
            "fn bad(point<AB> r, point<A> a) → signed { return r.left_fiber<bool>(a).length() }",
            DiagnosticId::IntrinsicMethodTypeArgs,
        ),
        (
            "ordinary_point_left_fiber",
            "fn bad(point<A> a) → signed { return a.left_fiber(a).length() }",
            DiagnosticId::UnknownMethod,
        ),
        (
            "ordinary_point_right_fiber",
            "fn bad(point<A> a) → signed { return a.right_fiber(a).length() }",
            DiagnosticId::UnknownMethod,
        ),
    ] {
        let bad = analyze_source_en(&format!("{prefix}\n{body}"));
        expect_error_diag(&bad, expected_diag);
        assert!(!bad.success(), "{label} must fail");
    }

    // Wrong arity on fiber methods.
    for call in ["r.left_fiber()", "r.right_fiber()", "r.left_fiber(a, a)"] {
        let bad = analyze_source_en(&format!(
            "{prefix}\nfn bad(point<AB> r, point<A> a) → signed {{ return {call}.length() }}"
        ));
        assert!(!bad.success(), "wrong arity `{call}` must fail");
    }

    // Ruling 7: fiber names are reserved on spaces/relations, free on unrelated classes.
    for method in ["left_fiber", "right_fiber"] {
        let collision = analyze_source_en(&format!(
            r#"
space S {{
    axis unsigned i ∈ 0 ‥ 2
    fn {method}() → signed ∴ 0
}}
"#
        ));
        expect_error_diag(&collision, DiagnosticId::SpaceIntrinsicMethodCollision);
    }

    // Latin spellings `fibra_sinistra` and `fibra_dextra`.
    let la_src = r#"
spatium A { axis u64 i ∈ 0 ‥ 3 }
spatium B { axis u64 j ∈ 0 ‥ 2 }
spatium AB = A ↔ B
spatium MapAB = A → B
functio proba(punctum<AB> r, punctum<MapAB> f, punctum<A> a, punctum<B> b) → signatus {
    sit lista<punctum<B>> lf ← r.fibra_sinistra(a)
    sit lista<punctum<A>> rf ← r.fibra_dextra(b)
    sit lista<punctum<A>> mf ← f.fibra_dextra(b)
    redde lf.longitudo() + rf.longitudo() + mf.longitudo()
}
"#;
    let res = crate::test_support::analyze_source_la(la_src);
    assert!(
        res.success(),
        "la fiber check failed: {:?}",
        res.result.diagnostics
    );
}

#[test]
fn endomap_power_typechecks_equivalent_domains_and_rejects_invalid_uses() {
    let prefix = r#"
space S { axis u64 i ∈ 0 ‥ 3 }
space AliasS = S
space SameSize { axis u64 j ∈ 0 ‥ 3 }
space SubS = S { without i ≡ 2 }
space MapSS = S → S
space AliasMapSS = MapSS
space AliasEndo = S → AliasS
space MapSameSize = S → SameSize
space MapSubToBase = SubS → S
space MapBaseToSub = S → SubS
space RelSS = S ↔ S
space ProdS = ∏ t ∈ S { S }
space SumS = ∑ t ∈ S { S }
"#;

    // Positive: zero, one, larger literals, computed integer exponents (unsigned,
    // unresolved-sign signed mirroring numeric checked power, integer expressions),
    // named aliases, equivalent alias endpoints, and preserving domain evidence
    // through a subsequent call `f.power(2)(seed)`.
    let ok = analyze_ok_en(&format!(
        r#"{prefix}
fn ok(
    point<MapSS> f,
    point<AliasMapSS> af,
    point<AliasEndo> ef,
    point<S> seed,
    unsigned u,
    signed s,
    u8 narrow
) → point<S> {{
    let point<MapSS> f0 ← f.power(0)
    let point<MapSS> f1 ← f.power(1)
    let point<MapSS> f2 ← f.power(2)
    let point<MapSS> f10 ← f.power(10)
    let point<MapSS> fu ← f.power(u)
    let point<MapSS> fs ← f.power(s)
    let point<MapSS> fnarrow ← f.power(narrow)
    let point<MapSS> fexpr ← f.power(1 + 2)
    let point<AliasMapSS> af2 ← af.power(2)
    let point<AliasEndo> ef3 ← ef.power(3)
    let point<S> out ← f0(seed)
    let point<S> out2 ← f2(seed)
    let point<S> out_direct ← f.power(2)(seed)
    let point<S> out_alias ← af2(ef3(f1(f10(fu(fs(fnarrow(fexpr(out))))))))
    return out_alias
}}
"#
    ));
    assert!(ok.success(), "{:?}", ok.result.diagnostics);

    // Negative: non-equivalent equal-size endpoints, strict subsets, space of all
    // functions, non-mapping points, negative constants, non-integers, explicit
    // type arguments.
    for (label, body, expected_diag) in [
        (
            "unrelated_equal_size_endpoints",
            "fn bad(point<MapSameSize> f) → point<MapSameSize> { return f.power(2) }",
            DiagnosticId::SpaceRelationNotProvable,
        ),
        (
            "strict_subset_to_base",
            "fn bad(point<MapSubToBase> f) → point<MapSubToBase> { return f.power(2) }",
            DiagnosticId::SpaceRelationNotProvable,
        ),
        (
            "base_to_strict_subset",
            "fn bad(point<MapBaseToSub> f) → point<MapBaseToSub> { return f.power(2) }",
            DiagnosticId::SpaceRelationNotProvable,
        ),
        (
            "space_of_all_functions_rejected",
            "fn bad() → signed { return MapSS.power(2).ordinal() }",
            DiagnosticId::UnknownMethod,
        ),
        (
            "ordinary_point_rejected",
            "fn bad(point<S> p) → point<S> { return p.power(2) }",
            DiagnosticId::UnknownMethod,
        ),
        (
            "relation_point_rejected",
            "fn bad(point<RelSS> r) → point<RelSS> { return r.power(2) }",
            DiagnosticId::SpaceRelationNotImplemented,
        ),
        (
            "product_binder_point_rejected",
            "fn bad(point<ProdS> p) → point<ProdS> { return p.power(2) }",
            DiagnosticId::SpaceBinderLiveUnsupported,
        ),
        (
            "sum_binder_point_rejected",
            "fn bad(point<SumS> p) → point<SumS> { return p.power(2) }",
            DiagnosticId::SpaceBinderLiveUnsupported,
        ),
        (
            "negative_constant_literal",
            "fn bad(point<MapSS> f) → point<MapSS> { return f.power(-1) }",
            DiagnosticId::PowerExponentNegative,
        ),
        (
            "negative_constant_expr",
            "fn bad(point<MapSS> f) → point<MapSS> { return f.power(1 - 2) }",
            DiagnosticId::PowerExponentNegative,
        ),
        (
            "float_exponent",
            "fn bad(point<MapSS> f) → point<MapSS> { return f.power(1.5) }",
            DiagnosticId::SemanticArgumentTypeMismatch011,
        ),
        (
            "bool_exponent",
            "fn bad(point<MapSS> f) → point<MapSS> { return f.power(true) }",
            DiagnosticId::SemanticArgumentTypeMismatch011,
        ),
        (
            "string_exponent",
            "fn bad(point<MapSS> f) → point<MapSS> { return f.power(\"2\") }",
            DiagnosticId::SemanticArgumentTypeMismatch011,
        ),
        (
            "decimal_exponent",
            "fn bad(point<MapSS> f, d64 d) → point<MapSS> { return f.power(d) }",
            DiagnosticId::SemanticArgumentTypeMismatch011,
        ),
        (
            "point_exponent",
            "fn bad(point<MapSS> f, point<S> s) → point<MapSS> { return f.power(s) }",
            DiagnosticId::SemanticArgumentTypeMismatch011,
        ),
        (
            "explicit_type_arg",
            "fn bad(point<MapSS> f) → point<MapSS> { return f.power<bool>(2) }",
            DiagnosticId::IntrinsicMethodTypeArgs,
        ),
    ] {
        let bad = analyze_source_en(&format!("{prefix}\n{body}"));
        expect_error_diag(&bad, expected_diag);
        assert!(!bad.success(), "{label} must fail");
    }

    // Wrong arity on mapping power.
    for call in ["f.power()", "f.power(1, 2)"] {
        let bad = analyze_source_en(&format!(
            "{prefix}\nfn bad(point<MapSS> f) → point<MapSS> {{ return {call} }}"
        ));
        assert!(!bad.success(), "wrong arity `{call}` must fail");
    }

    // Reserved method collision on space, free on unrelated classes.
    let collision = analyze_source_en(
        r#"
space S {
    axis unsigned i ∈ 0 ‥ 2
    fn power() → signed ∴ 0
}
"#,
    );
    expect_error_diag(&collision, DiagnosticId::SpaceIntrinsicMethodCollision);
    let class_ok = analyze_source_en(
        r#"
class Engine {
    let signed hp
    fn power() → signed { return self.hp }
}
"#,
    );
    assert!(class_ok.success(), "{:?}", class_ok.result.diagnostics);

    // Numeric `.power(n)` dispatch and diagnostics remain unchanged.
    let num_ok = analyze_ok_en(
        r#"
fn ok(signed n) → signed {
    let float half ← 2.0
    let float ignored ← half.power(-1.0) ⊥ 0.0
    return (2.power(3) ⊥ 0) + (0.power(0) ⊥ 0) + (2.power(n) ⊥ 0)
}
"#,
    );
    assert!(num_ok.success(), "{:?}", num_ok.result.diagnostics);
    let num_neg = analyze_source_en("fn bad() → signed { return 2.power(-1) }");
    expect_error_diag(&num_neg, DiagnosticId::PowerExponentNegative);

    // Latin surface uses the canonical standard math name `power` (no `potentia` alias in `locale/la/pack.toml`).
    let la_src = r#"
spatium S { axis u64 i ∈ 0 ‥ 3 }
spatium AliasS = S
spatium Endo = S → AliasS
spatium SameSize { axis u64 j ∈ 0 ‥ 3 }
spatium NonEndo = S → SameSize
functio proba(punctum<Endo> f, punctum<S> seed, signatus k) → punctum<S> {
    sit punctum<Endo> f0 ← f.power(0)
    sit punctum<Endo> f2 ← f.power(2)
    sit punctum<Endo> fk ← f.power(k)
    redde fk(f2(f0(seed)))
}
"#;
    let la_ok = crate::test_support::analyze_source_la(la_src);
    assert!(
        la_ok.success(),
        "la endomap power failed: {:?}",
        la_ok.result.diagnostics
    );
    let la_bad = crate::test_support::analyze_source_la(
        r#"
spatium S { axis u64 i ∈ 0 ‥ 3 }
spatium SameSize { axis u64 j ∈ 0 ‥ 3 }
spatium NonEndo = S → SameSize
functio bad(punctum<NonEndo> f) → punctum<NonEndo> {
    redde f.power(2)
}
"#,
    );
    expect_error_diag(&la_bad, DiagnosticId::SpaceRelationNotProvable);
}

#[test]
fn imported_endomap_power_typechecks_and_rejects_unequal_domains() {
    use crate::file_interface::{
        FileExport, FileExportKind, InterfaceIndexSnapshot, InterfaceLibraryIdentity,
        InterfaceNominalKind, InterfaceNominalType, InterfaceSpaceAxisDomain,
        InterfaceSpaceAxisValue, InterfaceSpaceDomain, InterfaceSpaceDomainAxis,
        InterfaceSpaceExport, InterfaceSpaceMapping, InterfaceSpacePredicateExpr,
        InterfaceSpaceRef, InterfaceTypeSnapshot,
    };
    use crate::passes::visibility_annotation::VisibilityTier;
    use std::collections::BTreeMap;

    let identity = InterfaceLibraryIdentity {
        provider: "test".to_owned(),
        package: Some("dom".to_owned()),
        module_path: vec!["dom".to_owned()],
    };
    let make_nom = |name: &str| InterfaceNominalType {
        kind: InterfaceNominalKind::Space,
        name: name.to_owned(),
        identity: Some(identity.clone()),
        kind_guessed: false,
    };
    let make_axis_space = |name: &str, axis_name: &str| FileExport {
        name: name.to_owned(),
        kind: FileExportKind::Space(InterfaceSpaceExport {
            name: name.to_owned(),
            params: vec![],
            witness_kinds: vec![],
            value_params: vec![],
            axes: vec![],
            methods: vec![],
            is_derived: false,
            domain: Some(InterfaceSpaceDomain {
                type_param_names: vec![],
                axes: vec![InterfaceSpaceDomainAxis {
                    name: axis_name.to_owned(),
                    origin: None,
                    ty: InterfaceTypeSnapshot::Primitive(Primitive::Unsigned),
                    domain: InterfaceSpaceAxisDomain::IntRange {
                        start: InterfaceSpaceAxisValue::Int(0),
                        end: InterfaceSpaceAxisValue::Int(3),
                        inclusive: false,
                        step: 1,
                    },
                    extent: InterfaceIndexSnapshot::Literal(3),
                    requires_runtime_uniqueness_check: false,
                }],
                methods: vec![],
                predicate: InterfaceSpacePredicateExpr::Value(InterfaceSpaceAxisValue::Bool(true)),
            }),
            mapping: None,
            relation: None,
            family: None,
            binder: None,
        }),
    };
    let make_mapping = |name: &str, dom: &str, cod: &str| FileExport {
        name: name.to_owned(),
        kind: FileExportKind::Space(InterfaceSpaceExport {
            name: name.to_owned(),
            params: vec![],
            witness_kinds: vec![],
            value_params: vec![],
            axes: vec![],
            methods: vec![],
            is_derived: true,
            domain: None,
            mapping: Some(InterfaceSpaceMapping {
                type_param_names: vec![],
                domain: InterfaceSpaceRef::Named(make_nom(dom)),
                codomain: InterfaceSpaceRef::Named(make_nom(cod)),
                alias: None,
            }),
            relation: None,
            family: None,
            binder: None,
        }),
    };

    let mut interface = crate::file_interface::FileInterface::new().with_identity(identity.clone());
    interface.insert(make_axis_space("S", "i"));
    interface.insert(make_axis_space("Other", "j"));
    interface.insert(make_mapping("Endo", "S", "S"));
    interface.insert(make_mapping("NonEndo", "S", "Other"));

    let exports = BTreeMap::from([(
        "dom".to_owned(),
        BTreeMap::from([
            ("S".to_owned(), VisibilityTier::Public),
            ("Other".to_owned(), VisibilityTier::Public),
            ("Endo".to_owned(), VisibilityTier::Public),
            ("NonEndo".to_owned(), VisibilityTier::Public),
        ]),
    )]);
    let interfaces = BTreeMap::from([("dom".to_owned(), interface)]);

    let ok = crate::test_support::analyze_source_with_import_contract_la(
        "importa ex \"./dom\" dom\n\n\
         functio proba(punctum<dom.Endo> f, punctum<dom.S> s) → punctum<dom.S> {\n\
             sit punctum<dom.Endo> f2 ← f.power(2)\n\
             redde f2(s)\n\
         }\n",
        exports.clone(),
        interfaces.clone(),
    );
    assert!(
        ok.success(),
        "imported endomap power failed: {:?}",
        ok.result.diagnostics
    );

    let bad = crate::test_support::analyze_source_with_import_contract_la(
        "importa ex \"./dom\" dom\n\n\
         functio proba(punctum<dom.NonEndo> f) → punctum<dom.NonEndo> {\n\
             redde f.power(2)\n\
         }\n",
        exports,
        interfaces,
    );
    expect_error_diag(&bad, DiagnosticId::SpaceRelationNotProvable);
}
