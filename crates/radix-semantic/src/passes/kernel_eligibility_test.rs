//! Bounded proof cases, including unknown graph edges and immutable input HIR.
use super::kernel_eligibility::{
    EligibilityReason, EligibilityStatus, FunctionEligibility, KernelEligibilityReport, infer,
};
use crate::test_support::{AnalyzedFixture, analyze_ok, analyze_source};
use radix_hir::{HirExpressionKind, HirItemKind, HirStatementKind};

fn report(fixture: &AnalyzedFixture) -> KernelEligibilityReport {
    infer(
        fixture.hir.as_ref().expect("typed HIR"),
        &fixture.resolver,
        &fixture.types,
        &fixture.interner,
        &fixture.tensor_edge_policies,
    )
}
fn row<'a>(
    fixture: &AnalyzedFixture,
    report: &'a KernelEligibilityReport,
    name: &str,
) -> &'a FunctionEligibility {
    let id = fixture
        .hir
        .as_ref()
        .expect("hir")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(function) if fixture.interner.resolve(function.name) == name => {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("named function");
    report.functions.get(&id).expect("eligibility row")
}

#[test]
fn kernel_eligibility_direct_two_hop_and_unused_helpers() {
    let fixture = analyze_ok(
        r"
functio leaf(f32 x) → f32 { redde x * x }
functio middle(f32 x) → f32 { redde leaf(x) }
functio outer(f32 x) → f32 { redde middle(x) }
functio unused(f32 x) → f32 { redde -x }
",
    );
    let proof = report(&fixture);
    assert_eq!(proof.functions.len(), 4);
    for name in ["leaf", "middle", "outer", "unused"] {
        assert!(
            row(&fixture, &proof, name).is_eligible(),
            "{name}: {:?}",
            row(&fixture, &proof, name)
        );
    }
    assert_eq!(row(&fixture, &proof, "outer").dependencies.len(), 1);
}

#[test]
fn kernel_eligibility_host_effect_propagates_two_hops() {
    let fixture = analyze_ok(
        r"
functio noisy(f32 x) → f32 { scribe x redde x }
functio middle(f32 x) → f32 { redde noisy(x) }
functio outer(f32 x) → f32 { redde middle(x) }
functio clean(f32 x) → f32 { redde x }
",
    );
    let proof = report(&fixture);
    assert_eq!(
        row(&fixture, &proof, "noisy").status,
        EligibilityStatus::Rejected
    );
    for name in ["middle", "outer"] {
        let dependent = row(&fixture, &proof, name);
        assert!(!dependent.is_eligible());
        assert!(
            dependent
                .reasons
                .iter()
                .any(|reason| matches!(reason, EligibilityReason::Dependency(_)))
        );
    }
    assert!(row(&fixture, &proof, "clean").is_eligible());
}

#[test]
fn kernel_eligibility_refuses_self_and_mutual_recursion() {
    let fixture = analyze_ok(
        r"
functio recur(f32 x) → f32 { redde recur(x) }
functio a(f32 x) → f32 { redde b(x) }
functio b(f32 x) → f32 { redde a(x) }
functio wrapper(f32 x) → f32 { redde a(x) }
",
    );
    let proof = report(&fixture);
    for name in ["recur", "a", "b"] {
        let recursive = row(&fixture, &proof, name);
        assert_eq!(recursive.status, EligibilityStatus::Unproven);
        assert!(
            recursive
                .reasons
                .iter()
                .any(|reason| matches!(reason, EligibilityReason::Recursion))
        );
    }
    assert!(!row(&fixture, &proof, "wrapper").is_eligible());
}

#[test]
fn kernel_eligibility_unknown_call_and_missing_body_fail_closed() {
    let mut fixture = analyze_ok(
        r"
functio leaf(f32 x) → f32 { redde x }
functio caller(f32 x) → f32 { redde leaf(x) }
",
    );
    let hir = fixture.result.hir.as_mut().expect("hir");
    let HirItemKind::Function(leaf) = &mut hir.items[0].kind else {
        panic!("leaf")
    };
    leaf.body = None;
    let proof = report(&fixture);
    assert!(
        row(&fixture, &proof, "leaf")
            .reasons
            .iter()
            .any(|reason| matches!(reason, EligibilityReason::MissingBody))
    );
    assert!(!row(&fixture, &proof, "caller").is_eligible());

    let hir = fixture.result.hir.as_mut().expect("hir");
    let HirItemKind::Function(caller) = &mut hir.items[1].kind else {
        panic!("caller")
    };
    let param = caller.params[0].def_id;
    let HirStatementKind::Redde(Some(expr)) =
        &mut caller.body.as_mut().expect("body").statements[0].kind
    else {
        panic!("return")
    };
    let HirExpressionKind::Call(callee, ..) = &mut expr.kind else {
        panic!("call")
    };
    callee.kind = HirExpressionKind::Path(param);
    let proof = report(&fixture);
    assert!(
        row(&fixture, &proof, "caller")
            .reasons
            .iter()
            .any(|reason| matches!(reason, EligibilityReason::UnknownCall(_)))
    );
    assert!(!row(&fixture, &proof, "caller").is_eligible());
}

#[test]
fn kernel_eligibility_generic_and_non_f32_cells_remain_unproven() {
    let fixture = analyze_ok(
        r"
functio generic<T>(f32 x) → f32 { redde x }
functio integer(u8 x) → u8 { redde x }
",
    );
    let proof = report(&fixture);
    assert!(
        row(&fixture, &proof, "generic")
            .reasons
            .iter()
            .any(|reason| matches!(reason, EligibilityReason::Generic))
    );
    assert!(!row(&fixture, &proof, "integer").is_eligible());
}

#[test]
fn kernel_eligibility_preserves_roles_types_and_local_stores() {
    let fixture = analyze_ok(
        r"
functio square(f32 x) → f32 {
    sit f32 stored ← x * x
    redde stored
}
",
    );
    let before = fixture.hir.clone();
    let types_before = fixture.types.snapshot();
    let proof = report(&fixture);
    assert!(
        row(&fixture, &proof, "square").is_eligible(),
        "{:?}",
        row(&fixture, &proof, "square")
    );
    assert_eq!(before, fixture.hir);
    assert_eq!(types_before, fixture.types.snapshot());
}

#[test]
fn kernel_eligibility_shared_admission_keeps_host_helper_role() {
    let fixture = analyze_source(
        r"
functio helper(f32 x) → f32 { redde x * x }
@ nucleum
@ publica
functio root(f32 x) → f32 { redde helper(x) }
functio host(f32 x) → f32 { redde helper(x) }
",
    );
    let proof = report(&fixture);
    let legality = super::kernel_legality::check_with_eligible_helpers(
        fixture.hir.as_ref().expect("hir"),
        &fixture.resolver,
        &fixture.types,
        &fixture.interner,
        &fixture.tensor_edge_policies,
        &proof.eligible_helpers(),
    );
    assert!(legality.errors.is_empty(), "{:?}", legality.errors);
    assert_eq!(legality.kernel_calls.len(), 3);
}

#[test]
fn kernel_eligibility_methods_have_inventory_without_receiver_proof() {
    let fixture = analyze_ok(
        r"
genus Holder {
    sit textus value
    functio scalar_identity(f32 x) → f32 { redde x }
}
functio plain(f32 x) → f32 { redde x }
",
    );
    let proof = report(&fixture);
    let hir = fixture.hir.as_ref().expect("hir");
    let method = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Struct(strukt) => strukt.methods.first(),
            _ => None,
        })
        .expect("method");
    let method_row = proof
        .functions
        .get(&method.def_id)
        .expect("method inventory");
    assert_eq!(proof.functions.len(), 2);
    assert_eq!(method_row.status, EligibilityStatus::Unproven);
    assert!(
        method_row
            .reasons
            .iter()
            .any(|reason| matches!(reason, EligibilityReason::OutsideScalarSubset(_)))
    );
    assert!(!proof.eligible_helpers().contains(&method.def_id));
    assert!(row(&fixture, &proof, "plain").is_eligible());
}
