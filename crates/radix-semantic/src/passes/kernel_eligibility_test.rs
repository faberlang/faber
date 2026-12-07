//! Bounded proof cases, including unknown graph edges and immutable input HIR.
use super::kernel_eligibility::{
    EligibilityReason, EligibilityStatus, FunctionEligibility, KernelEligibilityReport, infer,
    pure_static_helpers, pure_static_scalar_f32_helpers, scalar_f32_helpers,
};
use crate::test_support::{AnalyzedFixture, analyze_ok_la, analyze_source_la};
use radix_diagnostics::DiagnosticId;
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
fn scalar_helper_closure_matches_batch_rules_on_small_graphs() {
    use super::kernel_eligibility::close_dependency_candidates;
    use handroll::{FxHashMap, FxHashSet};
    use radix_hir::DefId;

    let initial: FxHashSet<_> = (1..=9).map(DefId).collect();
    let dependencies = FxHashMap::from_iter([
        (DefId(1), vec![DefId(2), DefId(3)]),
        (DefId(2), vec![DefId(4)]),
        (DefId(3), vec![DefId(4)]),
        (DefId(4), vec![DefId(99)]),
        (DefId(5), vec![DefId(6)]),
        (DefId(6), vec![DefId(5)]),
        (DefId(7), Vec::new()),
        (DefId(8), vec![DefId(7), DefId(7)]),
        (DefId(9), vec![DefId(100)]),
    ]);
    let mut batch = initial.clone();
    loop {
        let rejected: Vec<_> = batch
            .iter()
            .filter(|id| {
                dependencies
                    .get(id)
                    .is_some_and(|edges| edges.iter().any(|edge| !batch.contains(edge)))
            })
            .copied()
            .collect();
        if rejected.is_empty() {
            break;
        }
        for id in rejected {
            batch.remove(&id);
        }
    }
    let mut worklist = initial.clone();
    close_dependency_candidates(&mut worklist, &initial, |id| {
        dependencies.get(&id).cloned().unwrap_or_default()
    });
    assert_eq!(worklist, batch);
    assert_eq!(
        worklist,
        FxHashSet::from_iter([DefId(5), DefId(6), DefId(7), DefId(8)])
    );

    let mut empty = FxHashSet::default();
    let work = close_dependency_candidates(&mut empty, &FxHashSet::default(), |_| Vec::new());
    assert_eq!(empty, FxHashSet::default());
    assert_eq!(work, Default::default());
}

#[test]
fn scalar_helper_dependency_closure_work_is_linear_on_a_large_rejected_chain() {
    use super::kernel_eligibility::close_dependency_candidates;
    use handroll::{FxHashMap, FxHashSet};
    use radix_hir::DefId;

    let count = 4_000_u32;
    let mut candidates: FxHashSet<_> = (0..count).map(|id| DefId(id + 1)).collect();
    let unrelated = DefId(20_000);
    candidates.insert(unrelated);
    let known = candidates.clone();
    let dependencies: FxHashMap<_, _> = (0..count)
        .map(|id| {
            let target = if id + 1 == count {
                DefId(30_000)
            } else {
                DefId(id + 2)
            };
            (DefId(id + 1), vec![target])
        })
        .collect();
    let work = close_dependency_candidates(&mut candidates, &known, |id| {
        dependencies.get(&id).cloned().unwrap_or_default()
    });

    assert_eq!(candidates, FxHashSet::from_iter([unrelated]));
    let vertices = count as usize + 1;
    let edges = count as usize;
    assert!(
        work.candidate_checks + work.dependency_checks + work.propagation_checks
            <= 4 * (vertices + edges)
    );
    assert_eq!(work.candidate_checks, vertices);
    assert_eq!(work.dependency_checks, edges);
}

#[test]
fn kernel_eligibility_direct_two_hop_and_unused_helpers() {
    let fixture = analyze_ok_la(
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
    assert_eq!(
        scalar_f32_helpers(fixture.hir.as_ref().expect("hir"), &fixture.types, &proof).len(),
        4
    );
}

#[test]
fn pure_static_scalar_helpers_require_both_explicit_marks() {
    let fixture = analyze_ok_la(
        r"
functio both(f32 x) purus generis → f32 { redde x * x }
functio pure_only(f32 x) purus → f32 { redde x * x }
functio static_only(f32 x) generis → f32 { redde x * x }
functio neither(f32 x) → f32 { redde x * x }
functio chain(f32 x) purus generis → f32 { redde both(x) }
functio inferred_leaf(f32 x) → f32 { redde -x }
functio inferred_chain(f32 x) purus generis → f32 { redde inferred_leaf(x) }
",
    );
    let proof = report(&fixture);
    let selected =
        pure_static_scalar_f32_helpers(fixture.hir.as_ref().expect("hir"), &fixture.types, &proof);
    let names: Vec<_> = fixture
        .hir
        .as_ref()
        .expect("hir")
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(function) if selected.contains(&item.def_id) => {
                Some(fixture.interner.resolve(function.name))
            }
            _ => None,
        })
        .collect();
    assert_eq!(names, ["both", "chain"]);
}

#[test]
fn pure_static_helpers_admit_bit_math_and_vector_leaves() {
    let fixture = analyze_ok_la(
        r"
functio bits(i32 x, i32 y) purus generis → i32 { redde x ⊻ y }
functio halfwidth(f16 x) purus generis → f16 { redde x * 2.0 }
functio lane(vf32[4] v) purus generis → f32 { redde v[0] }
functio unmarked(i32 x) → i32 { redde x ∧ 1 }
functio pure_only(i32 x) purus → i32 { redde x ∧ 1 }
functio static_only(i32 x) generis → i32 { redde x ∧ 1 }
functio chain(i32 x, i32 y) purus generis → i32 { redde bits(x, y) + unmarked(x) }
functio marks_only(i32 x) purus generis → i32 { redde unmarked(x) }
",
    );
    let proof = report(&fixture);
    let selected = pure_static_helpers(fixture.hir.as_ref().expect("hir"), &fixture.types, &proof);
    let names: Vec<_> = fixture
        .hir
        .as_ref()
        .expect("hir")
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(function) if selected.contains(&item.def_id) => {
                Some(fixture.interner.resolve(function.name))
            }
            _ => None,
        })
        .collect();
    // `chain` and `marks_only` call the unmarked helper, so the dependency
    // closure removes them even though they carry both marks themselves.
    assert_eq!(names, ["bits", "halfwidth", "lane"]);
}

#[test]
fn pure_static_helpers_refuse_missing_call_graph_rows() {
    let fixture = analyze_ok_la(
        r"
functio leaf(i32 x) purus generis → i32 { redde x ⊻ x }
functio caller(i32 x) purus generis → i32 { redde leaf(x) }
",
    );
    let hir = fixture.hir.as_ref().expect("hir");
    let mut proof = report(&fixture);
    let leaf = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(function)
                if fixture.interner.resolve(function.name) == "leaf" =>
            {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("leaf");
    proof.functions.remove(&leaf);
    assert!(pure_static_helpers(hir, &fixture.types, &proof).is_empty());
}

#[test]
fn pure_static_helpers_refuse_non_leaf_signatures_and_unsized_ints() {
    // A `purus` body with a host effect is a hard error, so this fixture is
    // analyzed without the no-error assertion: the projection reads the HIR.
    let fixture = analyze_source_la(
        r"
functio tensor_param(tensor<f32, [4]> t) purus generis → f32 { redde t[0] }
functio body_gap(i32 x) purus generis → i32 { scribe x redde x }
",
    );
    let proof = report(&fixture);
    let selected = pure_static_helpers(fixture.hir.as_ref().expect("hir"), &fixture.types, &proof);
    assert!(selected.is_empty(), "selected: {selected:?}");
}

#[test]
fn kernel_eligibility_host_effect_propagates_two_hops() {
    let fixture = analyze_ok_la(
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
    let fixture = analyze_ok_la(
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
    let mut fixture = analyze_ok_la(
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
    let HirStatementKind::Return(Some(expr)) =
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
    let fixture = analyze_ok_la(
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
    let fixture = analyze_ok_la(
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
    let fixture = analyze_source_la(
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
    let fixture = analyze_ok_la(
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
            .any(|reason| matches!(reason, EligibilityReason::OutsideSupportedSubset(_)))
    );
    assert!(!proof.eligible_helpers().contains(&method.def_id));
    assert!(row(&fixture, &proof, "plain").is_eligible());
}

#[test]
fn kernel_eligibility_retained_facts_are_mode_independent() {
    let source = "functio leaf(f32 x) → f32 { redde x * x }
functio generic<T>(f32 x) → f32 { redde x }";
    let explicit =
        crate::test_support::analyze_source_with_config_la(source, crate::PassConfig::base());
    let mut config = crate::PassConfig::base();
    config.infer_kernel_helpers = true;
    let eligible = crate::test_support::analyze_source_with_config_la(source, config);
    assert!(explicit.success());
    assert!(eligible.success());
    assert_eq!(explicit.kernel_eligibility, eligible.kernel_eligibility);
    assert_eq!(
        row(&explicit, &explicit.kernel_eligibility, "leaf").status,
        EligibilityStatus::Proven
    );
    assert_eq!(
        row(&explicit, &explicit.kernel_eligibility, "generic").status,
        EligibilityStatus::Conditional
    );
    assert!(!row(&explicit, &explicit.kernel_eligibility, "generic").is_eligible());
}

#[test]
fn kernel_eligibility_unknown_direct_edge_is_retained() {
    let mut fixture = analyze_ok_la("functio leaf(f32 x) → f32 { redde x }");
    let HirItemKind::Function(function) =
        &mut fixture.result.hir.as_mut().expect("hir").items[0].kind
    else {
        panic!("function")
    };
    let body = function.body.as_mut().expect("body");
    let HirStatementKind::Return(Some(expr)) = &mut body.statements[0].kind else {
        panic!("return")
    };
    let arg = expr.clone();
    let missing = radix_hir::DefId(999_999);
    expr.kind = HirExpressionKind::Call(
        Box::new(radix_hir::HirExpression {
            kind: HirExpressionKind::Path(missing),
            ..arg.clone()
        }),
        Vec::new(),
        vec![radix_hir::HirCallArg {
            name: None,
            expr: arg,
            spread: false,
            marker: None,
            span: expr.span,
        }],
        None,
    );
    let proof = report(&fixture);
    let leaf = row(&fixture, &proof, "leaf");
    assert!(leaf.dependencies.contains(&missing));
    assert!(leaf.reasons.iter().any(
        |reason| matches!(reason, EligibilityReason::UnresolvedDependency(id) if *id == missing)
    ));
    assert!(!leaf.is_eligible());
}

#[test]
fn kernel_eligibility_graph_includes_handlers_traps_and_defaults() {
    use radix_hir::{HirBlock, HirCatch, HirExpression};
    use radix_lexer::Span;
    let source = "functio leaf(f32 x) → f32 { redde x }
functio caller(f32 x) → f32 { redde leaf(x) }";
    for location in [
        "handler",
        "trap",
        "call_default",
        "parameter_default",
        "callee_expression",
    ] {
        let mut fixture = analyze_ok_la(source);
        let hir = fixture.result.hir.as_mut().expect("hir");
        let leaf = hir.items[0].def_id;
        let HirItemKind::Function(function) = &mut hir.items[1].kind else {
            panic!("caller")
        };
        let original_body = function.body.clone().expect("body");
        let HirStatementKind::Return(Some(call)) = &original_body.statements[0].kind else {
            panic!("call")
        };
        let call = call.clone();
        let empty = HirBlock::simple(Vec::new(), None, Span::default());
        let mut replacement = call.clone();
        match location {
            "handler" => {
                replacement.kind = HirExpressionKind::Handled {
                    body: empty.clone(),
                    catch: Box::new(HirCatch {
                        binding_def_id: radix_hir::DefId(900_000),
                        binding_name: function.params[0].name,
                        binding_ty: None,
                        body: original_body,
                        span: Span::default(),
                    }),
                }
            }
            "trap" => replacement.kind = HirExpressionKind::Trap(Box::new(original_body)),
            "call_default" => {
                replacement.kind = HirExpressionKind::CallDefault {
                    body: Box::new(empty.clone()),
                    default: Box::new(call.clone()),
                    err_ty: None,
                }
            }
            "parameter_default" => {
                function.params[0].default = Some(call.clone());
                function.body = Some(empty);
                let proof = report(&fixture);
                assert!(
                    row(&fixture, &proof, "caller").dependencies.contains(&leaf),
                    "{location}"
                );
                continue;
            }
            "callee_expression" => {
                replacement.kind = HirExpressionKind::Call(
                    Box::new(HirExpression {
                        kind: HirExpressionKind::Block(original_body),
                        ..call.clone()
                    }),
                    Vec::new(),
                    Vec::new(),
                    None,
                )
            }
            _ => unreachable!(),
        }
        function.body = Some(HirBlock::simple(
            Vec::new(),
            Some(Box::new(replacement)),
            Span::default(),
        ));
        let proof = report(&fixture);
        let caller = row(&fixture, &proof, "caller");
        assert!(caller.dependencies.contains(&leaf), "{location}");
        assert!(!caller.is_eligible(), "{location}");
    }
}

#[test]
fn kernel_eligibility_synthetic_definition_has_no_inherited_proof() {
    let mut fixture = analyze_ok_la("functio leaf(f32 x) → f32 { redde x }");
    let mut facts = fixture.kernel_eligibility.clone();
    let hir = fixture.result.hir.as_mut().expect("hir");
    let mut synthetic = hir.items[0].clone();
    synthetic.def_id = radix_hir::DefId(900_000);
    hir.items.push(synthetic);
    assert_eq!(facts.missing_function(hir), Some(radix_hir::DefId(900_000)));
    facts.cover_synthesized(hir);
    let synthetic = facts.get(radix_hir::DefId(900_000)).expect("synthetic row");
    assert_eq!(synthetic.status, EligibilityStatus::Unproven);
    assert_eq!(synthetic.reasons, vec![EligibilityReason::MissingAnalysis]);
}

#[test]
fn kernel_eligibility_fixed_tensor_thread_copy_preserves_typed_host_hir() {
    let fixture = analyze_tensor(
        r#"
fn scale(tf32[4] a, mut tf32[4] out) → void {
    for from a at [i] thread lane let cell {
        out[i] ← cell * 2.0
    }
}
fn read(tf32[4] a) → f32 { return a[0] }
"#,
    );
    let before = fixture.hir.clone();
    let proof = report(&fixture);
    for name in ["scale", "read"] {
        assert!(
            row(&fixture, &proof, name).is_eligible(),
            "{name}: {:?}",
            row(&fixture, &proof, name)
        );
    }
    assert_eq!(before, fixture.hir);
    assert!(
        scalar_f32_helpers(fixture.hir.as_ref().expect("hir"), &fixture.types, &proof).is_empty()
    );
}

#[test]
fn kernel_eligibility_thread_lane_helper_dependencies_keep_host_effects_out() {
    let fixture = analyze_tensor(
        r#"
fn twice(f32 x) → f32 { return x * 2.0 }
fn noisy(f32 x) → f32 { print x return x }
fn clean(tf32[4] a, mut tf32[4] out) → void {
    for from a at [i] thread lane let cell { out[i] ← twice(cell) }
}
fn effectful(f32 x) → f32 { return noisy(x) }
"#,
    );
    let proof = report(&fixture);
    assert!(row(&fixture, &proof, "twice").is_eligible());
    let clean = row(&fixture, &proof, "clean");
    let twice = fixture
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find(|item| {
            matches!(&item.kind, HirItemKind::Function(function)
            if fixture.interner.resolve(function.name) == "twice")
        })
        .unwrap();
    assert!(clean.dependencies.contains(&twice.def_id));
    assert!(clean.is_eligible(), "{clean:?}");
    assert!(!row(&fixture, &proof, "noisy").is_eligible());
    assert!(!row(&fixture, &proof, "effectful").is_eligible());
}

#[test]
fn kernel_eligibility_tensor_rebind_and_nonpositive_shape_stay_host() {
    let fixture = analyze_tensor(
        r#"
fn rebind(tf32[4] a, mut tf32[4] out) → void { out ← a }
fn empty(tf32[0] a) → void { return }
fn wrong(tf64[4] a) → f64 { return a[0] }
fn generic<size N>(tensor<f32, [N]> a) → void { return }
"#,
    );
    let proof = report(&fixture);
    for name in ["rebind", "empty", "wrong", "generic"] {
        assert!(
            !row(&fixture, &proof, name).is_eligible(),
            "{name} must retain its host meaning"
        );
    }
}

#[test]
fn eligibility_diagnostics_prefer_the_typed_registry_code_over_the_kind_fallback() {
    use super::kernel_eligibility::EligibilityDiagnostic;
    use crate::{SemanticError, SemanticErrorKind};
    use radix_lexer::Span;

    let typed = SemanticError::from_id(
        DiagnosticId::KernelHostEffect,
        SemanticErrorKind::LoweringError,
        Span { start: 3, end: 9 },
    )
    .with_arg("operation", "scribe");
    let diagnostic = EligibilityDiagnostic::from(typed);
    assert_eq!(diagnostic.code, DiagnosticId::KernelHostEffect.code());
    assert_eq!(diagnostic.issue, None);
    assert_eq!(diagnostic.span, Span { start: 3, end: 9 });
    assert_eq!(
        diagnostic.args,
        [("operation".to_owned(), "scribe".to_owned())]
    );

    let legacy =
        SemanticError::structured(SemanticErrorKind::LoweringError, Span { start: 1, end: 2 })
            .with_arg("issue", "legacy_issue");
    let diagnostic = EligibilityDiagnostic::from(legacy);
    assert_eq!(
        diagnostic.code,
        crate::semantic_spec(SemanticErrorKind::LoweringError).code
    );
    assert_eq!(diagnostic.issue.as_deref(), Some("legacy_issue"));
}

#[test]
fn kernel_eligibility_tensor_post_grid_work_is_unproven() {
    let fixture = analyze_tensor(
        r#"
fn postlude(tf32[4] a, mut tf32[4] out) → void {
    for from a at [i] thread lane let cell { out[i] ← cell }
    let f32 later ← 1.0
}
"#,
    );
    let proof = report(&fixture);
    assert_eq!(
        row(&fixture, &proof, "postlude").status,
        EligibilityStatus::Unproven
    );
}

fn analyze_tensor(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale"),
    );
    let fixture = crate::test_support::analyze_source_with_config(source, config);
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    fixture
}
