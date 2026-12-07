//! Source-to-runner proof of active eligibility permission and CFG restoration.
//! The fake dispatcher represents precompiled candidates and returns the exact
//! host value, so the assertions observe permission without device hardware.
use crate::codegen::Target;
use crate::driver::{AnalyzedModule, Config, Session};
use crate::mir::lower::lane_form::LANE_FORM_POST_LOOP_ISSUE;
use crate::mir::{KernelEligibilityRejectionReason, MirError, MirLoweringOptions, lower_analyzed_unit};
use crate::program::analyze_prepared_program_name;
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirId, HirItemKind, HirLiteral, HirStatement, HirStatementKind,
};
use radix_lexer::Span;
use radix_mir::MirFunctionId;
use radix_mir_interpreter::kernel_dispatch::{KernelDispatcher, ResidencyHook};
use radix_mir_interpreter::{BufferHost, RunnerError, Value, run_function_with_kernel_dispatcher};
use radix_types::Primitive;
use std::cell::RefCell;
use std::rc::Rc;

struct ProbeDispatcher {
    probe: MirFunctionId,
    selected: Vec<i64>,
}

impl KernelDispatcher for ProbeDispatcher {
    fn claims_dispatch(&mut self, function: MirFunctionId) -> bool {
        function == self.probe
    }

    fn dispatch(&mut self, function: MirFunctionId, args: &mut [Value], _: Span) -> Result<Option<Value>, RunnerError> {
        assert_eq!(function, self.probe);
        let [Value::Int(tag)] = args else {
            panic!("probe argument must be evaluated once: {args:?}")
        };
        self.selected.push(*tag);
        Ok(Some(Value::Int(*tag)))
    }
}

fn run(body: &str) -> (Vec<i64>, Vec<String>) {
    let source = format!("+++\nlocale = \"en\"\n+++\nfn probe(i32 tag) → i32 {{ return tag }}\n{body}");
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let unit = analyze_prepared_program_name(&session, "eligible-scope.fab", &source)
        .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"));
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("source must lower: {errors:?}"));
    let probe = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == "probe")
        })
        .expect("source probe")
        .id;
    let context = lowered.validated.validation();
    let names =
        radix_mir::names::MirNames::new(lowered.validated.program(), context.types.as_table(), &lowered.interner);
    let entry = names.explicit_entry_function().expect("explicit main").id;
    let recorder = Rc::new(RefCell::new(ProbeDispatcher { probe, selected: Vec::new() }));
    let dispatcher: ResidencyHook = recorder.clone();
    let mut host = BufferHost::default();
    run_function_with_kernel_dispatcher(&lowered.validated, entry, &mut host, &dispatcher)
        .unwrap_or_else(|errors| panic!("source must run: {errors:?}"));
    let selected = recorder.borrow().selected.clone();
    (selected, host.stdout_lines)
}

#[test]
fn eligible_scope_argument_closure_materializes_helper_entry_metadata() {
    for invocation in [
        "let f32 mapped ← apply(f32 x ∴ helper(x))",
        r"let (f32) → f32 callback ← f32 x ∴ helper(x)
          let (f32) → f32 alias ← callback
          let f32 mapped ← apply(alias)",
        "let list<f32> mapped ← values.map(f32 x ∴ helper(x))",
    ] {
        assert_argument_closure_helper_metadata(invocation);
    }
}

fn assert_argument_closure_helper_metadata(invocation: &str) {
    use crate::driver::DeviceMode;
    use radix_mir::{MirCallee, MirFunctionOrigin, MirStatementKind};

    let source = format!(
        r#"+++
locale = "en"
+++
fn helper(f32 x) → f32 {{ return x * x }}
fn unused(f32 x) → f32 {{ return x }}
fn outside(f32 x) → f32 {{ return x + x }}
fn apply((f32) → f32 callback) → f32 {{ return callback(1.0) }}
main {{
    let list<f32> values ← [1.0]
    let f32 host_value ← apply(f32 x ∴ outside(x))
    do eligible {{
        let (f32) → f32 never_called ← f32 x ∴ unused(x)
        {invocation}
    }}
}}
"#
    );
    let session = Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_device_mode(DeviceMode::Eligible),
    );
    let unit = analyze_prepared_program_name(&session, "eligible-closure.fab", &source)
        .unwrap_or_else(|errors| panic!("callback source must analyze ({invocation}): {errors:?}"));
    let original_hir = unit.hir.clone();
    let [helper_source, unused_source, outside_source] = ["helper", "unused", "outside"].map(|name| {
        unit.hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                radix_hir::HirItemKind::Function(function) if unit.interner.resolve(function.name) == name => {
                    Some(item.def_id)
                }
                _ => None,
            })
            .expect("original HIR definition")
    });
    let lowered = lower_analyzed_unit(
        unit.application_view(),
        MirLoweringOptions { infer_kernel_helpers: true, ..Default::default() },
    )
    .unwrap_or_else(|errors| panic!("callback helper must lower ({invocation}): {errors:?}"));
    assert_eq!(original_hir, unit.hir, "candidate discovery must not rewrite source HIR");
    let report = lowered.kernel_eligibility_rejections.clone();
    for source in [unused_source, outside_source] {
        assert!(
            report.iter().any(|row| {
                row.source == Some(source) && row.reason == KernelEligibilityRejectionReason::NotRequested
            }),
            "unused initializers and outside-scope callbacks must not request helpers: {report:?}"
        );
    }
    let lowered = lowered
        .patch_program(|_| Ok::<_, ()>(()))
        .expect("no-op program patch keeps auxiliary reports");
    assert_eq!(lowered.kernel_eligibility_rejections, report);
    let functions = &lowered.validated.program().functions;
    let helper = functions
        .iter()
        .find(|function| function.source == Some(helper_source))
        .expect("original host helper");
    assert!(helper.shader_stage.is_none(), "the original helper remains a host function");
    let (entry, _) = lowered
        .device_function_metadata
        .iter()
        .find(|(_, row)| row.origin == MirFunctionOrigin::InferredKernelEntry && row.identity.parent == helper.id)
        .unwrap_or_else(|| {
            panic!(
                "closure-position helper must be registered as an inferred entry ({invocation}): {:?}",
                lowered.device_function_metadata
            )
        });
    assert_ne!(*entry, helper.id, "the inferred entry has a separate identity");
    assert!(
        functions
            .iter()
            .any(|function| function.id == *entry && function.source.is_none())
    );
    assert!(functions.iter().flat_map(|function| &function.blocks).flat_map(|block| &block.statements).any(|statement| {
        matches!(&statement.kind, MirStatementKind::Call { callee: MirCallee::Definition { source, .. }, .. } if *source == helper_source)
    }), "the host callback still calls the original helper definition");
}

#[test]
fn eligible_scope_has_markers_without_any_handler_or_kernel() {
    let (selected, output) = run(r"
main {
    print probe(1)
    do eligible { print probe(2) }
    print probe(3)
}
");
    assert_eq!(selected, [2]);
    assert_eq!(output, ["1", "2", "3"]);
}

#[test]
fn eligible_loop_continue_restores_before_condition_and_reenters_each_body() {
    let (selected, output) = run(r"
fn condition(i32 step) → bool {
    let i32 seen ← probe(90 + step)
    return step ≺ 2
}
main {
    mut i32 step ← 0
    mut bool first ← true
    for ∞ while first or condition(step) {
        first ← false
        do eligible {
            step ← step + 1
            print probe(10 + step)
            continue
        }
    }
    print probe(4)
}
");
    assert_eq!(selected, [11, 12]);
    assert_eq!(output, ["11", "12", "4"]);
}

#[test]
fn outer_eligible_scope_independently_covers_loop_condition() {
    let (selected, _) = run(r"
fn condition(i32 step) → bool {
    let i32 seen ← probe(90 + step)
    return step ≺ 2
}
main {
    do eligible {
        mut i32 step ← 0
        mut bool first ← true
        for ∞ while first or condition(step) {
            first ← false
            do eligible {
                step ← step + 1
                print probe(10 + step)
            }
        }
    }
    print probe(4)
}
");
    assert_eq!(selected, [11, 91, 12, 92]);
}

#[test]
fn return_and_break_restore_permission_without_consuming_sibling_branch_context() {
    let (selected, output) = run(r"
fn choose(i32 mode) → i32 {
    do eligible {
        if mode ≡ 0 { return probe(20) }
        if mode ≡ 1 { break }
        return probe(21)
    }
    return probe(22)
}
main {
    print choose(0)
    print choose(1)
    print choose(2)
    print probe(23)
}
");
    assert_eq!(selected, [20, 21]);
    assert_eq!(output, ["20", "22", "21", "23"]);
}

#[test]
fn errors_restore_to_the_enclosing_handler_permission_including_conversion_failure() {
    let (selected, output) = run(r#"
fn fail() → void ⇥ string { throw "bad" }
fn propagated() → void ⇥ string {
    do eligible {
        print probe(30)
        fail()
        print probe(31)
    }
}
main {
    do { propagated() } catch err { print probe(32) }
    do eligible {
        do { fail() } catch err { print probe(33) }
        print probe(34)
    }
    print probe(35)
    do {
        do eligible {
            print probe(36)
            let i32 bad ← "no" ↦ i32
            print probe(37)
        }
    } catch err { print probe(38) }
    print probe(39)
    do {
        do eligible { throw "bad" }
    } catch err { print probe(40) }
}
"#);
    assert_eq!(selected, [30, 33, 34, 36]);
    assert_eq!(output, ["30", "32", "33", "34", "35", "36", "38", "39", "40"]);
}

#[test]
fn trapped_error_leaves_inner_scope_but_preserves_outer_permission() {
    let (selected, _) = run(r#"
fn fail() → i32 ⇥ string { throw "bad" }
main {
    let ∪ result ← trap {
        do eligible {
            print probe(50)
            let i32 value ← fail()
        }
        1
    }
    print probe(51)
    do eligible {
        let ∪ nested_result ← trap {
            do eligible {
                print probe(52)
                let i32 value ← fail()
            }
            1
        }
        print probe(53)
    }
    print probe(54)
}
"#);
    assert_eq!(selected, [50, 52, 53]);
}

#[test]
fn eligible_tensor_helper_has_separate_typed_device_body_and_keeps_host_calls() {
    use crate::driver::DeviceMode;
    use radix_mir::{MirCallee, MirFunctionOrigin, MirIntrinsic, MirStatementKind};
    let source = r#"+++
locale = "en"
+++
fn tensor_copy(tf32[4] a, mut tf32[4] out) → void {
    for from a at [i] thread lane let cell { out[i] ← cell * 2.0 }
}
@ kernel
@ public
fn device(tf32[4] a, mut tf32[4] out) → void { tensor_copy(a, mut out) }
main {
    let tf32[4] a ← tf32[4] {}.fill(1.5)
    mut tf32[4] out ← tf32[4] {}
    tensor_copy(a, mut out)
    device(a, mut out)
    do eligible { tensor_copy(a, mut out) }
    tensor_copy(a, mut out)
}
"#;
    let session = Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_device_mode(DeviceMode::Eligible),
    );
    let unit = analyze_prepared_program_name(&session, "eligible-tensor-helper.fab", source)
        .unwrap_or_else(|errors| panic!("tensor helper must analyze: {errors:?}"));
    let original_hir = unit.hir.clone();
    let lowered = lower_analyzed_unit(
        unit.application_view(),
        MirLoweringOptions { infer_kernel_helpers: true, ..Default::default() },
    )
    .unwrap_or_else(|errors| panic!("tensor helper must lower: {errors:?}"));
    assert_eq!(original_hir, unit.hir);
    let functions = &lowered.validated.program().functions;
    let original = functions
        .iter()
        .find(|function| {
            function.source.is_some()
                && function
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "tensor_copy")
        })
        .expect("host original");
    assert!(original.shader_stage.is_none());
    assert!(original.blocks.iter().flat_map(|block| &block.statements).any(|statement| {
        matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Collection(_)))
    }), "host tensor reads/writes remain runtime operations");
    let entry = lowered
        .device_function_metadata
        .iter()
        .find(|(_, row)| row.origin == MirFunctionOrigin::InferredKernelEntry && row.identity.parent == original.id)
        .expect("private tensor device variant")
        .0;
    let variant = functions
        .iter()
        .find(|function| function.id == *entry)
        .expect("device variant retained");
    assert!(variant.source.is_none());
    assert!(
        variant
            .params
            .iter()
            .any(|param| param.mode == radix_mir::MirParamMode::Lane)
    );
    assert!(!variant.blocks.iter().flat_map(|block| &block.statements).any(|statement| {
        matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Collection(_)))
    }), "device variant uses lane/index lowering");
    let main = functions
        .iter()
        .find(|function| {
            function.source.is_none()
                && function.id != *entry
                && function
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "incipit")
        })
        .or_else(|| {
            let context = lowered.validated.validation();
            let names = radix_mir::names::MirNames::new(
                lowered.validated.program(),
                context.types.as_table(),
                &lowered.interner,
            );
            names.explicit_entry_function()
        })
        .expect("main");
    let calls = main.blocks.iter().flat_map(|block| &block.statements).filter(|statement| {
        matches!(&statement.kind, MirStatementKind::Call { callee: MirCallee::Definition { source, .. }, .. } if Some(*source) == original.source)
    }).count();
    assert_eq!(calls, 3, "host call identities are not rewritten inside or outside the scope");
}

struct TensorBodyFailureFixture {
    unit: AnalyzedModule,
    helper: DefId,
    helper_span: Span,
    region_span: Span,
    postlude_span: Span,
}

fn assert_clean_tensor_entry(unit: &AnalyzedModule, helper: DefId) {
    use radix_mir::{MirFunctionOrigin, MirParamMode};

    let lowered = lower_analyzed_unit(
        unit.application_view(),
        MirLoweringOptions { infer_kernel_helpers: true, ..Default::default() },
    )
    .unwrap_or_else(|errors| panic!("clean tensor entry must lower before failure injection: {errors:?}"));
    let host = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.source == Some(helper))
        .expect("clean tensor helper host function");
    let entry = lowered
        .device_function_metadata
        .iter()
        .find(|(_, metadata)| {
            metadata.origin == MirFunctionOrigin::InferredKernelEntry && metadata.identity.parent == host.id
        })
        .map(|(entry, _)| *entry)
        .expect("clean tensor helper has an inferred kernel entry");
    let device = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.id == entry)
        .expect("clean tensor device function");
    assert!(
        device
            .params
            .iter()
            .any(|param| param.mode == MirParamMode::Lane),
        "clean tensor entry carries its kernel-coordinate lane"
    );
}

/// Inject a device-only failure after analysis: inference normally rejects a
/// lane-loop postlude before speculative body lowering can encounter it. Keep
/// the positive proof to exercise lowering's defensive error-routing boundary,
/// not to extend the source language's supported tensor subset.
fn tensor_body_failure_fixture(required: bool) -> TensorBodyFailureFixture {
    use crate::driver::DeviceMode;

    let device = if required {
        r"
@ kernel
@ public
fn device(tf32[4] a, mut tf32[4] out) → void { tensor_copy(a, mut out) }
"
    } else {
        ""
    };
    let source = format!(
        r#"+++
locale = "en"
+++
fn tensor_copy(tf32[4] a, mut tf32[4] out) → void {{
    for from a at [i] thread lane let cell {{ out[i] ← cell * 2.0 }}
}}
{device}
main {{
    let tf32[4] a ← tf32[4] {{}}.fill(1.5)
    mut tf32[4] out ← tf32[4] {{}}
    tensor_copy(a, mut out)
    do eligible {{ tensor_copy(a, mut out) }}
    tensor_copy(a, mut out)
}}
"#
    );
    let session = Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_device_mode(DeviceMode::Eligible),
    );
    let mut unit = analyze_prepared_program_name(&session, "eligible-tensor-body-failure.fab", &source)
        .unwrap_or_else(|errors| panic!("tensor fixture must analyze before fault injection: {errors:?}"));
    let helper_item = unit
        .hir
        .items
        .iter()
        .find(|item| {
            matches!(&item.kind, HirItemKind::Function(function) if unit.interner.resolve(function.name) == "tensor_copy")
        })
        .expect("tensor helper HIR");
    let helper = helper_item.def_id;
    let helper_span = helper_item.span;
    assert!(
        unit.kernel_eligibility
            .get(helper)
            .expect("tensor helper proof")
            .is_eligible()
    );
    assert_clean_tensor_entry(&unit, helper);
    let item = unit
        .hir
        .items
        .iter_mut()
        .find(|item| item.def_id == helper)
        .expect("tensor helper HIR");
    let HirItemKind::Function(function) = &mut item.kind else {
        unreachable!("selected the tensor helper")
    };
    let body = function.body.as_mut().expect("tensor helper body");
    let HirStatementKind::Expr(region) = &body.statements[0].kind else {
        panic!("tensor helper starts with a lane loop")
    };
    assert!(matches!(region.kind, HirExpressionKind::For { filum: Some(_), .. }));
    let region_span = region.span;
    let postlude_span = Span::new(body.span.end - 1, body.span.end);
    body.statements.push(HirStatement {
        // Disjoint from the small source fixture's analyzed node IDs.
        id: HirId(10_000),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(10_001),
            kind: HirExpressionKind::Literal(HirLiteral::Bool(true)),
            ty: Some(unit.types.primitive(Primitive::Bool)),
            span: postlude_span,
        }),
        span: postlude_span,
    });
    TensorBodyFailureFixture { unit, helper, helper_span, region_span, postlude_span }
}

fn assert_tensor_body_failure(errors: &[MirError], fixture: &TensorBodyFailureFixture) {
    let [error] = errors else {
        panic!("expected exactly the injected tensor-body failure, got {errors:?}")
    };
    assert_eq!(error.issue, LANE_FORM_POST_LOOP_ISSUE);
    assert_eq!(error.span, fixture.postlude_span);
    assert_eq!(error.definition_span, Some(fixture.region_span));
}

#[test]
fn optional_tensor_body_failure_retains_errors_and_preserves_host_mir() {
    let fixture = tensor_body_failure_fixture(false);
    let original_hir = fixture.unit.hir.clone();
    let baseline = lower_analyzed_unit(fixture.unit.application_view(), MirLoweringOptions::default())
        .expect("injected postlude is valid on the host without inference");
    let parent = baseline
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.source == Some(fixture.helper))
        .expect("original host tensor helper");
    let lowered = lower_analyzed_unit(
        fixture.unit.application_view(),
        MirLoweringOptions { infer_kernel_helpers: true, ..Default::default() },
    )
    .expect("optional device-body errors must not fail host lowering");
    assert_eq!(fixture.unit.hir, original_hir);
    assert_eq!(lowered.validated.program(), baseline.validated.program());
    assert!(
        lowered.device_function_metadata.is_empty(),
        "failed variant must not be registered"
    );
    let [rejection] = lowered.kernel_eligibility_rejections.as_slice() else {
        panic!(
            "expected one attributable rejection, got {:?}",
            lowered.kernel_eligibility_rejections
        )
    };
    assert_eq!(rejection.source, Some(fixture.helper));
    assert_eq!(rejection.function, Some(parent.id));
    assert_eq!(rejection.span, fixture.helper_span);
    let KernelEligibilityRejectionReason::TensorLowering(errors) = &rejection.reason else {
        panic!("body failure must retain lowering errors, got {:?}", rejection.reason)
    };
    assert_tensor_body_failure(errors, &fixture);
}

#[test]
fn required_tensor_body_failure_remains_fatal() {
    let fixture = tensor_body_failure_fixture(true);
    let original_hir = fixture.unit.hir.clone();
    let errors = lower_analyzed_unit(
        fixture.unit.application_view(),
        MirLoweringOptions { infer_kernel_helpers: true, ..Default::default() },
    )
    .expect_err("a device caller requires a valid tensor variant; host fallback cannot satisfy it");
    assert_eq!(fixture.unit.hir, original_hir);
    assert_tensor_body_failure(&errors, &fixture);
}
