#![cfg(feature = "private-tests")]
//! Device-call composition and ordinary-helper behavioral fixtures.
//!
//! Each fixture includes a `@ nucleum` entry; inferred ordinary helpers have no
//! standalone runtime identity.

use super::{ExpansionBudget, ISSUE_CYCLE, ISSUE_EXPANSION, with_budget_override};
use crate::diagnostics::Diagnostic;
use crate::driver::{self, AnalyzeRequest, Config, Session};
use crate::lexer::Span;
use crate::mir::MirLoweringOptions;
use crate::mir::{
    MirBinOp, MirCallee, MirDeviceRole, MirFunction, MirOperand, MirPlaceBase, MirProgram, MirStatementKind,
    MirTerminatorKind, MirValue, MirValueKind, device_roles_from_hir,
};

fn assert_wrapper_route(source: &str) {
    let has_entry = source.lines().any(|line| {
        let trimmed = line.trim();
        trimmed == "@ nucleum" || trimmed.starts_with("@ nucleum {")
    });
    assert!(has_entry, "corpus fixture must include an @ nucleum entry:\n{source}");
}

fn session() -> Session {
    // Exercise helper composition under eligible device analysis.
    Session::new(
        Config::default()
            .with_latin_locale()
            .with_device_mode(crate::driver::DeviceMode::Eligible),
    )
}

fn analyze(source: &str) -> Result<crate::driver::AnalyzedModule, Vec<Diagnostic>> {
    assert_wrapper_route(source);
    driver::analyze_source(&session(), "device.fab", source, AnalyzeRequest::default())
}

fn lower(source: &str) -> Result<(crate::driver::AnalyzedModule, MirProgram), Vec<crate::mir::MirError>> {
    let analysis = analyze(source).unwrap_or_else(|errors| panic!("analyze must succeed: {errors:?}"));
    let lowered = crate::mir::lower_analyzed_unit(
        analysis.application_view(),
        MirLoweringOptions { infer_kernel_helpers: true, ..Default::default() },
    )?;
    let program = lowered.validated.program().clone();
    drop(lowered);
    Ok((analysis, program))
}

fn analyze_err(source: &str) -> Vec<Diagnostic> {
    match analyze(source) {
        Ok(_) => panic!("expected analyze to fail:\n{source}"),
        Err(errors) => errors,
    }
}

fn arg<'a>(args: &'a [crate::diagnostics::DiagnosticArg], name: &str) -> Option<&'a str> {
    args.iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
}

fn find_range(source: &str, needle: &str) -> (u32, u32) {
    let start = source
        .find(needle)
        .unwrap_or_else(|| panic!("needle {needle:?} missing in:\n{source}"));
    (start as u32, (start + needle.len()) as u32)
}

fn span_in(span: Span, source: &str, needle: &str) -> bool {
    let (start, end) = find_range(source, needle);
    span.start < end && span.end > start
}

fn expect_lower_issue<'a>(errors: &'a [crate::mir::MirError], issue: &str) -> &'a crate::mir::MirError {
    errors
        .iter()
        .find(|err| err.issue == issue)
        .unwrap_or_else(|| panic!("expected {issue}, got {errors:?}"))
}

fn source_id(analysis: &crate::driver::AnalyzedModule, name: &str) -> radix_hir::DefId {
    analysis
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(function) if analysis.interner.resolve(function.name) == name => {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("source function {name} missing from HIR"))
}

fn named_kernel<'a>(
    functions: &'a [MirFunction],
    analysis: &crate::driver::AnalyzedModule,
    name: &str,
) -> &'a MirFunction {
    let source = source_id(analysis, name);
    functions
        .iter()
        .find(|function| function.source == Some(source) && function.shader_stage.is_some())
        .unwrap_or_else(|| panic!("kernel {name} missing from {functions:#?}"))
}

fn assert_entry_composes(source: &str, entry_name: &str, helpers: &[&str], operations: &[MirBinOp]) {
    let (analysis, lowered) = lower(source).unwrap_or_else(|errors| panic!("legal wrapper must compose: {errors:?}"));
    let helper_ids = helpers
        .iter()
        .map(|name| source_id(&analysis, name))
        .collect::<Vec<_>>();
    let entry = named_kernel(&lowered.functions, &analysis, entry_name);
    let found_operations = entry
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Binary { op, .. }, .. }, .. } => Some(*op),
            _ => None,
        })
        .collect::<Vec<_>>();
    for operation in operations {
        assert!(
            found_operations.contains(operation),
            "{entry_name} MIR lacks {operation:?}: {entry:#?}"
        );
    }
    let helper_function_ids = lowered
        .functions
        .iter()
        .filter_map(|function| {
            function
                .source
                .filter(|source| helper_ids.contains(source))
                .map(|_| function.id)
        })
        .collect::<Vec<_>>();
    let calls_helper = |callee: &MirCallee| match callee {
        MirCallee::Definition { source, .. } => helper_ids.contains(source),
        MirCallee::Function(id) => helper_function_ids.contains(id),
        MirCallee::Closure(_) | MirCallee::Value(_) => false,
    };
    assert!(
        entry.blocks.iter().all(|block| {
            block.statements.iter().all(
                |statement| !matches!(&statement.kind, MirStatementKind::Call { callee, .. } if calls_helper(callee)),
            ) && !matches!(&block.terminator.kind, MirTerminatorKind::TryCall { callee, .. } if calls_helper(callee))
        }),
        "calls to composed helpers survive in {entry_name}: {entry:#?}"
    );
}

fn named_function<'a>(
    functions: &'a [MirFunction],
    analysis: &crate::driver::AnalyzedModule,
    name: &str,
) -> &'a MirFunction {
    let source = source_id(analysis, name);
    functions
        .iter()
        .find(|function| function.source == Some(source) && function.shader_stage.is_none())
        .unwrap_or_else(|| panic!("host function {name} missing from {functions:#?}"))
}

#[test]
fn recursive_applied_field_with_unchanged_argument_lowers() {
    let source = r"
genus Rec<T> {
    varia Rec<T> ∪ nihil next
}

functio pede(Rec<signatus> r) → vacuum { }

@ nucleum
functio k(f32 x) → f32 { redde x }
";
    lower(source).unwrap_or_else(|errors| panic!("finite recursion must lower: {errors:?}"));
}

#[test]
fn transitive_ordinary_helpers_compose_into_the_kernel_body() {
    let source = r"
functio leaf(f32 x) → f32 {
    redde x * 2.0
}

functio helper(f32 x) → f32 {
    redde leaf(x) + 1.0
}

@ nucleum
functio k(f32 x) → f32 {
    redde helper(x)
}
";
    assert_entry_composes(source, "k", &["leaf", "helper"], &[MirBinOp::Mul, MirBinOp::Add]);
}

#[test]
fn transitive_helper_can_be_shared_with_host_code() {
    let source = r"
functio leaf(f32 x) → f32 {
    redde x * 2.0
}

functio helper(f32 x) → f32 {
    redde leaf(x) + 1.0
}

functio host(f32 x) → f32 {
    redde helper(x)
}

@ nucleum
functio k(f32 x) → f32 {
    redde helper(x)
}
";
    assert_entry_composes(source, "k", &["leaf", "helper"], &[MirBinOp::Mul, MirBinOp::Add]);
    let (analysis, lowered) = lower(source).expect("shared transitive helpers must compose");
    let helper = source_id(&analysis, "helper");
    let host = named_function(&lowered.functions, &analysis, "host");
    assert!(host.blocks.iter().any(|block| block.statements.iter().any(|statement| {
        matches!(&statement.kind, MirStatementKind::Call { callee: MirCallee::Definition { source, .. }, .. } if *source == helper)
    })), "host MIR must retain its helper call: {host:#?}");
}

#[test]
fn one_ordinary_helper_remains_host_callable_and_composes_for_a_kernel() {
    let source = include_str!("../../../../corpus/eligible-helpers/shared-ordinary-helper.fab");
    let (analysis, lowered) = lower(source).unwrap_or_else(|errors| panic!("shared helper must compose: {errors:?}"));
    let helper = source_id(&analysis, "helper");
    let host = named_function(&lowered.functions, &analysis, "host");
    assert!(host.blocks.iter().any(|block| block.statements.iter().any(|statement| {
        matches!(&statement.kind, MirStatementKind::Call { callee: MirCallee::Definition { source, .. }, .. } if *source == helper)
    })), "host MIR must retain its ordinary helper call: {host:#?}");
    let kernel = named_kernel(&lowered.functions, &analysis, "k");
    assert!(
        kernel
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Assign {
                        value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Add, .. }, .. },
                        ..
                    }
                )
            }),
        "kernel MIR must contain helper arithmetic: {kernel:#?}"
    );
    assert_entry_composes(source, "k", &["helper"], &[MirBinOp::Add]);
}

#[test]
fn host_only_effectful_helper_does_not_prevent_kernel_composition() {
    let source = r"
functio noisy(f32 x) → f32 {
    scribe x
    redde x
}

functio host(f32 x) → f32 {
    redde noisy(x)
}

functio helper(f32 x) → f32 {
    redde x + 1.0
}

@ nucleum
functio k(f32 x) → f32 {
    redde helper(x)
}
";
    assert_entry_composes(source, "k", &["helper"], &[MirBinOp::Add]);
    let (analysis, lowered) =
        lower(source).unwrap_or_else(|errors| panic!("host effect must remain legal: {errors:?}"));
    let noisy = source_id(&analysis, "noisy");
    let host = named_function(&lowered.functions, &analysis, "host");
    assert!(host.blocks.iter().any(|block| block.statements.iter().any(|statement| {
        matches!(&statement.kind, MirStatementKind::Call { callee: MirCallee::Definition { source, .. }, .. } if *source == noisy)
    })), "host MIR must retain the effectful helper call: {host:#?}");
}

#[test]
fn a_host_effect_helper_is_rejected_with_kernel_call_diagnostic_identity_and_span() {
    let source = r"
functio noisy(f32 x) → f32 {
    scribe x
    redde x
}

@ nucleum
functio k(f32 x) → f32 {
    redde noisy(x)
}
";
    let errors = analyze_err(source);
    let err = errors
        .iter()
        .find(|err| {
            err.diagnostic_id == Some(crate::diagnostics::DiagnosticId::KernelHostCall)
                && arg(&err.args, "callee") == Some("noisy")
                && arg(&err.args, "reason") == Some("not_a_kernel")
        })
        .unwrap_or_else(|| panic!("expected KernelHostCall for noisy, got {errors:?}"));
    assert!(
        span_in(
            err.span
                .expect("host-call diagnostic needs an offending span"),
            source,
            "noisy(x)"
        ),
        "diagnostic span must identify the kernel's illegal helper call: {err:?}"
    );
}

#[test]
fn kernel_signature_host_type_is_rejected_at_check_time() {
    // A host-only `textus` in a kernel signature is a check-time diagnostic.
    let source = r"
@ nucleum
functio k(textus x) → textus {
    redde x
}
";
    let errors = analyze_err(source);
    let err = errors
        .iter()
        .find(|err| {
            err.diagnostic_id == Some(crate::diagnostics::DiagnosticId::KernelHostType)
                && arg(&err.args, "family") == Some("textus")
        })
        .unwrap_or_else(|| panic!("expected KernelHostType textus, got {errors:?}"));
    assert_eq!(arg(&err.args, "site"), Some("parameter"));
}

#[test]
fn matrix_entry_to_ordinary_helper_composes_through_wrapper() {
    assert_entry_composes(
        r"
functio helper(f32 x) → f32 {
    redde x + 1.0
}

@ nucleum
functio k(f32 x) → f32 {
    redde helper(x)
}
",
        "k",
        &["helper"],
        &[MirBinOp::Add],
    );
}

#[test]
fn matrix_transitive_ordinary_helpers_compose() {
    assert_entry_composes(
        r"
functio inner(f32 x) → f32 {
    redde x * 2.0
}

functio outer(f32 x) → f32 {
    redde inner(x) + 1.0
}

@ nucleum
functio k(f32 x) → f32 {
    redde outer(x)
}
",
        "k",
        &["inner", "outer"],
        &[MirBinOp::Mul, MirBinOp::Add],
    );
}

#[test]
fn matrix_entry_to_kernel_helper_composes() {
    // The authored helper is ordinary, and both kernel entries remain present.
    let source = r"
functio helper(f32 x) → f32 {
    redde x + 1.0
}

@ nucleum
functio inner(f32 x) → f32 {
    redde helper(x)
}

@ nucleum
functio outer(f32 x) → f32 {
    redde inner(x)
}
";
    let analysis = analyze(source).unwrap_or_else(|errors| panic!("both kernel entries must analyze: {errors:?}"));
    let roles = device_roles_from_hir(&analysis.hir);
    for name in ["inner", "outer"] {
        let source = source_id(&analysis, name);
        assert_eq!(
            roles.get(&source),
            Some(&MirDeviceRole::Kernel),
            "{name} must remain a kernel entry"
        );
    }
    // Lowering inlines private `inner` into `outer`; its arithmetic is proved in the outer MIR.
    assert_entry_composes(source, "outer", &["helper", "inner"], &[MirBinOp::Add]);
}

#[test]
fn matrix_entry_to_ordinary_nested_helpers_compose() {
    let source = r"
@ nucleum
functio helper(f32 x) → f32 {
    redde x * 2.0
}

functio host_add(f32 x) → f32 {
    redde x + 1.0
}

@ nucleum
functio k(f32 x) → f32 {
    redde host_add(helper(x))
}
";
    assert_entry_composes(source, "k", &["helper", "host_add"], &[MirBinOp::Mul, MirBinOp::Add]);
}

/// Compose `k(x)` → `twice(arg)` and return the entry plus the operands of its one add.
fn composed_twice_add(source: &str) -> (MirFunction, MirOperand, MirOperand) {
    let (analysis, lowered) =
        lower(source).unwrap_or_else(|errors| panic!("eval-once fixture must compose: {errors:?}"));
    assert_entry_composes(source, "k", &["twice"], &[MirBinOp::Add]);
    let entry = named_kernel(&lowered.functions, &analysis, "k").clone();
    let add_uses = entry
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter_map(|stmt| match &stmt.kind {
            MirStatementKind::Assign {
                value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Add, lhs, rhs }, .. },
                ..
            } => Some((lhs.clone(), rhs.clone())),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(add_uses.len(), 1, "composed twice() must keep one add: {entry:#?}");
    let (lhs, rhs) = add_uses[0].clone();
    (entry, lhs, rhs)
}

#[test]
fn eval_once_through_wrapper_reads_a_local_argument_once() {
    // A bare local argument aliases the parameter: both uses read the caller's `x` itself.
    let (entry, lhs, rhs) = composed_twice_add(
        r"
@ nucleum
functio k(f32 x) → f32 {
    redde twice(x)
}

@ nucleum
functio twice(f32 x) → f32 {
    redde x + x
}
",
    );
    assert_eq!(lhs, rhs, "both add operands must read one place: {entry:#?}");
    assert!(
        matches!(&lhs, MirOperand::Place(place) if place.base == MirPlaceBase::Local(entry.params[0].local)),
        "the operand is the caller's own parameter: {entry:#?}"
    );
}

#[test]
fn eval_once_through_wrapper_binds_an_expression_argument_once() {
    // An expression argument is evaluated once into a bind local that both uses read.
    let (entry, lhs, rhs) = composed_twice_add(
        r"
@ nucleum
functio k(f32 x) → f32 {
    redde twice(x * 2.0)
}

@ nucleum
functio twice(f32 x) → f32 {
    redde x + x
}
",
    );
    assert_eq!(lhs, rhs, "both add operands must read the eval-once bind: {entry:#?}");
    assert!(
        !matches!(&lhs, MirOperand::Place(place) if place.base == MirPlaceBase::Local(entry.params[0].local)),
        "the operand is a bind of the product, not the raw parameter: {entry:#?}"
    );
}

#[test]
fn cycle_rejection_reports_caller_callee_chain() {
    let source = r"
@ nucleum
functio ping(f32 x) → f32 {
    redde pong(x)
}

@ nucleum
functio pong(f32 x) → f32 {
    redde ping(x)
}

@ nucleum
functio k(f32 x) → f32 {
    redde ping(x)
}
";
    let analysis = analyze(source).unwrap_or_else(|errors| panic!("cycle analyzes: {errors:?}"));
    let errors = crate::mir::lower_analyzed_unit(
        analysis.application_view(),
        MirLoweringOptions { infer_kernel_helpers: true, ..Default::default() },
    )
    .expect_err("cycle must fail closed");
    let err = expect_lower_issue(&errors, ISSUE_CYCLE);
    assert!(span_in(err.span, source, "pong(x)") || span_in(err.span, source, "ping(x)"));
}

#[test]
fn budget_override_rejects_wrapper_expansion() {
    let source = r"
@ nucleum
functio helper(f32 x) → f32 {
    redde x
}

@ nucleum
functio k(f32 x) → f32 {
    redde helper(x)
}
";
    let budget = ExpansionBudget { max_concrete_instances: 0, ..ExpansionBudget::DOCUMENTED_DEFAULTS };
    with_budget_override(budget, || {
        let analysis = analyze(source).unwrap_or_else(|errors| panic!("budget fixture analyzes: {errors:?}"));
        let errors = crate::mir::lower_analyzed_unit(
            analysis.application_view(),
            MirLoweringOptions { infer_kernel_helpers: true, ..Default::default() },
        )
        .expect_err("budget override must fail closed");
        let err = expect_lower_issue(&errors, ISSUE_EXPANSION);
        assert!(
            span_in(err.span, source, "helper(x)"),
            "budget span must be the wrapper call: {:?}",
            err.span
        );
    });
}
