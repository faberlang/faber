//! Companion tests for ordered single-unit HIR pass pipeline execution (`#4858`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use faber_cli::emitter_protocol::{HIR_SCHEMA, PROTOCOL_MAJOR, Refusal};
use faber_cli::exit_status;
use radix::module::syntax::CallablePosture;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirLiteral, HirModule, HirPresentation, HirStatement, HirStatementKind, LibraryRegistry,
};
use radix_hir_fhir::{
    AdmittedPassDelta, DisplayTokensWire, EligibilityReasonWire, EligibilityStatusWire,
    FunctionEligibilityWire, FunctionFactTableWire, FunctionProvenanceTableWire, HirArtifact,
    KernelEligibilityWire, PassResultErrorKind, ResolverSnapshot, SCHEMA_VERSION, SourceIdentity,
    encode_sexp, wire_shape_hash,
};
use radix_lexer::{Span, Symbol};
use radix_types::{DefId, NumericWidth, Primitive, Type, TypeId, TypeTable, USER_DEF_ID_BASE};

use super::*;
use crate::pass_plan::{PassPlanOptions, ProbeLimits, plan_hir_pass_chain_with};
use crate::phase_counts;

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "faber-pass-pipeline-{label}-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        drop(fs::remove_dir_all(&self.0));
    }
}

fn expr_span() -> Span {
    Span::new(31, 43)
}

fn scalar_i32_return_artifact(initial_value: u64) -> HirArtifact {
    let fn_def = DefId(USER_DEF_ID_BASE + 1);
    let mut type_table = TypeTable::new();
    let ret_ty = type_table.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));

    let item = HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id: fn_def,
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: Symbol(0),
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: Some(ret_ty),
            err_ty: None,
            body: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(10),
                    kind: HirStatementKind::Return(Some(HirExpression {
                        id: HirId(11),
                        kind: HirExpressionKind::Literal(HirLiteral::Int(initial_value)),
                        ty: Some(ret_ty),
                        span: expr_span(),
                    })),
                    span: Span::new(24, 44),
                }],
                None,
                Span::new(20, 47),
            )),
            posture: CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
        })),
        span: Span::new(10, 48),
    };

    HirArtifact {
        schema_version: SCHEMA_VERSION,
        portable_policy: String::new(),
        shape_hash: wire_shape_hash(),
        source_identity: SourceIdentity {
            content_hash: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                .to_owned(),
            relative_path: "src/pipeline_unit.fab".to_owned(),
        },
        hir: HirModule {
            items: vec![item],
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        },
        presentation: HirPresentation::empty(),
        cli_program: None,
        types: type_table.snapshot(),
        authored_wide_int: None,
        resolved_generic_calls: Vec::new(),
        conversion_policy_verdicts: Vec::new(),
        radix_lanes: Vec::new(),
        interner: vec!["entry_fn".to_owned(), "pipeline_marker".to_owned()],
        resolver: ResolverSnapshot {
            namespace_exports: Vec::new(),
            file_interfaces: Vec::new(),
            used_namespaces: Vec::new(),
            imported_nominal_types: Vec::new(),
            ambiguous_imported_nominal_types: Vec::new(),
            conversion_rows: Vec::new(),
            module_bindings: Vec::new(),
            selective_shader_contract_roles: Vec::new(),
        },
        libraries: LibraryRegistry::default(),
        function_facts: FunctionFactTableWire {
            entries: Vec::new(),
            entry: None,
        },
        resolved_uses: Vec::new(),
        analysis_stamp: 77,
        gpu_builtins: Vec::new(),
        capability_provenance: FunctionProvenanceTableWire::default(),
        provider_units: BTreeMap::new(),
        local_constant_facts: Vec::new(),
        shape_obligations: radix_hir_fhir::ShapeObligationTableWire::default(),
        contract_roles: radix_hir_fhir::ContractRolesWire::default(),
        kernel_requirements: radix_hir_fhir::KernelRequirementsWire::default(),
        kernel_eligibility: KernelEligibilityWire {
            functions: vec![(
                fn_def,
                FunctionEligibilityWire {
                    status: EligibilityStatusWire::Unproven,
                    reasons: vec![EligibilityReasonWire::MissingBody],
                    dependencies: Vec::new(),
                },
            )],
        },
        tensor_edge_policies: radix_hir_fhir::TensorEdgePolicyTableWire::default(),
        display_tokens: DisplayTokensWire {
            true_: "true".to_owned(),
            false_: "false".to_owned(),
            none: "none".to_owned(),
            tuple: "tuple".to_owned(),
        },
        conversation_constructor: None,
        discard_binding_exprs: Vec::new(),
        callable_discipline: Vec::new(),
        deprecations: radix_hir::HirDeprecationTable::default(),
    }
}

fn read_return_int_literal(artifact: &HirArtifact) -> Option<u64> {
    let HirItemKind::Function(function) = &artifact.hir.items.first()?.kind else {
        return None;
    };
    let body = function.body.as_ref()?;
    let stmt = body.statements.first()?;
    let HirStatementKind::Return(Some(expr)) = &stmt.kind else {
        return None;
    };
    let HirExpressionKind::Literal(HirLiteral::Int(value)) = expr.kind else {
        return None;
    };
    Some(value)
}

fn with_return_int_literal(input: &HirArtifact, new_value: u64) -> HirArtifact {
    let mut updated = input.clone();
    let HirItemKind::Function(function) = &mut updated.hir.items[0].kind else {
        panic!("expected function item");
    };
    let body = function.body.as_mut().expect("function body");
    let HirStatementKind::Return(Some(expr)) = &mut body.statements[0].kind else {
        panic!("expected return statement");
    };
    expr.kind = HirExpressionKind::Literal(HirLiteral::Int(new_value));
    updated
}

#[cfg(unix)]
fn write_executable(dir: &Path, file_name: &str, script: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    fs::create_dir_all(dir).expect("create pass dir");
    let path = dir.join(file_name);
    fs::write(&path, script).expect("write executable");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod +x");
    path
}

#[cfg(unix)]
fn shell_quote(path: &Path) -> String {
    let raw = path.to_string_lossy();
    format!("'{}'", raw.replace('\'', "'\\''"))
}

fn pass_caps_json(name: &str) -> String {
    let shape = wire_shape_hash();
    format!(
        r#"{{"protocol_version":{PROTOCOL_MAJOR},"role":"pass","name":"{name}","description":"test pass {name}","supports_package":true,"deterministic":true,"cacheable":true,"input":{{"tier":"hir","schema_version":{HIR_SCHEMA},"shape_hash":"{shape}"}},"output":{{"tier":"hir","schema_version":{HIR_SCHEMA},"shape_hash":"{shape}"}}}}"#,
    )
}

#[cfg(unix)]
fn install_test_pass(
    dir: &Path,
    name: &str,
    transform_body: &str,
    invocation_log: Option<&Path>,
) -> PassProviderIdentity {
    fs::create_dir_all(dir).expect("create pass dir");
    let caps_path = dir.join(format!("{name}.caps.json"));
    fs::write(&caps_path, pass_caps_json(name)).expect("write caps");
    let log_stmt = invocation_log.map_or_else(String::new, |log| {
        format!("printf '%s\\n' \"$1\" >> {}\n", shell_quote(log))
    });
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  transform)\n    {log_stmt}    {transform_body}\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path)
    );
    let exe = write_executable(dir, &format!("faber-pass-{name}"), &script);
    PassProviderIdentity::external(name, exe)
}

#[cfg(unix)]
fn install_stub_emitter(dir: &Path, name: &str, supports_package: bool) {
    fs::create_dir_all(dir).expect("create emitter dir");
    let shape = wire_shape_hash();
    let caps_path = dir.join(format!("{name}.emitter.caps.json"));
    let caps = format!(
        r#"{{"protocol_version":{PROTOCOL_MAJOR},"target":"{name}","description":"mock {name}","output_extension":"out","supports_package":{supports_package},"input_tiers":[{{"tier":"hir","schema_version":{HIR_SCHEMA},"shape_hash":"{shape}"}}]}}"#
    );
    fs::write(&caps_path, caps).expect("write emitter caps");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path)
    );
    drop(write_executable(
        dir,
        &format!("faber-emit-{name}"),
        &script,
    ));
}

#[cfg(unix)]
fn plan_for_passes(pass_dir: &Path, passes: &[&str]) -> PassPlan {
    for name in passes {
        install_test_pass(pass_dir, name, "cat", None);
    }
    let opts = PassPlanOptions {
        pass_search_dirs: Some(vec![pass_dir.to_path_buf()]),
        probe_limits: ProbeLimits::default(),
        ..PassPlanOptions::default()
    };
    plan_hir_pass_chain_with(passes, "hir", false, &opts).expect("plan passes")
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SpyCall {
    stage_index: usize,
    requested_name: String,
    provider_name: String,
    input_value: u64,
    input_hash: String,
}

struct SpyAdapter<F>
where
    F: FnMut(
        &PlannedPassStage,
        &ResolvedPassProvider,
        &HirArtifact,
    ) -> Result<StageCandidate, PassProcessError>,
{
    calls: Vec<SpyCall>,
    handler: F,
}

impl<F> SpyAdapter<F>
where
    F: FnMut(
        &PlannedPassStage,
        &ResolvedPassProvider,
        &HirArtifact,
    ) -> Result<StageCandidate, PassProcessError>,
{
    fn new(handler: F) -> Self {
        Self {
            calls: Vec::new(),
            handler,
        }
    }
}

impl<F> UnitPassStageAdapter for SpyAdapter<F>
where
    F: FnMut(
        &PlannedPassStage,
        &ResolvedPassProvider,
        &HirArtifact,
    ) -> Result<StageCandidate, PassProcessError>,
{
    fn execute_stage(
        &mut self,
        stage: &PlannedPassStage,
        provider: &ResolvedPassProvider,
        input: &HirArtifact,
    ) -> Result<StageCandidate, PassProcessError> {
        let input_value = read_return_int_literal(input).expect("scalar int return literal");
        self.calls.push(SpyCall {
            stage_index: stage.stage_index,
            requested_name: stage.requested_name.clone(),
            provider_name: provider.identity.name.clone(),
            input_value,
            input_hash: input.source_identity.content_hash.clone(),
        });
        (self.handler)(stage, provider, input)
    }
}

fn math_stage_handler(
    stage: &PlannedPassStage,
    _provider: &ResolvedPassProvider,
    input: &HirArtifact,
) -> Result<StageCandidate, PassProcessError> {
    let current = read_return_int_literal(input).expect("scalar int return literal");
    let next = match stage.requested_name.as_str() {
        "add_one" => current + 1,
        "double" => current * 2,
        other => panic!("unexpected math pass `{other}`"),
    };
    Ok(StageCandidate::Artifact(with_return_int_literal(
        input, next,
    )))
}

#[cfg(unix)]
#[test]
fn pass_pipeline_noncommuting_and_repeated_order_with_spy() {
    let tmp = TempDir::new("noncommuting");
    let initial = scalar_i32_return_artifact(3);
    let initial_snapshot = initial.clone();

    // 1. [add_one, double] -> (3 + 1) * 2 = 8
    let plan_add_double = plan_for_passes(tmp.path(), &["add_one", "double"]);
    let mut spy_add_double = SpyAdapter::new(math_stage_handler);
    let out_add_double =
        execute_unit_pass_pipeline_with(&plan_add_double, &initial, &mut spy_add_double)
            .expect("[add_one, double] executes");

    assert_eq!(initial, initial_snapshot);
    assert_eq!(read_return_int_literal(&out_add_double.artifact), Some(8));
    assert!(out_add_double.loaded.is_some());
    assert_eq!(out_add_double.source_path, "src/pipeline_unit.fab");
    assert_eq!(
        out_add_double.initial_content_hash,
        initial.source_identity.content_hash
    );
    assert_eq!(spy_add_double.calls.len(), 2);
    assert_eq!(
        spy_add_double
            .calls
            .iter()
            .map(|c| (c.stage_index, c.requested_name.as_str(), c.input_value))
            .collect::<Vec<_>>(),
        vec![(0, "add_one", 3), (1, "double", 4)]
    );
    assert_eq!(out_add_double.stages.len(), 2);
    assert_eq!(
        out_add_double.stages[0].input_content_hash,
        out_add_double.initial_content_hash
    );
    assert_eq!(
        out_add_double.stages[0].output_content_hash,
        out_add_double.stages[1].input_content_hash
    );
    assert_eq!(
        out_add_double.stages[1].output_content_hash,
        out_add_double.final_content_hash
    );
    assert_ne!(
        out_add_double.stages[0].input_content_hash,
        out_add_double.stages[0].output_content_hash
    );
    assert_ne!(
        out_add_double.stages[1].input_content_hash,
        out_add_double.stages[1].output_content_hash
    );
    assert_ne!(
        out_add_double.initial_content_hash,
        out_add_double.final_content_hash
    );

    let AdmittedPassDelta::ScalarIntReturnLiteralEdits(edits0) = &out_add_double.stages[0].delta
    else {
        panic!("expected scalar int edit in stage 0");
    };
    assert_eq!(edits0.len(), 1);
    assert_eq!(edits0[0].previous_value, "3");
    assert_eq!(edits0[0].new_value, "4");
    assert_eq!(edits0[0].span, expr_span());

    let AdmittedPassDelta::ScalarIntReturnLiteralEdits(edits1) = &out_add_double.stages[1].delta
    else {
        panic!("expected scalar int edit in stage 1");
    };
    assert_eq!(edits1.len(), 1);
    assert_eq!(edits1[0].previous_value, "4");
    assert_eq!(edits1[0].new_value, "8");
    assert_eq!(edits1[0].span, expr_span());

    // 2. [double, add_one] -> (3 * 2) + 1 = 7
    let plan_double_add = plan_for_passes(tmp.path(), &["double", "add_one"]);
    let mut spy_double_add = SpyAdapter::new(math_stage_handler);
    let out_double_add =
        execute_unit_pass_pipeline_with(&plan_double_add, &initial, &mut spy_double_add)
            .expect("[double, add_one] executes");

    assert_eq!(read_return_int_literal(&out_double_add.artifact), Some(7));
    assert_eq!(
        spy_double_add
            .calls
            .iter()
            .map(|c| (c.stage_index, c.requested_name.as_str(), c.input_value))
            .collect::<Vec<_>>(),
        vec![(0, "double", 3), (1, "add_one", 6)]
    );
    assert_ne!(
        out_double_add.final_content_hash,
        out_add_double.final_content_hash
    );

    // 3. [add_one, add_one] -> 3 + 1 + 1 = 5 (no involuntary deduplication)
    let plan_repeat = plan_for_passes(tmp.path(), &["add_one", "add_one"]);
    let mut spy_repeat = SpyAdapter::new(math_stage_handler);
    let out_repeat = execute_unit_pass_pipeline_with(&plan_repeat, &initial, &mut spy_repeat)
        .expect("[add_one, add_one] executes twice");

    assert_eq!(read_return_int_literal(&out_repeat.artifact), Some(5));
    assert_eq!(
        spy_repeat
            .calls
            .iter()
            .map(|c| (c.stage_index, c.requested_name.as_str(), c.input_value))
            .collect::<Vec<_>>(),
        vec![(0, "add_one", 3), (1, "add_one", 4)]
    );
    assert_eq!(out_repeat.stages.len(), 2);
    assert_eq!(out_repeat.stages[0].stage_index, 0);
    assert_eq!(out_repeat.stages[1].stage_index, 1);
    assert_ne!(
        out_repeat.stages[0].output_content_hash,
        out_repeat.stages[1].output_content_hash
    );
    assert_eq!(initial, initial_snapshot);
}

#[test]
fn pass_pipeline_empty_plan_returns_untouched_identity_with_zero_calls() {
    let opts = PassPlanOptions::default();
    let empty_plan =
        plan_hir_pass_chain_with::<&str>(&[], "hir", false, &opts).expect("empty plan");
    let initial = scalar_i32_return_artifact(3);
    let initial_snapshot = initial.clone();
    let mut spy = SpyAdapter::new(math_stage_handler);

    let output = execute_unit_pass_pipeline_with(&empty_plan, &initial, &mut spy)
        .expect("empty plan executes cleanly");

    assert!(spy.calls.is_empty());
    assert!(output.stages.is_empty());
    assert!(output.loaded.is_none());
    assert_eq!(output.artifact, initial);
    assert_eq!(initial, initial_snapshot);
    assert_eq!(
        output.initial_content_hash,
        initial.source_identity.content_hash
    );
    assert_eq!(
        output.final_content_hash,
        initial.source_identity.content_hash
    );
    assert_eq!(output.source_path, "src/pipeline_unit.fab");
}

#[cfg(unix)]
#[test]
fn pass_pipeline_unchanged_and_document_candidates_preserve_provenance() {
    let tmp = TempDir::new("unchanged-and-doc");
    let plan = plan_for_passes(tmp.path(), &["noop", "doc_rewrite"]);
    let initial = scalar_i32_return_artifact(3);

    let mut spy = SpyAdapter::new(|stage, _provider, input| match stage.stage_index {
        0 => Ok(StageCandidate::Unchanged),
        1 => {
            let modified = with_return_int_literal(input, 10);
            let sexp = encode_sexp(&modified).expect("encode sexp");
            Ok(StageCandidate::Document(format!(
                "+++ toml\nstage = 1\n\n+++ sexp hir\n{sexp}\n"
            )))
        }
        other => panic!("unexpected stage {other}"),
    });

    let output = execute_unit_pass_pipeline_with(&plan, &initial, &mut spy)
        .expect("Unchanged + Document pipeline succeeds");

    assert_eq!(spy.calls.len(), 2);
    assert_eq!(output.stages.len(), 2);
    assert_eq!(output.stages[0].delta, AdmittedPassDelta::Identity);
    assert_eq!(
        output.stages[0].input_content_hash,
        output.stages[0].output_content_hash
    );
    assert_ne!(
        output.stages[1].input_content_hash,
        output.stages[1].output_content_hash
    );
    assert_eq!(read_return_int_literal(&output.artifact), Some(10));
    assert_eq!(output.source_path, "src/pipeline_unit.fab");
    assert_eq!(
        output.artifact.source_identity.relative_path,
        "src/pipeline_unit.fab"
    );
    assert!(output.loaded.is_some());
}

#[cfg(unix)]
#[test]
fn pass_pipeline_single_initial_prepare_and_zero_additional_frontend_runs() {
    let tmp = TempDir::new("no-frontend-reentry");
    let mut prepare_calls = 0usize;
    let mut prepare_once = || {
        prepare_calls += 1;
        scalar_i32_return_artifact(3)
    };
    let initial = prepare_once();
    let plan = plan_for_passes(tmp.path(), &["add_one", "double", "add_one"]);
    let mut spy = SpyAdapter::new(math_stage_handler);

    let (result, report) = phase_counts::capture("emit", "hir", || {
        execute_unit_pass_pipeline_with(&plan, &initial, &mut spy)
    });
    let output = result.expect("pipeline executes without frontend re-entry");

    assert_eq!(prepare_calls, 1);
    assert_eq!(report.preflight.analyses, 0);
    assert_eq!(report.preflight.modules_analyzed, 0);
    assert_eq!(report.prepare.analyses, 0);
    assert_eq!(report.prepare.modules_analyzed, 0);
    assert_eq!(report.cache_target.analyses, 0);
    assert_eq!(report.transport.prepare_subprocesses, 0);
    assert_eq!(read_return_int_literal(&output.artifact), Some(9));
    assert_eq!(output.artifact.analysis_stamp, initial.analysis_stamp);
    assert_eq!(output.artifact.types, initial.types);
    assert_eq!(output.artifact.interner, initial.interner);
    assert_eq!(output.artifact.resolver, initial.resolver);
    assert_eq!(
        output.artifact.kernel_eligibility,
        initial.kernel_eligibility
    );
}

#[cfg(unix)]
#[test]
fn pass_pipeline_rejects_package_plan_without_invoking_adapter() {
    let tmp = TempDir::new("package-rejected");
    install_test_pass(tmp.path(), "add_one", "cat", None);
    install_stub_emitter(tmp.path(), "c", true);
    let opts = PassPlanOptions {
        pass_search_dirs: Some(vec![tmp.path().to_path_buf()]),
        emitter_search_dirs: Some(vec![tmp.path().to_path_buf()]),
        probe_limits: ProbeLimits::default(),
        ..PassPlanOptions::default()
    };
    let pkg_plan = plan_hir_pass_chain_with(&["add_one"], "c", true, &opts).expect("package plan");
    assert!(pkg_plan.package());

    let initial = scalar_i32_return_artifact(3);
    let initial_snapshot = initial.clone();
    let mut spy = SpyAdapter::new(math_stage_handler);

    let err = execute_unit_pass_pipeline_with(&pkg_plan, &initial, &mut spy)
        .expect_err("package plan must be rejected");
    assert_eq!(err.kind, PassPipelineErrorKind::PackagePlanUnsupported);
    assert!(spy.calls.is_empty());
    assert_eq!(initial, initial_snapshot);
    let failure = err.to_failure();
    assert_eq!(failure.status, exit_status::UNAVAILABLE);
    assert!(failure.message.contains("package"));
}

#[cfg(unix)]
#[test]
fn pass_pipeline_stops_after_stage_error_and_preserves_input_and_context() {
    let tmp = TempDir::new("halt-on-error");
    let plan = plan_for_passes(tmp.path(), &["add_one", "fail_here", "double"]);
    let initial = scalar_i32_return_artifact(3);
    let initial_snapshot = initial.clone();

    // Case A: stage 1 fails inside adapter with structured refusal.
    let mut spy_proc = SpyAdapter::new(|stage, provider, input| {
        if stage.stage_index == 1 {
            let cat = "unsupported";
            let msg = "cannot handle constant";
            return Err(PassProcessError {
                stage_index: stage.stage_index,
                requested_pass: stage.requested_name.clone(),
                provider: provider.identity.clone(),
                kind: PassProcessErrorKind::Refusal,
                expected_contract: Some("transformed HIR".to_owned()),
                actual_contract: Some(format!("refusal [{cat}]: {msg}")),
                reason: format!("refused: [{cat}] {msg}"),
                refusals: vec![Refusal {
                    kind: "refusal".to_owned(),
                    category: cat.to_owned(),
                    target: serde_json::Value::Null,
                    issue: serde_json::Value::Null,
                    shape: None,
                    message: msg.to_owned(),
                    span: None,
                    file: None,
                }],
                stderr_lines: Vec::new(),
                status: exit_status::DATA_ERROR,
            });
        }
        math_stage_handler(stage, provider, input)
    });

    let err_proc = execute_unit_pass_pipeline_with(&plan, &initial, &mut spy_proc)
        .expect_err("stage 1 process failure aborts pipeline");
    assert_eq!(initial, initial_snapshot);
    assert_eq!(
        spy_proc
            .calls
            .iter()
            .map(|c| (c.stage_index, c.requested_name.as_str()))
            .collect::<Vec<_>>(),
        vec![(0, "add_one"), (1, "fail_here")]
    );
    assert_eq!(err_proc.kind, PassPipelineErrorKind::StageExecution);
    assert_eq!(err_proc.stage_index, Some(1));
    assert_eq!(err_proc.stage_display(), Some(2));
    assert_eq!(err_proc.requested_name.as_deref(), Some("fail_here"));
    assert_eq!(
        err_proc.provider.as_ref().map(|p| p.name.as_str()),
        Some("fail_here")
    );
    assert_eq!(err_proc.source_path, "src/pipeline_unit.fab");
    assert!(err_proc.process_error.is_some());
    assert!(err_proc.to_string().contains("pass #2 (`fail_here`"));
    let failure_proc = err_proc.to_failure();
    assert_eq!(failure_proc.status, exit_status::DATA_ERROR);
    assert!(failure_proc.message.contains("cannot handle constant"));

    // Case B: stage 1 mutates an expression span; C1 rejects and stage 2 never runs.
    let mut spy_c1 = SpyAdapter::new(|stage, provider, input| match stage.stage_index {
        0 => math_stage_handler(stage, provider, input),
        1 => {
            let mut bad = input.clone();
            let HirItemKind::Function(func) = &mut bad.hir.items[0].kind else {
                panic!("expected function");
            };
            let body = func.body.as_mut().expect("body");
            let HirStatementKind::Return(Some(expr)) = &mut body.statements[0].kind else {
                panic!("expected return");
            };
            expr.span = Span::new(31, 44);
            Ok(StageCandidate::Artifact(bad))
        }
        other => panic!("stage {other} must not execute after failure"),
    });

    let err_c1 = execute_unit_pass_pipeline_with(&plan, &initial, &mut spy_c1)
        .expect_err("stage 1 C1 rejection aborts pipeline");
    assert_eq!(initial, initial_snapshot);
    assert_eq!(
        spy_c1
            .calls
            .iter()
            .map(|c| (c.stage_index, c.requested_name.as_str()))
            .collect::<Vec<_>>(),
        vec![(0, "add_one"), (1, "fail_here")]
    );
    assert_eq!(err_c1.kind, PassPipelineErrorKind::ValidationRejected);
    assert_eq!(err_c1.stage_index, Some(1));
    assert_eq!(err_c1.stage_display(), Some(2));
    assert_eq!(err_c1.requested_name.as_deref(), Some("fail_here"));
    assert_eq!(err_c1.source_path, "src/pipeline_unit.fab");
    assert_eq!(err_c1.span, Some(Span::new(31, 44)));
    let validation_err = err_c1.validation_error.as_ref().expect("validation error");
    assert_eq!(validation_err.kind, PassResultErrorKind::SpanViolation);
    let rendered = err_c1.to_string();
    assert!(rendered.contains("pass #2 (`fail_here`"));
    assert!(rendered.contains("src/pipeline_unit.fab:31..44"));
    assert_eq!(err_c1.to_failure().status, exit_status::DATA_ERROR);
}

#[cfg(unix)]
#[test]
fn pass_pipeline_c1_rejects_bad_type_id_out_of_range_int_mutated_span_and_semantic_delta() {
    let tmp = TempDir::new("c1-invalid-candidates");
    let plan = plan_for_passes(tmp.path(), &["invalid_stage", "never_runs"]);
    let initial = scalar_i32_return_artifact(3);
    let initial_snapshot = initial.clone();

    // 1. Bad TypeId in S-expression Document candidate.
    let mut bad_type_artifact = initial.clone();
    {
        let HirItemKind::Function(func) = &mut bad_type_artifact.hir.items[0].kind else {
            panic!("expected function");
        };
        let body = func.body.as_mut().expect("body");
        let HirStatementKind::Return(Some(expr)) = &mut body.statements[0].kind else {
            panic!("expected return");
        };
        expr.ty = Some(TypeId(99_999));
    }
    let bad_type_sexp = encode_sexp(&bad_type_artifact).expect("encode bad type artifact");
    let mut spy_bad_type = SpyAdapter::new(|stage, _provider, _input| {
        if stage.stage_index == 0 {
            Ok(StageCandidate::Document(format!(
                "+++ sexp hir\n{bad_type_sexp}\n"
            )))
        } else {
            panic!("stage 1 must not execute");
        }
    });
    let err_bad_type = execute_unit_pass_pipeline_with(&plan, &initial, &mut spy_bad_type)
        .expect_err("bad TypeId must be refused");
    assert_eq!(err_bad_type.kind, PassPipelineErrorKind::ValidationRejected);
    assert_eq!(
        err_bad_type
            .validation_error
            .as_ref()
            .expect("validation error")
            .kind,
        PassResultErrorKind::ArtifactIntegrity
    );
    assert_eq!(spy_bad_type.calls.len(), 1);

    // 2. Out-of-range i32 integer literal (i32::MAX is 2_147_483_647).
    let out_of_range = with_return_int_literal(&initial, 9_999_999_999);
    let mut spy_oob = SpyAdapter::new(|stage, _provider, _input| {
        if stage.stage_index == 0 {
            Ok(StageCandidate::Artifact(out_of_range.clone()))
        } else {
            panic!("stage 1 must not execute");
        }
    });
    let err_oob = execute_unit_pass_pipeline_with(&plan, &initial, &mut spy_oob)
        .expect_err("out-of-range i32 literal must be refused");
    assert_eq!(err_oob.kind, PassPipelineErrorKind::ValidationRejected);
    assert_eq!(err_oob.span, Some(expr_span()));
    assert_eq!(
        err_oob
            .validation_error
            .as_ref()
            .expect("validation error")
            .kind,
        PassResultErrorKind::IntegerLiteralOutOfRange
    );
    assert_eq!(spy_oob.calls.len(), 1);

    // 3. Unsupported semantic delta (changing statement kind from Return to Expr).
    let mut bad_stmt = initial.clone();
    {
        let HirItemKind::Function(func) = &mut bad_stmt.hir.items[0].kind else {
            panic!("expected function");
        };
        let body = func.body.as_mut().expect("body");
        let HirStatementKind::Return(Some(expr)) = body.statements[0].kind.clone() else {
            panic!("expected return");
        };
        body.statements[0].kind = HirStatementKind::Expr(expr);
    }
    let mut spy_delta = SpyAdapter::new(|stage, _provider, _input| {
        if stage.stage_index == 0 {
            Ok(StageCandidate::Artifact(bad_stmt.clone()))
        } else {
            panic!("stage 1 must not execute");
        }
    });
    let err_delta = execute_unit_pass_pipeline_with(&plan, &initial, &mut spy_delta)
        .expect_err("unsupported semantic delta must be refused");
    assert_eq!(err_delta.kind, PassPipelineErrorKind::ValidationRejected);
    assert_eq!(
        err_delta
            .validation_error
            .as_ref()
            .expect("validation error")
            .kind,
        PassResultErrorKind::UnsupportedSemanticDelta
    );
    assert_eq!(spy_delta.calls.len(), 1);
    assert_eq!(initial, initial_snapshot);
}

#[cfg(unix)]
#[test]
fn pass_pipeline_external_executable_exit_zero_invalid_delta_refused_before_stage_two() {
    let tmp = TempDir::new("external-exit0-c1");
    let pass_dir = tmp.path().join("passes");
    let stage2_log = tmp.path().join("stage2.log");

    // Stage 0 exits 0 with a valid `+++ sexp hir` document whose integer literal overflows i32,
    // plus forged `content_hash` / `analysis_stamp` check via separate sub-case.
    install_test_pass(
        &pass_dir,
        "bad_lit",
        "sed 's/(int 3)/(int 9999999999)/g'",
        None,
    );
    install_test_pass(&pass_dir, "stage_two", "cat", Some(&stage2_log));

    let opts = PassPlanOptions {
        pass_search_dirs: Some(vec![pass_dir.clone()]),
        probe_limits: ProbeLimits::default(),
        ..PassPlanOptions::default()
    };
    let plan = plan_hir_pass_chain_with(&["bad_lit", "stage_two"], "hir", false, &opts)
        .expect("plan external passes");

    let initial = scalar_i32_return_artifact(3);
    let initial_snapshot = initial.clone();

    let err = execute_unit_pass_pipeline(&plan, &initial, TransformLimits::default())
        .expect_err("C1 must refuse out-of-range literal even when external pass exits 0");

    assert_eq!(initial, initial_snapshot);
    assert!(!stage2_log.exists(), "stage 2 executable must never run");
    assert_eq!(err.kind, PassPipelineErrorKind::ValidationRejected);
    assert_eq!(err.stage_index, Some(0));
    assert_eq!(err.stage_display(), Some(1));
    assert_eq!(err.requested_name.as_deref(), Some("bad_lit"));
    assert_eq!(err.source_path, "src/pipeline_unit.fab");
    assert_eq!(err.span, Some(expr_span()));
    assert_eq!(
        err.validation_error
            .as_ref()
            .expect("validation error")
            .kind,
        PassResultErrorKind::IntegerLiteralOutOfRange
    );

    // Also prove an unsupported semantic delta (e.g. mutated analysis_stamp) from an exit-0
    // external executable is refused by C1 and stage 2 never runs.
    let bad_stamp_dir = tmp.path().join("passes-bad-stamp");
    let stage2_stamp_log = tmp.path().join("stage2-stamp.log");
    install_test_pass(
        &bad_stamp_dir,
        "bad_stamp",
        "sed 's/(stamp 77)/(stamp 78)/g'",
        None,
    );
    install_test_pass(&bad_stamp_dir, "stage_two", "cat", Some(&stage2_stamp_log));
    let opts_stamp = PassPlanOptions {
        pass_search_dirs: Some(vec![bad_stamp_dir]),
        probe_limits: ProbeLimits::default(),
        ..PassPlanOptions::default()
    };
    let plan_stamp =
        plan_hir_pass_chain_with(&["bad_stamp", "stage_two"], "hir", false, &opts_stamp)
            .expect("plan stamp passes");
    let err_stamp = execute_unit_pass_pipeline(&plan_stamp, &initial, TransformLimits::default())
        .expect_err("C1 must refuse mutated analysis_stamp even when external pass exits 0");
    assert!(!stage2_stamp_log.exists(), "stage 2 must never run");
    assert_eq!(err_stamp.kind, PassPipelineErrorKind::ValidationRejected);
    assert_eq!(
        err_stamp
            .validation_error
            .as_ref()
            .expect("validation error")
            .kind,
        PassResultErrorKind::RetainedFactMutation
    );

    // And prove a valid 2-stage external executable chain succeeds via execute_unit_pass_pipeline.
    let good_dir = tmp.path().join("passes-good");
    let good_log = tmp.path().join("good.log");
    install_test_pass(
        &good_dir,
        "ext_add_one",
        "sed 's/(int 3)/(int 4)/g'",
        Some(&good_log),
    );
    install_test_pass(
        &good_dir,
        "ext_double",
        "sed 's/(int 4)/(int 8)/g'",
        Some(&good_log),
    );
    let opts_good = PassPlanOptions {
        pass_search_dirs: Some(vec![good_dir]),
        probe_limits: ProbeLimits::default(),
        ..PassPlanOptions::default()
    };
    let plan_good =
        plan_hir_pass_chain_with(&["ext_add_one", "ext_double"], "hir", false, &opts_good)
            .expect("plan good external passes");

    let output = execute_unit_pass_pipeline(&plan_good, &initial, TransformLimits::default())
        .expect("valid external 2-stage pipeline succeeds");
    assert_eq!(read_return_int_literal(&output.artifact), Some(8));
    assert_eq!(output.stages.len(), 2);
    assert_ne!(
        output.stages[0].input_content_hash,
        output.stages[0].output_content_hash
    );
    assert_eq!(
        output.stages[0].output_content_hash,
        output.stages[1].input_content_hash
    );
    assert_ne!(
        output.stages[1].input_content_hash,
        output.stages[1].output_content_hash
    );
    assert_eq!(
        fs::read_to_string(&good_log).expect("read good log"),
        "transform\ntransform\n"
    );
    assert_eq!(initial, initial_snapshot);
}
