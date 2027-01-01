//! Companion tests for bounded external HIR pass `transform` subprocess
//! execution, framing checks, pipe backpressure handling, and error attribution.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use faber_cli::emitter_protocol::{
    HIR_SCHEMA, PROTOCOL_MAJOR,
    faber_emitter_api::{EmitterError, InProcessPass, PassOutput, PassRequest, register_pass},
    in_process_pass_path,
};
use faber_cli::exit_status;
use radix::module::syntax::CallablePosture;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirLiteral, HirModule, HirPresentation, HirStatement, HirStatementKind, LibraryRegistry,
};
use radix_hir_fhir::{
    DisplayTokensWire, EligibilityReasonWire, EligibilityStatusWire, FunctionEligibilityWire,
    FunctionFactTableWire, FunctionProvenanceTableWire, HirArtifact, KernelEligibilityWire,
    ResolverSnapshot, SCHEMA_VERSION, SourceIdentity, wire_shape_hash,
};
use radix_lexer::{Span, Symbol};
use radix_types::{DefId, TypeTable, USER_DEF_ID_BASE};

use super::*;
use crate::pass_plan::{PassPlanOptions, ProbeLimits, plan_hir_pass_chain_with};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "faber-pass-process-{label}-{}-{id}",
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
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn int_literal_artifact(value: u64, stmt_count: usize) -> HirArtifact {
    let fn_def = DefId(USER_DEF_ID_BASE + 1);
    let mut statements = Vec::with_capacity(stmt_count);
    for idx in 0..stmt_count {
        let base = u32::try_from(idx * 2 + 10).expect("hir id fits u32");
        let literal_value = if idx == 0 {
            value
        } else {
            value + 1000 + idx as u64
        };
        statements.push(HirStatement {
            id: HirId(base),
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(base + 1),
                kind: HirExpressionKind::Literal(HirLiteral::Int(literal_value)),
                ty: None,
                span: Span::default(),
            }),
            span: Span::default(),
        });
    }

    let item = HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id: fn_def,
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: Symbol(0),
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: None,
            err_ty: None,
            body: Some(HirBlock {
                statements,
                expr: None,
                span: Span::default(),
                ..Default::default()
            }),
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
        span: Span::default(),
    };

    HirArtifact {
        schema_version: SCHEMA_VERSION,
        portable_policy: String::new(),
        shape_hash: wire_shape_hash(),
        source_identity: SourceIdentity {
            content_hash: "deadbeef".to_owned(),
            relative_path: "src/unit.fab".to_owned(),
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
        types: TypeTable::new().snapshot(),
        authored_wide_int: None,
        resolved_generic_calls: Vec::new(),
        conversion_policy_verdicts: Vec::new(),
        radix_lanes: Vec::new(),
        interner: vec!["entry_fn".to_owned(), "unique_sentinel_marker".to_owned()],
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
        analysis_stamp: 7,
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
        deprecations: Default::default(),
    }
}

fn first_int_literal(artifact: &HirArtifact) -> Option<u64> {
    let HirItemKind::Function(function) = &artifact.hir.items.first()?.kind else {
        return None;
    };
    let body = function.body.as_ref()?;
    let stmt = body.statements.first()?;
    let HirStatementKind::Expr(expr) = &stmt.kind else {
        return None;
    };
    let HirExpressionKind::Literal(HirLiteral::Int(v)) = expr.kind else {
        return None;
    };
    Some(v)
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

fn assert_error_attribution_and_no_hir_dump(
    err: &PassProcessError,
    expected_stage_index: usize,
    expected_pass_name: &str,
) {
    let one_based = expected_stage_index + 1;
    let rendered = err.to_string();
    assert!(
        rendered.contains(&format!("pass #{one_based}")),
        "error display must include 1-based stage index #{one_based}: {rendered}"
    );
    assert!(
        rendered.contains(expected_pass_name),
        "error display must include pass name `{expected_pass_name}`: {rendered}"
    );
    assert!(
        !rendered.contains("unique_sentinel_marker"),
        "error must never dump raw HIR payload: {rendered}"
    );
    assert!(
        !rendered.contains("(int 42)"),
        "error must never dump raw HIR body: {rendered}"
    );
    assert!(
        !rendered.contains("deadbeef"),
        "error must never dump raw HIR metadata: {rendered}"
    );
}

#[cfg(unix)]
#[test]
fn pass_process_echo_invokes_once_and_decodes_unchanged_candidate() {
    let tmp = TempDir::new("echo");
    let pass_dir = tmp.path().join("passes");
    let log = tmp.path().join("invocations.log");

    let provider = install_test_pass(&pass_dir, "echo", "cat", Some(&log));
    let input = int_literal_artifact(42, 1);

    let candidate = transform_hir_unit_artifact(
        0,
        "echo",
        &provider,
        Some("locale = \"en\""),
        &input,
        TransformLimits::default(),
    )
    .expect("echo pass should succeed");

    assert!(!candidate.unchanged);
    assert_eq!(candidate.artifact, input);
    assert_eq!(
        candidate.toml_header.as_deref(),
        Some("locale = \"en\"\n\n")
    );
    assert!(candidate.stderr_lines.is_empty());

    let recorded = fs::read_to_string(&log).expect("read invocation log");
    assert_eq!(recorded, "transform\n");

    // Also verify integration with PassPlan from C0.
    let opts = PassPlanOptions {
        pass_search_dirs: Some(vec![pass_dir]),
        probe_limits: ProbeLimits::default(),
        ..PassPlanOptions::default()
    };
    let plan = plan_hir_pass_chain_with(&["echo"], "hir", false, &opts).expect("plan echo");
    let stage = &plan.stages()[0];
    let resolved_provider = plan.provider(stage).expect("provider exists");
    let planned_candidate = transform_planned_stage_artifact(
        stage,
        resolved_provider,
        None,
        &input,
        TransformLimits::default(),
    )
    .expect("planned stage transform succeeds");
    assert_eq!(planned_candidate.artifact, input);

    let recorded_after = fs::read_to_string(&log).expect("read invocation log");
    assert_eq!(recorded_after, "transform\ntransform\n");
}

#[cfg(unix)]
#[test]
fn pass_process_changed_literal_decodes_modified_candidate_without_mutating_input() {
    let tmp = TempDir::new("changed-literal");
    let pass_dir = tmp.path().join("passes");
    let provider = install_test_pass(
        &pass_dir,
        "rewrite-lit",
        "sed 's/(int 42)/(int 99)/g'",
        None,
    );

    let input = int_literal_artifact(42, 1);
    let candidate = transform_hir_unit_artifact(
        0,
        "rewrite-lit",
        &provider,
        Some("locale = \"en\""),
        &input,
        TransformLimits::default(),
    )
    .expect("changed_literal pass should succeed");

    assert_eq!(first_int_literal(&input), Some(42));
    assert_eq!(first_int_literal(&candidate.artifact), Some(99));
}

#[cfg(unix)]
#[test]
fn pass_process_structured_refusal_parses_refusal_and_ignores_broken_pipe() {
    let tmp = TempDir::new("refusal");
    let pass_dir = tmp.path().join("passes");

    // Child immediately emits refusal on stderr and exits non-zero WITHOUT reading stdin.
    let provider = install_test_pass(
        &pass_dir,
        "refuser",
        r#"printf '{"kind":"refusal","category":"unsupported","target":"refuser","issue":"bad_node","message":"cannot transform target node"}\n' >&2
exit 65"#,
        None,
    );

    // Use a large (>128 KiB) input artifact to exercise BrokenPipe tolerance when child exits early.
    let large_input = int_literal_artifact(42, 2_500);
    let encoded = encode_hir_unit_document(None, &large_input).expect("encode large input");
    assert!(encoded.len() > 128 * 1024, "input must exceed 128 KiB");

    let err = transform_hir_unit_document(
        2,
        "refuser",
        &provider,
        &encoded,
        TransformLimits::default(),
    )
    .expect_err("structured refusal must fail");

    assert_eq!(err.kind, PassProcessErrorKind::Refusal);
    assert_eq!(err.status, exit_status::DATA_ERROR);
    assert_eq!(err.refusals.len(), 1);
    assert_eq!(err.refusals[0].category, "unsupported");
    assert_eq!(err.refusals[0].message, "cannot transform target node");
    assert_error_attribution_and_no_hir_dump(&err, 2, "refuser");

    let stage_failure = err.into_stage_failure();
    assert_eq!(stage_failure.stage_index, 2);
    assert_eq!(stage_failure.kind, PassStageFailureKind::Refusal);
    assert_eq!(stage_failure.refusals.len(), 1);
    assert!(stage_failure.reason.contains("pass #3"));
    assert!(stage_failure.reason.contains("refuser"));
    assert!(stage_failure.to_string().contains("pass #3"));

    // Exit 0 with structured refusal on stderr must also fail closed.
    let zero_refuser = install_test_pass(
        &pass_dir,
        "zero-refuser",
        r#"cat >/dev/null
printf '{"kind":"refusal","category":"policy","message":"refused despite zero exit"}\n' >&2
printf '+++ sexp hir\n(artifact)\n'
exit 0"#,
        None,
    );
    let err_zero = transform_hir_unit_artifact(
        1,
        "zero-refuser",
        &zero_refuser,
        None,
        &int_literal_artifact(42, 1),
        TransformLimits::default(),
    )
    .expect_err("exit 0 with structured refusal must fail");
    assert_eq!(err_zero.kind, PassProcessErrorKind::Refusal);
    assert_error_attribution_and_no_hir_dump(&err_zero, 1, "zero-refuser");
}

#[cfg(unix)]
#[test]
fn pass_process_rejects_malformed_truncated_utf8_and_source_fallback() {
    let tmp = TempDir::new("malformed");
    let pass_dir = tmp.path().join("passes");
    let input = int_literal_artifact(42, 1);

    // 1. Truncated S-expression
    let truncated = install_test_pass(
        &pass_dir,
        "truncated",
        "cat >/dev/null\nprintf '+++ sexp hir\\n(artifact (header 169\\n'",
        None,
    );
    let err = transform_hir_unit_artifact(
        0,
        "truncated",
        &truncated,
        None,
        &input,
        TransformLimits::default(),
    )
    .expect_err("truncated S-exp must fail");
    assert_eq!(err.kind, PassProcessErrorKind::InvalidOutput);
    assert_eq!(err.status, exit_status::DATA_ERROR);
    assert_error_attribution_and_no_hir_dump(&err, 0, "truncated");

    // 2. Invalid UTF-8 bytes
    let bad_utf8 = install_test_pass(
        &pass_dir,
        "bad-utf8",
        "cat >/dev/null\nprintf '+++ sexp hir\\n\\377\\376\\n'",
        None,
    );
    let err = transform_hir_unit_artifact(
        1,
        "bad-utf8",
        &bad_utf8,
        None,
        &input,
        TransformLimits::default(),
    )
    .expect_err("invalid UTF-8 must fail");
    assert_eq!(err.kind, PassProcessErrorKind::InvalidUtf8);
    assert_error_attribution_and_no_hir_dump(&err, 1, "bad-utf8");

    // 3. Plain Faber source fallback
    let source_fallback = install_test_pass(
        &pass_dir,
        "src-fallback",
        "cat >/dev/null\nprintf 'functio main() {\\n  scribe \"unique_source_leak_check\"\\n}\\n'",
        None,
    );
    let err = transform_hir_unit_artifact(
        0,
        "src-fallback",
        &source_fallback,
        None,
        &input,
        TransformLimits::default(),
    )
    .expect_err("plain source fallback must fail");
    assert_eq!(err.kind, PassProcessErrorKind::InvalidOutput);
    assert!(!err.to_string().contains("unique_source_leak_check"));
    assert_error_attribution_and_no_hir_dump(&err, 0, "src-fallback");

    // 4. Empty +++ sexp hir section
    let empty_section = install_test_pass(
        &pass_dir,
        "empty-sec",
        "cat >/dev/null\nprintf '+++ sexp hir\\n   \\n'",
        None,
    );
    let err = transform_hir_unit_artifact(
        0,
        "empty-sec",
        &empty_section,
        None,
        &input,
        TransformLimits::default(),
    )
    .expect_err("empty section must fail");
    assert_eq!(err.kind, PassProcessErrorKind::InvalidOutput);
    assert_error_attribution_and_no_hir_dump(&err, 0, "empty-sec");

    // 5. Preamble text before +++ sexp hir
    let preamble = install_test_pass(
        &pass_dir,
        "preamble",
        "printf 'stray_preamble_text\\n'; cat",
        None,
    );
    let err = transform_hir_unit_artifact(
        0,
        "preamble",
        &preamble,
        None,
        &input,
        TransformLimits::default(),
    )
    .expect_err("stray preamble must fail");
    assert_eq!(err.kind, PassProcessErrorKind::InvalidOutput);
    assert!(!err.to_string().contains("stray_preamble_text"));
    assert_error_attribution_and_no_hir_dump(&err, 0, "preamble");

    // 6. Schema version drift in output HIR S-expression
    let bad_schema = install_test_pass(
        &pass_dir,
        "bad-schema",
        &format!("sed 's/(header {SCHEMA_VERSION}/(header 999999/'"),
        None,
    );
    let err = transform_hir_unit_artifact(
        0,
        "bad-schema",
        &bad_schema,
        None,
        &input,
        TransformLimits::default(),
    )
    .expect_err("wrong schema version must fail");
    assert_eq!(err.kind, PassProcessErrorKind::InvalidOutput);
    assert_error_attribution_and_no_hir_dump(&err, 0, "bad-schema");
}

#[cfg(unix)]
#[test]
fn pass_process_rejects_extra_documents_and_non_hir_sections() {
    let tmp = TempDir::new("extra-doc");
    let pass_dir = tmp.path().join("passes");
    let input = int_literal_artifact(42, 1);

    // 1. Two +++ sexp hir sections
    let two_hir = install_test_pass(
        &pass_dir,
        "two-hir",
        "cat\nprintf '\\n+++ sexp hir\\n(artifact)\\n'",
        None,
    );
    let err = transform_hir_unit_artifact(
        0,
        "two-hir",
        &two_hir,
        None,
        &input,
        TransformLimits::default(),
    )
    .expect_err("duplicate HIR sections must fail");
    assert_eq!(err.kind, PassProcessErrorKind::InvalidOutput);
    assert_error_attribution_and_no_hir_dump(&err, 0, "two-hir");

    // 2. Trailing +++ sexp mir section
    let trailing_mir = install_test_pass(
        &pass_dir,
        "trailing-mir",
        "cat\nprintf '\\n+++ sexp mir\\n(mir)\\n'",
        None,
    );
    let err = transform_hir_unit_artifact(
        1,
        "trailing-mir",
        &trailing_mir,
        None,
        &input,
        TransformLimits::default(),
    )
    .expect_err("trailing MIR section must fail");
    assert_eq!(err.kind, PassProcessErrorKind::InvalidOutput);
    assert_error_attribution_and_no_hir_dump(&err, 1, "trailing-mir");

    // 3. Trailing +++ faber section
    let trailing_faber = install_test_pass(
        &pass_dir,
        "trailing-faber",
        "cat\nprintf '\\n+++ faber\\nfunctio leaked() {}\\n'",
        None,
    );
    let err = transform_hir_unit_artifact(
        2,
        "trailing-faber",
        &trailing_faber,
        None,
        &input,
        TransformLimits::default(),
    )
    .expect_err("trailing faber section must fail");
    assert_eq!(err.kind, PassProcessErrorKind::InvalidOutput);
    assert!(!err.to_string().contains("functio leaked"));
    assert_error_attribution_and_no_hir_dump(&err, 2, "trailing-faber");
}

#[cfg(unix)]
#[test]
fn pass_process_rejects_nonzero_exit_even_after_valid_stdout() {
    let tmp = TempDir::new("nonzero-after-write");
    let pass_dir = tmp.path().join("passes");
    let input = int_literal_artifact(42, 1);

    let fail_after_write = install_test_pass(
        &pass_dir,
        "fail-after-write",
        "cat\necho 'post-write failure occurred' >&2\nexit 2",
        None,
    );

    let err = transform_hir_unit_artifact(
        0,
        "fail-after-write",
        &fail_after_write,
        None,
        &input,
        TransformLimits::default(),
    )
    .expect_err("nonzero exit after valid stdout MUST be rejected");

    assert_eq!(err.kind, PassProcessErrorKind::ExecutionFailed);
    assert!(err.to_string().contains("post-write failure occurred"));
    assert_error_attribution_and_no_hir_dump(&err, 0, "fail-after-write");

    let silent_nonzero = install_test_pass(&pass_dir, "silent-nonzero", "cat\nexit 65", None);
    let err_silent = transform_hir_unit_artifact(
        3,
        "silent-nonzero",
        &silent_nonzero,
        None,
        &input,
        TransformLimits::default(),
    )
    .expect_err("silent nonzero exit after valid stdout MUST be rejected");
    assert_eq!(err_silent.kind, PassProcessErrorKind::ExecutionFailed);
    assert_eq!(err_silent.status, exit_status::DATA_ERROR);
    assert_error_attribution_and_no_hir_dump(&err_silent, 3, "silent-nonzero");
}

#[cfg(unix)]
#[test]
fn pass_process_handles_large_pipe_backpressure_without_deadlock() {
    let tmp = TempDir::new("backpressure");
    let pass_dir = tmp.path().join("passes");

    // 2500 statements -> >128 KiB framed `+++ sexp hir` document (well above macOS 64 KiB pipe buffer).
    let large_input = int_literal_artifact(42, 2_500);
    let large_doc = encode_hir_unit_document(Some("locale = \"en\""), &large_input)
        .expect("encode large input");
    assert!(
        large_doc.len() > 128 * 1024,
        "expected >128 KiB document, got {} bytes",
        large_doc.len()
    );

    // 1. Concurrent echo (`cat`) of >128 KiB stdin + stdout.
    let echo_large = install_test_pass(&pass_dir, "echo-large", "cat", None);
    let candidate = transform_hir_unit_document(
        0,
        "echo-large",
        &echo_large,
        &large_doc,
        TransformLimits::default(),
    )
    .expect("large concurrent echo must not deadlock");
    assert_eq!(candidate.artifact, large_input);

    // 2. Child writes >128 KiB output to stdout BEFORE draining stdin (tests full backpressure
    //    when stdout fills before child reads stdin).
    let reply_file = tmp.path().join("canned_large.fab");
    fs::write(&reply_file, &large_doc).expect("write large reply file");
    let write_first = install_test_pass(
        &pass_dir,
        "write-first",
        &format!("cat {}\ncat >/dev/null", shell_quote(&reply_file)),
        None,
    );
    let candidate_wf = transform_hir_unit_document(
        0,
        "write-first",
        &write_first,
        &large_doc,
        TransformLimits::default(),
    )
    .expect("write-before-read large document must not deadlock");
    assert_eq!(candidate_wf.artifact, large_input);
}

#[cfg(unix)]
#[test]
fn pass_process_handles_abnormal_signal_exit_timeout_and_oversized_output() {
    let tmp = TempDir::new("abnormal-timeout-oversized");
    let pass_dir = tmp.path().join("passes");
    let input = int_literal_artifact(42, 1);

    // 1. Abnormal signal termination (SIGKILL) even after writing valid HIR to stdout.
    let killed = install_test_pass(&pass_dir, "killed", "cat\nkill -KILL $$", None);
    let err = transform_hir_unit_artifact(
        0,
        "killed",
        &killed,
        None,
        &input,
        TransformLimits::default(),
    )
    .expect_err("signal termination must be rejected");
    assert_eq!(err.kind, PassProcessErrorKind::ExecutionFailed);
    assert_eq!(err.status, exit_status::SOFTWARE);
    assert_error_attribution_and_no_hir_dump(&err, 0, "killed");

    // 2. Wall-clock timeout with child kill + reap (record child PID and verify it is dead).
    let pid_file = tmp.path().join("slow.pid");
    let slow = install_test_pass(
        &pass_dir,
        "slow",
        &format!(
            "printf '%s\\n' \"$$\" > {}\nexec sleep 10",
            shell_quote(&pid_file)
        ),
        None,
    );
    let start = Instant::now();
    let limits = TransformLimits {
        timeout: Duration::from_millis(60),
        ..TransformLimits::default()
    };
    let err = transform_hir_unit_artifact(1, "slow", &slow, None, &input, limits)
        .expect_err("slow pass must time out");
    let elapsed = start.elapsed();
    assert_eq!(err.kind, PassProcessErrorKind::Timeout);
    assert_eq!(err.status, exit_status::UNAVAILABLE);
    assert!(
        elapsed < Duration::from_secs(2),
        "timeout must kill promptly without waiting for child sleep ({elapsed:?})"
    );
    assert_error_attribution_and_no_hir_dump(&err, 1, "slow");

    if let Ok(pid_text) = fs::read_to_string(&pid_file) {
        let pid_str = pid_text.trim();
        if !pid_str.is_empty() {
            let alive = Command::new("kill")
                .args(["-0", pid_str])
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|status| status.success());
            assert!(
                !alive,
                "timed out child pid {pid_str} must be killed and reaped"
            );
        }
    }

    // 3. Oversized stdout output is capped, killed, and reaped.
    let noisy = install_test_pass(
        &pass_dir,
        "noisy",
        "cat >/dev/null\nyes '(artifact)' | head -c 16384",
        None,
    );
    let small_limits = TransformLimits {
        max_stdout_bytes: 512,
        ..TransformLimits::default()
    };
    let err = transform_hir_unit_artifact(4, "noisy", &noisy, None, &input, small_limits)
        .expect_err("oversized stdout must be rejected");
    assert_eq!(err.kind, PassProcessErrorKind::OversizedOutput);
    assert_eq!(err.status, exit_status::DATA_ERROR);
    assert_error_attribution_and_no_hir_dump(&err, 4, "noisy");
}

#[test]
fn pass_process_in_process_provider_works_and_never_falls_back() {
    struct LinkedEchoPass;
    impl InProcessPass for LinkedEchoPass {
        fn name(&self) -> &'static str {
            "pass-process-linked-4857"
        }

        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok(pass_caps_json(self.name()))
        }

        fn transform(&self, request: PassRequest<'_>) -> Result<PassOutput, EmitterError> {
            let faber_cli::emitter_protocol::faber_emitter_api::PassInput::Document(doc) =
                request.input
            else {
                return Err(EmitterError::usage(self.name(), "expected document"));
            };
            Ok(PassOutput::Document(doc.to_owned()))
        }
    }

    static LINKED: LinkedEchoPass = LinkedEchoPass;
    register_pass(&LINKED);

    let id = PassProviderIdentity::in_process(LINKED.name(), in_process_pass_path(LINKED.name()));
    let input = int_literal_artifact(42, 1);
    let candidate = transform_hir_unit_artifact(
        0,
        LINKED.name(),
        &id,
        None,
        &input,
        TransformLimits::default(),
    )
    .expect("in-process pass should succeed");
    assert_eq!(candidate.artifact, input);
    assert!(!candidate.unchanged);
}
