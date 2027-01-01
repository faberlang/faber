//! Tests for HIR pass-chain planning, bounded capability probing, memoization,
//! authoritative provider selection, and terminal target validation.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use faber_cli::emitter_protocol::{
    HIR_SCHEMA, PROTOCOL_MAJOR, Tier,
    faber_emitter_api::{
        self, EmitterError, InProcessPass, PassOutput, PassRequest, register_pass,
    },
    in_process_pass_path,
};
use faber_cli::exit_status;

use super::*;

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "faber-pass-plan-{label}-{}-{id}",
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

fn host() -> HostHirIdentity {
    HostHirIdentity::current()
}

fn valid_pass_caps_json(
    name: &str,
    supports_package: bool,
    deterministic: bool,
    cacheable: bool,
) -> String {
    let h = host();
    format!(
        r#"{{"protocol_version":{PROTOCOL_MAJOR},"role":"pass","name":"{name}","description":"test pass {name}","supports_package":{supports_package},"deterministic":{deterministic},"cacheable":{cacheable},"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
        h.schema_version, h.shape_hash, h.schema_version, h.shape_hash
    )
}

fn single_hir_emitter_caps_json(
    target: &str,
    supports_package: bool,
    canonical_format: Option<u32>,
    legacy_schema: Option<u32>,
) -> String {
    let mut tier_fields = vec![r#""tier":"hir""#.to_owned()];
    if let Some(fmt) = canonical_format {
        tier_fields.push(format!(r#""formats":[{fmt}]"#));
    }
    if let Some(schema) = legacy_schema {
        tier_fields.push(format!(r#""schema_version":{schema}"#));
    }
    format!(
        r#"{{"protocol_version":{PROTOCOL_MAJOR},"target":"{target}","description":"mock {target}","output_extension":"out","supports_package":{supports_package},"input_tiers":[{{{}}}]}}"#,
        tier_fields.join(",")
    )
}

#[cfg(unix)]
fn write_executable(dir: &Path, file_name: &str, script: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    fs::create_dir_all(dir).expect("create plugin dir");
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

#[cfg(unix)]
fn install_counting_pass(
    dir: &Path,
    name: &str,
    caps_json: &str,
    caps_log: Option<&Path>,
    transform_log: Option<&Path>,
) -> PathBuf {
    fs::create_dir_all(dir).expect("create pass dir");
    let caps_file = dir.join(format!("{name}.caps.json"));
    fs::write(&caps_file, caps_json).expect("write pass caps");
    let caps_log_stmt = caps_log.map_or_else(String::new, |log| {
        format!("printf 'capabilities\\n' >> {}\n", shell_quote(log))
    });
    let transform_log_stmt = transform_log.map_or_else(String::new, |log| {
        format!("printf 'transform\\n' >> {}\n", shell_quote(log))
    });
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    {caps_log_stmt}    cat {}\n    ;;\n  transform)\n    {transform_log_stmt}    cat\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_file)
    );
    write_executable(dir, &format!("faber-pass-{name}"), &script)
}

#[cfg(unix)]
fn install_counting_emitter(
    dir: &Path,
    target: &str,
    caps_json: &str,
    caps_log: Option<&Path>,
    emit_log: Option<&Path>,
) -> PathBuf {
    fs::create_dir_all(dir).expect("create emitter dir");
    let caps_file = dir.join(format!("{target}.emitter.caps.json"));
    fs::write(&caps_file, caps_json).expect("write emitter caps");
    let caps_log_stmt = caps_log.map_or_else(String::new, |log| {
        format!("printf 'capabilities\\n' >> {}\n", shell_quote(log))
    });
    let emit_log_stmt = emit_log.map_or_else(String::new, |log| {
        format!("printf 'emit\\n' >> {}\n", shell_quote(log))
    });
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    {caps_log_stmt}    cat {}\n    ;;\n  emit)\n    {emit_log_stmt}    cat >/dev/null\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_file)
    );
    write_executable(dir, &format!("faber-emit-{target}"), &script)
}

fn isolated_options(pass_dirs: Vec<PathBuf>, emitter_dirs: Vec<PathBuf>) -> PassPlanOptions {
    PassPlanOptions {
        host: host(),
        probe_limits: ProbeLimits::default(),
        pass_search_dirs: Some(pass_dirs),
        resolve_linked_with_search_dirs: false,
        emitter_search_dirs: Some(emitter_dirs),
    }
}

#[cfg(unix)]
#[test]
fn empty_pass_list_short_circuits_with_zero_discovery_and_probes() {
    let tmp = TempDir::new("empty-short-circuit");
    let pass_dir = tmp.path().join("passes");
    let emitter_dir = tmp.path().join("emitters");
    let pass_log = tmp.path().join("pass.log");
    let emitter_log = tmp.path().join("emitter.log");

    install_counting_pass(
        &pass_dir,
        "alpha",
        &valid_pass_caps_json("alpha", true, true, true),
        Some(&pass_log),
        None,
    );
    install_counting_emitter(
        &emitter_dir,
        "rust",
        &single_hir_emitter_caps_json("rust", true, Some(1), None),
        Some(&emitter_log),
        None,
    );

    let opts = isolated_options(vec![pass_dir], vec![emitter_dir]);
    let empty: &[&str] = &[];

    // Even when target is nonexistent or external, empty pass list short-circuits immediately.
    let plan_nonexistent =
        plan_hir_pass_chain_with(empty, "no-such-target", false, &opts).expect("empty plan");
    assert!(plan_nonexistent.is_empty());
    assert_eq!(plan_nonexistent.len(), 0);
    assert!(plan_nonexistent.stages().is_empty());
    assert!(plan_nonexistent.providers().is_empty());
    assert!(plan_nonexistent.terminal().is_none());
    assert_eq!(plan_nonexistent.probe_count(), 0);
    assert_eq!(plan_nonexistent.target_name(), "no-such-target");

    let plan_rust = plan_hir_pass_chain_with(empty, "rust", true, &opts).expect("empty plan");
    assert!(plan_rust.is_empty());
    assert_eq!(plan_rust.probe_count(), 0);
    assert!(plan_rust.package());
    assert!(
        !pass_log.exists(),
        "pass probe must not run for empty chain"
    );
    assert!(
        !emitter_log.exists(),
        "terminal emitter probe must not run for empty chain"
    );
}

#[cfg(unix)]
#[test]
fn duplicate_passes_preserve_three_occurrences_and_memoize_capabilities_probe() {
    let tmp = TempDir::new("memoize-a-b-a");
    let pass_dir = tmp.path().join("passes");
    let emitter_dir = tmp.path().join("emitters");
    let a_log = tmp.path().join("a.probe.log");
    let b_log = tmp.path().join("b.probe.log");
    let ts_log = tmp.path().join("ts.probe.log");

    let path_a = install_counting_pass(
        &pass_dir,
        "a",
        &valid_pass_caps_json("a", true, true, true),
        Some(&a_log),
        None,
    );
    let path_b = install_counting_pass(
        &pass_dir,
        "b",
        &valid_pass_caps_json("b", true, false, false),
        Some(&b_log),
        None,
    );
    let path_ts = install_counting_emitter(
        &emitter_dir,
        "ts",
        &single_hir_emitter_caps_json("ts", true, Some(1), Some(HIR_SCHEMA)),
        Some(&ts_log),
        None,
    );

    let opts = isolated_options(vec![pass_dir], vec![emitter_dir]);
    let plan = plan_hir_pass_chain_with(&["a", "b", "a"], "typescript", true, &opts)
        .expect("plan A, B, A -> typescript succeeds");

    assert!(!plan.is_empty());
    assert_eq!(plan.len(), 3);
    assert_eq!(plan.stages().len(), 3);
    assert_eq!(plan.providers().len(), 2);
    assert_eq!(plan.probe_count(), 3); // 1 for a + 1 for b + 1 for ts

    assert_eq!(plan.stages()[0].stage_index, 0);
    assert_eq!(plan.stages()[0].requested_name, "a");
    assert_eq!(plan.stages()[0].provider_name, "a");
    assert_eq!(plan.stages()[0].provider_index, 0);

    assert_eq!(plan.stages()[1].stage_index, 1);
    assert_eq!(plan.stages()[1].requested_name, "b");
    assert_eq!(plan.stages()[1].provider_name, "b");
    assert_eq!(plan.stages()[1].provider_index, 1);

    assert_eq!(plan.stages()[2].stage_index, 2);
    assert_eq!(plan.stages()[2].requested_name, "a");
    assert_eq!(plan.stages()[2].provider_name, "a");
    assert_eq!(plan.stages()[2].provider_index, 0);

    assert_eq!(plan.providers()[0].identity.path, path_a);
    assert!(plan.providers()[0].capabilities.is_cache_eligible());
    assert_eq!(plan.providers()[1].identity.path, path_b);
    assert!(!plan.providers()[1].capabilities.is_cache_eligible());
    assert_eq!(
        plan.provider(&plan.stages()[2]).map(|p| &p.identity),
        Some(&plan.providers()[0].identity)
    );
    assert_eq!(
        plan.provider_by_name("b").map(|p| &p.identity),
        Some(&plan.providers()[1].identity)
    );

    let a_probes = fs::read_to_string(&a_log).expect("read a log");
    let b_probes = fs::read_to_string(&b_log).expect("read b log");
    let ts_probes = fs::read_to_string(&ts_log).expect("read ts log");
    assert_eq!(
        a_probes.lines().count(),
        1,
        "A capabilities must be probed exactly once across A, B, A"
    );
    assert_eq!(b_probes.lines().count(), 1);
    assert_eq!(ts_probes.lines().count(), 1);

    match plan.terminal() {
        Some(PlannedTerminalTarget::ExternalEmitter {
            canonical_target,
            identity,
            negotiated_hir,
            ..
        }) => {
            assert_eq!(canonical_target, "ts");
            assert_eq!(identity.path, path_ts);
            assert_eq!(negotiated_hir.tier, Tier::Hir);
            assert_eq!(negotiated_hir.version, 1);
        }
        other => panic!("expected ExternalEmitter terminal, got {other:?}"),
    }
}

#[cfg(unix)]
#[test]
fn builtin_hir_target_succeeds_for_unit_and_rejects_package() {
    let tmp = TempDir::new("builtin-hir");
    let pass_dir = tmp.path().join("passes");
    install_counting_pass(
        &pass_dir,
        "norm",
        &valid_pass_caps_json("norm", true, true, false),
        None,
        None,
    );
    let opts = isolated_options(vec![pass_dir], Vec::new());

    let unit_plan = plan_hir_pass_chain_with(&["norm"], "hir", false, &opts)
        .expect("builtin hir sink accepts unit pass chain");
    assert!(matches!(
        unit_plan.terminal(),
        Some(PlannedTerminalTarget::BuiltinHir)
    ));
    assert_eq!(unit_plan.probe_count(), 1);

    let pkg_err = plan_hir_pass_chain_with(&["norm"], "hir", true, &opts)
        .expect_err("builtin hir sink must reject package mode");
    assert_eq!(pkg_err.kind, PassPlanErrorKind::TerminalIncompatible);
    assert_eq!(pkg_err.stage_index, None);
    assert_eq!(pkg_err.requested_name, "hir");
    assert!(pkg_err.expected_contract.is_some());
    assert!(pkg_err.actual_contract.is_some());
}

#[cfg(unix)]
#[test]
fn failing_selected_provider_never_falls_through_to_lower_precedence_provider() {
    let tmp = TempDir::new("no-fallthrough");
    let high_dir = tmp.path().join("high");
    let low_dir = tmp.path().join("low");
    let low_probe_log = tmp.path().join("low.probe.log");

    // High-precedence binary is broken (non-zero exit).
    let broken_high = write_executable(
        &high_dir,
        "faber-pass-shadowed",
        "#!/bin/sh\necho 'broken high-precedence pass' >&2\nexit 1\n",
    );
    // Low-precedence binary is completely valid and records if it was ever probed.
    install_counting_pass(
        &low_dir,
        "shadowed",
        &valid_pass_caps_json("shadowed", false, true, true),
        Some(&low_probe_log),
        None,
    );

    let opts = isolated_options(vec![high_dir, low_dir], Vec::new());
    let err = plan_hir_pass_chain_with(&["shadowed"], "hir", false, &opts)
        .expect_err("broken higher-precedence provider must fail without falling through");

    assert_eq!(err.stage_index, Some(0));
    assert_eq!(err.requested_name, "shadowed");
    assert_eq!(
        err.provider.as_ref().map(|p| &p.path),
        Some(&broken_high),
        "error must identify the failing high-precedence provider"
    );
    assert!(
        !low_probe_log.exists(),
        "lower-precedence provider must never be probed after selected provider fails"
    );
}

#[cfg(unix)]
#[test]
fn failing_last_pass_aborts_before_transform_or_terminal_calls() {
    let tmp = TempDir::new("fail-last-pass");
    let pass_dir = tmp.path().join("passes");
    let emitter_dir = tmp.path().join("emitters");
    let transform_log = tmp.path().join("transform.log");
    let terminal_probe_log = tmp.path().join("terminal.probe.log");
    let terminal_emit_log = tmp.path().join("terminal.emit.log");

    install_counting_pass(
        &pass_dir,
        "first",
        &valid_pass_caps_json("first", false, true, true),
        None,
        Some(&transform_log),
    );
    install_counting_emitter(
        &emitter_dir,
        "rust",
        &single_hir_emitter_caps_json("rust", false, Some(1), None),
        Some(&terminal_probe_log),
        Some(&terminal_emit_log),
    );

    let opts = isolated_options(vec![pass_dir], vec![emitter_dir]);

    // Missing last pass
    let missing_err = plan_hir_pass_chain_with(&["first", "missing-last"], "rust", false, &opts)
        .expect_err("missing last pass must fail preflight");
    assert_eq!(missing_err.kind, PassPlanErrorKind::PassNotFound);
    assert_eq!(missing_err.stage_index, Some(1));
    assert_eq!(missing_err.requested_name, "missing-last");
    assert!(!transform_log.exists(), "zero transform calls on failure");
    assert!(
        !terminal_probe_log.exists(),
        "zero terminal probes when last pass fails"
    );
    assert!(
        !terminal_emit_log.exists(),
        "zero terminal emit calls on failure"
    );
}

#[cfg(unix)]
#[test]
fn probe_rejects_invalid_utf8_timeout_oversized_nonzero_and_malformed_json() {
    let tmp = TempDir::new("probe-failures");
    let pass_dir = tmp.path().join("passes");

    // 1. Invalid UTF-8 stdout
    let bad_utf8 = write_executable(
        &pass_dir,
        "faber-pass-bad-utf8",
        "#!/bin/sh\nprintf '\\377\\376bad'\n",
    );
    let mut opts = isolated_options(vec![pass_dir.clone()], Vec::new());
    let err = plan_hir_pass_chain_with(&["bad-utf8"], "hir", false, &opts)
        .expect_err("invalid UTF-8 must fail");
    assert_eq!(
        err.kind,
        PassPlanErrorKind::PassStage(PassStageFailureKind::InvalidDescriptor)
    );
    assert_eq!(err.stage_index, Some(0));
    assert_eq!(err.requested_name, "bad-utf8");
    assert_eq!(err.provider.as_ref().map(|p| &p.path), Some(&bad_utf8));
    assert!(err.expected_contract.is_some());
    assert!(err.actual_contract.is_some());
    assert!(err.to_string().contains("UTF-8"));

    // 2. Timeout
    let slow = write_executable(
        &pass_dir,
        "faber-pass-slow",
        "#!/bin/sh\nsleep 2\necho '{}'\n",
    );
    opts.probe_limits.timeout = Duration::from_millis(80);
    let err =
        plan_hir_pass_chain_with(&["slow"], "hir", false, &opts).expect_err("timeout must fail");
    assert_eq!(
        err.kind,
        PassPlanErrorKind::PassStage(PassStageFailureKind::ExecutionFailed)
    );
    assert_eq!(err.stage_index, Some(0));
    assert_eq!(err.requested_name, "slow");
    assert_eq!(err.provider.as_ref().map(|p| &p.path), Some(&slow));
    assert!(err.expected_contract.is_some());
    assert!(err.actual_contract.is_some());
    assert!(err.to_string().contains("timed out"));

    // 3. Oversized capabilities output
    opts.probe_limits.timeout = Duration::from_secs(5);
    opts.probe_limits.max_capabilities_bytes = 64;
    let huge = install_counting_pass(
        &pass_dir,
        "huge",
        &valid_pass_caps_json("huge", false, false, false),
        None,
        None,
    );
    let err = plan_hir_pass_chain_with(&["huge"], "hir", false, &opts)
        .expect_err("oversized capabilities must fail");
    assert_eq!(
        err.kind,
        PassPlanErrorKind::PassStage(PassStageFailureKind::InvalidDescriptor)
    );
    assert_eq!(err.stage_index, Some(0));
    assert_eq!(err.requested_name, "huge");
    assert_eq!(err.provider.as_ref().map(|p| &p.path), Some(&huge));
    assert!(
        err.expected_contract
            .as_deref()
            .is_some_and(|s| s.contains("64"))
    );
    assert!(err.actual_contract.is_some());

    // 4. Nonzero exit with structured refusal
    opts.probe_limits.max_capabilities_bytes = DEFAULT_MAX_CAPABILITIES_BYTES;
    let refuse = write_executable(
        &pass_dir,
        "faber-pass-refuse",
        r#"#!/bin/sh
printf '{"kind":"refusal","category":"unsupported","message":"pass disabled by policy"}\n' >&2
exit 69
"#,
    );
    let err = plan_hir_pass_chain_with(&["refuse"], "hir", false, &opts)
        .expect_err("structured refusal must fail");
    assert_eq!(
        err.kind,
        PassPlanErrorKind::PassStage(PassStageFailureKind::Refusal)
    );
    assert_eq!(err.stage_index, Some(0));
    assert_eq!(err.requested_name, "refuse");
    assert_eq!(err.provider.as_ref().map(|p| &p.path), Some(&refuse));
    assert_eq!(err.status, exit_status::UNAVAILABLE);
    let stage = err.stage_failure.as_ref().expect("stage failure present");
    assert_eq!(stage.refusals.len(), 1);
    assert_eq!(stage.refusals[0].message, "pass disabled by policy");
    assert_eq!(err.to_failure().status, err.status);

    // 4b. Exit 0 with structured refusal on stderr must still fail closed.
    let zero_refuse = write_executable(
        &pass_dir,
        "faber-pass-zero-refuse",
        &format!(
            "#!/bin/sh\nprintf '{{\"kind\":\"refusal\",\"category\":\"policy\",\"message\":\"refused despite exit 0\"}}\\n' >&2\nprintf '%s\\n' '{}'\n",
            valid_pass_caps_json("zero-refuse", false, false, false)
        ),
    );
    let err = plan_hir_pass_chain_with(&["zero-refuse"], "hir", false, &opts)
        .expect_err("exit 0 with structured refusal must fail");
    assert_eq!(
        err.kind,
        PassPlanErrorKind::PassStage(PassStageFailureKind::Refusal)
    );
    assert_eq!(err.provider.as_ref().map(|p| &p.path), Some(&zero_refuse));

    // 5. Nonzero exit without structured refusal
    let crash = write_executable(
        &pass_dir,
        "faber-pass-crash",
        "#!/bin/sh\necho 'fatal boom' >&2\nexit 69\n",
    );
    let err = plan_hir_pass_chain_with(&["crash"], "hir", false, &opts)
        .expect_err("nonzero exit must fail");
    assert_eq!(
        err.kind,
        PassPlanErrorKind::PassStage(PassStageFailureKind::ExecutionFailed)
    );
    assert_eq!(err.status, exit_status::UNAVAILABLE);
    assert_eq!(err.provider.as_ref().map(|p| &p.path), Some(&crash));
    assert!(err.reason.contains("fatal boom"));

    // 6. Malformed JSON
    let bad_json = write_executable(
        &pass_dir,
        "faber-pass-bad-json",
        "#!/bin/sh\nprintf '{not json'\n",
    );
    let err = plan_hir_pass_chain_with(&["bad-json"], "hir", false, &opts)
        .expect_err("malformed JSON must fail");
    assert_eq!(
        err.kind,
        PassPlanErrorKind::PassStage(PassStageFailureKind::InvalidDescriptor)
    );
    assert_eq!(err.provider.as_ref().map(|p| &p.path), Some(&bad_json));
    assert_eq!(err.status, exit_status::CONFIG);
}

#[cfg(unix)]
#[test]
fn rejects_emitter_disguised_as_pass_package_unsupported_and_shape_drift() {
    let tmp = TempDir::new("contract-failures");
    let pass_dir = tmp.path().join("passes");
    let opts = isolated_options(vec![pass_dir.clone()], Vec::new());

    // 1. Emitter disguised as a pass
    let disguised_json = single_hir_emitter_caps_json("disguised", true, Some(1), None);
    let disguised = install_counting_pass(&pass_dir, "disguised", &disguised_json, None, None);
    let err = plan_hir_pass_chain_with(&["disguised"], "hir", false, &opts)
        .expect_err("emitter disguised as pass must fail");
    assert_eq!(
        err.kind,
        PassPlanErrorKind::PassStage(PassStageFailureKind::InvalidDescriptor)
    );
    assert_eq!(err.stage_index, Some(0));
    assert_eq!(err.requested_name, "disguised");
    assert_eq!(err.provider.as_ref().map(|p| &p.path), Some(&disguised));
    assert!(err.expected_contract.is_some());
    assert!(err.actual_contract.is_some());

    // 2. Package unsupported
    let unit_only = install_counting_pass(
        &pass_dir,
        "unit-only",
        &valid_pass_caps_json("unit-only", false, true, true),
        None,
        None,
    );
    let mut pkg_emitter_dir = tmp.path().join("emitters");
    install_counting_emitter(
        &mut pkg_emitter_dir,
        "rust",
        &single_hir_emitter_caps_json("rust", true, Some(1), None),
        None,
        None,
    );
    let pkg_opts = isolated_options(vec![pass_dir.clone()], vec![pkg_emitter_dir]);
    let err = plan_hir_pass_chain_with(&["unit-only"], "rust", true, &pkg_opts)
        .expect_err("unit-only pass must reject package mode");
    assert_eq!(
        err.kind,
        PassPlanErrorKind::PassStage(PassStageFailureKind::ContractMismatch)
    );
    assert_eq!(err.stage_index, Some(0));
    assert_eq!(err.requested_name, "unit-only");
    assert_eq!(err.provider.as_ref().map(|p| &p.path), Some(&unit_only));
    assert_eq!(
        err.expected_contract.as_deref(),
        Some("supports_package=true")
    );
    assert_eq!(
        err.actual_contract.as_deref(),
        Some("supports_package=false")
    );

    // 3. Shape drift on output (and input)
    let h = host();
    let drifted_shape = h.shape_hash.wrapping_add(1);
    let drift_json = format!(
        r#"{{"protocol_version":{PROTOCOL_MAJOR},"role":"pass","name":"drift","supports_package":false,"input":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}},"output":{{"tier":"hir","schema_version":{},"shape_hash":"{}"}}}}"#,
        h.schema_version, h.shape_hash, h.schema_version, drifted_shape
    );
    let drift = install_counting_pass(&pass_dir, "drift", &drift_json, None, None);
    let err = plan_hir_pass_chain_with(&["drift"], "hir", false, &opts)
        .expect_err("shape drift must fail preflight");
    assert_eq!(
        err.kind,
        PassPlanErrorKind::PassStage(PassStageFailureKind::ContractMismatch)
    );
    assert_eq!(err.provider.as_ref().map(|p| &p.path), Some(&drift));
    assert!(
        err.expected_contract
            .as_deref()
            .is_some_and(|s| s.contains(&h.shape_hash.to_string()))
    );
    assert!(
        err.actual_contract
            .as_deref()
            .is_some_and(|s| s.contains(&drifted_shape.to_string()))
    );
}

#[cfg(unix)]
#[test]
fn rejects_incompatible_and_broken_terminal_targets() {
    let tmp = TempDir::new("terminal-rejects");
    let pass_dir = tmp.path().join("passes");
    let emitter_dir = tmp.path().join("emitters");
    install_counting_pass(
        &pass_dir,
        "good",
        &valid_pass_caps_json("good", true, true, true),
        None,
        None,
    );
    let opts = isolated_options(vec![pass_dir], vec![emitter_dir.clone()]);

    // 1. Built-in non-HIR targets
    for builtin in ["clif", "mir", "air", "lir", "kir", "metal", "faber", "fhir"] {
        let err = plan_hir_pass_chain_with(&["good"], builtin, false, &opts)
            .expect_err("builtin non-HIR target must fail");
        assert_eq!(err.kind, PassPlanErrorKind::TerminalIncompatible);
        assert_eq!(err.requested_name, builtin);
        assert!(err.expected_contract.is_some());
        assert!(err.actual_contract.is_some());
    }

    // 2. Missing external target
    let err = plan_hir_pass_chain_with(&["good"], "no-such-emitter", false, &opts)
        .expect_err("missing terminal emitter must fail");
    assert_eq!(err.kind, PassPlanErrorKind::TerminalNotFound);
    assert_eq!(err.requested_name, "no-such-emitter");

    // 3. Broken external terminal target (nonzero exit)
    let broken_path = write_executable(
        &emitter_dir,
        "faber-emit-broken",
        "#!/bin/sh\necho 'emitter broke' >&2\nexit 1\n",
    );
    let err = plan_hir_pass_chain_with(&["good"], "broken", false, &opts)
        .expect_err("broken terminal emitter must fail");
    assert_eq!(err.kind, PassPlanErrorKind::TerminalProbeFailed);
    assert_eq!(err.provider.as_ref().map(|p| &p.path), Some(&broken_path));

    // 4. Mixed-tier target (HIR + MIR)
    let mixed_json = format!(
        r#"{{"protocol_version":{PROTOCOL_MAJOR},"target":"mixed","output_extension":"txt","supports_package":true,"supports_build":true,"input_tiers":[{{"tier":"hir","formats":[1]}},{{"tier":"mir","schema_version":{}}}]}}"#,
        faber_cli::emitter_protocol::PACKAGE_MIR_SCHEMA
    );
    install_counting_emitter(&emitter_dir, "mixed", &mixed_json, None, None);
    let err = plan_hir_pass_chain_with(&["good"], "mixed", false, &opts)
        .expect_err("mixed-tier target must fail");
    assert_eq!(err.kind, PassPlanErrorKind::TerminalIncompatible);
    assert!(
        err.actual_contract
            .as_deref()
            .is_some_and(|s| s.contains("hir") && s.contains("mir"))
    );

    // 5. MIR-only, LIR-only, KIR-only, AIR-only targets
    for (name, tier, schema) in [
        ("mir-only", "mir", faber_cli::emitter_protocol::MIR_SCHEMA),
        ("lir-only", "lir", faber_cli::emitter_protocol::LIR_SCHEMA),
        ("kir-only", "kir", faber_cli::emitter_protocol::KIR_SCHEMA),
        ("air-only", "air", faber_cli::emitter_protocol::AIR_SCHEMA),
    ] {
        let json = format!(
            r#"{{"protocol_version":{PROTOCOL_MAJOR},"target":"{name}","output_extension":"out","input_tiers":[{{"tier":"{tier}","schema_version":{schema}}}]}}"#,
        );
        install_counting_emitter(&emitter_dir, name, &json, None, None);
        let err = plan_hir_pass_chain_with(&["good"], name, false, &opts)
            .expect_err("non-HIR terminal must fail");
        assert_eq!(err.kind, PassPlanErrorKind::TerminalIncompatible);
        assert!(
            err.actual_contract
                .as_deref()
                .is_some_and(|s| s.contains(tier)),
            "{name}: {:?}",
            err.actual_contract
        );
    }

    // 6. standalone_air target
    let air_json = format!(
        r#"{{"protocol_version":{PROTOCOL_MAJOR},"target":"stablehlo","output_extension":"mlir","standalone_air":true,"input_tiers":[{{"tier":"air","schema_version":{}}}]}}"#,
        faber_cli::emitter_protocol::AIR_SCHEMA
    );
    install_counting_emitter(&emitter_dir, "stablehlo", &air_json, None, None);
    let err = plan_hir_pass_chain_with(&["good"], "stablehlo", false, &opts)
        .expect_err("standalone_air target must fail");
    assert_eq!(err.kind, PassPlanErrorKind::TerminalIncompatible);
    assert!(
        err.actual_contract
            .as_deref()
            .is_some_and(|s| s.contains("standalone_air=true"))
    );

    // 7. Unsupported canonical format
    install_counting_emitter(
        &emitter_dir,
        "badfmt",
        &single_hir_emitter_caps_json("badfmt", true, Some(99), None),
        None,
        None,
    );
    let err = plan_hir_pass_chain_with(&["good"], "badfmt", false, &opts)
        .expect_err("unsupported canonical format must fail");
    assert_eq!(err.kind, PassPlanErrorKind::TerminalIncompatible);

    // 8. Package mode unsupported on terminal emitter
    install_counting_emitter(
        &emitter_dir,
        "unit-emitter",
        &single_hir_emitter_caps_json("unit-emitter", false, Some(1), None),
        None,
        None,
    );
    let err = plan_hir_pass_chain_with(&["good"], "unit-emitter", true, &opts)
        .expect_err("unit-only terminal emitter must reject package mode");
    assert_eq!(err.kind, PassPlanErrorKind::TerminalIncompatible);
    assert_eq!(
        err.expected_contract.as_deref(),
        Some("supports_package=true")
    );
    assert_eq!(
        err.actual_contract.as_deref(),
        Some("supports_package=false")
    );
}

#[test]
fn linked_in_process_pass_probe_and_refusal() {
    struct LinkedFixture {
        name: &'static str,
        fail: bool,
    }
    impl InProcessPass for LinkedFixture {
        fn name(&self) -> &'static str {
            self.name
        }

        fn capabilities_json(&self) -> Result<String, EmitterError> {
            if self.fail {
                return Err(EmitterError::refusal(
                    69,
                    self.name,
                    "unavailable",
                    "linked_disabled",
                    "pass",
                    "linked pass refused capabilities",
                ));
            }
            Ok(valid_pass_caps_json(self.name, true, true, true))
        }

        fn transform(&self, _request: PassRequest<'_>) -> Result<PassOutput, EmitterError> {
            Ok(PassOutput::Unchanged)
        }
    }

    static OK_PASS: LinkedFixture = LinkedFixture {
        name: "pass-plan-linked-ok-4854",
        fail: false,
    };
    static FAIL_PASS: LinkedFixture = LinkedFixture {
        name: "pass-plan-linked-fail-4854",
        fail: true,
    };

    register_pass(&OK_PASS);
    register_pass(&FAIL_PASS);

    let ok_id = PassProviderIdentity::in_process(OK_PASS.name, in_process_pass_path(OK_PASS.name));
    let caps = probe_pass_capabilities(&ok_id).expect("linked in-process pass probes cleanly");
    assert_eq!(caps.name, OK_PASS.name);
    assert!(caps.is_cache_eligible());

    // Oversized check also applies to linked providers.
    let mut small_limits = ProbeLimits::default();
    small_limits.max_capabilities_bytes = 32;
    let oversized_err = probe_pass_capabilities_with_limits(&ok_id, small_limits)
        .expect_err("oversized linked capabilities must fail");
    assert_eq!(oversized_err.kind, PassProbeErrorKind::OversizedOutput);

    let fail_id =
        PassProviderIdentity::in_process(FAIL_PASS.name, in_process_pass_path(FAIL_PASS.name));
    let fail_err = probe_pass_capabilities(&fail_id).expect_err("linked refusal must fail");
    assert_eq!(fail_err.kind, PassProbeErrorKind::Refusal);
    assert_eq!(fail_err.status, exit_status::UNAVAILABLE);
    assert_eq!(fail_err.refusals.len(), 1);
    assert_eq!(
        fail_err.refusals[0].message,
        "linked pass refused capabilities"
    );

    // Verify discover_pass path resolution in default plan_hir_pass_chain.
    let plan = plan_hir_pass_chain(&[OK_PASS.name, OK_PASS.name], "hir", false)
        .expect("default plan resolves registered in-process pass");
    assert_eq!(plan.len(), 2);
    assert_eq!(plan.providers().len(), 1);
    assert_eq!(plan.probe_count(), 1);
    assert!(plan.providers()[0].identity.in_process);
    assert_eq!(
        faber_emitter_api::get_pass(OK_PASS.name).map(InProcessPass::name),
        Some(OK_PASS.name)
    );
}

#[cfg(unix)]
#[test]
fn pass_name_mismatch_legacy_hir_emitter_and_broken_terminal_variants() {
    let tmp = TempDir::new("extra-variants");
    let pass_dir = tmp.path().join("passes");
    let emitter_dir = tmp.path().join("emitters");

    // 1. Pass name mismatch: binary `faber-pass-alpha` declares `"name":"beta"`.
    let alpha_path = install_counting_pass(
        &pass_dir,
        "alpha",
        &valid_pass_caps_json("beta", false, true, true),
        None,
        None,
    );
    let opts = isolated_options(vec![pass_dir.clone()], vec![emitter_dir.clone()]);
    let err = plan_hir_pass_chain_with(&["alpha"], "hir", false, &opts)
        .expect_err("mismatched pass name must fail");
    assert_eq!(
        err.kind,
        PassPlanErrorKind::PassStage(PassStageFailureKind::ContractMismatch)
    );
    assert_eq!(err.stage_index, Some(0));
    assert_eq!(err.requested_name, "alpha");
    assert_eq!(err.provider.as_ref().map(|p| &p.path), Some(&alpha_path));
    assert_eq!(err.expected_contract.as_deref(), Some("name=alpha"));
    assert_eq!(err.actual_contract.as_deref(), Some("name=beta"));

    // 2. Legacy HIR-only external emitter succeeds and negotiates Legacy wire family.
    install_counting_pass(
        &pass_dir,
        "good",
        &valid_pass_caps_json("good", true, true, true),
        None,
        None,
    );
    install_counting_emitter(
        &emitter_dir,
        "legacy-c",
        &single_hir_emitter_caps_json("legacy-c", true, None, Some(HIR_SCHEMA)),
        None,
        None,
    );
    let plan = plan_hir_pass_chain_with(&["good"], "legacy-c", true, &opts)
        .expect("legacy single-HIR emitter succeeds");
    match plan.terminal() {
        Some(PlannedTerminalTarget::ExternalEmitter { negotiated_hir, .. }) => {
            assert_eq!(negotiated_hir.tier, Tier::Hir);
            assert_eq!(
                negotiated_hir.family,
                faber_cli::emitter_protocol::WireFamily::Legacy
            );
            assert_eq!(negotiated_hir.version, HIR_SCHEMA);
        }
        other => panic!("expected ExternalEmitter, got {other:?}"),
    }

    // 3. Invalid emitter profile combination (package_files_v1 without supports_build).
    let bad_profile_json = format!(
        r#"{{"protocol_version":{PROTOCOL_MAJOR},"target":"badprof","output_extension":"py","supports_package":true,"package_files_v1":true,"input_tiers":[{{"tier":"hir","formats":[1]}}]}}"#
    );
    install_counting_emitter(&emitter_dir, "badprof", &bad_profile_json, None, None);
    let err = plan_hir_pass_chain_with(&["good"], "badprof", true, &opts)
        .expect_err("invalid emitter profile combination must fail");
    assert_eq!(err.kind, PassPlanErrorKind::TerminalIncompatible);

    // 4. Broken terminal emitter: invalid UTF-8 and malformed JSON.
    write_executable(
        &emitter_dir,
        "faber-emit-badutf8",
        "#!/bin/sh\nprintf '\\377\\376'\n",
    );
    let err = plan_hir_pass_chain_with(&["good"], "badutf8", false, &opts)
        .expect_err("invalid UTF-8 terminal emitter must fail");
    assert_eq!(err.kind, PassPlanErrorKind::TerminalProbeFailed);

    write_executable(
        &emitter_dir,
        "faber-emit-badjson",
        "#!/bin/sh\nprintf '{not json'\n",
    );
    let err = plan_hir_pass_chain_with(&["good"], "badjson", false, &opts)
        .expect_err("malformed JSON terminal emitter must fail");
    assert_eq!(err.kind, PassPlanErrorKind::TerminalProbeFailed);
}
