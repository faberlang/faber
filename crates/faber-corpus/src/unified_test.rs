use super::super::manifest::{self, TargetContract};
use super::super::selection::Selectors;
use super::super::unified_targets::{
    BackendHooks, EmitBytesOutcome, ProductionBackends, TargetPrep, classify_text_emit_error,
    direct_macho_isa_supported, invoke_external_plugin, judge_diagnostics_against_contract,
    judge_run_against_contract, prepare_file_output_dir, read_capped_with_overflow,
    view_refusals_for_graph,
};
use super::super::{RefusalClass, SuiteError, single_case};
use super::{UnifiedConfig, UnifiedSummary, exit_code_for_summary, run_manifest};
use clap::Parser;
use radix::module::codegen::Target;
use radix::module::driver::AnalyzedModule;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tempfile::TempDir;

fn must<T>(res: Result<T, SuiteError>, context: &str) -> T {
    res.unwrap_or_else(|err| panic!("{context}: {} (status {})", err.message, err.status))
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("canonical repo root")
}

fn fixture_path(rel: &str) -> PathBuf {
    repo_root().join(rel)
}

fn write_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    fs::write(path, content).expect("write file");
}

/// Write a tiny portable executable script returning `stdout` and exit `code`.
fn write_echo_script(dir: &Path, name: &str, stdout: &str, code: i32) -> PathBuf {
    let path = dir.join(name);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create script parent");
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let escaped = stdout.replace('\'', "'\\''");
        let body = format!("#!/bin/sh\nprintf '%s' '{escaped}'\nexit {code}\n");
        fs::write(&path, body).expect("write script");
        let mut perms = fs::metadata(&path).expect("metadata").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod");
    }
    #[cfg(windows)]
    {
        let _ = stdout;
        let _ = code;
        fs::write(&path, "@echo off\r\nexit /b 0\r\n").expect("write script");
    }
    path
}

pub(super) struct MockBackends {
    script_dir: PathBuf,
    stdout_by_target: BTreeMap<String, String>,
    hir_emitted: RefCell<Vec<String>>,
    isa_emitted: AtomicUsize,
    clif_prepared: AtomicUsize,
    reanalyze_target: Option<String>,
    fail_isa_emit: Option<EmitBytesOutcome>,
    fail_clif_prep: Option<TargetPrep>,
    delegate_clif_to_prod: bool,
    real_external_sources: Option<BTreeMap<(String, String), Vec<u8>>>,
    clif_saw_kernel: Cell<bool>,
    phase_delay: Duration,
    preflight_addresses: RefCell<Vec<usize>>,
}

impl MockBackends {
    pub(super) fn new(script_dir: PathBuf) -> Self {
        Self {
            script_dir,
            stdout_by_target: BTreeMap::new(),
            hir_emitted: RefCell::new(Vec::new()),
            isa_emitted: AtomicUsize::new(0),
            clif_prepared: AtomicUsize::new(0),
            reanalyze_target: None,
            fail_isa_emit: None,
            fail_clif_prep: None,
            delegate_clif_to_prod: false,
            real_external_sources: None,
            clif_saw_kernel: Cell::new(false),
            phase_delay: Duration::ZERO,
            preflight_addresses: RefCell::new(Vec::new()),
        }
    }

    pub(super) fn with_phase_delay(mut self, delay: Duration) -> Self {
        self.phase_delay = delay;
        self
    }

    pub(super) fn preflight_addresses(&self) -> Vec<usize> {
        self.preflight_addresses.borrow().clone()
    }

    fn script_for(&self, target: &str, contract: &TargetContract) -> TargetPrep {
        let stdout = self
            .stdout_by_target
            .get(target)
            .cloned()
            .unwrap_or_else(|| {
                contract
                    .stdout
                    .as_ref()
                    .map(|g| {
                        radix::module::driver::normalize_section_text(&String::from_utf8_lossy(
                            &g.bytes,
                        ))
                    })
                    .unwrap_or_default()
            });
        let script = write_echo_script(&self.script_dir, &format!("run-{target}.sh"), &stdout, 0);
        TargetPrep::Runnable {
            program: script,
            args: Vec::new(),
            env: Vec::new(),
            output_dir: None,
        }
    }
}

impl BackendHooks for MockBackends {
    fn emit_external_hir(
        &self,
        target: &str,
        entry_path: &Path,
        unit: &AnalyzedModule,
        config: &radix::module::driver::Config,
        _widen_host_floats: bool,
        _setup_timeout: Duration,
        _limits: &super::super::isolation::ResourceLimits,
    ) -> EmitBytesOutcome {
        std::thread::sleep(self.phase_delay);
        if let Some(sources) = &self.real_external_sources {
            let name = entry_path
                .file_name()
                .expect("fixture name")
                .to_string_lossy();
            return EmitBytesOutcome::Bytes(
                sources
                    .get(&(name.into_owned(), target.to_owned()))
                    .expect("target source")
                    .clone(),
            );
        }
        self.hir_emitted.borrow_mut().push(target.to_owned());
        if self.reanalyze_target.as_deref() == Some(target) {
            let _ = radix::program::analyze::analyze_package_retaining_library_cache(
                config,
                entry_path,
                &faber_cli_core::package::faber_analysis_seams(),
            );
        }
        assert!(
            !unit.hir.items.is_empty(),
            "shared analyzed HIR must be live for {target}"
        );
        EmitBytesOutcome::Bytes(format!("/* stub {target} */").into_bytes())
    }

    fn build_external(
        &self,
        target: &str,
        _source_bytes: &[u8],
        contract: &TargetContract,
        _work_dir: &Path,
        _limits: &super::super::isolation::ResourceLimits,
    ) -> TargetPrep {
        std::thread::sleep(self.phase_delay);
        if self.real_external_sources.is_some() {
            return ProductionBackends.build_external(
                target,
                _source_bytes,
                contract,
                _work_dir,
                _limits,
            );
        }
        self.script_for(target, contract)
    }

    fn build_external_preflight(
        &self,
        target: &str,
        source: &[u8],
        contract: &TargetContract,
        work_dir: &Path,
        limits: &super::super::isolation::ResourceLimits,
        preflight: Option<&mut super::super::static_preflight::Preflight>,
    ) -> TargetPrep {
        if let Some(checker) = preflight.as_ref() {
            self.preflight_addresses
                .borrow_mut()
                .push(std::ptr::from_ref(&**checker) as usize);
        }
        if self.real_external_sources.is_some() {
            ProductionBackends
                .build_external_preflight(target, source, contract, work_dir, limits, preflight)
        } else {
            self.build_external(target, source, contract, work_dir, limits)
        }
    }

    fn emit_isa_object(
        &self,
        _validated: &radix_mir::ValidatedMir<'_>,
        _setup_timeout: Duration,
        _limits: &super::super::isolation::ResourceLimits,
    ) -> (EmitBytesOutcome, bool) {
        self.isa_emitted.fetch_add(1, Ordering::Relaxed);
        if let Some(outcome) = &self.fail_isa_emit {
            return (outcome.clone(), true);
        }
        (EmitBytesOutcome::Bytes(b"stub-obj".to_vec()), true)
    }

    fn prepare_isa_runnable(
        &self,
        _object_bytes: &[u8],
        _has_main_entry: bool,
        contract: &TargetContract,
        _work_dir: &Path,
        _limits: &super::super::isolation::ResourceLimits,
    ) -> TargetPrep {
        self.script_for("isa", contract)
    }

    fn prepare_clif_jit(
        &self,
        entry_path: &Path,
        lowered: &radix::module::mir::LoweredMirUnit<'_>,
        contract: &TargetContract,
        work_dir: &Path,
        limits: &super::super::isolation::ResourceLimits,
        device: &str,
    ) -> TargetPrep {
        self.clif_prepared.fetch_add(1, Ordering::Relaxed);
        #[cfg(all(feature = "run", feature = "device-runtime"))]
        if faber_cli_core::package::host_bridge::has_reachable_kernels(&lowered.validated, lowered)
        {
            self.clif_saw_kernel.set(true);
        }
        if let Some(prep) = &self.fail_clif_prep {
            return prep.clone();
        }
        if self.delegate_clif_to_prod {
            return ProductionBackends
                .prepare_clif_jit(entry_path, lowered, contract, work_dir, limits, device);
        }
        self.script_for("clif-jit", contract)
    }
}

fn four_targets() -> Vec<String> {
    vec![
        "isa".to_owned(),
        "clif-jit".to_owned(),
        "c".to_owned(),
        "go".to_owned(),
    ]
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mir-clif"))]
#[test]
fn resident_isa_report_counts_execution_once() {
    use super::super::isolation::{CleanupReport, ControlReport, IsolatedRun, JobKey, RunOutcome};

    let work = TempDir::new().expect("work dir");
    let input = work.path().join("main.fab");
    write_file(&input, "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n");
    let manifest = must(manifest::load_single_manifest(&input, &["isa"]), "manifest");
    let entry = &manifest.cases[0];
    let contract = entry.target("isa").expect("isa contract");
    let run = IsolatedRun {
        key: JobKey::new("case", "isa", 1),
        workspace_path: work.path().to_path_buf(),
        outcome: RunOutcome::Exited { code: 0 },
        stdout: Vec::new(),
        stderr: Vec::new(),
        stdout_truncated: false,
        stderr_truncated: false,
        stdout_discarded_bytes: 0,
        stderr_discarded_bytes: 0,
        max_stdout_bytes: 1024,
        max_stderr_bytes: 1024,
        elapsed: Duration::from_millis(80),
        peak_rss_bytes: None,
        controls: ControlReport::default(),
        cleanup: CleanupReport {
            direct_reaped: true,
            group_signaled: true,
            group_empty: true,
            workspace_removed: true,
            cleanup_error: None,
        },
    };
    let mut queued = Vec::new();
    let mut reports = BTreeMap::new();
    super::record_prep(
        entry,
        contract,
        TargetPrep::IsolatedIsa {
            run,
            output_dir: None,
        },
        0,
        125.0,
        &mut queued,
        &mut reports,
    );
    assert!(queued.is_empty());
    let report = reports.get("isa").expect("ISA report");
    assert_eq!(report.status, "pass");
    assert_eq!(report.elapsed_ms, 125.0);
}

#[cfg(unix)]
#[test]
fn successful_build_with_reject_oracle_is_not_queued() {
    use std::os::unix::fs::PermissionsExt;

    let work = TempDir::new().expect("tempdir");
    let input = work.path().join("main.fab");
    write_file(&input, "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n");
    let manifest = must(manifest::load_single_manifest(&input, &["go"]), "manifest");
    let entry = &manifest.cases[0];
    let mut contract = entry.target("go").expect("go contract").clone();
    let sentinel = work.path().join("sentinel");
    let script = work.path().join("run.sh");
    write_file(
        &script,
        "#!/bin/sh\ntouch \"$1\"\necho 'runtime failure' >&2\nexit 7\n",
    );
    fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).expect("chmod");
    let prep = || TargetPrep::Runnable {
        program: script.clone(),
        args: vec![sentinel.to_string_lossy().into_owned()],
        env: Vec::new(),
        output_dir: None,
    };
    contract.reject_tokens = vec!["E1765".to_owned()];
    let mut queued = Vec::new();
    let mut reports = BTreeMap::new();
    super::record_prep(entry, &contract, prep(), 0, 0.0, &mut queued, &mut reports);
    assert!(queued.is_empty());
    let report = reports.get("go").expect("build report");
    assert_eq!((report.status, report.phase), ("fail", "build"));
    assert_eq!(
        report.reason.as_deref(),
        Some("diagnostics oracle expected a rejection, but compilation succeeded")
    );
    assert!(!sentinel.exists());

    contract.reject_tokens.clear();
    contract.exit = manifest::ExitExpectation::NonZero;
    contract.stderr_contains = vec!["runtime failure".to_owned()];
    reports.clear();
    super::record_prep(entry, &contract, prep(), 0, 0.0, &mut queued, &mut reports);
    assert_eq!(queued.len(), 1);
    assert!(reports.is_empty());
    let job = &queued[0].job.payload;
    let output = std::process::Command::new(&job.program)
        .args(&job.args)
        .output()
        .expect("run control");
    assert_eq!(output.status.code(), Some(7));
    let verdict = judge_run_against_contract(
        &contract,
        output.status.code(),
        None,
        &output.stdout,
        &output.stderr,
        None,
        &[],
    );
    assert_eq!(verdict.0, "pass", "{verdict:?}");
    assert!(sentinel.exists());
}

#[test]
fn single_analysis_and_shared_mir_across_four_targets() {
    let input = fixture_path(
        "corpus/behavior/bounded-cord-methods/bounded-cord-textus-split-widens-to-textus/main.fab",
    );
    let work = TempDir::new().expect("tempdir");
    let clean_path = work.path().join("clean.fab");
    write_file(
        &clean_path,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {\n    console.out ⇇ \"2\\n\"\n}\n\n+++ text stdout\n2\n",
    );
    let targets = four_targets();
    let target_refs: Vec<&str> = targets.iter().map(String::as_str).collect();
    let manifest = must(
        manifest::load_single_manifest(&clean_path, &target_refs),
        "manifest",
    );
    let hooks = MockBackends::new(work.path().join("scripts"));
    let cfg = UnifiedConfig::new(targets.len(), work.path().join("work"));

    let report = run_manifest(&manifest, &cfg, &hooks);
    assert_eq!(report.cases.len(), 1);
    let case = &report.cases[0];
    assert_eq!(case.frontend_analyses, 1, "must analyze entry exactly once");
    assert_eq!(
        case.shared_mir_lowerings, 1,
        "must lower one shared native MIR for isa + clif-jit"
    );
    assert_eq!(
        case.dispatched_reanalyses, 0,
        "no dispatched branch may re-analyze"
    );
    assert_eq!(hooks.isa_emitted.load(Ordering::Relaxed), 1);
    assert_eq!(hooks.clif_prepared.load(Ordering::Relaxed), 1);
    assert_eq!(hooks.hir_emitted.borrow().len(), 2);

    // Every target executed through `ResidentSupervisor` + `IsolatedCommandBackend` and passed.
    for target in &targets {
        let row = case.target(target).expect("target row");
        assert_eq!(row.status, "pass", "{target}: {row:?}");
        assert_eq!(row.reanalyses, 0);
        assert!(row.controls.is_some(), "{target} must carry ControlReport");
        assert!(row.cleanup.is_some(), "{target} must carry CleanupReport");
        // Verify oracle parity against the ordinary `single_case` loader.
        let ordinary = must(single_case(&clean_path, target), "ordinary single_case");
        assert_eq!(ordinary.id, case.case_id);
    }

    // Also verify the real Latin fixture keeps its target-specific `[case.targets.c]` oracle intact.
    let la_manifest = must(
        manifest::load_single_manifest(&input, &target_refs),
        "la manifest",
    );
    let la_hooks = MockBackends::new(work.path().join("la-scripts"));
    let la_report = run_manifest(
        &la_manifest,
        &UnifiedConfig::new(targets.len(), work.path().join("la-work")),
        &la_hooks,
    );
    let la_case = &la_report.cases[0];
    assert_eq!(la_case.frontend_analyses, 1);
    assert_eq!(la_case.shared_mir_lowerings, 1);
    assert_eq!(la_case.dispatched_reanalyses, 0);
    for t in ["isa", "clif-jit", "go"] {
        assert_eq!(la_case.target(t).expect(t).status, "pass");
    }
    let la_c = la_case.target("c").expect("c");
    assert_eq!(
        la_c.status, "fail",
        "c oracle E1765 must not pass on exit 0"
    );
}

#[test]
fn byte_view_refuses_c_and_go_while_native_qualifies() {
    let input =
        fixture_path("corpus/behavior/byte-slice-view/byte-view-endian-tensor-roundtrip/main.fab");
    let targets = four_targets();
    let target_refs: Vec<&str> = targets.iter().map(String::as_str).collect();
    let manifest = must(
        manifest::load_single_manifest(&input, &target_refs),
        "manifest",
    );
    let work = TempDir::new().expect("tempdir");
    let hooks = MockBackends::new(work.path().join("scripts"));
    let cfg = UnifiedConfig::new(targets.len(), work.path().join("work"));

    let report = run_manifest(&manifest, &cfg, &hooks);
    let case = &report.cases[0];
    assert_eq!(case.frontend_analyses, 1);
    assert_eq!(case.shared_mir_lowerings, 1);
    assert_eq!(case.dispatched_reanalyses, 0);
    assert!(
        hooks.hir_emitted.borrow().is_empty(),
        "C and Go must be refused at qualify before emitter dispatch"
    );

    let c_row = case.target("c").expect("c row");
    assert_eq!(c_row.status, "refused");
    assert_eq!(c_row.phase, "qualify");
    assert!(
        c_row.diagnostics.as_deref().unwrap_or("").contains("E1256"),
        "expected E1256 for c, got {c_row:?}"
    );
    let go_row = case.target("go").expect("go row");
    assert_eq!(go_row.status, "refused");
    assert_eq!(go_row.phase, "qualify");
    assert!(
        go_row
            .diagnostics
            .as_deref()
            .unwrap_or("")
            .contains("E1256"),
        "expected E1256 for go, got {go_row:?}"
    );

    assert_eq!(case.target("isa").expect("isa").status, "pass");
    assert_eq!(case.target("clif-jit").expect("clif-jit").status, "pass");
}

#[test]
fn tensor_view_refuses_c_and_go_while_native_qualifies() {
    let input =
        fixture_path("corpus/behavior/tensor/tensor-window-copy-into-writes-the-base/main.fab");
    let targets = four_targets();
    let target_refs: Vec<&str> = targets.iter().map(String::as_str).collect();
    let manifest = must(
        manifest::load_single_manifest(&input, &target_refs),
        "manifest",
    );
    let work = TempDir::new().expect("tempdir");
    let hooks = MockBackends::new(work.path().join("scripts"));
    let cfg = UnifiedConfig::new(targets.len(), work.path().join("work"));

    let report = run_manifest(&manifest, &cfg, &hooks);
    let case = &report.cases[0];
    assert_eq!(case.frontend_analyses, 1);
    assert_eq!(case.shared_mir_lowerings, 1);
    assert_eq!(case.dispatched_reanalyses, 0);
    assert!(hooks.hir_emitted.borrow().is_empty());

    for target in ["c", "go"] {
        let row = case.target(target).expect("row");
        assert_eq!(row.status, "refused", "{target}: {row:?}");
        assert_eq!(row.phase, "qualify");
        assert!(
            row.diagnostics.as_deref().unwrap_or("").contains("E1847"),
            "expected E1847 for {target}, got {row:?}"
        );
    }
    assert_eq!(case.target("isa").expect("isa").status, "pass");
    assert_eq!(case.target("clif-jit").expect("clif-jit").status, "pass");
}

#[test]
fn localized_generic_policy_qualifies_without_reanalysis() {
    let cases = [
        "corpus/behavior/ordina-key/sort-method-direction-policy-forward/main.fab",
        "corpus/behavior/ordina-key/sort-method-direction-policy-forward-la/main.fab",
        "corpus/behavior/generic-params/policy-generic-head-via-en/main.fab",
    ];
    for rel in cases {
        let input = fixture_path(rel);
        let targets = four_targets();
        let target_refs: Vec<&str> = targets.iter().map(String::as_str).collect();
        let manifest = must(
            manifest::load_single_manifest(&input, &target_refs),
            "manifest",
        );
        let work = TempDir::new().expect("tempdir");
        let hooks = MockBackends::new(work.path().join("scripts"));
        let cfg = UnifiedConfig::new(targets.len(), work.path().join("work"));

        let report = run_manifest(&manifest, &cfg, &hooks);
        let case = &report.cases[0];
        assert_eq!(case.frontend_analyses, 1, "{rel}: expected 1 analysis");
        assert_eq!(
            case.shared_mir_lowerings, 1,
            "{rel}: expected 1 shared native MIR"
        );
        assert_eq!(
            case.dispatched_reanalyses, 0,
            "{rel}: expected 0 reanalyses"
        );
        assert_eq!(
            case.target("clif-jit").expect("clif-jit").status,
            "pass",
            "{rel}: {:?}",
            case.target("clif-jit")
        );
        assert_eq!(
            case.target("isa").expect("isa").status,
            "pass",
            "{rel}: {:?}",
            case.target("isa")
        );
    }
}

#[test]
fn real_kernel_fixture_shares_mir_and_routes_to_clif_device_bridge() {
    let input = fixture_path(
        "corpus/behavior/reduction-thread/a-returned-sum-and-extremum-is-the-kernels-scalar-result/main.fab",
    );
    let targets = four_targets();
    let target_refs: Vec<&str> = targets.iter().map(String::as_str).collect();
    let manifest = must(
        manifest::load_single_manifest(&input, &target_refs),
        "manifest",
    );
    let work = TempDir::new().expect("tempdir");
    let mut hooks = MockBackends::new(work.path().join("scripts"));
    hooks.delegate_clif_to_prod = true;
    let cfg = UnifiedConfig::new(targets.len(), work.path().join("work"));

    let report = run_manifest(&manifest, &cfg, &hooks);
    let case = &report.cases[0];
    assert_eq!(case.frontend_analyses, 1);
    assert_eq!(case.shared_mir_lowerings, 1);
    assert_eq!(case.dispatched_reanalyses, 0);
    #[cfg(all(feature = "run", feature = "device-runtime"))]
    assert!(
        hooks.clif_saw_kernel.get(),
        "kernel fixture must take the reachable-kernel bridge path"
    );

    let clif = case.target("clif-jit").expect("clif-jit");
    // In multithreaded `cargo test`, `ProductionBackends` compiles via `emit_jit_with_device`
    // and safely refuses in-process fork execution rather than causing UB. Under a single-
    // threaded process it executes the kernel image and passes.
    assert!(
        clif.status == "pass"
            || (clif.status == "refused"
                && clif
                    .diagnostics
                    .as_deref()
                    .unwrap_or("")
                    .contains("single-threaded")),
        "unexpected clif-jit kernel outcome: {clif:?}"
    );
    assert_eq!(case.target("isa").expect("isa").status, "pass");
}

#[test]
fn shared_native_refusal_leaves_external_c_and_go_intact() {
    let work = TempDir::new().expect("tempdir");
    let input = work.path().join("clean.fab");
    write_file(
        &input,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {\n    console.out ⇇ \"2\\n\"\n}\n\n+++ text stdout\n2\n",
    );
    let targets = four_targets();
    let target_refs: Vec<&str> = targets.iter().map(String::as_str).collect();
    let manifest = must(
        manifest::load_single_manifest(&input, &target_refs),
        "manifest",
    );
    let mut hooks = MockBackends::new(work.path().join("scripts"));
    hooks.fail_isa_emit = Some(EmitBytesOutcome::Refused {
        class: RefusalClass::NotYet,
        diagnostics: "error[CODEGEN001:isa_op_unsupported_not_yet]: simulated refusal".to_owned(),
    });
    hooks.fail_clif_prep = Some(TargetPrep::Refused {
        phase: "jit",
        class: RefusalClass::Never,
        diagnostics: "error[ENGINE001:refused]: simulated native decline".to_owned(),
    });
    let cfg = UnifiedConfig::new(targets.len(), work.path().join("work"));

    let report = run_manifest(&manifest, &cfg, &hooks);
    let case = &report.cases[0];
    assert_eq!(case.frontend_analyses, 1);
    assert_eq!(case.dispatched_reanalyses, 0);

    // External C and Go ran completely intact and passed.
    assert_eq!(case.target("c").expect("c").status, "pass");
    assert_eq!(case.target("go").expect("go").status, "pass");

    // Native declines stayed exact without redirecting to C or Go.
    let isa = case.target("isa").expect("isa");
    assert_eq!(isa.status, "refused");
    assert_eq!(isa.refusal_class, Some(RefusalClass::NotYet));
    let clif = case.target("clif-jit").expect("clif-jit");
    assert_eq!(clif.status, "refused");
    assert_eq!(clif.refusal_class, Some(RefusalClass::Never));
}

#[test]
fn expected_negative_and_target_specific_diagnostic_oracles() {
    let dir = TempDir::new().expect("suite dir");
    write_file(
        &dir.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\n",
    );
    write_file(
        &dir.path().join("cases/neg.fab"),
        "+++ toml\nlocale = \"en\"\ndiagnostics = [\"E0877\"]\n\n+++ faber\nmain {\n    let signed x ← \"oops\"\n}\n",
    );
    write_file(
        &dir.path().join("cases/view-pin.fab"),
        r#"+++ toml
locale = "en"

[case.targets.c]
diagnostics = ["E1256"]

+++ faber
import from "norma:console"

main {
    let list<b8> raw ← |01 02 03 04|
    let tensor<u16, [1]> little ← raw.slice<size 2>(0) ↦ tensor<u16, [1]> via le
    console.out ⇇ "§\n"(little[[0]])
}

+++ text stdout
513
"#,
    );

    let targets = four_targets();
    let target_refs: Vec<&str> = targets.iter().map(String::as_str).collect();
    let manifest = must(
        manifest::load_suite_manifest(dir.path(), &target_refs, &Selectors::default()),
        "suite manifest",
    );
    let work = TempDir::new().expect("work dir");
    let hooks = MockBackends::new(work.path().join("scripts"));
    let cfg = UnifiedConfig::new(targets.len(), work.path().join("work"));
    let report = run_manifest(&manifest, &cfg, &hooks);

    let neg = report
        .cases
        .iter()
        .find(|c| c.case_id.contains("neg"))
        .expect("neg case");
    assert_eq!(neg.frontend_analyses, 1);
    assert_eq!(neg.shared_mir_lowerings, 0);
    assert_eq!(neg.dispatched_reanalyses, 0);
    for target in ["isa", "clif-jit", "c", "go"] {
        let row = neg.target(target).expect("row");
        assert_eq!(row.status, "refused", "{target}: {row:?}");
        assert_eq!(row.phase, "analyze");
        assert_eq!(
            row.refusal_class,
            Some(RefusalClass::Designed),
            "{target}: {row:?}"
        );
    }

    let view = report
        .cases
        .iter()
        .find(|c| c.case_id.contains("view-pin"))
        .expect("view-pin case");
    assert_eq!(view.frontend_analyses, 1);
    assert_eq!(view.dispatched_reanalyses, 0);
    let c_row = view.target("c").expect("c row");
    assert_eq!(c_row.status, "refused");
    assert_eq!(c_row.refusal_class, Some(RefusalClass::Designed));
    let go_row = view.target("go").expect("go row");
    assert_eq!(go_row.status, "refused");
    assert_eq!(go_row.refusal_class, Some(RefusalClass::Never));
}

#[test]
fn reanalysis_inside_dispatched_branch_fails_closed() {
    let input = fixture_path(
        "corpus/behavior/bounded-cord-methods/bounded-cord-textus-split-widens-to-textus/main.fab",
    );
    let targets = vec!["c".to_owned(), "go".to_owned()];
    let target_refs: Vec<&str> = targets.iter().map(String::as_str).collect();
    let manifest = must(
        manifest::load_single_manifest(&input, &target_refs),
        "manifest",
    );
    let work = TempDir::new().expect("work dir");
    let mut hooks = MockBackends::new(work.path().join("scripts"));
    hooks.reanalyze_target = Some("c".to_owned());
    let cfg = UnifiedConfig::new(targets.len(), work.path().join("work"));

    let report = run_manifest(&manifest, &cfg, &hooks);
    let case = &report.cases[0];
    assert_eq!(case.frontend_analyses, 1);
    assert!(case.dispatched_reanalyses >= 1);
    let c_row = case.target("c").expect("c row");
    assert_eq!(c_row.status, "fail");
    assert_eq!(c_row.phase, "reanalysis");
    assert_eq!(case.target("go").expect("go row").status, "pass");
}

#[test]
fn cross_platform_isa_refusal_path_never_panics_or_falls_back() {
    let work = TempDir::new().expect("work dir");
    let input = fixture_path(
        "corpus/behavior/bounded-cord-methods/bounded-cord-textus-split-widens-to-textus/main.fab",
    );
    let manifest = must(manifest::load_single_manifest(&input, &["isa"]), "manifest");
    let contract = manifest.cases[0].target("isa").expect("isa contract");
    let prep = ProductionBackends.prepare_isa_runnable(
        b"not-an-object",
        true,
        contract,
        work.path(),
        &super::super::isolation::ResourceLimits::default(),
    );
    match prep {
        TargetPrep::Refused {
            phase, diagnostics, ..
        } => {
            if !direct_macho_isa_supported() {
                assert_eq!(phase, "load");
                assert!(diagnostics.contains("macOS arm64"));
            }
        }
        TargetPrep::Failed { phase, .. } => {
            assert_eq!(phase, "link");
        }
        other => panic!("invalid ISA bytes must refuse or fail, never run: {other:?}"),
    }
}

#[test]
fn all_not_applicable_skips_frontend_analysis() {
    let dir = TempDir::new().expect("suite dir");
    write_file(
        &dir.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\n",
    );
    write_file(
        &dir.path().join("cases/only-test.fab"),
        "+++ faber test\ntest \"noop\" { }\n",
    );
    let targets = vec!["isa".to_owned(), "c".to_owned(), "go".to_owned()];
    let target_refs: Vec<&str> = targets.iter().map(String::as_str).collect();
    let manifest = must(
        manifest::load_suite_manifest(dir.path(), &target_refs, &Selectors::default()),
        "manifest",
    );
    let work = TempDir::new().expect("work dir");
    let hooks = MockBackends::new(work.path().join("scripts"));
    let cfg = UnifiedConfig::new(targets.len(), work.path().join("work"));
    let report = run_manifest(&manifest, &cfg, &hooks);
    let case = &report.cases[0];
    assert_eq!(case.frontend_analyses, 0);
    assert_eq!(case.shared_mir_lowerings, 0);
    assert_eq!(case.dispatched_reanalyses, 0);
    for t in ["isa", "c", "go"] {
        assert_eq!(case.target(t).expect("row").status, "not-applicable");
    }
}

#[test]
fn real_c_and_go_build_and_execute_via_supervisor_when_tools_present() {
    let input = fixture_path(
        "corpus/behavior/bounded-cord-methods/bounded-cord-textus-split-widens-to-textus/main.fab",
    );
    let work = TempDir::new().expect("work dir");
    let manifest = must(
        manifest::load_single_manifest(&input, &["c", "go"]),
        "manifest",
    );
    let c_contract = manifest.cases[0].target("c").expect("c");
    let go_contract = manifest.cases[0].target("go").expect("go");
    let limits = super::super::isolation::ResourceLimits::default();

    let c_prep = ProductionBackends.build_external(
        "c",
        b"#include <stdio.h>\nint main(void){ puts(\"2\"); return 0; }\n",
        c_contract,
        work.path(),
        &limits,
    );
    let go_prep = ProductionBackends.build_external(
        "go",
        b"package main\nimport \"fmt\"\nfunc main(){ fmt.Println(\"2\") }\n",
        go_contract,
        work.path(),
        &limits,
    );

    if let TargetPrep::Runnable { program, args, .. } = c_prep {
        let mut cmd = std::process::Command::new(program);
        cmd.args(args);
        let run = super::super::isolation::run_isolated(
            work.path(),
            &super::super::isolation::JobKey::new("smoke", "c", 1),
            &limits,
            &mut cmd,
        )
        .expect("run c");
        assert_eq!(
            run.outcome,
            super::super::isolation::RunOutcome::Exited { code: 0 }
        );
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "2");
    }
    if let TargetPrep::Runnable { program, args, .. } = go_prep {
        let mut cmd = std::process::Command::new(program);
        cmd.args(args);
        let run = super::super::isolation::run_isolated(
            work.path(),
            &super::super::isolation::JobKey::new("smoke", "go", 1),
            &limits,
            &mut cmd,
        )
        .expect("run go");
        assert_eq!(
            run.outcome,
            super::super::isolation::RunOutcome::Exited { code: 0 }
        );
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "2");
    }
}

#[test]
fn cli_unified_flags_are_strictly_opt_in() {
    #[derive(Parser)]
    struct Wrapper {
        #[command(flatten)]
        args: faber_cli_core::cli::CorpusRunArgs,
    }

    let default = Wrapper::try_parse_from(["corpus"]).expect("default parse");
    assert!(!default.args.unified);
    assert!(!default.args.static_preflight);
    assert!(Wrapper::try_parse_from(["corpus", "--static-preflight"]).is_err());
    assert!(
        Wrapper::try_parse_from(["corpus", "--static-preflight-helper", "/tmp/helper"]).is_err()
    );
    let static_opt_in = Wrapper::try_parse_from([
        "corpus",
        "--unified",
        "--static-preflight",
        "--static-preflight-helper",
        "/tmp/helper",
    ])
    .expect("preflight parse");
    assert!(static_opt_in.args.static_preflight);
    assert_eq!(
        static_opt_in.args.static_preflight_helper.as_deref(),
        Some(Path::new("/tmp/helper"))
    );
    assert!(default.args.targets.is_empty());

    let opt_in = Wrapper::try_parse_from([
        "corpus",
        "--unified",
        "--targets",
        "clif-jit,c",
        "corpus/behavior",
    ])
    .expect("unified parse");
    assert!(opt_in.args.unified);
    assert_eq!(opt_in.args.targets, vec!["clif-jit", "c"]);
    assert_eq!(
        opt_in.args.input.as_deref(),
        Some(Path::new("corpus/behavior"))
    );

    // Ensure `--unified` without `--targets` never greedily swallows the positional input.
    let no_targets =
        Wrapper::try_parse_from(["corpus", "--unified", "corpus/behavior"]).expect("parse");
    assert!(no_targets.args.unified);
    assert!(no_targets.args.targets.is_empty());
    assert_eq!(
        no_targets.args.input.as_deref(),
        Some(Path::new("corpus/behavior"))
    );
}

#[test]
fn view_refusals_preserve_owning_file_and_target_independence() {
    let input =
        fixture_path("corpus/behavior/byte-slice-view/byte-view-endian-tensor-roundtrip/main.fab");
    let cfg = faber_cli_core::package::product_locale_base().with_target(Target::HirFhir);
    let graph = radix::program::analyze::analyze_package(
        &cfg,
        &input,
        &faber_cli_core::package::faber_analysis_seams(),
    )
    .expect("analyze");
    assert!(view_refusals_for_graph(&graph, Target::MirClif).is_ok());
    let (_, c_err) = view_refusals_for_graph(&graph, Target::HirC).expect_err("c must refuse");
    assert!(c_err.contains("E1256"));
    assert!(c_err.contains("main.fab"));
    let (_, go_err) = view_refusals_for_graph(&graph, Target::HirGo).expect_err("go must refuse");
    assert!(go_err.contains("E1256"));
    assert!(go_err.contains("main.fab"));
}

#[test]
fn exit_code_for_summary_fails_when_any_target_fails() {
    let mut summary = UnifiedSummary::default();
    summary.passed = 3;
    assert_eq!(exit_code_for_summary(&summary), 0);

    summary.refused_designed = 1;
    assert_eq!(exit_code_for_summary(&summary), 0);

    summary.failed = 1;
    assert_ne!(exit_code_for_summary(&summary), 0);
}

#[test]
fn file_oracle_directories_are_isolated_per_target() {
    let dir = TempDir::new().expect("suite dir");
    let digest = handroll::sha256_hex(b"good-bytes");
    write_file(
        &dir.path().join("corpus.toml"),
        "version = 1\ncases_dir = \"cases\"\n",
    );
    write_file(
        &dir.path().join("cases/out/case.toml"),
        &format!(
            "version = 1\ninput = \"main.fab\"\nargs = [\"{{file:out.bin}}\"]\n\n[expect]\nfiles = [{{ path = \"out.bin\", sha256 = \"{digest}\" }}]\n"
        ),
    );
    write_file(
        &dir.path().join("cases/out/main.fab"),
        "+++ faber\nmain { }\n",
    );
    let targets = four_targets();
    let target_refs: Vec<&str> = targets.iter().map(String::as_str).collect();
    let manifest = must(
        manifest::load_suite_manifest(dir.path(), &target_refs, &Selectors::default()),
        "manifest",
    );
    let case = &manifest.cases[0];
    let work = TempDir::new().expect("work dir");
    let mut dirs = std::collections::BTreeSet::new();
    for target in &targets {
        let contract = case.target(target).expect("contract");
        let out_dir = prepare_file_output_dir(contract, work.path())
            .expect("prepare dir")
            .expect("must allocate dir");
        assert!(
            dirs.insert(out_dir.clone()),
            "target {target} reused output dir {}",
            out_dir.display()
        );
    }

    // Write matching bytes in c's directory and conflicting bytes in go's directory.
    let c_contract = case.target("c").expect("c");
    let go_contract = case.target("go").expect("go");
    let c_dir = prepare_file_output_dir(c_contract, work.path())
        .unwrap()
        .unwrap();
    let go_dir = prepare_file_output_dir(go_contract, work.path())
        .unwrap()
        .unwrap();
    fs::write(c_dir.join("out.bin"), b"good-bytes").expect("write c file");
    fs::write(go_dir.join("out.bin"), b"bad-bytes").expect("write go file");

    let (c_status, _, _) =
        judge_run_against_contract(c_contract, Some(0), None, b"", b"", Some(&c_dir), &[]);
    let (go_status, _, go_reason) =
        judge_run_against_contract(go_contract, Some(0), None, b"", b"", Some(&go_dir), &[]);
    assert_eq!(c_status, "pass");
    assert_eq!(go_status, "fail");
    assert!(go_reason.unwrap_or_default().contains("SHA-256 mismatch"));
}

#[test]
fn host_only_clif_jit_uses_emit_jit_route_not_linked_object() {
    let work = TempDir::new().expect("work dir");
    let input = work.path().join("host.fab");
    write_file(
        &input,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {\n    console.out ⇇ \"ok\\n\"\n}\n\n+++ text stdout\nok\n",
    );
    let targets = vec!["clif-jit".to_owned()];
    let manifest = must(
        manifest::load_single_manifest(&input, &["clif-jit"]),
        "manifest",
    );
    let mut hooks = MockBackends::new(work.path().join("scripts"));
    hooks.delegate_clif_to_prod = true;
    let work_dir = work.path().join("work");
    let cfg = UnifiedConfig::new(targets.len(), work_dir.clone());
    let report = run_manifest(&manifest, &cfg, &hooks);
    let case = &report.cases[0];
    assert_eq!(case.frontend_analyses, 1);
    assert_eq!(case.shared_mir_lowerings, 1);
    assert_eq!(case.dispatched_reanalyses, 0);
    // Must NEVER silently substitute a linked object executable (`build-clif`).
    assert!(
        !work_dir.join("case-0000/build-clif").exists(),
        "clif-jit must never fall back to linked object code"
    );
    let row = case.target("clif-jit").expect("clif-jit row");
    assert!(
        row.status == "pass"
            || (row.status == "refused"
                && row
                    .diagnostics
                    .as_deref()
                    .unwrap_or("")
                    .contains("single-threaded")),
        "unexpected host-only clif-jit outcome: {row:?}"
    );
}

#[cfg(unix)]
#[test]
fn invoke_external_plugin_drains_concurrently_and_times_out() {
    use std::os::unix::fs::PermissionsExt;
    let dir = TempDir::new().expect("plugin dir");
    let write_plugin = |name: &str, body: &str| {
        let path = dir.path().join(name);
        fs::write(&path, format!("#!/bin/sh\n{body}\n")).expect("write plugin");
        let mut perms = fs::metadata(&path).expect("meta").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod");
        path
    };

    // 1. Plugin emits >128 KiB before reading stdin (would deadlock without concurrent draining).
    let chatty = write_plugin(
        "faber-emit-chatty",
        "yes 'abcdefghij' | head -c 131072\ncat >/dev/null\n",
    );
    let mut limits = super::super::isolation::ResourceLimits::default();
    limits.max_stdout_bytes = 256 * 1024;
    limits.max_stderr_bytes = 64 * 1024;
    let large_stdin = vec![b'x'; 128 * 1024];
    match invoke_external_plugin(
        &chatty,
        "chatty",
        &large_stdin,
        &[],
        Duration::from_secs(5),
        &limits,
    ) {
        EmitBytesOutcome::Bytes(bytes) => assert_eq!(bytes.len(), 131_072),
        other => panic!("expected chatty plugin success without deadlock, got {other:?}"),
    }

    // 2. Plugin exceeds max_stdout_bytes: must fail with explicit overflow report.
    limits.max_stdout_bytes = 1024;
    match invoke_external_plugin(
        &chatty,
        "chatty",
        b"in",
        &[],
        Duration::from_secs(5),
        &limits,
    ) {
        EmitBytesOutcome::Failed(msg) => assert!(msg.contains("overflow"), "{msg}"),
        other => panic!("expected overflow failure, got {other:?}"),
    }

    // 3. Plugin sleeps past timeout: must terminate promptly and report timeout.
    let slow = write_plugin("faber-emit-slow", "sleep 10\n");
    match invoke_external_plugin(&slow, "slow", b"", &[], Duration::from_millis(150), &limits) {
        EmitBytesOutcome::Failed(msg) => assert!(msg.contains("timed out"), "{msg}"),
        other => panic!("expected timeout failure, got {other:?}"),
    }
}

#[test]
fn read_capped_with_overflow_reports_stdout_and_stderr_overflow() {
    let dir = TempDir::new().expect("tempdir");
    let exact = dir.path().join("exact.out");
    fs::write(&exact, b"12345").expect("write exact");
    let (bytes, overflow) = read_capped_with_overflow(&exact, 5, "stdout");
    assert_eq!(bytes, b"12345");
    assert!(overflow.is_none());

    let over = dir.path().join("over.out");
    fs::write(&over, b"1234567").expect("write over");
    let (bytes, overflow) = read_capped_with_overflow(&over, 5, "stdout");
    assert_eq!(bytes, b"12345");
    let msg = overflow.expect("must report stdout overflow");
    assert!(msg.contains("stdout overflow"), "{msg}");
    assert!(msg.contains("2 discarded"), "{msg}");

    let err_over = dir.path().join("over.err");
    fs::write(&err_over, b"abcdef").expect("write err over");
    let (_, err_overflow) = read_capped_with_overflow(&err_over, 5, "stderr");
    let err_msg = err_overflow.expect("must report stderr overflow");
    assert!(err_msg.contains("stderr overflow"), "{err_msg}");

    // Ensure overflow fails even if the truncated prefix matches the oracle.
    let input = dir.path().join("ok.fab");
    write_file(&input, "+++ faber\nmain { }\n\n+++ text stdout\n12345\n");
    let manifest = must(manifest::load_single_manifest(&input, &["c"]), "manifest");
    let contract = manifest.cases[0].target("c").expect("c");
    let (status, _, reason) =
        judge_run_against_contract(contract, Some(0), None, b"12345", b"", None, &[msg]);
    assert_eq!(status, "fail");
    assert!(reason.unwrap_or_default().contains("overflow"));
}

#[test]
fn go_build_resolves_faber_rt_module_via_go_mod_replace() {
    if std::process::Command::new("go")
        .arg("version")
        .output()
        .is_err()
    {
        return;
    }
    let work = TempDir::new().expect("tempdir");
    let input = work.path().join("rt_smoke.fab");
    write_file(&input, "+++ faber\nmain { }\n\n+++ text stdout\nverum\n");
    let manifest = must(manifest::load_single_manifest(&input, &["go"]), "manifest");
    let go_contract = manifest.cases[0].target("go").expect("go");
    let limits = super::super::isolation::ResourceLimits::default();

    let src = b"package main\n\nimport (\n\t\"fmt\"\n\trt \"faber/rt\"\n)\n\nfunc main() {\n\tfmt.Println(rt.DisplayVerum(true))\n}\n";
    let prep = ProductionBackends.build_external("go", src, go_contract, work.path(), &limits);
    match prep {
        TargetPrep::Runnable { program, args, .. } => {
            let mut cmd = std::process::Command::new(program);
            cmd.args(args);
            let run = super::super::isolation::run_isolated(
                work.path(),
                &super::super::isolation::JobKey::new("smoke-rt", "go", 1),
                &limits,
                &mut cmd,
            )
            .expect("run go rt binary");
            assert_eq!(
                run.outcome,
                super::super::isolation::RunOutcome::Exited { code: 0 }
            );
            assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "verum");
        }
        other => {
            panic!("expected go build with faber/rt to produce runnable binary, got {other:?}")
        }
    }

    let go_mod = fs::read_to_string(work.path().join("build-go/go.mod")).expect("read go.mod");
    assert!(
        go_mod.contains("require faber/rt v0.0.0"),
        "go.mod must require faber/rt: {go_mod}"
    );
    assert!(
        go_mod.contains("replace faber/rt => "),
        "go.mod must replace faber/rt: {go_mod}"
    );
}

#[test]
fn json_refusals_classify_and_judge_identically_to_external_judge() {
    let json_not_yet = r#"{"kind":"refusal","category":"not_yet","issue":"c_target_unsupported_not_yet","target":"c","shape":"c_target_unsupported_not_yet","message":"unsupported on target c: unsupported optional payload (byte 297)"}"#;
    match classify_text_emit_error(json_not_yet) {
        EmitBytesOutcome::Refused { class, diagnostics } => {
            assert_eq!(class, RefusalClass::NotYet);
            assert_eq!(diagnostics, json_not_yet);
        }
        other => panic!("expected NotYet refusal for JSON not_yet record, got {other:?}"),
    }

    let json_unsupported_never = r#"{"kind":"refusal","category":"unsupported","issue":"c_target_unsupported","target":"c","shape":"c_target_unsupported","message":"unsupported on target c"}"#;
    match classify_text_emit_error(json_unsupported_never) {
        EmitBytesOutcome::Refused { class, .. } => assert_eq!(class, RefusalClass::Never),
        other => panic!("expected Never refusal for JSON unsupported record, got {other:?}"),
    }

    let json_unsupported_not_yet = r#"{"kind":"refusal","category":"unsupported","issue":"c_target_unsupported_not_yet","target":"c","shape":"c_target_unsupported_not_yet","message":"not yet"}"#;
    match classify_text_emit_error(json_unsupported_not_yet) {
        EmitBytesOutcome::Refused { class, .. } => assert_eq!(class, RefusalClass::NotYet),
        other => panic!("expected NotYet refusal for _not_yet unsupported record, got {other:?}"),
    }

    // Non-capability refusal categories (usage, build, etc.) must remain failures.
    let json_usage = r#"{"kind":"refusal","category":"usage","issue":"c_usage_error","target":"c","shape":"cli","message":"bad flag"}"#;
    match classify_text_emit_error(json_usage) {
        EmitBytesOutcome::Failed(_) => {}
        other => panic!("expected Failed for usage refusal category, got {other:?}"),
    }

    let dir = TempDir::new().expect("tempdir");
    let e1765_path = dir.path().join("e1765.fab");
    write_file(
        &e1765_path,
        "+++ toml\nlocale = \"en\"\n\n[case.targets.c]\ndiagnostics = [\"E1765\"]\n\n+++ faber\nmain { }\n",
    );
    let e1765_manifest = must(
        manifest::load_single_manifest(&e1765_path, &["c"]),
        "manifest",
    );
    let e1765_contract = e1765_manifest.cases[0].target("c").expect("c");

    // Raw JSON capability refusal not named in reject_tokens => refused (NotYet), matching external_judge.
    let (status, class, reason, phase) = judge_diagnostics_against_contract(
        e1765_contract,
        json_not_yet,
        Some(RefusalClass::NotYet),
        "emit",
    );
    assert_eq!(status, "refused");
    assert_eq!(class, Some(RefusalClass::NotYet));
    assert_eq!(phase, "emit");
    assert!(
        reason
            .as_deref()
            .unwrap_or("")
            .contains("c_target_unsupported_not_yet"),
        "unexpected reason: {reason:?}"
    );

    // Same case when reject_tokens explicitly names the issue => refused (Designed).
    let mut named_contract = e1765_contract.clone();
    named_contract.reject_tokens = vec!["c_target_unsupported_not_yet".to_owned()];
    let (status, class, reason, phase) = judge_diagnostics_against_contract(
        &named_contract,
        json_not_yet,
        Some(RefusalClass::NotYet),
        "emit",
    );
    assert_eq!(status, "refused");
    assert_eq!(class, Some(RefusalClass::Designed));
    assert_eq!(reason, None);
    assert_eq!(phase, "emit");

    // Empty reject_tokens with raw JSON capability refusal => refused (NotYet).
    let mut empty_contract = e1765_contract.clone();
    empty_contract.reject_tokens.clear();
    let (status, class, _, phase) =
        judge_diagnostics_against_contract(&empty_contract, json_not_yet, None, "emit");
    assert_eq!(status, "refused");
    assert_eq!(class, Some(RefusalClass::NotYet));
    assert_eq!(phase, "emit");

    // Non-capability refusal with default_class=None stays fail.
    let (status, class, reason, _) =
        judge_diagnostics_against_contract(e1765_contract, json_usage, None, "emit");
    assert_eq!(status, "fail");
    assert_eq!(class, None);
    assert!(
        reason
            .as_deref()
            .unwrap_or("")
            .contains("reject diagnostic token(s) missing: E1765"),
        "unexpected reason: {reason:?}"
    );

    // Caller-supplied default_class preserves Refused when none of reject_tokens matched.
    let (status, class, _, _) = judge_diagnostics_against_contract(
        e1765_contract,
        "go runtime unavailable",
        Some(RefusalClass::Never),
        "build",
    );
    assert_eq!(status, "refused");
    assert_eq!(class, Some(RefusalClass::Never));

    // Partial match on reject_tokens still fails for the missing token even with default_class
    // or an unrelated JSON capability refusal present in diagnostics.
    let pair_path = dir.path().join("pair.fab");
    write_file(
        &pair_path,
        "+++ toml\nlocale = \"en\"\n\n[case.targets.c]\ndiagnostics = [\"E1765\", \"E9999\"]\n\n+++ faber\nmain { }\n",
    );
    let pair_manifest = must(
        manifest::load_single_manifest(&pair_path, &["c"]),
        "manifest",
    );
    let pair_contract = pair_manifest.cases[0].target("c").expect("c");
    let (status, class, reason, _) = judge_diagnostics_against_contract(
        pair_contract,
        "error[E1765]: partial diagnostic",
        Some(RefusalClass::Never),
        "build",
    );
    assert_eq!(status, "fail");
    assert_eq!(class, None);
    assert!(
        reason
            .as_deref()
            .unwrap_or("")
            .contains("reject diagnostic token(s) missing: E9999"),
        "unexpected reason: {reason:?}"
    );

    let mixed_diag = format!("error[E1765]: partial diagnostic\n{json_not_yet}\n");
    let (status, class, reason, _) = judge_diagnostics_against_contract(
        pair_contract,
        &mixed_diag,
        Some(RefusalClass::NotYet),
        "emit",
    );
    assert_eq!(status, "fail");
    assert_eq!(class, None);
    assert!(
        reason
            .as_deref()
            .unwrap_or("")
            .contains("reject diagnostic token(s) missing: E9999"),
        "unexpected reason: {reason:?}"
    );
}

#[cfg(unix)]
#[test]
fn unified_cache_provider_uses_pch_retries_and_reuses_go_path() {
    const PROBE: &str = "FABER_UNIFIED_CACHE_PROBE";
    if std::env::var_os(PROBE).is_none() {
        let dir = TempDir::new().expect("tempdir");
        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "unified::unified_test::unified_cache_provider_uses_pch_retries_and_reuses_go_path",
            ])
            .env(PROBE, dir.path())
            .env("CC", dir.path().join("fake-cc"))
            .env_remove("FABER_C_RUNTIME_DIR")
            .env_remove("FABER_GO_RUNTIME_DIR")
            .output()
            .expect("run isolated test");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    fn root() -> PathBuf {
        PathBuf::from(std::env::var_os(PROBE).expect("probe path"))
    }
    fn c_cache(
        _: &Path,
        _: &mut dyn FnMut(&mut std::process::Command) -> Option<(bool, Vec<u8>, Vec<u8>)>,
    ) -> Option<(PathBuf, Option<PathBuf>)> {
        let dir = root().join("cached-c");
        Some((dir.clone(), Some(dir.join("faber.h"))))
    }
    fn invalidate(_: &Path, _: &Path) {
        fs::write(root().join("invalidated"), "yes").expect("invalidation marker");
    }
    fn go_cache() -> Option<PathBuf> {
        Some(root().join("go-runtime/digest"))
    }
    faber_cli_core::runtime_cache::register(faber_cli_core::runtime_cache::RuntimeCache {
        c: c_cache,
        invalidate_c: invalidate,
        go: go_cache,
        rust_norma: |_| None,
    });
    let root = root();
    fs::create_dir_all(root.join("cached-c")).expect("cache dir");
    fs::write(root.join("cached-c/faber.h"), "/* header */").expect("header");
    fs::write(root.join("cached-c/faber.h.gch"), "stale").expect("stale PCH");
    let compiler = root.join("fake-cc");
    let script = format!(
        "#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{}'; case \" $* \" in *' -include '*) [ \"$(cat '{}')\" = yes ] || exit 1;; esac\nexit 0\n",
        root.join("cc.log").display(),
        root.join("allow-pch").display()
    );
    write_file(&compiler, &script);
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(&compiler, fs::Permissions::from_mode(0o755)).expect("chmod");
    let input = root.join("test.fab");
    write_file(&input, "+++ faber\nmain { }\n\n+++ text stdout\n\n");
    let manifest = must(manifest::load_single_manifest(&input, &["c"]), "manifest");
    let contract = manifest.cases[0].target("c").expect("c contract");
    let limits = super::super::isolation::ResourceLimits::default();
    fs::write(root.join("allow-pch"), "yes").expect("allow PCH");
    let success = root.join("success");
    fs::create_dir(&success).expect("success workspace");
    let prep = ProductionBackends.build_external(
        "c",
        b"#include \"faber.h\"\nint main(void) { return 0; }\n",
        contract,
        &success,
        &limits,
    );
    assert!(matches!(prep, TargetPrep::Runnable { .. }), "{prep:?}");
    let log = fs::read_to_string(root.join("cc.log")).expect("compiler log");
    assert_eq!(log.lines().count(), 1);
    assert!(log.contains("-include"));
    assert!(!root.join("invalidated").exists());
    fs::write(root.join("cc.log"), "").expect("clear log");
    fs::write(root.join("allow-pch"), "no").expect("reject PCH");
    let prep = ProductionBackends.build_external(
        "c",
        b"#include \"faber.h\"\nint main(void) { return 0; }\n",
        contract,
        &root,
        &limits,
    );
    assert!(matches!(prep, TargetPrep::Runnable { .. }), "{prep:?}");
    let log = fs::read_to_string(root.join("cc.log")).expect("compiler log");
    let lines: Vec<_> = log.lines().collect();
    assert_eq!(lines.len(), 2);
    assert!(lines[0].contains("-include"));
    assert!(!lines[1].contains("-include"));
    assert!(lines[1].contains("include-no-pch"));
    assert!(!root.join("build-c/include-no-pch/faber.h.gch").exists());
    assert!(root.join("invalidated").exists());
    let selected = super::super::unified_targets::resolve_unified_go_runtime().expect("go cache");
    assert_eq!(selected, go_cache().expect("provider cache"));
    let go_mod = super::super::unified_targets::format_go_mod(Some(&selected));
    assert!(go_mod.contains(&root.join("go-runtime/digest").display().to_string()));
}

#[cfg(unix)]
#[test]
fn static_preflight_skips_only_rejected_go_builds() {
    const PROBE: &str = "FABER_STATIC_PREFLIGHT_PROBE";
    if std::env::var_os(PROBE).is_none() {
        let dir = TempDir::new().expect("tempdir");
        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "unified::unified_test::static_preflight_skips_only_rejected_go_builds",
            ])
            .env(PROBE, dir.path())
            .env("PATH", dir.path())
            .env("FABER_GO_RUNTIME_DIR", dir.path().join("runtime"))
            .output()
            .expect("run isolated test");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    use std::os::unix::fs::PermissionsExt;
    let root = PathBuf::from(std::env::var_os(PROBE).expect("probe path"));
    let runtime = root.join("runtime");
    write_file(&runtime.join("go.mod"), "module faber/rt\n\ngo 1.22\n");
    let go = root.join("go");
    write_file(
        &go,
        &format!(
            "#!/bin/sh\nif [ \"$1\" = env ]; then printf '%s\\n' '{{\"GOVERSION\":\"go1.22.1\",\"GOOS\":\"linux\",\"GOARCH\":\"amd64\",\"GOWORK\":\"\",\"GOTOOLCHAIN\":\"auto\",\"GOEXPERIMENT\":\"\"}}'; else printf 'build\\n' >> '{}'; exit 1; fi\n",
            root.join("build.log").display()
        ),
    );
    fs::set_permissions(&go, fs::Permissions::from_mode(0o755)).expect("chmod go");
    let helper = root.join("helper");
    write_file(
        &helper,
        "#!/bin/sh\nread line; printf '%s\\n' '{\"version\":1,\"id\":\"1\",\"status\":\"identity\",\"diagnostic\":\"\",\"identity\":{\"go_version\":\"go1.22.1\"}}'\nread line; printf '%s\\n' '{\"version\":1,\"id\":\"2\",\"status\":\"rejected\",\"diagnostic\":\"source error\"}'\nread line; printf '%s\\n' '{\"version\":1,\"id\":\"3\",\"status\":\"accepted\",\"diagnostic\":\"\"}'\n",
    );
    fs::set_permissions(&helper, fs::Permissions::from_mode(0o755)).expect("chmod helper");
    let input = root.join("test.fab");
    write_file(&input, "+++ faber\nmain { }\n");
    let manifest = must(manifest::load_single_manifest(&input, &["go"]), "manifest");
    let contract = manifest.cases[0].target("go").expect("go contract");
    let limits = super::super::isolation::ResourceLimits::default();
    let mut preflight = super::super::static_preflight::Preflight::new(&helper);
    let build = |preflight: Option<&mut super::super::static_preflight::Preflight>| {
        ProductionBackends.build_external_preflight(
            "go",
            b"package main\nfunc main() {}\n",
            contract,
            &root,
            &limits,
            preflight,
        )
    };
    assert!(matches!(
        build(Some(&mut preflight)),
        TargetPrep::Failed { .. }
    ));
    assert!(
        !root.join("build.log").exists(),
        "rejection must avoid go build"
    );
    assert!(matches!(
        build(Some(&mut preflight)),
        TargetPrep::Failed { .. }
    ));
    assert!(matches!(build(None), TargetPrep::Failed { .. }));
    let mut pinned = contract.clone();
    pinned.reject_tokens.push("E0001".to_owned());
    assert!(matches!(
        ProductionBackends.build_external_preflight(
            "go",
            b"package main\nfunc main() {}\n",
            &pinned,
            &root,
            &limits,
            Some(&mut preflight)
        ),
        TargetPrep::Failed { .. }
    ));
    drop(preflight);
    let mut missing = super::super::static_preflight::Preflight::new(&root.join("missing"));
    assert!(matches!(
        build(Some(&mut missing)),
        TargetPrep::Failed { .. }
    ));
    drop(missing);
    for (name, tail) in [("crash", "exit 1"), ("timeout", "exec /bin/sleep 5")] {
        let path = root.join(name);
        write_file(
            &path,
            &format!(
                "#!/bin/sh\nread line; printf '%s\\n' '{{\"version\":1,\"id\":\"1\",\"status\":\"identity\",\"diagnostic\":\"\",\"identity\":{{\"go_version\":\"go1.22.1\"}}}}'\nread line; {tail}\n"
            ),
        );
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod helper");
        let mut failing = super::super::static_preflight::Preflight::new(&path);
        let mut fast_contract = contract.clone();
        fast_contract.setup_timeout = Duration::from_millis(100);
        assert!(matches!(
            ProductionBackends.build_external_preflight(
                "go",
                b"package main\nfunc main() {}\n",
                &fast_contract,
                &root,
                &limits,
                Some(&mut failing)
            ),
            TargetPrep::Failed { .. }
        ));
    }
    assert_eq!(
        fs::read_to_string(root.join("build.log"))
            .expect("build log")
            .lines()
            .count(),
        6
    );
}

#[cfg(unix)]
#[test]
fn static_preflight_skips_only_rejected_c_builds() {
    const PROBE: &str = "FABER_STATIC_C_PREFLIGHT_PROBE";
    if std::env::var_os(PROBE).is_none() {
        let dir = TempDir::new().expect("tempdir");
        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "unified::unified_test::static_preflight_skips_only_rejected_c_builds",
            ])
            .env(PROBE, dir.path())
            .env("CC", dir.path().join("fake-clang"))
            .env_remove("FABER_C_RUNTIME_DIR")
            .output()
            .expect("run isolated test");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    use std::os::unix::fs::PermissionsExt;
    fn root() -> PathBuf {
        PathBuf::from(std::env::var_os(PROBE).expect("probe path"))
    }
    fn c_cache(
        _: &Path,
        _: &mut dyn FnMut(&mut std::process::Command) -> Option<(bool, Vec<u8>, Vec<u8>)>,
    ) -> Option<(PathBuf, Option<PathBuf>)> {
        let dir = root().join("include");
        Some((dir.clone(), Some(dir.join("faber.h"))))
    }
    fn invalidate(_: &Path, _: &Path) {}
    fn go_cache() -> Option<PathBuf> {
        None
    }
    faber_cli_core::runtime_cache::register(faber_cli_core::runtime_cache::RuntimeCache {
        c: c_cache,
        invalidate_c: invalidate,
        go: go_cache,
        rust_norma: |_| None,
    });
    let root = root();
    write_file(&root.join("include/faber.h"), "/* header */");
    write_file(&root.join("include/faber.h.pch"), "PCH");
    fs::create_dir_all(root.join("resource")).expect("resource");
    fs::create_dir_all(root.join("sdk")).expect("sdk");
    let cc = root.join("fake-clang");
    write_file(
        &cc,
        &format!(
            "#!/bin/sh\ncase \"$1\" in\n--version) printf '%s\\n' 'clang version test';;\n-###) printf '%s\\n' '\"clang\" \"-cc1\" \"-triple\" \"test-triple\" \"-isysroot\" \"{}\"' >&2;;\n-print-resource-dir) printf '%s\\n' '{}';;\n*) printf 'build\\n' >> '{}'; exit 1;;\nesac\n",
            root.join("sdk").display(),
            root.join("resource").display(),
            root.join("build.log").display()
        ),
    );
    fs::set_permissions(&cc, fs::Permissions::from_mode(0o755)).expect("chmod clang");
    let helper = root.join("helper");
    write_file(
        &helper,
        "#!/bin/sh\nread line; printf '%s\\n' '{\"version\":1,\"id\":\"1\",\"status\":\"identity\",\"diagnostic\":\"\",\"identity\":{\"clang_version\":\"clang version test\",\"clang_target\":\"test-triple\"}}'\nread line; printf '%s\\n' '{\"version\":1,\"id\":\"2\",\"status\":\"rejected\",\"diagnostic\":\"source error\"}'\nread line; printf '%s\\n' '{\"version\":1,\"id\":\"3\",\"status\":\"accepted\",\"diagnostic\":\"\"}'\n",
    );
    fs::set_permissions(&helper, fs::Permissions::from_mode(0o755)).expect("chmod helper");
    let input = root.join("test.fab");
    write_file(&input, "+++ faber\nmain { }\n");
    let manifest = must(manifest::load_single_manifest(&input, &["c"]), "manifest");
    let contract = manifest.cases[0].target("c").expect("c contract");
    let limits = super::super::isolation::ResourceLimits::default();
    let mut preflight = super::super::static_preflight::Preflight::new(&helper);
    let build = |preflight: Option<&mut super::super::static_preflight::Preflight>| {
        ProductionBackends.build_external_preflight(
            "c",
            b"#include \"faber.h\"\nint main(void) { return 0; }\n",
            contract,
            &root,
            &limits,
            preflight,
        )
    };
    assert!(matches!(
        build(Some(&mut preflight)),
        TargetPrep::Failed { .. }
    ));
    assert!(
        !root.join("build.log").exists(),
        "rejection must avoid clang"
    );
    assert!(matches!(
        build(Some(&mut preflight)),
        TargetPrep::Failed { .. }
    ));
    assert!(
        root.join("build.log").exists(),
        "acceptance must invoke clang"
    );
    let before = fs::read_to_string(root.join("build.log"))
        .expect("build log")
        .lines()
        .count();
    write_file(&root.join("include/faber.h.pch"), "changed PCH");
    assert!(matches!(
        build(Some(&mut preflight)),
        TargetPrep::Failed { .. }
    ));
    let after = fs::read_to_string(root.join("build.log"))
        .expect("build log")
        .lines()
        .count();
    assert!(after > before, "stale PCH must use ordinary build");
}

/// Real resident checker and real compiler integration. Only the emitted bytes are controlled,
/// so both valid and deliberately invalid generated sources exercise the production build path.
#[cfg(unix)]
#[test]
fn real_static_preflight_preserves_c_go_verdicts_across_cases() {
    const PROBE: &str = "FABER_REAL_PREFLIGHT_PROBE";
    if std::env::var_os(PROBE).is_none() {
        let query = |arg: &str| -> Option<String> {
            let output = std::process::Command::new("llvm-config")
                .arg(arg)
                .output()
                .ok()?;
            output
                .status
                .success()
                .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        };
        let (Some(bin), Some(include), Some(lib)) =
            (query("--bindir"), query("--includedir"), query("--libdir"))
        else {
            eprintln!("real preflight regression skipped: llvm-config is unavailable");
            return;
        };
        if std::process::Command::new("go")
            .arg("version")
            .output()
            .is_err()
        {
            eprintln!("real preflight regression skipped: Go is unavailable");
            return;
        }
        let root = TempDir::new().expect("temporary test root");
        let helper = root.path().join("corpus-preflight");
        let output = std::process::Command::new("go")
            .args(["build", "-o"])
            .arg(&helper)
            .arg(".")
            .current_dir(repo_root().join("tools/corpus-preflight"))
            .env("CGO_ENABLED", "1")
            .env("CGO_CFLAGS", format!("-I{include}"))
            .env("CGO_LDFLAGS", format!("-L{lib} -Wl,-rpath,{lib} -lclang"))
            .env("GOWORK", "off")
            .output()
            .expect("build actual helper");
        assert!(
            output.status.success(),
            "helper build: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let clang = Path::new(&bin).join("clang");
        assert!(
            clang.is_file(),
            "matching clang unavailable: {}",
            clang.display()
        );
        let go_env = std::process::Command::new("go")
            .args(["env", "GOROOT"])
            .output()
            .expect("resolve Go toolchain");
        assert!(go_env.status.success());
        let go = PathBuf::from(String::from_utf8_lossy(&go_env.stdout).trim()).join("bin/go");
        assert!(go.is_file(), "Go executable unavailable");
        let wrappers = root.path().join("wrappers");
        fs::create_dir_all(&wrappers).expect("wrapper directory");
        let shell_path =
            |path: &Path| format!("'{}'", path.display().to_string().replace('\'', "'\\''"));
        let cc_wrapper = wrappers.join("clang");
        let go_wrapper = wrappers.join("go");
        write_file(
            &cc_wrapper,
            &format!(
                "#!/bin/sh\nif [ \"$1\" = -O0 ]; then printf '%s\\n' \"$*\" >> \"${{{PROBE}}}/c-builds.log\"; fi\nexec {} \"$@\"\n",
                shell_path(&clang)
            ),
        );
        write_file(
            &go_wrapper,
            &format!(
                "#!/bin/sh\nif [ \"$1\" = build ]; then pwd >> \"${{{PROBE}}}/go-builds.log\"; fi\nexec {} \"$@\"\n",
                shell_path(&go)
            ),
        );
        use std::os::unix::fs::PermissionsExt;
        for path in [&cc_wrapper, &go_wrapper] {
            fs::set_permissions(path, fs::Permissions::from_mode(0o755))
                .expect("chmod compiler wrapper");
        }
        let mut paths = vec![wrappers];
        paths.extend(std::env::split_paths(
            &std::env::var_os("PATH").unwrap_or_default(),
        ));
        let include_dir = root.path().join("include");
        fs::create_dir_all(&include_dir).expect("include dir");
        let source_dir = repo_root().join("emitters-rs/c/runtime/c");
        for entry in fs::read_dir(source_dir).expect("C runtime") {
            let entry = entry.expect("runtime entry");
            let path = entry.path();
            if path.is_file()
                && matches!(
                    path.extension().and_then(|ext| ext.to_str()),
                    Some("h" | "inc")
                )
            {
                fs::copy(&path, include_dir.join(entry.file_name())).expect("copy runtime header");
            }
        }
        let output = std::process::Command::new(&clang)
            .args(["-O0", "-pthread", "-I"])
            .arg(&include_dir)
            .args(["-x", "c-header"])
            .arg(include_dir.join("faber.h"))
            .arg("-o")
            .arg(include_dir.join("faber.h.pch"))
            .output()
            .expect("prepare real PCH");
        assert!(
            output.status.success(),
            "PCH: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "unified::unified_test::real_static_preflight_preserves_c_go_verdicts_across_cases",
            ])
            .env(PROBE, root.path())
            .env("CC", cc_wrapper)
            .env("PATH", std::env::join_paths(paths).expect("test PATH"))
            .env(
                "FABER_GO_RUNTIME_DIR",
                repo_root().join("emitters-rs/go/runtime"),
            )
            .env_remove("FABER_C_RUNTIME_DIR")
            .env("GOWORK", "off")
            .env("GOPROXY", "off")
            .output()
            .expect("run isolated parity test");
        assert!(
            output.status.success(),
            "parity test: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    fn c_cache(
        _: &Path,
        _: &mut dyn FnMut(&mut std::process::Command) -> Option<(bool, Vec<u8>, Vec<u8>)>,
    ) -> Option<(PathBuf, Option<PathBuf>)> {
        let include = PathBuf::from(std::env::var_os(PROBE)?).join("include");
        Some((include.clone(), Some(include.join("faber.h"))))
    }
    fn invalidate(_: &Path, _: &Path) {}
    fn go_cache() -> Option<PathBuf> {
        None
    }
    faber_cli_core::runtime_cache::register(faber_cli_core::runtime_cache::RuntimeCache {
        c: c_cache,
        invalidate_c: invalidate,
        go: go_cache,
        rust_norma: |_| None,
    });
    let root = PathBuf::from(std::env::var_os(PROBE).expect("probe root"));
    let suite = root.join("suite");
    write_file(
        &suite.join("corpus.toml"),
        "version = 1\ncases_dir = 'cases'\n",
    );
    let names = [
        "01-valid.fab",
        "02-errors.fab",
        "03-valid.fab",
        "04-unavailable.fab",
    ];
    for name in names {
        write_file(&suite.join("cases").join(name), "+++ faber\nmain { }\n");
    }
    let targets = ["c", "go", "clif-jit"];
    let manifest = must(
        manifest::load_suite_manifest(&suite, &targets, &Selectors::default()),
        "manifest",
    );
    assert_eq!(manifest.cases.len(), 4);
    let mut sources = BTreeMap::new();
    for name in names {
        let invalid = name == "02-errors.fab";
        let c = if invalid {
            "#include \"faber.h\"\nint main(void) { return missing_value; }\n"
        } else {
            "#include \"faber.h\"\nint main(void) { return 0; }\n"
        };
        let go = if name == "04-unavailable.fab" {
            "package main\nimport _ \"example.invalid/missing\"\nfunc main() {}\n"
        } else if invalid {
            "package main\nfunc main() { _ = missing_value }\n"
        } else {
            "package main\nfunc main() {}\n"
        };
        sources.insert((name.to_owned(), "c".to_owned()), c.as_bytes().to_vec());
        sources.insert((name.to_owned(), "go".to_owned()), go.as_bytes().to_vec());
    }
    let mut hooks = MockBackends::new(root.join("scripts"));
    hooks.real_external_sources = Some(sources);
    hooks.delegate_clif_to_prod = true;
    let run = |name: &str, helper: Option<PathBuf>| {
        let mut cfg = UnifiedConfig::new(targets.len(), root.join(name));
        cfg.static_preflight_helper = helper;
        run_manifest(&manifest, &cfg, &hooks)
    };
    let ordinary = run("ordinary", None);
    let enabled = run("enabled", Some(root.join("corpus-preflight")));
    let fallback = run("fallback", Some(root.join("missing-helper")));
    for index in 0..4 {
        for target in targets {
            let baseline = ordinary.cases[index]
                .target(target)
                .expect("ordinary target");
            let checked = enabled.cases[index].target(target).expect("checked target");
            let missing = fallback.cases[index]
                .target(target)
                .expect("fallback target");
            assert_eq!(
                (checked.status, checked.refusal_class),
                (baseline.status, baseline.refusal_class),
                "{index} {target}: {checked:?}"
            );
            assert_eq!(
                (missing.status, missing.refusal_class),
                (baseline.status, baseline.refusal_class),
                "{index} {target}: {missing:?}"
            );
            assert_eq!(checked.reanalyses, 0, "{index} {target}");
            if target != "clif-jit" {
                let expected = if index == 1 {
                    "rejected:"
                } else if index == 3 && target == "go" {
                    "unavailable:"
                } else {
                    "accepted:"
                };
                assert!(
                    checked
                        .preflight_note
                        .as_deref()
                        .unwrap_or("")
                        .starts_with(expected),
                    "real helper did not {expected}: {checked:?}"
                );
                assert!(
                    missing
                        .preflight_note
                        .as_deref()
                        .unwrap_or("")
                        .starts_with("unavailable:"),
                    "missing-helper fallback: {missing:?}"
                );
                assert_eq!(
                    baseline.status,
                    if index == 1 || (index == 3 && target == "go") {
                        "fail"
                    } else {
                        "pass"
                    }
                );
            }
        }
        assert_eq!(enabled.cases[index].dispatched_reanalyses, 0);
        assert_eq!(ordinary.cases[index].dispatched_reanalyses, 0);
        assert_eq!(fallback.cases[index].dispatched_reanalyses, 0);
    }
    for (log, suffix) in [("c-builds.log", "build-c"), ("go-builds.log", "build-go")] {
        let log = fs::read_to_string(root.join(log)).expect("compiler invocation log");
        let contains = |mode: &str, index: usize| {
            log.lines()
                .any(|line| line.contains(&format!("/{mode}/case-{index:04}/{suffix}")))
        };
        assert!(
            contains("ordinary", 1),
            "baseline error must invoke compiler: {log}"
        );
        assert!(
            !contains("enabled", 1),
            "real rejection must skip compiler: {log}"
        );
        for index in [0, 2, 3] {
            assert!(
                contains("enabled", index),
                "acceptance/unavailability must invoke compiler: {log}"
            );
        }
        assert!(
            contains("fallback", 1),
            "missing-helper fallback must invoke compiler: {log}"
        );
    }
}
