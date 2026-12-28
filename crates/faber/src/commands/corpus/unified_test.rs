use super::super::manifest::{self, TargetContract};
use super::super::selection::Selectors;
use super::super::unified_targets::{
    BackendHooks, EmitBytesOutcome, ProductionBackends, TargetPrep, direct_macho_isa_supported,
    view_refusals_for_graph,
};
use super::super::{RefusalClass, SuiteError, single_case};
use super::{UnifiedConfig, run_manifest};
use clap::Parser;
use radix::module::codegen::Target;
use radix::module::driver::AnalyzedModule;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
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

struct MockBackends {
    script_dir: PathBuf,
    stdout_by_target: BTreeMap<String, String>,
    hir_emitted: RefCell<Vec<String>>,
    isa_emitted: AtomicUsize,
    clif_prepared: AtomicUsize,
    reanalyze_target: Option<String>,
    fail_isa_emit: Option<EmitBytesOutcome>,
    fail_clif_prep: Option<TargetPrep>,
    delegate_clif_to_prod: bool,
    clif_saw_kernel: Cell<bool>,
}

impl MockBackends {
    fn new(script_dir: PathBuf) -> Self {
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
            clif_saw_kernel: Cell::new(false),
        }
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
    ) -> EmitBytesOutcome {
        self.hir_emitted.borrow_mut().push(target.to_owned());
        if self.reanalyze_target.as_deref() == Some(target) {
            let _ = radix::program::analyze::analyze_package_retaining_library_cache(
                config,
                entry_path,
                &faber_cli::package::faber_analysis_seams(),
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
        self.script_for(target, contract)
    }

    fn emit_isa_object(
        &self,
        _validated: &radix_mir::ValidatedMir<'_>,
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
        if faber_cli::package::host_bridge::has_reachable_kernels(&lowered.validated, lowered) {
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
    let prep =
        ProductionBackends.prepare_isa_runnable(b"not-an-object", true, contract, work.path());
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
        args: crate::cli::CorpusRunArgs,
    }

    let default = Wrapper::try_parse_from(["corpus"]).expect("default parse");
    assert!(!default.args.unified);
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
    let cfg = faber_cli::package::product_locale_base().with_target(Target::HirFhir);
    let graph = radix::program::analyze::analyze_package(
        &cfg,
        &input,
        &faber_cli::package::faber_analysis_seams(),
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
