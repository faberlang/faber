//! Focused tests for shared test execution, worker scaling, retries, shared JIT reuse,
//! host-only kernel refusal, and device-runtime CPU session execution.

use crate::package;
use crate::test_execution::{
    UnitJitSession, execute_unit_cases, resolve_parallel_cpu_workers,
    run_unit_cases_with_shared_jit,
};
use crate::test_report::{RunMetadata, result_key};
use crate::test_selection::TestRunOptions;
use proba::{CaseOutcome, ProbaModifierView, TestCase};
use radix::module::driver::Config;
use radix::module::hir::DefId;
use radix::module::lexer::Span;
use radix::module::mir::MirFunctionId;
use std::cell::{Cell, RefCell};
use std::convert::Infallible;
use std::fs;
use std::num::NonZeroU32;
use std::path::Path;
use std::rc::Rc;
use std::sync::{Mutex, MutexGuard, PoisonError};

// WHY: `run_attempts_parallel` reaps via `waitpid(-1, WNOHANG)`, which can steal child statuses
// from sibling tests if multiple `jobs > 1` tests run concurrently in the same test binary.
static FORK_TEST_SERIAL: Mutex<()> = Mutex::new(());

fn lock_fork_tests() -> MutexGuard<'static, ()> {
    FORK_TEST_SERIAL
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

fn make_case(def_id: u32, name: &str, modifiers: Vec<ProbaModifierView>) -> TestCase {
    TestCase {
        def_id: DefId(def_id),
        name: name.to_owned(),
        suite_path: String::new(),
        span: Span::new(0, 1),
        modifiers,
    }
}

struct RecordingSession {
    freed: Rc<Cell<usize>>,
    refusal: Option<String>,
}

impl UnitJitSession for RecordingSession {
    fn run_case(&self, _function: MirFunctionId) -> Infallible {
        if let Some(reason) = &self.refusal {
            return crate::package::run_image_or_refuse(|| Err(reason.clone()));
        }
        std::process::exit(0);
    }

    unsafe fn free_memory(self) {
        self.freed.set(self.freed.get() + 1);
    }
}

#[test]
fn resolve_parallel_cpu_workers_scales_and_respects_override() {
    let explicit = NonZeroU32::new(7);
    assert_eq!(resolve_parallel_cpu_workers(explicit, 4, 18), explicit);
    assert_eq!(resolve_parallel_cpu_workers(None, 0, 18), None);
    assert_eq!(resolve_parallel_cpu_workers(None, 1, 18), None);
    assert_eq!(
        resolve_parallel_cpu_workers(None, 4, 18),
        NonZeroU32::new(2)
    );
    assert_eq!(
        resolve_parallel_cpu_workers(None, 12, 18),
        NonZeroU32::new(1)
    );
    assert_eq!(
        resolve_parallel_cpu_workers(None, usize::MAX, 18),
        NonZeroU32::new(1)
    );
}

#[test]
fn shared_jit_plans_only_runnable_cases_with_attempt_counts_and_frees_once() {
    let _fork_guard = lock_fork_tests();
    let unit_path = Path::new("unit.proba");
    let cases = vec![
        make_case(1, "single", vec![]),
        make_case(2, "repeated", vec![ProbaModifierView::Repeat(3)]),
        make_case(3, "skipped", vec![ProbaModifierView::Skip("later".into())]),
        make_case(4, "invalid_flaky", vec![ProbaModifierView::Flaky(2)]),
        make_case(5, "unmapped", vec![]),
    ];
    let planned_seen = RefCell::new(Vec::new());
    let freed = Rc::new(Cell::new(0));
    let mut metadata = RunMetadata::default();
    let options = TestRunOptions {
        jobs: 2,
        ..TestRunOptions::default()
    };

    let report = run_unit_cases_with_shared_jit(
        unit_path,
        &cases,
        &options,
        false,
        |case| match case.def_id.0 {
            5 => None,
            id => Some(MirFunctionId(id)),
        },
        |planned| {
            planned_seen.borrow_mut().extend_from_slice(planned);
            RecordingSession {
                freed: Rc::clone(&freed),
                refusal: None,
            }
        },
        &mut metadata,
    );

    assert_eq!(
        *planned_seen.borrow(),
        vec![(MirFunctionId(1), 1), (MirFunctionId(2), 3)],
        "skipped, planned-failed, and unmapped cases must not enter shared JIT planning"
    );
    assert_eq!(
        freed.get(),
        1,
        "shared JIT memory must be released exactly once after children exit"
    );
    assert_eq!(report.results.len(), 5, "{report:?}");
    assert!(matches!(report.results[0].outcome, CaseOutcome::Passed));
    assert!(matches!(report.results[1].outcome, CaseOutcome::Passed));
    assert!(matches!(
        report.results[2].outcome,
        CaseOutcome::Skipped { .. }
    ));
    assert!(matches!(
        report.results[3].outcome,
        CaseOutcome::Failed { .. }
    ));
    assert!(
        matches!(&report.results[4].outcome, CaseOutcome::Blocked { reason } if reason.contains("no lowered MIR function")),
        "{:?}",
        report.results[4]
    );
}

#[test]
fn execute_unit_cases_matches_serial_and_parallel_for_refusal_and_unmapped_cases() {
    let _fork_guard = lock_fork_tests();
    let unit_path = Path::new("refusal.proba");
    let cases = vec![
        make_case(1, "refused", vec![]),
        make_case(2, "unmapped", vec![]),
        make_case(3, "skipped", vec![ProbaModifierView::Skip("skip".into())]),
        make_case(4, "repeated_refused", vec![ProbaModifierView::Repeat(2)]),
    ];
    let refusal = "device kernels require device-runtime".to_owned();
    let run_with_jobs = |jobs| {
        let mut metadata = RunMetadata::default();
        let options = TestRunOptions {
            jobs,
            ..TestRunOptions::default()
        };
        let report = execute_unit_cases(
            unit_path,
            &cases,
            &options,
            false,
            |case| match case.def_id.0 {
                2 => None,
                id => Some(MirFunctionId(id)),
            },
            |_function| crate::package::run_image_or_refuse(|| Err(refusal.clone())),
            &mut metadata,
        );
        report.results
    };

    let serial = run_with_jobs(1);
    let parallel = run_with_jobs(2);
    assert_eq!(serial, parallel);
    assert!(
        matches!(&serial[0].outcome, CaseOutcome::Blocked { reason } if reason.contains("device kernels require device-runtime")),
        "{:?}",
        serial[0]
    );
    assert!(
        matches!(&serial[1].outcome, CaseOutcome::Blocked { reason } if reason.contains("no lowered MIR function")),
        "{:?}",
        serial[1]
    );
    assert!(matches!(serial[2].outcome, CaseOutcome::Skipped { .. }));
    assert!(
        matches!(&serial[3].outcome, CaseOutcome::Blocked { reason } if reason.contains("device kernels require device-runtime")),
        "{:?}",
        serial[3]
    );
}

fn write_manifest(root: &Path, name: &str) {
    fs::create_dir_all(root.join("src")).expect("mkdir src");
    fs::write(
        root.join("faber.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n[library]\nprovider = \"{name}\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n"
        ),
    )
    .expect("manifest");
}

fn package_config(root: &Path) -> Config {
    let target = package::executed_lane_analysis_target(&package::product_locale_base(), root)
        .expect("analysis target");
    let (config, _) = package::config_with_locale(target, root, None, None).expect("config");
    config
}

#[test]
fn host_only_serial_and_parallel_match_outcomes_retries_and_fail_fast() {
    let _fork_guard = lock_fork_tests();
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    write_manifest(root, "exec_parity");
    fs::write(
        root.join("src/cases.proba"),
        r#"+++ toml
locale = "en"
+++ faber
test "alpha" {
    print "a"
    assert 1 + 1 ≡ 2
}
test "beta_skipped" skip "deferred" {
    assert 1 ≡ 2
}
test "gamma_repeat" repeat 2 {
    assert 2 * 3 ≡ 6
}
test "delta_expected_failure" expect_failure {
    assert 1 ≡ 2
}
test "epsilon_fail" {
    print "boom"
    assert 1 ≡ 2
}
test "zeta_after_fail" {
    assert 3 ≡ 3
}
"#,
    )
    .expect("cases.proba");
    let config = package_config(root);

    let (serial, _, _) = crate::commands::test::run_package_with_options(
        &config,
        root,
        &TestRunOptions {
            jobs: 1,
            ..TestRunOptions::default()
        },
        None,
        false,
        false,
    )
    .expect("serial host run");
    let (parallel, _, _) = crate::commands::test::run_package_with_options(
        &config,
        root,
        &TestRunOptions {
            jobs: 4,
            ..TestRunOptions::default()
        },
        None,
        false,
        false,
    )
    .expect("parallel host run");

    assert_eq!(serial.results, parallel.results);
    assert_eq!(serial.passed(), 4, "{serial:?}");
    assert_eq!(serial.skipped(), 1, "{serial:?}");
    assert_eq!(serial.failed(), 1, "{serial:?}");
    assert_eq!(serial.blocked(), 0, "{serial:?}");

    let (serial_ff, _, _) = crate::commands::test::run_package_with_options(
        &config,
        root,
        &TestRunOptions {
            jobs: 1,
            fail_fast: true,
            ..TestRunOptions::default()
        },
        None,
        false,
        false,
    )
    .expect("serial fail-fast host run");
    let (parallel_ff, _, _) = crate::commands::test::run_package_with_options(
        &config,
        root,
        &TestRunOptions {
            jobs: 4,
            fail_fast: true,
            ..TestRunOptions::default()
        },
        None,
        false,
        false,
    )
    .expect("parallel fail-fast host run");

    let serial_ff_keys: Vec<_> = serial_ff.results.iter().map(result_key).collect();
    let parallel_ff_keys: Vec<_> = parallel_ff.results.iter().map(result_key).collect();
    assert!(
        serial_ff_keys
            .iter()
            .any(|key| key.ends_with("::epsilon_fail")),
        "serial fail-fast stops at epsilon_fail: {serial_ff_keys:?}"
    );
    assert!(
        !serial_ff_keys
            .iter()
            .any(|key| key.ends_with("::zeta_after_fail")),
        "serial fail-fast must not include zeta_after_fail: {serial_ff_keys:?}"
    );
    assert!(
        parallel_ff_keys
            .iter()
            .any(|key| key.ends_with("::epsilon_fail")),
        "parallel fail-fast must include epsilon_fail: {parallel_ff_keys:?}"
    );
    assert!(
        parallel_ff_keys.iter().all(|key| serial_ff_keys
            .iter()
            .any(|serial_key| serial_key == key)
            || key.ends_with("::zeta_after_fail")),
        "parallel fail-fast unexpected keys: {parallel_ff_keys:?}"
    );
}

#[cfg(feature = "device-runtime")]
#[test]
fn host_adapter_refuses_kernel_while_device_adapter_runs_explicit_cpu_session() {
    use crate::device_cli::test_cmd::DeviceSessionOptions;

    let _fork_guard = lock_fork_tests();
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    write_manifest(root, "kernel_parity");
    fs::write(
        root.join("src/main.fab"),
        r#"+++ toml
locale = "en"
+++ faber
main {}
+++ faber test
@ public
kernel fill(mut tensor<i32, [2]> y) → void {
    for from y at [i] thread lane { y[[i]] ← 7 }
}
test "host_ok" {
    assert 2 + 2 ≡ 4 ∷ i32
}
test "runs_kernel" {
    mut tensor<i32, [2]> out ← ti32[2] {}
    fill(mut out)
    assert out[[0]] ≡ 7 ∷ i32
}
test "runs_kernel_again" {
    mut tensor<i32, [2]> out ← ti32[2] {}
    fill(mut out)
    assert out[[1]] ≡ 7 ∷ i32
}
"#,
    )
    .expect("main.fab");
    let config = package_config(root);
    let options = TestRunOptions {
        jobs: 2,
        ..TestRunOptions::default()
    };

    let (host_report, host_unmatched, _) = crate::commands::test::run_package_with_options(
        &config, root, &options, None, false, false,
    )
    .expect("host-only package run");
    assert!(!host_unmatched);
    assert_eq!(host_report.passed(), 1, "{host_report:?}");
    assert_eq!(host_report.blocked(), 2, "{host_report:?}");
    assert_eq!(host_report.failed(), 0, "{host_report:?}");
    for row in &host_report.results {
        if row.name.starts_with("runs_kernel") {
            assert!(
                matches!(&row.outcome, CaseOutcome::Blocked { reason } if reason.contains("device kernels require device-runtime")),
                "{row:?}"
            );
        }
    }

    let (device_report, device_unmatched, _) =
        crate::device_cli::test_cmd::run_package_with_options(
            &config,
            root,
            &options,
            DeviceSessionOptions::cpu(NonZeroU32::new(1)),
            None,
            false,
            false,
        )
        .expect("device package run with explicit CPU session");
    assert!(!device_unmatched);
    assert_eq!(device_report.passed(), 3, "{device_report:?}");
    assert_eq!(device_report.blocked(), 0, "{device_report:?}");
    assert_eq!(device_report.failed(), 0, "{device_report:?}");
}
