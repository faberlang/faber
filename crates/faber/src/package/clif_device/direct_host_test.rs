//! Focused tests for the single-pass direct host CLIF-JIT route (`run_bound_plain_host`).
//!
//! Covers #1437:
//! - Explicit `run_clif_jit_host_only` with `package_prep = false`, `stats = false`, and
//!   `no_package = false` executes `run_bound_plain_host` instead of returning `KernelFree`.
//! - The same program with `stats = true` still returns `HostJitOutcome::KernelFree`.
//! - Default-route entryless programs flow through `run_host_image`, print
//!   `error: no entry function in MIR program`, and exit `70` (`SOFTWARE`).

use super::*;
use radix::module::codegen::Target;
use radix::module::driver::Config;

const PROBE_MODE_ENV: &str = "FABER_DIRECT_HOST_PROBE_MODE";
const PROBE_INPUT_ENV: &str = "FABER_DIRECT_HOST_PROBE_INPUT";

fn run_probe(mode: &str, input: &Path) -> std::process::Output {
    std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            "package::clif_device::direct_host_test::direct_host_route_probe",
            "--nocapture",
        ])
        .env(PROBE_MODE_ENV, mode)
        .env(PROBE_INPUT_ENV, input)
        .output()
        .expect("spawn direct host route probe")
}

#[test]
fn direct_host_route_probe() {
    let Ok(mode) = std::env::var(PROBE_MODE_ENV) else {
        return;
    };
    let input = PathBuf::from(std::env::var_os(PROBE_INPUT_ENV).expect("probe input path"));
    crate::package::register_clif_runtime();
    let config = Config::default().with_target(Target::MirClif);
    let rendering = FailureRendering {
        mode: radix::services::DiagnosticMode::Normal,
        pack: None,
    };
    let diagnostic_policy = radix::module::DiagnosticPolicy::default();
    let route_timing = std::cell::Cell::new(None);
    let outcome = match mode.as_str() {
        "explicit" => run_clif_jit_host_only(
            &config,
            &input,
            &[],
            HostRoute::Explicit {
                rendering: &rendering,
                diagnostic_policy: &diagnostic_policy,
                no_package: false,
                stats: false,
                route_timing: &route_timing,
            },
            false,
        ),
        "default" => run_clif_jit_host_only(
            &config,
            &input,
            &[],
            HostRoute::Default {
                debug_note: false,
                banner: super::super::clif_jit::EngineBanner::Show,
                pre_exec_cleanup: None,
                rendering: &rendering,
                allow_direct_host: true,
            },
            false,
        ),
        other => panic!("unknown probe mode: {other}"),
    };
    match outcome {
        HostJitOutcome::KernelFree => {
            panic!("direct host route unexpectedly returned KernelFree in mode `{mode}`");
        }
        other => {
            panic!(
                "direct host route returned before executing in mode `{mode}`: {}",
                match other {
                    HostJitOutcome::RequiresDevicePlugin => "RequiresDevicePlugin",
                    HostJitOutcome::PrepareFailed(_) => "PrepareFailed",
                    HostJitOutcome::Failed(_) => "Failed",
                    HostJitOutcome::Refused(_) => "Refused",
                    HostJitOutcome::HostDeclined(_) => "HostDeclined",
                    HostJitOutcome::KernelFree => unreachable!(),
                }
            );
        }
    }
}

#[test]
fn explicit_plain_host_executes_without_returning_kernel_free() {
    let dir = tempfile::tempdir().expect("temp dir");
    let entry = dir.path().join("plain.fab");
    std::fs::write(&entry, "main { print \"direct-ok\" }\n").expect("write source");

    let output = run_probe("explicit", &entry);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stdout={stdout}\nstderr={stderr}"
    );
    assert!(
        stdout.contains("direct-ok"),
        "stdout={stdout}\nstderr={stderr}"
    );
    assert!(
        stderr.contains("engine: clif-jit"),
        "stdout={stdout}\nstderr={stderr}"
    );
}

#[test]
fn explicit_plain_host_with_stats_returns_kernel_free() {
    let dir = tempfile::tempdir().expect("temp dir");
    let entry = dir.path().join("plain.fab");
    std::fs::write(&entry, "main { print \"stats-skip\" }\n").expect("write source");

    let config = Config::default().with_target(Target::MirClif);
    let rendering = FailureRendering {
        mode: radix::services::DiagnosticMode::Normal,
        pack: None,
    };
    let diagnostic_policy = radix::module::DiagnosticPolicy::default();
    let route_timing = std::cell::Cell::new(None);
    let outcome = run_clif_jit_host_only(
        &config,
        &entry,
        &[],
        HostRoute::Explicit {
            rendering: &rendering,
            diagnostic_policy: &diagnostic_policy,
            no_package: false,
            stats: true,
            route_timing: &route_timing,
        },
        false,
    );
    assert!(matches!(outcome, HostJitOutcome::KernelFree));
    assert!(route_timing.get().is_some());
}

#[test]
fn default_entryless_program_exits_software_via_run_host_image() {
    let dir = tempfile::tempdir().expect("temp dir");
    let entry = dir.path().join("lib.fab");
    std::fs::write(
        &entry,
        "fn helper(signed x) → signed {\n    return x + 1\n}\n",
    )
    .expect("write source");

    let output = run_probe("default", &entry);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(crate::exit_status::SOFTWARE),
        "stderr={stderr}"
    );
    assert!(
        stderr.contains("engine: clif-jit"),
        "expected engine banner: {stderr}"
    );
    assert!(
        stderr.contains(&format!("error: {}", radix_mir::names::NO_ENTRY_FUNCTION)),
        "expected run_host_image missing-entry message: {stderr}"
    );
}
