//! Minimal host-only subprocess harness for running kernel-free Faber packages
//! on the CLIF JIT route inside `crates/faber` tests.
//!
//! Device/GPU/spanning/mock-driver test support lives in `device/faber-device-tests`.

use super::*;
use radix::module::codegen::Target;
use radix::module::diagnostics::{Diagnostic, DiagnosticId, DiagnosticPhase};
use radix::module::driver::Config;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};

const CHILD_SPEC_ENV: &str = "FABER_CLIF_TEST_SPEC";
const STDOUT_BEGIN_MARKER: &str = "FABER_CLIF_TEST_STDOUT_BEGIN";

/// Which CLIF JIT route the child runner executes.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) enum ClifTestTarget {
    /// Kernel-free host package (plain CLIF JIT or host tensor bridge).
    Host,
}

/// Serializable request passed from a parent test to the child runner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ClifTestRequest {
    pub(crate) input: PathBuf,
    pub(crate) target: ClifTestTarget,
    pub(crate) args: Vec<String>,
    pub(crate) library_home: Option<PathBuf>,
    pub(crate) diagnostics_out: Option<PathBuf>,
}

/// Serializable summary of a pre-execution compiler or admission diagnostic.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct ClifTestDiagnostic {
    pub(crate) code: Option<String>,
    pub(crate) diagnostic_id: Option<DiagnosticId>,
    pub(crate) phase: DiagnosticPhase,
    pub(crate) message: String,
    pub(crate) args: Vec<(String, String)>,
    pub(crate) rendered: String,
    pub(crate) debug: String,
}

impl ClifTestDiagnostic {
    fn from_diagnostic(diagnostic: &Diagnostic) -> Self {
        let rendered_args = diagnostic
            .args
            .iter()
            .map(|arg| format!("{arg:?}"))
            .collect::<Vec<_>>()
            .join(" ");
        Self {
            code: diagnostic.code.map(str::to_owned),
            diagnostic_id: diagnostic.diagnostic_id,
            phase: diagnostic.phase,
            message: diagnostic.message.clone(),
            args: diagnostic
                .args
                .iter()
                .map(|arg| (arg.name.to_owned(), arg.value.clone()))
                .collect(),
            rendered: format!("{rendered_args} {}", diagnostic.message),
            debug: format!("{diagnostic:?}"),
        }
    }
}

/// Captured outcome of one subprocess CLIF JIT package run.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct ClifTestRun {
    pub(crate) stdout_lines: Vec<String>,
    pub(crate) stderr: String,
    pub(crate) exit_status: i32,
    pub(crate) pre_exec_diagnostics: Vec<ClifTestDiagnostic>,
}

impl ClifTestRun {
    /// Return `Ok(stdout_lines)` on exit status 0, or a human-readable error
    /// string combining pre-execution diagnostics and stderr on failure.
    #[allow(dead_code)]
    pub(crate) fn into_stdout_or_err(self) -> Result<Vec<String>, String> {
        if self.exit_status == 0 {
            return Ok(self.stdout_lines);
        }
        if !self.pre_exec_diagnostics.is_empty() {
            return Err(self
                .pre_exec_diagnostics
                .iter()
                .map(|diag| diag.rendered.clone())
                .collect::<Vec<_>>()
                .join("\n"));
        }
        Err(self.stderr)
    }
}

/// Execute `request` in a child test process and capture stdout, stderr,
/// exit status, and any pre-execution diagnostics.
pub(crate) fn run_package(mut request: ClifTestRequest) -> ClifTestRun {
    let diag_dir = tempfile::tempdir().expect("create CLIF test diagnostic dir");
    let diag_path = diag_dir.path().join("diagnostics.json");
    request.diagnostics_out = Some(diag_path.clone());
    let encoded = serde_json::to_string(&request).expect("encode CLIF test request");

    let child_test = format!(
        "{}::clif_jit_test_child_runner",
        module_path!()
            .split_once("::")
            .expect("crate prefix in module_path")
            .1
    );
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", &child_test, "--nocapture"])
        .env(CHILD_SPEC_ENV, encoded)
        .output()
        .expect("spawn CLIF JIT child test runner");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    let program_stdout = stdout
        .split_once(&format!("{STDOUT_BEGIN_MARKER}\n"))
        .map_or("", |(_, tail)| tail);
    let stdout_lines = program_stdout.lines().map(str::to_owned).collect();
    let pre_exec_diagnostics = std::fs::read_to_string(&diag_path)
        .ok()
        .and_then(|json| serde_json::from_str::<Vec<ClifTestDiagnostic>>(&json).ok())
        .unwrap_or_default();

    ClifTestRun {
        stdout_lines,
        stderr,
        exit_status: output.status.code().unwrap_or(-1),
        pre_exec_diagnostics,
    }
}

/// Convenience builder for a [`ClifTestRequest`].
pub(crate) fn request(input: &Path, target: ClifTestTarget, args: &[&str]) -> ClifTestRequest {
    ClifTestRequest {
        input: input.to_path_buf(),
        target,
        args: args.iter().map(|arg| (*arg).to_owned()).collect(),
        library_home: None,
        diagnostics_out: None,
    }
}

fn finish_with_pre_exec_diagnostics(
    diagnostics: &[Diagnostic],
    diagnostics_out: Option<&Path>,
) -> ! {
    let summaries: Vec<ClifTestDiagnostic> = diagnostics
        .iter()
        .map(ClifTestDiagnostic::from_diagnostic)
        .collect();
    if let Some(path) = diagnostics_out
        && let Ok(encoded) = serde_json::to_string(&summaries)
    {
        let _ = std::fs::write(path, encoded);
    }
    for summary in &summaries {
        eprintln!("{}", summary.rendered);
    }
    std::process::exit(crate::exit_status::SOFTWARE);
}

#[test]
fn clif_jit_test_child_runner() {
    let Ok(encoded) = std::env::var(CHILD_SPEC_ENV) else {
        return;
    };
    crate::package::register_clif_runtime();
    let request: ClifTestRequest =
        serde_json::from_str(&encoded).expect("decode CLIF test request");
    let mut config = Config::default().with_target(Target::MirClif);
    if let Some(lib_home) = &request.library_home {
        config = config.with_library_home(lib_home.clone());
    }

    println!("{STDOUT_BEGIN_MARKER}");
    std::io::stdout().flush().expect("flush stdout marker");

    let ClifTestTarget::Host = request.target;
    let route_timing = std::cell::Cell::new(None);
    let rendering = FailureRendering {
        mode: radix::services::DiagnosticMode::Normal,
        pack: None,
    };
    let diagnostic_policy = radix::module::DiagnosticPolicy::default();
    let outcome = run_clif_jit_host_only(
        &config,
        &request.input,
        &request.args,
        HostRoute::Explicit {
            rendering: &rendering,
            diagnostic_policy: &diagnostic_policy,
            stats: false,
            no_package: false,
            route_timing: &route_timing,
        },
        true,
    );

    match outcome {
        HostJitOutcome::KernelFree => {
            eprintln!("error: CLIF test runner received unexpected KernelFree outcome");
            std::process::exit(crate::exit_status::SOFTWARE);
        }
        HostJitOutcome::RequiresDevicePlugin => {
            eprintln!("error: host-only CLIF test runner cannot execute device kernels");
            std::process::exit(crate::exit_status::UNAVAILABLE);
        }
        HostJitOutcome::PrepareFailed(diagnostics)
        | HostJitOutcome::Failed(diagnostics)
        | HostJitOutcome::HostDeclined(diagnostics)
        | HostJitOutcome::Refused(diagnostics) => {
            finish_with_pre_exec_diagnostics(&diagnostics, request.diagnostics_out.as_deref());
        }
    }
}
