#![cfg(all(feature = "mir-clif", feature = "private-tests"))]
//! Shared subprocess harness for running single-module Faber programs on the
//! Cranelift JIT inside `radix-module` unit tests.
//!
//! The CLIF runtime owns process stdout/stderr and exits the process on traps
//! or explicit exit codes, so each execution spawns the current test binary on
//! `clif_jit_test_child_runner` parameterized via JSON in an environment variable.

use serde::{Deserialize, Serialize};
use std::io::Write;
use std::process::Command;

const CHILD_SPEC_ENV: &str = "RADIX_MODULE_CLIF_TEST_SPEC";
const STDOUT_BEGIN_MARKER: &str = "RADIX_MODULE_CLIF_STDOUT_BEGIN\n";
const COMPILE_FAILED_EXIT: i32 = 124;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ClifRunRequest {
    pub(crate) name: String,
    pub(crate) source: String,
    pub(crate) latin_locale: bool,
    pub(crate) locale: Option<String>,
    pub(crate) host_kernels: bool,
    pub(crate) args: Vec<String>,
}

impl ClifRunRequest {
    pub(crate) fn new(name: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            source: source.into(),
            latin_locale: false,
            locale: None,
            host_kernels: false,
            args: Vec::new(),
        }
    }

    pub(crate) fn latin(name: impl Into<String>, source: impl Into<String>) -> Self {
        Self { latin_locale: true, ..Self::new(name, source) }
    }

    pub(crate) fn with_locale(mut self, locale: impl Into<String>) -> Self {
        self.locale = Some(locale.into());
        self
    }

    pub(crate) fn with_host_kernels(mut self) -> Self {
        self.host_kernels = true;
        self
    }

    pub(crate) fn with_args(mut self, args: Vec<String>) -> Self {
        self.args = args;
        self
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ClifRunOutput {
    pub(crate) exit_code: Option<i32>,
    pub(crate) stdout_lines: Vec<String>,
    pub(crate) stderr: String,
    pub(crate) compile_failed: bool,
}

impl ClifRunOutput {
    pub(crate) fn assert_ok(&self) -> &[String] {
        assert!(
            !self.compile_failed && self.exit_code == Some(0),
            "CLIF JIT failed (compile_failed={}, exit={:?}):\nstdout:\n{}\nstderr:\n{}",
            self.compile_failed,
            self.exit_code,
            self.stdout_lines.join("\n"),
            self.stderr
        );
        &self.stdout_lines
    }
}

pub(crate) fn run_source_clif_jit(request: &ClifRunRequest) -> ClifRunOutput {
    let spec = serde_json::to_string(request).expect("serialize CLIF run request");
    let child = Command::new(std::env::current_exe().expect("current test binary"))
        .args([
            "--exact",
            "mir::clif_harness_test::clif_jit_test_child_runner",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD_SPEC_ENV, spec)
        .output()
        .expect("spawn CLIF JIT child runner");

    let raw_stdout = String::from_utf8_lossy(&child.stdout);
    let stderr = String::from_utf8_lossy(&child.stderr).into_owned();
    let exit_code = child.status.code();
    let compile_failed = exit_code == Some(COMPILE_FAILED_EXIT);
    let stdout_lines = raw_stdout
        .split_once(STDOUT_BEGIN_MARKER)
        .map(|(_, body)| body.lines().map(ToOwned::to_owned).collect())
        .unwrap_or_default();

    ClifRunOutput { exit_code, stdout_lines, stderr, compile_failed }
}

#[test]
fn clif_jit_test_child_runner() {
    let Some(spec) = std::env::var_os(CHILD_SPEC_ENV) else {
        return;
    };
    let request: ClifRunRequest = serde_json::from_str(&spec.to_string_lossy()).expect("parse CLIF run request");

    let temp = tempfile::tempdir().expect("create CLIF test tempdir");
    let file_name = std::path::Path::new(&request.name)
        .file_name()
        .unwrap_or_else(|| std::ffi::OsStr::new("test.fab"));
    let input_path = temp.path().join(file_name);
    std::fs::write(&input_path, &request.source).expect("write CLIF test source");

    let locale = request
        .locale
        .as_deref()
        .or(request.latin_locale.then_some("la"));

    print!("{STDOUT_BEGIN_MARKER}");
    let _ = std::io::stdout().flush();

    faber_cli::package::run_standalone_clif_jit_on_cpu(&input_path, locale, request.host_kernels, &request.args);
    drop(temp);
    std::process::exit(COMPILE_FAILED_EXIT);
}
