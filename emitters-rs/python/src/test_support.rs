#![allow(dead_code)]

//! The host Python interpreter the executable proofs run emitted modules under.
//!
//! The one place that decides which `python` runs generated code in tests;
//! every proof goes through [`run_python`]. System `python3` may be older than
//! the generated code allows (macOS ships 3.9), so the lookup scans for Python
//! 3.12 or newer the way `scripta/check-static-gates` does, and a host with
//! none fails the proof with one message instead of skipping it.

use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

/// Oldest Python minor version (3.x) the tensor helper proofs run on.
const MIN_MINOR: u32 = 12;

/// Candidate interpreter names, in the order `scripta/check-static-gates`
/// tries them: the bare `python3` first, then versioned names.
const CANDIDATES: [&str; 6] = [
    "python3",
    "python3.15",
    "python3.14",
    "python3.13",
    "python3.12",
    "python3.11",
];

/// The result of running one emitted module.
pub(crate) struct PythonRun {
    pub(crate) stdout: String,
    pub(crate) stderr: String,
    pub(crate) success: bool,
    pub(crate) exit_code: Option<i32>,
}

/// Whether `candidate` is on PATH and at least Python 3.[`MIN_MINOR`].
fn is_supported(candidate: &str) -> bool {
    let check = format!("import sys; sys.exit(sys.version_info < (3, {MIN_MINOR}))");
    Command::new(candidate)
        .args(["-c", &check])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// The first supported interpreter on PATH; panics, naming the required
/// version, when none exists.
fn interpreter() -> &'static str {
    static FOUND: OnceLock<Option<&'static str>> = OnceLock::new();
    FOUND
        .get_or_init(|| CANDIDATES.into_iter().find(|name| is_supported(name)))
        .unwrap_or_else(|| {
            panic!(
                "the python executable proofs need Python 3.{MIN_MINOR} or newer on PATH \
                 (tried {}); install one, or put one first on PATH",
                CANDIDATES.join(", ")
            )
        })
}

/// Feed `code` to the supported interpreter on stdin and collect its output.
pub(crate) fn run_python(code: &str) -> PythonRun {
    run_python_input(code, code.as_bytes(), true)
}

fn run_python_input(code: &str, input: &[u8], source_on_stdin: bool) -> PythonRun {
    let mut command = Command::new(interpreter());
    if source_on_stdin {
        command.arg("-");
    } else {
        command.arg("-c").arg(code);
    }
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start the python interpreter");
    child
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(input)
        .expect("feed the python process");
    let finished = child.wait_with_output().expect("wait for python");
    PythonRun {
        stdout: String::from_utf8_lossy(&finished.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&finished.stderr).into_owned(),
        success: finished.status.success(),
        exit_code: finished.status.code(),
    }
}
