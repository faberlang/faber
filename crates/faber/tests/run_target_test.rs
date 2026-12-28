//! `faber run --device interpreter` selects the MIR runner. A plain
//! `faber run` uses the default host engine (clif-jit first, then the runner
//! on a compile-time decline). The retired runner-target spelling is
//! rejected with guidance to use `--device interpreter`; build and emit still
//! reject their hidden legacy artifact spelling by name.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn faber() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber-bare"));
    command.stdin(Stdio::null());
    command
}

struct Outcome {
    stdout: String,
    stderr: String,
    status: Option<i32>,
}

fn outcome(command: &mut Command) -> Outcome {
    let output = command.output().expect("spawn faber");
    Outcome {
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        status: output.status.code(),
    }
}

fn write(dir: &std::path::Path, name: &str, text: &str) -> PathBuf {
    let path = dir.join(format!("{name}.fab"));
    fs::write(&path, text).expect("write source");
    path
}

/// The retired target spelling is rejected without suggesting an unavailable interpreter.
#[test]
fn retired_runner_target_reports_interpreter_unavailable() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = write(dir.path(), "hello", "main {\n    print \"hello\"\n}\n");
    let result = outcome(
        faber()
            .args(["run", "--target", "interpreter"])
            .arg(&source),
    );
    assert_eq!(result.status, Some(64), "usage status");
    assert!(
        result
            .stderr
            .contains("the MIR interpreter is no longer available"),
        "migration guidance: {}",
        result.stderr
    );
}

#[test]
fn runner_is_not_a_run_target_help_value() {
    let result = outcome(faber().args(["run", "--help"]));
    assert_eq!(result.status, Some(0));
    let lines = result.stdout.lines().collect::<Vec<_>>();
    let target_start = lines
        .iter()
        .position(|line| line.contains("--target"))
        .expect("target help line");
    let target_help = lines[target_start..]
        .iter()
        .take_while(|line| !line.contains("--locale"))
        .copied()
        .collect::<Vec<_>>()
        .join("\\n");
    assert!(!target_help.contains("- interpreter"), "{target_help}");
}

#[test]
fn build_and_emit_refuse_the_runner_by_name() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = write(dir.path(), "hello", "main {\n    print \"hello\"\n}\n");
    for subcommand in ["build", "emit"] {
        let result = outcome(
            faber()
                .args([subcommand, "--target", "interpreter"])
                .arg(&source),
        );
        assert_eq!(result.status, Some(64), "{subcommand}: usage status");
        assert!(
            result
                .stderr
                .contains("interpreter is the in-memory interpreter"),
            "{subcommand}: {}",
            result.stderr
        );
    }
}
