//! `faber run --device interpreter` selects the MIR runner. A plain
//! `faber run` uses the default host engine (clif-jit first, then the runner
//! on a compile-time decline). The retired runner-target spelling is
//! rejected with guidance to use `--device interpreter`; build and emit still
//! reject their hidden legacy artifact spelling by name.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn faber() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber"));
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

/// The retired target spelling is rejected with migration guidance to the reference device.
#[test]
fn retired_runner_target_suggests_reference_device() {
    let dir = tempfile::tempdir().expect("scratch");
    let source = write(dir.path(), "hello", "main {\n    print \"hello\"\n}\n");
    let result = outcome(
        faber()
            .args(["run", "--target", "interpreter"])
            .arg(&source),
    );
    assert_eq!(result.status, Some(64), "usage status");
    assert!(
        result.stderr.contains("--device interpreter"),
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

/// Compiled host runners must preserve the leaf-gate reason and report it once.
#[cfg(any(feature = "hir-python", feature = "hir-c"))]
fn run_unsupported_stdio_leaf(target: &str) -> Outcome {
    let dir = tempfile::tempdir().expect("scratch");
    let source = write(
        dir.path(),
        "leaf",
        "import from \"norma:console\"\nimport from \"norma:text\"\n\nmain {\n    console.print(text.join([\"a\", \"b\"], \",\"))\n}\n",
    );
    outcome(faber().args(["run", "--target", target]).arg(source))
}

#[cfg(feature = "hir-python")]
#[test]
fn python_run_reports_leaf_failure_once() {
    let result = run_unsupported_stdio_leaf("python");
    assert_ne!(result.status, Some(0), "{}", result.stderr);
    assert_eq!(
        result.stderr.matches("error[E1741]").count(),
        1,
        "{}",
        result.stderr
    );
    assert!(result.stderr.contains("stdio leaf"), "{}", result.stderr);
    assert!(
        result.stderr.contains("consolum:hauri"),
        "{}",
        result.stderr
    );
}

#[cfg(feature = "hir-c")]
#[test]
fn c_run_reports_leaf_failure_reason() {
    let result = run_unsupported_stdio_leaf("c");
    assert_ne!(result.status, Some(0), "{}", result.stderr);
    assert!(result.stderr.contains("stdio leaf"), "{}", result.stderr);
    assert!(
        result.stderr.contains("consolum:hauri"),
        "{}",
        result.stderr
    );
}
