//! Process-level coverage for the hidden `faber debug` namespace and its one-release aliases.

use std::process::{Command, Output};

fn faber() -> String {
    std::env::var("CARGO_BIN_EXE_faber").expect("cargo supplies the faber test binary path")
}

fn run(args: &[&str]) -> Output {
    Command::new(faber())
        .args(args)
        .output()
        .unwrap_or_else(|error| panic!("failed to run faber {args:?}: {error}"))
}

#[test]
fn debug_phase_commands_execute_and_retired_top_level_spellings_fail() {
    let directory = tempfile::tempdir().expect("temporary fixture directory");
    let source = directory.path().join("main.fab");
    std::fs::write(&source, "main {\n    print 1\n}\n").expect("write source fixture");
    let source_path = source.to_str().expect("UTF-8 temp path");

    for subcommand in ["lex", "parse", "hir", "mir", "cli-ir"] {
        let output = run(&["debug", subcommand, source_path]);
        assert!(
            output.status.success(),
            "faber debug {subcommand} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            !output.stdout.is_empty(),
            "faber debug {subcommand} produced no inspection output"
        );

        let retired = run(&[subcommand, source_path]);
        assert!(
            !retired.status.success(),
            "retired top-level `faber {subcommand}` must be rejected"
        );
    }

    for retired_cmd in [
        "fac-batch-codemod",
        "field-modifier-codemod",
        "range-word-codemod",
        "check-library",
        "verify-library",
    ] {
        let retired = run(&[retired_cmd, "--help"]);
        assert!(
            !retired.status.success(),
            "retired command `faber {retired_cmd}` must be rejected"
        );
    }
}

#[test]
fn debug_abi_renders_json_and_rust_to_stdout_or_file() {
    let json = run(&["debug", "abi", "--format", "json"]);
    assert!(
        json.status.success(),
        "faber debug abi failed: {}",
        String::from_utf8_lossy(&json.stderr)
    );
    assert!(String::from_utf8_lossy(&json.stdout).contains("abi_version"));

    let directory = tempfile::tempdir().expect("temporary ABI output directory");
    let path = directory.path().join("abi.rs");
    let rust = run(&[
        "debug",
        "abi",
        "--format",
        "rust",
        "-o",
        path.to_str().expect("UTF-8 output path"),
    ]);
    assert!(
        rust.status.success(),
        "faber debug abi --format rust failed: {}",
        String::from_utf8_lossy(&rust.stderr)
    );
    let text = std::fs::read_to_string(path).expect("ABI Rust output");
    assert!(
        text.contains("pub const"),
        "unexpected ABI Rust output: {text}"
    );
}

#[test]
fn root_help_hides_low_level_names_and_explains_debug_tools() {
    let output = run(&["--help"]);
    assert!(output.status.success());
    let help = String::from_utf8_lossy(&output.stdout);
    assert!(
        help.contains("Developer tools"),
        "missing developer-tools block:\n{help}"
    );
    assert!(help.contains("faber debug"));
    let commands = help.split("LLM Guidance:").next().unwrap_or(&help);
    for hidden in ["debug", "lex", "parse", "hir", "mir", "cli-ir"] {
        assert!(
            !commands.lines().any(|line| line.trim() == hidden),
            "root help lists hidden command {hidden}:\n{commands}"
        );
    }
}

#[test]
fn debug_help_lists_all_debug_commands() {
    let output = run(&["debug", "--help"]);
    assert!(
        output.status.success(),
        "faber debug --help failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let help = String::from_utf8_lossy(&output.stdout);
    for command in ["lex", "parse", "hir", "mir", "cli-ir", "abi"] {
        assert!(
            help.contains(command),
            "missing {command} in debug help:\n{help}"
        );
    }
}
