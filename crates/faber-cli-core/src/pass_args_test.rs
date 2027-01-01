//! Companion CLI parsing tests for `-p` / `--pass` on `faber emit` (`#4859`).

use std::path::PathBuf;

use clap::{CommandFactory, Parser, error::ErrorKind};
use faber_emitter_protocol::valid_name;
use faber_ir_driver::pass_plan::{PassPlanErrorKind, plan_hir_pass_chain};

use crate::cli::{Cli, Command};

#[test]
fn pass_args_preserve_interleaved_flags_and_repetitions() {
    let cli = Cli::try_parse_from([
        "faber", "emit", "-p", "a", "--pass", "b", "-p", "a", "-t", "hir", "main.fab",
    ])
    .expect("parse interleaved -p and --pass");
    let Some(Command::Emit(args)) = cli.command else {
        panic!("expected emit command");
    };
    assert_eq!(args.passes, vec!["a", "b", "a"]);
    assert_eq!(args.target, "hir");
    assert_eq!(args.input, vec!["main.fab"]);
}

#[test]
fn pass_args_support_stdin_library_and_output_file() {
    let cli = Cli::try_parse_from([
        "faber",
        "emit",
        "--pass",
        "add1",
        "-p",
        "double",
        "-t",
        "mockhir",
        "--library",
        "-o",
        "out.txt",
        "-",
    ])
    .expect("parse pass args with stdin, --library, and -o");
    let Some(Command::Emit(args)) = cli.command else {
        panic!("expected emit command");
    };
    assert_eq!(args.passes, vec!["add1", "double"]);
    assert_eq!(args.target, "mockhir");
    assert!(args.emit_library);
    assert_eq!(args.output, Some(PathBuf::from("out.txt")));
    assert_eq!(args.input, vec!["-"]);
}

#[test]
fn pass_args_default_to_empty_when_omitted() {
    let cli = Cli::try_parse_from(["faber", "emit", "-t", "hir", "main.fab"])
        .expect("parse zero-pass emit");
    let Some(Command::Emit(args)) = cli.command else {
        panic!("expected emit command");
    };
    assert!(args.passes.is_empty());
}

#[test]
fn pass_args_reject_missing_values() {
    for argv in [
        ["faber", "emit", "-p"].as_slice(),
        ["faber", "emit", "--pass"].as_slice(),
        ["faber", "emit", "-t", "hir", "main.fab", "-p"].as_slice(),
        ["faber", "emit", "-t", "hir", "main.fab", "--pass"].as_slice(),
    ] {
        let err = Cli::try_parse_from(argv).expect_err("missing pass value must be rejected");
        assert!(
            matches!(
                err.kind(),
                ErrorKind::InvalidValue | ErrorKind::MissingRequiredArgument
            ),
            "unexpected error kind for {argv:?}: {:?}\n{err}",
            err.kind()
        );
    }
}

#[test]
fn pass_args_still_reject_repeated_target_flag() {
    for argv in [
        ["faber", "emit", "-t", "hir", "-t", "rust", "main.fab"].as_slice(),
        [
            "faber", "emit", "--target", "hir", "--target", "rust", "-p", "a", "main.fab",
        ]
        .as_slice(),
    ] {
        let err = Cli::try_parse_from(argv).expect_err("repeated -t/--target must be rejected");
        assert_eq!(err.kind(), ErrorKind::ArgumentConflict, "{err}");
    }
}

#[test]
fn pass_args_reject_invalid_pass_names() {
    for invalid in ["", "bad/name", "has space", "a.b", "../escape"] {
        assert!(!valid_name(invalid), "`{invalid}` should fail valid_name");
        let err = plan_hir_pass_chain(&[invalid], "hir", false)
            .expect_err("invalid pass name must fail planning");
        assert_eq!(err.kind, PassPlanErrorKind::PassNotFound);
    }
}

#[test]
fn pass_args_emit_help_and_non_emit_commands_stay_scoped() {
    let mut cmd = Cli::command();
    let emit_cmd = cmd
        .find_subcommand_mut("emit")
        .expect("emit subcommand must exist");
    let short_help = emit_cmd.render_help().to_string();
    let long_help = emit_cmd.render_long_help().to_string();
    for (label, help) in [("short", &short_help), ("long", &long_help)] {
        assert!(
            help.contains("-p, --pass <NAME>"),
            "missing `-p, --pass <NAME>` in {label} emit help:\n{help}"
        );
    }

    for subcommand in ["build", "run", "test"] {
        let err = Cli::try_parse_from(["faber", subcommand, "--pass", "a", "main.fab"])
            .expect_err("`--pass` must not be accepted on build/run/test");
        assert_eq!(
            err.kind(),
            ErrorKind::UnknownArgument,
            "{subcommand}: {err}"
        );
    }
}
