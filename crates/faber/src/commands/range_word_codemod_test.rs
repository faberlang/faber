//! CLI adapter and file-mode tests for `faber range-word-codemod`.

use super::codemod_range_word;
use clap::Parser;
use std::fs;
use std::path::Path;

const DRIFTING: &str =
    "+++\nlocale = \"en\"\n+++\nmain {\n    for range 0 ‥ n let i {\n        print i\n    }\n}\n";
const REWRITTEN: &str =
    "+++\nlocale = \"en\"\n+++\nmain {\n    for exclusive n let i {\n        print i\n    }\n}\n";
const CLEAN: &str =
    "+++\nlocale = \"en\"\n+++\nmain {\n    for exclusive n let i {\n        print i\n    }\n}\n";

#[test]
fn reader_locale_controls_the_rewrite() {
    for (locale, source, expected) in [
        (
            "en",
            "+++\nlocale = \"en\"\n+++\nfor range 0 ‥ n let i {\n    print i\n}\n",
            "+++\nlocale = \"en\"\n+++\nfor exclusive n let i {\n    print i\n}\n",
        ),
        (
            "la",
            "+++\nlocale = \"la\"\n+++\nitera ab 0 ‥ n sit i {\n    nota i\n}\n",
            "+++\nlocale = \"la\"\n+++\nitera ante n sit i {\n    nota i\n}\n",
        ),
    ] {
        let result = codemod_range_word(Path::new("main.fab"), source).expect("codemod accepted");
        assert_eq!(result.rewritten, 1, "{locale}");
        assert_eq!(result.source, expected, "{locale}");
    }
}

fn run_codemod(args: &[&str]) -> std::process::Output {
    let mut full = vec!["range-word-codemod"];
    full.extend_from_slice(args);
    super::super::format_test::run_faber_capture(&full, None)
}

#[test]
fn cli_range_word_codemod_defaults_to_report_only_and_collects_excludes() {
    let cli = crate::cli::Cli::try_parse_from([
        "faber",
        "range-word-codemod",
        "corpus",
        "--exclude",
        "corpus/bench-gpu",
        "--exclude",
        "corpus/training",
    ])
    .expect("parse range-word-codemod");
    let Some(crate::cli::Command::RangeWordCodemod(args)) = cli.command else {
        panic!("expected range-word-codemod command");
    };
    assert!(!args.write && !args.check && !args.stdout);
    assert_eq!(args.paths, vec![std::path::PathBuf::from("corpus")]);
    assert_eq!(
        args.exclude,
        vec![
            std::path::PathBuf::from("corpus/bench-gpu"),
            std::path::PathBuf::from("corpus/training")
        ]
    );
}

#[test]
fn cli_range_word_codemod_modes_are_mutually_exclusive() {
    for pair in [
        ["--write", "--check"],
        ["--write", "--stdout"],
        ["--check", "--stdout"],
    ] {
        let result =
            crate::cli::Cli::try_parse_from(["faber", "range-word-codemod", pair[0], pair[1]]);
        assert!(result.is_err(), "{pair:?} must conflict");
    }
}

fn fixture() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("create scratch");
    fs::write(dir.path().join("main.fab"), DRIFTING).expect("write drifting fixture");
    fs::write(dir.path().join("other.fab"), CLEAN).expect("write clean fixture");
    dir
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn cli_range_word_codemod_reports_drift_writes_and_excludes() {
    let dir = fixture();
    let root = dir.path().to_str().expect("utf8 path").to_owned();
    let drifting = dir.path().join("main.fab");
    let clean = dir.path().join("other.fab");

    let report = run_codemod(&[&root]);
    let report_out = String::from_utf8_lossy(&report.stdout);
    assert_eq!(report.status.code(), Some(1), "{report_out}");
    assert!(
        report_out.contains("would codemod ") && report_out.contains("(1 heads)"),
        "{report_out}"
    );
    assert!(
        report_out.contains("1 of 2 files would be codemodded"),
        "{report_out}"
    );
    assert_eq!(
        fs::read_to_string(&drifting).expect("read after report"),
        DRIFTING
    );

    let check = run_codemod(&["--check", &root]);
    assert_eq!(
        check.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&check.stdout)
    );

    let excluded = run_codemod(&["--exclude", drifting.to_str().expect("utf8 path"), &root]);
    let excluded_out = String::from_utf8_lossy(&excluded.stdout);
    assert_eq!(excluded.status.code(), Some(0), "{excluded_out}");
    assert!(
        excluded_out.contains("1 files already codemodded"),
        "{excluded_out}"
    );
    assert_eq!(
        fs::read_to_string(&drifting).expect("read after exclude"),
        DRIFTING
    );

    let write = run_codemod(&["--write", &root]);
    assert_eq!(
        write.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&write.stdout)
    );
    assert_eq!(
        fs::read_to_string(&drifting).expect("read after write"),
        REWRITTEN
    );
    assert_eq!(
        fs::read_to_string(&clean).expect("clean file untouched"),
        CLEAN
    );

    let second = run_codemod(&["--write", &root]);
    assert_eq!(
        second.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&second.stdout)
    );
    assert_eq!(
        String::from_utf8_lossy(&second.stdout).trim_end(),
        "2 files already codemodded"
    );

    let stdout = run_codemod(&["--stdout", drifting.to_str().expect("utf8 path")]);
    assert_eq!(stdout.status.code(), Some(0));
    assert_eq!(String::from_utf8_lossy(&stdout.stdout), REWRITTEN);

    let usage = run_codemod(&["--stdout", &root]);
    assert_eq!(
        usage.status.code(),
        Some(64),
        "{}",
        String::from_utf8_lossy(&usage.stderr)
    );
}
