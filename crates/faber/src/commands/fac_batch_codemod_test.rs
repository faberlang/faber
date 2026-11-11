//! CLI adapter and file-mode tests for `faber fac-batch-codemod`.

use super::codemod_fac_batch;
use clap::Parser;
use std::fs;
use std::path::Path;

#[test]
fn reader_locale_controls_rewrite_for_english_latin_and_chinese() {
    for (path, source, expected) in [
        (
            "main.fab",
            "+++\nlocale = \"en\"\n+++\ndo all {}\n",
            "+++\nlocale = \"en\"\n+++\ndo batch {}\n",
        ),
        (
            "main.fab",
            "+++\nlocale = \"la\"\n+++\nfac omnia {}\n",
            "+++\nlocale = \"la\"\n+++\nfac gregatim {}\n",
        ),
        (
            "main.fab",
            "+++\nlocale = \"zh-Hans\"\n+++\n执行 全部 {}\n",
            "+++\nlocale = \"zh-Hans\"\n+++\n执行 批量 {}\n",
        ),
    ] {
        let result = codemod_fac_batch(Path::new(path), source).expect("codemod accepted");
        assert_eq!(result.rewritten, 1);
        assert_eq!(result.source, expected);
    }
}

fn run_codemod(args: &[&str]) -> std::process::Output {
    let mut full = vec!["fac-batch-codemod"];
    full.extend_from_slice(args);
    super::super::format_test::run_faber_capture(&full, None)
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn cli_fac_batch_codemod_defaults_to_report_only_and_supports_write() {
    let cli = crate::cli::Cli::try_parse_from(["faber", "fac-batch-codemod", "main.fab"])
        .expect("parse fac-batch-codemod");
    let Some(crate::cli::Command::FacBatchCodemod(args)) = cli.command else {
        panic!("expected fac-batch-codemod command");
    };
    assert!(!args.write && !args.check && !args.stdout);

    let dir = tempfile::tempdir().expect("create scratch");
    let path = dir.path().join("main.fab");
    let source = "+++\nlocale = \"en\"\n+++\ndo all {}\n";
    let expected = "+++\nlocale = \"en\"\n+++\ndo batch {}\n";
    fs::write(&path, source).expect("write fixture");

    let report = run_codemod(&[path.to_str().expect("utf8 path")]);
    let report_out = String::from_utf8_lossy(&report.stdout);
    assert_eq!(report.status.code(), Some(1), "{report_out}");
    assert!(report_out.contains("would codemod "), "{report_out}");
    assert!(
        report_out.contains("1 of 1 files would be codemodded"),
        "{report_out}"
    );
    assert_eq!(
        fs::read_to_string(&path).expect("read after report"),
        source
    );

    let write = run_codemod(&["--write", path.to_str().expect("utf8 path")]);
    assert_eq!(
        write.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&write.stdout)
    );
    assert_eq!(
        fs::read_to_string(&path).expect("read after write"),
        expected
    );

    let second = run_codemod(&["--write", path.to_str().expect("utf8 path")]);
    assert_eq!(
        second.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&second.stdout)
    );
    assert_eq!(
        String::from_utf8_lossy(&second.stdout).trim_end(),
        "1 files already codemodded"
    );
}

#[test]
fn cli_fac_batch_codemod_modes_are_mutually_exclusive() {
    for pair in [
        ["--write", "--check"],
        ["--write", "--stdout"],
        ["--check", "--stdout"],
    ] {
        let result =
            crate::cli::Cli::try_parse_from(["faber", "fac-batch-codemod", pair[0], pair[1]]);
        assert!(result.is_err(), "{pair:?} must conflict");
    }
}
