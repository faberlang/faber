//! Process-level parity for the explicit and ordinary CLI entry points.
use std::ffi::{OsStr, OsString};
use std::process::{Command, Stdio};

#[test]
fn supplied_entry_child() {
    if std::env::var_os("FABER_ARGV_TEST_CHILD").is_none() {
        return;
    }
    let count: usize = std::env::var("FABER_ARGV_TEST_COUNT")
        .unwrap()
        .parse()
        .unwrap();
    let args: Vec<_> = (0..count)
        .map(|i| std::env::var_os(format!("FABER_ARGV_TEST_{i}")).unwrap())
        .collect();
    faber_cli::run_cli_with_args(args);
    std::process::exit(0);
}

fn compare(args: &[OsString]) {
    let binary = OsStr::new(env!("CARGO_BIN_EXE_faber-bare"));
    let ordinary = Command::new(binary)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let mut supplied = Command::new(std::env::current_exe().unwrap());
    supplied
        .args([
            "--exact",
            "explicit_argv_test::supplied_entry_child",
            "--nocapture",
            "--quiet",
        ])
        .env("FABER_ARGV_TEST_CHILD", "1")
        .env("FABER_ARGV_TEST_COUNT", (args.len() + 1).to_string())
        .env("FABER_ARGV_TEST_0", binary)
        .stdin(Stdio::null());
    for (i, arg) in args.iter().enumerate() {
        supplied.env(format!("FABER_ARGV_TEST_{}", i + 1), arg);
    }
    let supplied = supplied.output().unwrap();
    // The Rust test harness announces the child test before invoking the entry point.
    let prefix = b"\nrunning 1 test\n";
    assert!(supplied.stdout.starts_with(prefix), "{:?}", supplied.stdout);
    assert_eq!(
        &supplied.stdout[prefix.len()..],
        ordinary.stdout,
        "args: {args:?}"
    );
    assert_eq!(supplied.stderr, ordinary.stderr, "args: {args:?}");
    assert_eq!(
        supplied.status.code(),
        ordinary.status.code(),
        "args: {args:?}"
    );
}

#[test]
fn supplied_arguments_match_process_arguments() {
    for args in [
        vec!["--help"],
        vec!["--version"],
        vec!["--not-a-real-flag"],
        vec![],
        vec!["--"],
    ] {
        compare(&args.into_iter().map(OsString::from).collect::<Vec<_>>());
    }
}

#[cfg(unix)]
#[test]
fn supplied_non_utf8_path_matches_process_arguments() {
    use std::os::unix::ffi::OsStringExt;
    compare(&[
        OsString::from("format"),
        OsString::from("--check"),
        OsString::from_vec(b"missing-\xff.fab".to_vec()),
    ]);
}
