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
    if std::env::var_os("FABER_ARGV_TEST_FILTER").is_some() {
        faber_cli::run_cli_with_args_filtered(args, |_| true);
    } else {
        faber_cli::run_cli_with_args(args);
    }
    std::process::exit(0);
}

fn compare(args: &[OsString], filtered: bool) {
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
    if filtered {
        supplied.env("FABER_ARGV_TEST_FILTER", "1");
    }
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
        let args = args.into_iter().map(OsString::from).collect::<Vec<_>>();
        compare(&args, false);
        compare(&args, true);
    }
}

#[test]
fn declining_uninstall_leaves_install_untouched() {
    let dir = tempfile::tempdir().unwrap();
    let bin = dir.path().join("bin");
    std::fs::create_dir(&bin).unwrap();
    let installed = bin.join(format!("faber-1.2.3{}", std::env::consts::EXE_SUFFIX));
    std::fs::write(&installed, b"sentinel").unwrap();
    let args = vec![
        OsString::from("faber"),
        OsString::from("uninstall"),
        OsString::from("--all"),
        OsString::from("--prefix"),
        dir.path().as_os_str().to_owned(),
    ];
    let accepted = faber_cli::run_cli_with_args_filtered(args.clone(), |invocation| {
        assert_eq!(invocation, faber_cli::CliInvocation::Command("uninstall"));
        false
    });
    assert!(!accepted);
    assert_eq!(std::fs::read(&installed).unwrap(), b"sentinel");
    assert_eq!(std::fs::read_dir(&bin).unwrap().count(), 1);
    faber_cli::run_cli_with_args(args);
    assert!(!installed.exists());
}

#[cfg(unix)]
#[test]
fn supplied_non_utf8_path_matches_process_arguments() {
    use std::os::unix::ffi::OsStringExt;
    let args = [
        OsString::from("format"),
        OsString::from("--check"),
        OsString::from_vec(b"missing-\xff.fab".to_vec()),
    ];
    compare(&args, false);
    compare(&args, true);
}
