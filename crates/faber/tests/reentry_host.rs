//! A host executable that routes a prefixed invocation into the real CLI.
#[cfg(unix)]
fn main() {
    use std::ffi::OsString;
    use std::io::Write;
    use std::process::Command;

    let args: Vec<OsString> = std::env::args_os().collect();
    if std::env::var_os("FABER_REENTRY_HOST").is_some() {
        assert_eq!(args.get(1).unwrap(), "--embedded compiler");
        let mut marker = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(std::env::var_os("FABER_REENTRY_MARKER").unwrap())
            .unwrap();
        writeln!(marker, "{}", args.get(2).unwrap().to_string_lossy()).unwrap();
        faber_cli::configure_cli_reentry(
            std::env::current_exe().unwrap(),
            vec!["--embedded compiler".into()],
        )
        .unwrap();
        assert!(faber_cli::configure_cli_reentry("other".into(), vec![]).is_err());
        let cli_args = std::iter::once(OsString::from("faber")).chain(args.into_iter().skip(2));
        faber_cli::run_cli_with_args(cli_args);
        return;
    }

    let temp = tempfile::tempdir().unwrap();
    let host = temp.path().join("host executable with spaces");
    std::fs::copy(std::env::current_exe().unwrap(), &host).unwrap();
    let marker = temp.path().join("launches");
    let suite = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference");
    let output = Command::new(&host)
        .arg("--embedded compiler")
        .arg("corpus")
        .arg(suite)
        .args([
            "--unified",
            "--targets",
            "clif-jit",
            "--case",
            "concept/generics/prae.fab",
        ])
        .env("PATH", "")
        .env("FABER_REENTRY_HOST", "1")
        .env("FABER_REENTRY_MARKER", &marker)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let launches = std::fs::read_to_string(marker).unwrap();
    assert_eq!(launches.lines().filter(|line| *line == "corpus").count(), 1);
    assert_eq!(
        launches
            .lines()
            .filter(|line| *line == "--internal-corpus-worker")
            .count(),
        1
    );
    assert_eq!(launches.lines().count(), 2);
}

#[cfg(not(unix))]
fn main() {}
