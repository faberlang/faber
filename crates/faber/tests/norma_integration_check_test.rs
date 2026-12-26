//! `faber check` over the NA1 and NA2 Norma integration acceptance packages.
//!
//! WHY: the acceptance packages prove the whole Norma stack end to end, but
//! nothing else in the ladder checks them as packages, so any change in their
//! check status could land unnoticed. Each package is checked exactly as a
//! user would run it, with only the product binary installed: no sibling
//! repos, no package fetch.
//!
//! `KNOWN_FAILING` lists packages that fail `faber check` today with their
//! first error diagnostic identity. A listed package that starts passing, or
//! whose first error identity changes, fails the test; the allowlist can only
//! shrink or change with intent.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Packages that fail `faber check` when checked as a whole, as (package
/// directory, first error diagnostic identity).
const KNOWN_FAILING: &[(&str, &str)] = &[];

fn integration_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/norma-integration")
}

fn check_package(package: &Path) -> (String, Option<i32>) {
    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .arg("check")
        .arg(package)
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber check");
    (
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.code(),
    )
}

/// The first `error[CODE:issue]` identity in the diagnostic stream, if any.
fn first_error_identity(stderr: &str) -> Option<&str> {
    stderr.lines().find_map(|line| {
        let rest = line.strip_prefix("error[")?;
        rest.split_once(']').map(|(identity, _)| identity)
    })
}

#[test]
#[ignore = "corpus-wide sweep; run with scripta/corpus-sweeps norma-integration"]
fn norma_integration_packages_pass_faber_check() {
    let root = integration_root();
    let mut failures = Vec::new();
    let mut packages: Vec<_> = std::fs::read_dir(&root)
        .expect("read Norma integration directory")
        .map(|entry| entry.expect("read Norma integration entry").path())
        .filter(|path| path.join("faber.toml").is_file())
        .collect();
    packages.sort();
    assert!(!packages.is_empty(), "no Norma integration packages found");
    for name in ["na1-csv-https", "na2-https-stack"] {
        assert!(
            root.join(name).join("faber.toml").is_file(),
            "missing {name}"
        );
    }
    for (name, _) in KNOWN_FAILING {
        assert!(
            root.join(name).join("faber.toml").is_file(),
            "missing allowlisted package {name}"
        );
    }
    for package in packages {
        let name = package
            .file_name()
            .expect("package name")
            .to_str()
            .expect("UTF-8 package name");
        assert!(
            package.join("faber.toml").is_file(),
            "{} is not a package (no faber.toml)",
            package.display()
        );
        let known = KNOWN_FAILING.iter().find(|(dir, _)| *dir == name);
        let (stderr, status) = check_package(&package);
        match (status, known) {
            (Some(0), None) => {}
            (Some(0), Some((dir, identity))) => failures.push(format!(
                "{dir}: listed in KNOWN_FAILING ({identity}) but now passes `faber check`"
            )),
            (_, Some((dir, identity))) => {
                let actual = first_error_identity(&stderr).unwrap_or("<no error identity>");
                if actual != *identity {
                    failures.push(format!(
                        "{dir}: KNOWN_FAILING lists {identity}, but the first error is {actual} (exit {status:?})\n{stderr}"
                    ));
                }
            }
            (_, None) => {
                let actual = first_error_identity(&stderr).unwrap_or("<no error identity>");
                failures.push(format!(
                    "{name} (exit {status:?}, first error {actual}):\n{stderr}"
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "Norma integration packages failing the `faber check` gate:\n{}",
        failures.join("\n")
    );
}

#[cfg(feature = "run")]
#[test]
fn tls_integration_exchanges_and_stops() {
    let root = integration_root()
        .canonicalize()
        .expect("locate TLS fixtures");
    let work = tempfile::tempdir().expect("create TLS fixture directory");
    let certs = Command::new(root.join("gen-test-certs"))
        .arg(work.path())
        .status()
        .expect("generate local TLS fixture");
    assert!(certs.success(), "certificate generation failed");

    for (name, port_file) in [
        ("na1-csv-https", "na1-port"),
        ("na2-https-stack", "na2-port"),
    ] {
        let package = root.join(name);
        let mut server = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
            .arg("run")
            .arg(&package)
            .args(["--", "serve"])
            .current_dir(work.path())
            .env("TMPDIR", work.path())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn TLS server");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        while !work.path().join(port_file).exists() && std::time::Instant::now() < deadline {
            if server.try_wait().expect("poll TLS server").is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        if !work.path().join(port_file).exists() {
            let _ = server.kill();
            let output = server.wait_with_output().expect("reap TLS server");
            panic!(
                "{name}: server did not start: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        let mut client = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
            .arg("run")
            .arg(&package)
            .current_dir(work.path())
            .env("TMPDIR", work.path())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn TLS client");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        while client.try_wait().expect("poll TLS client").is_none()
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        if client.try_wait().expect("poll TLS client").is_none() {
            let _ = client.kill();
        }
        let client = client.wait_with_output().expect("reap TLS client");
        if !client.status.success() {
            let _ = server.kill();
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while server.try_wait().expect("poll TLS server").is_none()
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        if server.try_wait().expect("poll TLS server").is_none() {
            let _ = server.kill();
        }
        let output = server.wait_with_output().expect("reap TLS server");
        assert!(
            client.status.success(),
            "{name}: client: {}",
            String::from_utf8_lossy(&client.stderr)
        );
        assert!(
            output.status.success(),
            "{name}: server: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            String::from_utf8_lossy(&client.stdout).contains(if name.starts_with("na1") {
                "na1-ok"
            } else {
                "na2-ok"
            })
        );
    }
}
