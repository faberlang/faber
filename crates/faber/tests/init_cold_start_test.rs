//! Cold-start command-line behavior for generated packages.
use std::process::Command;

fn faber(root: &std::path::Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .current_dir(root)
        .args(args)
        .output()
        .expect("run faber")
}

#[test]
fn fresh_package_checks_runs_and_tests_without_warnings() {
    let root = tempfile::tempdir().unwrap();
    for args in [
        vec!["init", "demo"],
        vec!["check", "demo"],
        vec!["run", "demo"],
        vec!["test", "demo"],
    ] {
        let output = faber(root.path(), &args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{args:?}: {stderr}");
        assert!(
            !stderr.to_lowercase().contains("warning"),
            "{args:?}: {stderr}"
        );
    }
}

#[test]
fn no_tests_reports_localized_discovery_help() {
    let root = tempfile::tempdir().unwrap();
    assert!(faber(root.path(), &["init", "demo"]).status.success());
    std::fs::remove_file(root.path().join("demo/src/main.proba")).unwrap();
    let output = faber(root.path(), &["test", "demo"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(stderr.contains("error: no test cases discovered\n  hint: write test \"name\" { assert ... }\n  hint: test files are discovered in src/*.proba"), "{stderr}");
    let output = faber(root.path(), &["test", "demo", "--diagnostics-locale", "la"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(
        stderr.contains("nullae probationes proba inventae sunt"),
        "{stderr}"
    );
    assert!(stderr.contains("test \"nomen\" { assert ... }"), "{stderr}");
    let output = faber(root.path(), &["test", "demo", "--allow-no-tests"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(
        stderr.contains("warning: no test cases discovered"),
        "{stderr}"
    );
}

#[test]
fn check_and_run_advise_about_ignored_root_entry() {
    let root = tempfile::tempdir().unwrap();
    assert!(faber(root.path(), &["init", "demo"]).status.success());
    std::fs::write(root.path().join("demo/main.fab"), "main {}\n").unwrap();
    for command in ["check", "run"] {
        let output = faber(root.path(), &[command, "demo"]);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{command}: {stderr}");
        assert!(
            stderr.contains("./main.fab is ignored; the package entry is src/main.fab"),
            "{command}: {stderr}"
        );
    }
}

#[test]
fn referenced_root_file_is_not_reported_as_ignored() {
    let root = tempfile::tempdir().unwrap();
    assert!(faber(root.path(), &["init", "demo"]).status.success());
    std::fs::write(
        root.path().join("demo/main.fab"),
        "+++\ngroup = \"helper\"\n+++\n\n@ public\nfn value() → int { return 1 }\n",
    )
    .unwrap();
    std::fs::write(
        root.path().join("demo/src/main.fab"),
        "import from \"../main\" helper\n\nmain {\n    let int n ← helper.value()\n}\n",
    )
    .unwrap();
    for command in ["check", "run"] {
        let output = faber(root.path(), &[command, "demo"]);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !stderr.contains("main.fab is ignored"),
            "{command}: {stderr}"
        );
        assert!(output.status.success(), "{command}: {stderr}");
    }
}
