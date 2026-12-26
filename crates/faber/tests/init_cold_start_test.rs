//! Cold-start command-line behavior for generated packages.
use std::process::Command;

fn faber(root: &std::path::Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .current_dir(root)
        .args(args)
        .output()
        .expect("run faber")
}

#[test]
fn init_does_not_materialize_cold_runtime_cache() {
    let root = tempfile::tempdir().unwrap();
    let cache = root.path().join("cache");
    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .current_dir(root.path())
        .env("HOME", root.path())
        .env("XDG_CACHE_HOME", &cache)
        .args(["init", "demo"])
        .output()
        .expect("run faber init");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(root.path().join("demo/faber.toml").is_file());
    assert!(root.path().join("demo/src/main.fab").is_file());
    assert!(root.path().join("demo/src/main.proba").is_file());
    assert!(!cache.exists(), "init created {}", cache.display());
    assert!(
        !stderr.contains("`norma` library was not found"),
        "{stderr}"
    );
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
fn configured_root_entry_is_not_reported_as_ignored() {
    let root = tempfile::tempdir().unwrap();
    assert!(faber(root.path(), &["init", "demo"]).status.success());
    let manifest_path = root.path().join("demo/faber.toml");
    let manifest = std::fs::read_to_string(&manifest_path)
        .unwrap()
        .replace("source = \"src\"", "source = \".\"");
    std::fs::write(&manifest_path, manifest).unwrap();
    std::fs::write(
        root.path().join("demo/main.fab"),
        "import from \"norma:console\"\n\nmain {\n    console.print(\"from root\")\n}\n",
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

#[cfg(unix)]
#[test]
fn referenced_root_file_is_not_reported_as_ignored() {
    let root = tempfile::tempdir().unwrap();
    assert!(faber(root.path(), &["init", "demo"]).status.success());
    let root_main = root.path().join("demo/main.fab");
    std::fs::write(&root_main, "@ public\nfn value() → signed { return 1 }\n").unwrap();
    std::os::unix::fs::symlink(&root_main, root.path().join("demo/src/helper.fab")).unwrap();
    std::fs::write(
        root.path().join("demo/src/main.fab"),
        "import from \"./helper\" let helper\n\nmain {\n    let signed n ← helper.value()\n    assert n ≡ 1\n}\n",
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
