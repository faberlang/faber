#![cfg(all(feature = "private-tests", feature = "hir-fhir", unix))]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output};

#[path = "support/temp.rs"]
mod temp;

fn plugin(home: &Path, distinct: bool, target: &str, failure: bool) {
    let dir = home.join(".faber/emitters");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("faber-emit-{target}"));
    let caps = format!(
        r#"{{"protocol_version":1,"target":"{target}","description":"mock","output_extension":"bin","supports_package":true,"supports_build":true,"distinct_build_verb":{distinct},"supports_run":false,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        radix_hir_fhir::SCHEMA_VERSION
    );
    let build = if failure {
        "exit 42"
    } else {
        "cat <<'ARTIFACT'\n#!/bin/sh\nprintf 'argument:%s\\n' \"$1\"\nprintf 'child stderr\\n' >&2\nexit 37\nARTIFACT"
    };
    fs::write(&path, format!("#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{caps}'\n  exit 0\nfi\n[ \"$1\" = build ] || exit 43\ncat >/dev/null\n{build}\n")).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

fn faber(home: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(args)
        .env("FABER_BARE_PLUGIN_DIR", home.join(".faber/emitters"))
        .env("HOME", home)
        .env("PATH", "/usr/bin:/bin")
        .output()
        .unwrap()
}

fn source(path: &Path) {
    fs::write(
        path,
        "+++\nlocale = \"en\"\n+++\nmain {\n    print \"Salve\"\n}\n",
    )
    .unwrap();
}

#[test]
fn go_run_builds_and_executes_single_file_and_package() {
    let dir = temp::TempDir::new("go-run", "execute");
    let home = dir.join("home");
    plugin(&home, true, "go", false);
    let plugin_path = home.join(".faber/emitters/faber-emit-go");
    let script = fs::read_to_string(&plugin_path).unwrap().replace(
        "cat >/dev/null",
        r#"if [ -n "$2" ]; then [ -f "$2/package.json" ] || exit 44; else cat >/dev/null; fi"#,
    );
    fs::write(&plugin_path, script).unwrap();
    let file = dir.join("demo.fab");
    source(&file);
    let pkg = dir.join("pkg");
    fs::create_dir_all(pkg.join("src")).unwrap();
    fs::write(pkg.join("faber.toml"), "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n").unwrap();
    source(&pkg.join("src/main.fab"));
    let package_entry = pkg.join("src/main.fab");
    for (flag, path) in [("--target", &file), ("-t", &pkg), ("-t", &package_entry)] {
        let output = faber(
            &home,
            &["run", flag, "go", path.to_str().unwrap(), "--", "hello"],
        );
        assert_eq!(
            output.status.code(),
            Some(37),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.stdout, b"argument:hello\n");
        assert!(String::from_utf8_lossy(&output.stderr).contains("child stderr"));
    }
}

#[test]
fn go_run_refuses_legacy_missing_and_failed_builds() {
    let dir = temp::TempDir::new("go-run", "refusal");
    let home = dir.join("home");
    let file = dir.join("demo.fab");
    source(&file);
    let args = ["run", "-t", "go", file.to_str().unwrap()];
    let missing = faber(&home, &args);
    assert!(!missing.status.success());
    assert!(missing.stdout.is_empty());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("faber-emit-go"));
    plugin(&home, false, "go", false);
    let legacy = faber(&home, &args);
    assert!(!legacy.status.success());
    assert!(legacy.stdout.is_empty());
    assert!(String::from_utf8_lossy(&legacy.stderr).contains("upgrade"));
    plugin(&home, true, "go", true);
    let failed = faber(&home, &args);
    assert!(!failed.status.success());
    assert_ne!(failed.status.code(), Some(37));
    assert!(failed.stdout.is_empty());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("failed"));
}

#[test]
fn go_run_capabilities_are_host_managed_and_conditional() {
    let dir = temp::TempDir::new("go-run", "targets");
    let home = dir.join("home");
    plugin(&home, true, "go", false);
    plugin(&home, true, "other", false);
    let output = faber(&home, &["targets"]);
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    let go = text
        .lines()
        .find(|line| line.starts_with("go ") && line.contains("plugin="))
        .unwrap();
    assert!(go.contains("run=yes"), "{go}");
    assert!(go.contains("declares_run=no"), "{go}");
    let other = text
        .lines()
        .find(|line| line.starts_with("other "))
        .unwrap();
    assert!(other.contains("run=no"), "{other}");
    plugin(&home, false, "go", false);
    let output = faber(&home, &["targets"]);
    let text = String::from_utf8(output.stdout).unwrap();
    let go = text
        .lines()
        .find(|line| line.starts_with("go ") && line.contains("plugin="))
        .unwrap();
    assert!(go.contains("run=no"), "{go}");
}

#[test]
fn go_run_refuses_unsupported_options_and_entryless_package() {
    let dir = temp::TempDir::new("go-run", "options");
    let home = dir.join("home");
    plugin(&home, true, "go", false);
    let file = dir.join("demo.fab");
    source(&file);
    for option in ["--safe", "--no-package", "--deny-warnings"] {
        let output = faber(&home, &["run", "-t", "go", option, file.to_str().unwrap()]);
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert_ne!(output.status.code(), Some(37));
    }
    let pkg = dir.join("library");
    fs::create_dir_all(pkg.join("src")).unwrap();
    fs::write(pkg.join("faber.toml"), "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[build]\nkind = \"lib\"\n\n[paths]\nsource = \"src\"\n").unwrap();
    source(&pkg.join("src/lib.fab"));
    let output = faber(&home, &["run", "-t", "go", pkg.to_str().unwrap()]);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert_ne!(output.status.code(), Some(37));
}

#[test]
fn go_run_rejects_incompatible_plugin_and_manifest_policies() {
    let dir = temp::TempDir::new("go-run", "incompatible");
    let home = dir.join("home");
    plugin(&home, true, "go", false);
    let plugin_path = home.join(".faber/emitters/faber-emit-go");
    let script = fs::read_to_string(&plugin_path).unwrap();
    fs::write(
        &plugin_path,
        script.replace("\"protocol_version\":1", "\"protocol_version\":999"),
    )
    .unwrap();
    let file = dir.join("demo.fab");
    source(&file);
    let output = faber(&home, &["run", "-t", "go", file.to_str().unwrap()]);
    assert!(!output.status.success());
    assert_ne!(output.status.code(), Some(37));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("protocol"));
    let output = faber(&home, &["targets"]);
    let rows = String::from_utf8(output.stdout).unwrap();
    let row = rows
        .lines()
        .find(|line| line.starts_with("go ") && line.contains("plugin="))
        .unwrap();
    assert!(row.contains("run=no"), "{row}");

    plugin(&home, true, "go", false);
    let pkg = dir.join("pkg");
    fs::create_dir_all(pkg.join("src")).unwrap();
    fs::write(pkg.join("faber.toml"), "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[device]\nsafe = true\n").unwrap();
    source(&pkg.join("src/main.fab"));
    let output = faber(&home, &["run", "-t", "go", pkg.to_str().unwrap()]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("manifest"));
    assert!(output.stdout.is_empty());
}

#[test]
fn go_run_spellings_are_accepted_by_clap() {
    let dir = temp::TempDir::new("go-run", "spelling");
    for flag in ["--target", "-t"] {
        let output = faber(&dir, &["run", flag, "go", "--help"]);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn go_corpus_default_uses_plugin_and_respects_override() {
    let dir = temp::TempDir::new("go-corpus", "recipe");
    let home = dir.join("home");
    let suite = dir.join("suite");
    fs::create_dir_all(&suite).unwrap();
    let manifest = suite.join("corpus.toml");
    fs::write(&manifest, "version = 1\ncases_dir = '.'\n").unwrap();
    fs::write(
        suite.join("main.fab"),
        "main {\n    print \"Salve\"\n}\n+++ text stdout\nSalve\n",
    )
    .unwrap();
    let args = [
        "corpus",
        "--target",
        "go",
        "--device",
        "cpu",
        suite.to_str().unwrap(),
    ];
    let missing = faber(&home, &args);
    assert_eq!(missing.status.code(), Some(69));
    assert!(String::from_utf8_lossy(&missing.stderr).contains("faber-emit-go"));

    plugin(&home, true, "go", false);
    let plugin_path = home.join(".faber/emitters/faber-emit-go");
    let incompatible = fs::read_to_string(&plugin_path)
        .unwrap()
        .replace("\"supports_build\":true", "\"supports_build\":false");
    fs::write(&plugin_path, incompatible).unwrap();
    let rejected = faber(&home, &args);
    let rows: Vec<serde_json::Value> = String::from_utf8_lossy(&rejected.stdout)
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows[0]["status"], "fail", "{rows:?}");
    assert_eq!(rows[0]["phase"], "build");
    assert!(
        rows[0]["reason"]
            .as_str()
            .unwrap()
            .contains("does not support build")
    );

    plugin(&home, true, "go", false);
    let plugin_path = home.join(".faber/emitters/faber-emit-go");
    let original = fs::read_to_string(&plugin_path).unwrap();
    let script = original.replace(
        "printf 'argument:%s\\n' \"$1\"\nprintf 'child stderr\\n' >&2\nexit 37",
        "printf 'Salve\\n'",
    );
    assert_ne!(
        script, original,
        "fixture must produce a successful artifact"
    );
    fs::write(&plugin_path, script).unwrap();
    let run = || faber(&home, &args);
    let passed = run();
    assert!(
        passed.status.success(),
        "{} {}",
        String::from_utf8_lossy(&passed.stdout),
        String::from_utf8_lossy(&passed.stderr)
    );
    let rows: Vec<serde_json::Value> = String::from_utf8_lossy(&passed.stdout)
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows[0]["status"], "pass", "{rows:?}");
    assert_eq!(rows[0]["phase"], "run");
    assert_eq!(rows.last().unwrap()["passed"], 1);
    fs::write(
        suite.join("main.fab"),
        "main {\n    print \"Salve\"\n}\n+++ text stdout\nwrong\n",
    )
    .unwrap();
    let mismatch = run();
    let rows: Vec<serde_json::Value> = String::from_utf8_lossy(&mismatch.stdout)
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows[0]["reason"], "stdout mismatch");

    plugin(&home, true, "go", true);
    let failed = run();
    let rows: Vec<serde_json::Value> = String::from_utf8_lossy(&failed.stdout)
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows[0]["status"], "fail", "{rows:?}");
    assert_eq!(rows[0]["phase"], "build");
    assert_eq!(rows.last().unwrap()["failed"], 1);

    fs::remove_file(plugin_path).unwrap();
    fs::write(
        manifest,
        "version = 1\ncases_dir = '.'\n[targets.go]\nmode = 'none'\n",
    )
    .unwrap();
    let overridden = run();
    let rows: Vec<serde_json::Value> = String::from_utf8_lossy(&overridden.stdout)
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows[0]["phase"], "setup", "{rows:?}");
    assert_eq!(rows[0]["status"], "fail");
}
