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
        "cat <<'ARTIFACT'\n#!/bin/sh\nprintf 'argument:%s\\n' \"$@\"\nprintf 'child stderr\\n' >&2\nexit 37\nARTIFACT"
    };
    fs::write(&path, format!("#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{caps}'\n  exit 0\nfi\n[ \"$1\" = build ] || exit 43\ncat >/dev/null\n{build}\n")).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

fn faber(home: &Path, args: &[&str]) -> Output {
    fs::create_dir_all(home.parent().unwrap().join("scratch")).unwrap();
    Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(args)
        .env("FABER_BARE_PLUGIN_DIR", home.join(".faber/emitters"))
        .env("HOME", home)
        .env("PATH", "/usr/bin:/bin")
        .env("TMPDIR", home.parent().unwrap().join("scratch"))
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
fn swift_run_builds_and_executes_single_file_and_package() {
    let dir = temp::TempDir::new("swift-run", "execute");
    let home = dir.join("home");
    plugin(&home, true, "swift", false);
    let plugin_path = home.join(".faber/emitters/faber-emit-swift");
    let script = fs::read_to_string(&plugin_path).unwrap().replace(
        "cat >/dev/null",
        r#"if [ -n "$2" ]; then [ -f "$2/package.json" ] && grep -q '+++ sexp hir' "$2"/*.fab || exit 44; else grep '+++ sexp hir' >/dev/null || exit 45; fi"#,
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
            &[
                "run",
                flag,
                "swift",
                path.to_str().unwrap(),
                "--",
                "hello",
                "two words",
            ],
        );
        assert_eq!(
            output.status.code(),
            Some(37),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.stdout, b"argument:hello\nargument:two words\n");
        assert!(String::from_utf8_lossy(&output.stderr).contains("child stderr"));
        assert_eq!(fs::read_dir(dir.join("scratch")).unwrap().count(), 0);
    }
}

#[test]
fn swift_run_refuses_legacy_missing_and_failed_builds() {
    let dir = temp::TempDir::new("swift-run", "refusal");
    let home = dir.join("home");
    let file = dir.join("demo.fab");
    source(&file);
    let args = ["run", "-t", "swift", file.to_str().unwrap()];
    for flag in ["--target", "-t"] {
        let missing = faber(&home, &["run", flag, "swift", file.to_str().unwrap()]);
        assert!(String::from_utf8_lossy(&missing.stderr).contains("faber-emit-swift"));
    }
    let missing = faber(&home, &args);
    assert!(!missing.status.success());
    assert!(missing.stdout.is_empty());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("faber-emit-swift"));
    plugin(&home, false, "swift", false);
    let legacy = faber(&home, &args);
    assert!(!legacy.status.success());
    assert!(legacy.stdout.is_empty());
    assert!(String::from_utf8_lossy(&legacy.stderr).contains("upgrade"));
    let plugin_path = home.join(".faber/emitters/faber-emit-swift");
    plugin(&home, true, "swift", false);
    let script = fs::read_to_string(&plugin_path).unwrap();
    fs::write(
        &plugin_path,
        script.replace("\"supports_build\":true", "\"supports_build\":false"),
    )
    .unwrap();
    let no_build = faber(&home, &args);
    assert!(!no_build.status.success());
    assert!(no_build.stdout.is_empty());
    assert!(String::from_utf8_lossy(&no_build.stderr).contains("does not support build"));
    plugin(&home, true, "swift", true);
    let failed = faber(&home, &args);
    assert!(!failed.status.success());
    assert_ne!(failed.status.code(), Some(37));
    assert!(failed.stdout.is_empty());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("failed"));
    assert_eq!(fs::read_dir(dir.join("scratch")).unwrap().count(), 0);
}

#[test]
fn swift_run_capabilities_are_host_managed_and_conditional() {
    let dir = temp::TempDir::new("swift-run", "targets");
    let home = dir.join("home");
    plugin(&home, true, "swift", false);
    plugin(&home, true, "other", false);
    let other_path = home.join(".faber/emitters/faber-emit-other");
    let other_script = fs::read_to_string(&other_path)
        .unwrap()
        .replace("\"supports_run\":false", "\"supports_run\":true");
    fs::write(other_path, other_script).unwrap();
    let output = faber(&home, &["targets"]);
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    let swift = text
        .lines()
        .find(|line| line.starts_with("swift ") && line.contains("plugin="))
        .unwrap();
    assert!(swift.contains("run=yes"), "{swift}");
    assert!(swift.contains("declares_run=no"), "{swift}");
    let other = text
        .lines()
        .find(|line| line.starts_with("other "))
        .unwrap();
    assert!(other.contains("run=no"), "{other}");
    assert!(other.contains("declares_run=yes"), "{other}");
    let swift_path = home.join(".faber/emitters/faber-emit-swift");
    let swift_script = fs::read_to_string(&swift_path).unwrap();
    fs::write(
        &swift_path,
        swift_script.replace("\"supports_run\":false", "\"supports_run\":true"),
    )
    .unwrap();
    let output = faber(&home, &["targets"]);
    let text = String::from_utf8(output.stdout).unwrap();
    let swift = text
        .lines()
        .find(|line| line.starts_with("swift ") && line.contains("plugin="))
        .unwrap();
    assert!(swift.contains("run=yes"), "{swift}");
    assert!(swift.contains("declares_run=yes"), "{swift}");
    plugin(&home, false, "swift", false);
    let output = faber(&home, &["targets"]);
    let text = String::from_utf8(output.stdout).unwrap();
    let swift = text
        .lines()
        .find(|line| line.starts_with("swift ") && line.contains("plugin="))
        .unwrap();
    assert!(swift.contains("run=no"), "{swift}");
}

#[test]
fn swift_run_refuses_unsupported_options_and_entryless_package() {
    let dir = temp::TempDir::new("swift-run", "options");
    let home = dir.join("home");
    plugin(&home, true, "swift", false);
    let file = dir.join("demo.fab");
    source(&file);
    for option in ["--safe", "--no-package", "--deny-warnings"] {
        let output = faber(
            &home,
            &["run", "-t", "swift", option, file.to_str().unwrap()],
        );
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert_ne!(output.status.code(), Some(37));
    }
    let pkg = dir.join("library");
    fs::create_dir_all(pkg.join("src")).unwrap();
    fs::write(pkg.join("faber.toml"), "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[build]\nkind = \"lib\"\n\n[paths]\nsource = \"src\"\n").unwrap();
    source(&pkg.join("src/lib.fab"));
    let output = faber(&home, &["run", "-t", "swift", pkg.to_str().unwrap()]);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert_ne!(output.status.code(), Some(37));
}

#[test]
fn swift_run_rejects_incompatible_plugin_and_manifest_policies() {
    let dir = temp::TempDir::new("swift-run", "incompatible");
    let home = dir.join("home");
    plugin(&home, true, "swift", false);
    let plugin_path = home.join(".faber/emitters/faber-emit-swift");
    let script = fs::read_to_string(&plugin_path).unwrap();
    fs::write(
        &plugin_path,
        script.replace("\"protocol_version\":1", "\"protocol_version\":999"),
    )
    .unwrap();
    let file = dir.join("demo.fab");
    source(&file);
    let output = faber(&home, &["run", "-t", "swift", file.to_str().unwrap()]);
    assert!(!output.status.success());
    assert_ne!(output.status.code(), Some(37));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("protocol"));
    let output = faber(&home, &["targets"]);
    let rows = String::from_utf8(output.stdout).unwrap();
    let row = rows
        .lines()
        .find(|line| line.starts_with("swift ") && line.contains("plugin="))
        .unwrap();
    assert!(row.contains("run=no"), "{row}");

    plugin(&home, true, "swift", false);
    let script = fs::read_to_string(&plugin_path).unwrap();
    fs::write(
        &plugin_path,
        script.replace(
            &format!("\"schema_version\":{}", radix_hir_fhir::SCHEMA_VERSION),
            "\"schema_version\":999999",
        ),
    )
    .unwrap();
    let schema = faber(&home, &["run", "-t", "swift", file.to_str().unwrap()]);
    assert!(!schema.status.success());
    assert!(schema.stdout.is_empty());
    assert!(String::from_utf8_lossy(&schema.stderr).contains("schema"));

    plugin(&home, true, "swift", false);
    let script = fs::read_to_string(&plugin_path).unwrap();
    fs::write(
        &plugin_path,
        script.replace("\"supports_package\":true", "\"supports_package\":false"),
    )
    .unwrap();
    let pkg = dir.join("pkg");
    fs::create_dir_all(pkg.join("src")).unwrap();
    source(&pkg.join("src/main.fab"));
    fs::write(pkg.join("faber.toml"), "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n").unwrap();
    let no_package = faber(&home, &["run", "-t", "swift", pkg.to_str().unwrap()]);
    assert!(!no_package.status.success());
    assert!(String::from_utf8_lossy(&no_package.stderr).contains("does not support packages"));
    plugin(&home, true, "swift", false);
    fs::write(pkg.join("faber.toml"), "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[device]\nsafe = true\n").unwrap();
    let output = faber(&home, &["run", "-t", "swift", pkg.to_str().unwrap()]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("manifest"));
    assert!(output.stdout.is_empty());
}

#[test]
fn swift_run_spellings_are_accepted_by_clap() {
    let dir = temp::TempDir::new("swift-run", "spelling");
    for flag in ["--target", "-t"] {
        let output = faber(&dir.join("home"), &["run", flag, "swift", "--help"]);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
