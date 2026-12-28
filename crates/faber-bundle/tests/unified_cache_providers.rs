#![cfg(feature = "emit-rust")]
//! Exercise the production unified corpus path with multiple external providers.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn write(path: &Path, text: &str) {
    fs::create_dir_all(path.parent().expect("parent")).expect("create fixture directory");
    fs::write(path, text).expect("write fixture");
}

fn metadata_in(root: &Path) -> Option<PathBuf> {
    for entry in fs::read_dir(root).ok()? {
        let path = entry.ok()?.path();
        if path.is_dir() {
            if let Some(found) = metadata_in(&path) {
                return Some(found);
            }
        } else if path.file_name().is_some_and(|name| name == "metadata.json") {
            return Some(path);
        }
    }
    None
}

fn run(
    entry: &Path,
    library_home: &Path,
    cache: &Path,
) -> (std::process::ExitStatus, serde_json::Value) {
    let output = Command::new(env!("CARGO_BIN_EXE_faber-thin"))
        .args([
            "corpus",
            "--unified",
            "--targets",
            "clif-jit",
            "--cache-dir",
        ])
        .arg(cache)
        .arg("--library-home")
        .arg(library_home)
        .arg(entry)
        .output()
        .expect("run bundled corpus");
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 corpus output");
    let row = stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .find(|row| row["target"] == "clif-jit")
        .unwrap_or_else(|| {
            panic!(
                "missing corpus target row: {stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            )
        });
    (output.status, row)
}

#[test]
fn native_multiple_providers_reuse_and_recheck_behavior() {
    let temp = tempfile::tempdir().expect("fixture root");
    let home = temp.path().join("libraries");
    let app = temp.path().join("app");
    let mut lock = String::new();
    for (name, value) in [("first", 2), ("second", 3)] {
        let library = home.join(name);
        write(
            &library.join("faber.toml"),
            &format!(
                "[package]\nname = \"{name}\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n[library]\nprovider = \"{name}\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n[locale]\nlocale = \"en\"\n"
            ),
        );
        let source = if name == "first" {
            format!(
                "+++ toml\nlocale = \"la\"\n\n+++ faber\n@ publica\nfunctio value() → signatus {{\n    redde {value}\n}}\n"
            )
        } else {
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"first:lib\" let first\n@ public\nfn value() → signed {\n    return first.value() + 1\n}\n".to_owned()
        };
        write(&library.join("src/lib.fab"), &source);
        let path = library.display();
        lock.push_str(&format!("[[package]]\nname = \"{name}\"\nversion = \"1.0.0\"\nsource = \"path:{path}\"\npackage_root = \"{path}\"\nkind = \"source\"\ntarget_language = \"\"\ntarget_triple = \"\"\ntarget_manifest = \"\"\ninterface_root = \"{path}/src\"\nartifact = \"\"\ncrate = \"\"\nrustc = \"\"\n"));
    }
    write(
        &app.join("faber.toml"),
        "[package]\nname = \"app\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[dependencies]\nfirst = \"1.0.0\"\nsecond = \"1.0.0\"\n[build]\nkind = \"bin\"\n[locale]\nlocale = \"en\"\n",
    );
    write(&app.join("faber.lock"), &lock);
    let entry = app.join("src/main.fab");
    write(
        &entry,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./leaf\" let leaf\nimport from \"first:lib\" let first\nimport from \"second:lib\" let second\nimport from \"faber:console\"\nmain {\n    assert first.value() ≡ 2\n    assert second.value() ≡ 3\n    let signed total ← first.value() + second.value() + leaf.value()\n    console.out ⇇ \"§\\n\"(total)\n}\n\n+++ text stdout\n8\n",
    );
    let leaf = app.join("src/leaf.fab");
    let leaf_v1 = "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn value() → signed {\n    return 3\n}\n";
    write(&leaf, leaf_v1);
    let cache = temp.path().join("cache");

    let (status, cold) = run(&entry, &home, &cache);
    assert!(status.success(), "cold: {cold}");
    assert_eq!(cold["status"], "pass");
    assert_eq!(cold["cache_status"], "miss");
    assert_eq!(cold["frontend_analyses"], 2);
    assert!(cold["cache_baseline_digest"].as_str().is_some());
    assert_eq!(cold["verdicts_reused"], false);
    let metadata = metadata_in(&cache).expect("cache metadata");
    let record: serde_json::Value =
        serde_json::from_slice(&fs::read(&metadata).expect("read metadata"))
            .expect("metadata JSON");
    for provider in ["first:lib", "second:lib", "faber:console"] {
        assert!(
            record["providers"][provider]["source_hash"]
                .as_str()
                .is_some(),
            "{provider}: {record}"
        );
    }
    assert_ne!(
        record["providers"]["first:lib"]["reader_digest"],
        record["providers"]["second:lib"]["reader_digest"]
    );

    let (status, warm) = run(&entry, &home, &cache);
    assert!(status.success(), "warm: {warm}");
    assert_eq!(warm["status"], "pass");
    assert_eq!(warm["cache_status"], "hit");
    assert_eq!(warm["frontend_analyses"], 0);
    assert_eq!(warm["verdicts_reused"], false);

    // The unchanged oracle must fail after the leaf edit, proving the target ran fresh code.
    write(&leaf, &leaf_v1.replace("return 3", "return 4"));
    let (status, edited) = run(&entry, &home, &cache);
    assert!(!status.success(), "edited: {edited}");
    assert_eq!(edited["status"], "fail");
    assert_eq!(edited["cache_status"], "partial-hit");
    assert_eq!(edited["frontend_analyses"], 1);
    assert_eq!(edited["reanalyzed_modules"], 1);
    assert_eq!(edited["skipped_modules"], 1);
    assert_eq!(edited["verdicts_reused"], false);

    write(&leaf, leaf_v1);
    let provider = home.join("second/src/lib.fab");
    let provider_v1 = fs::read_to_string(&provider).expect("provider source");
    write(
        &provider,
        &provider_v1.replace("first.value() + 1", "first.value() + 2"),
    );
    let (status, changed_provider) = run(&entry, &home, &cache);
    assert!(!status.success(), "changed provider: {changed_provider}");
    assert_eq!(changed_provider["status"], "fail");
    assert_eq!(changed_provider["cache_status"], "miss");
    assert_ne!(changed_provider["frontend_analyses"], 0);
    assert_eq!(changed_provider["verdicts_reused"], false);
    write(&provider, &provider_v1);
    write(&metadata, "{ invalid metadata");
    let (status, repaired) = run(&entry, &home, &cache);
    assert!(status.success(), "repaired: {repaired}");
    assert_eq!(repaired["status"], "pass");
    assert_eq!(repaired["cache_status"], "miss");
    assert_eq!(repaired["cache_miss_reason"], "corrupt_entry");
    assert_eq!(repaired["frontend_analyses"], 2);
    assert_eq!(repaired["verdicts_reused"], false);
    let (status, warm_repaired) = run(&entry, &home, &cache);
    assert!(status.success(), "warm repaired: {warm_repaired}");
    assert_eq!(warm_repaired["status"], "pass");
    assert_eq!(warm_repaired["cache_status"], "hit");
    assert_eq!(warm_repaired["frontend_analyses"], 0);
    assert_eq!(warm_repaired["verdicts_reused"], false);
}

#[test]
fn deprecated_console_warning_does_not_create_a_baseline() {
    let temp = tempfile::tempdir().expect("fixture root");
    let entry = temp.path().join("main.fab");
    write(
        &entry,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    print \"legacy\"\n}\n\n+++ text stdout\nlegacy\n",
    );
    let home = temp.path().join("libraries");
    fs::create_dir_all(&home).expect("library home");
    let cache = temp.path().join("cache");
    for _ in 0..2 {
        let (status, row) = run(&entry, &home, &cache);
        assert!(status.success(), "warning-bearing execution: {row}");
        assert_eq!(row["status"], "pass");
        assert_eq!(row["cache_status"], "miss");
        assert_eq!(row["cache_miss_reason"], "warning_bearing_build");
        assert!(row.get("cache_baseline_digest").is_none());
        assert_eq!(row["frontend_analyses"], 1);
        assert_eq!(row["verdicts_reused"], false);
    }
}

#[test]
fn qualified_self_import_reuses_local_graph() {
    let temp = tempfile::tempdir().expect("fixture root");
    let home = temp.path().join("libraries");
    let root = home.join("local");
    write(
        &root.join("faber.toml"),
        "[package]\nname = \"local\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n[library]\nprovider = \"local\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n[locale]\nlocale = \"en\"\n",
    );
    let entry = root.join("src/main.fab");
    write(
        &entry,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"local:helper\" let helper\nmain {\n    assert helper.value() ≡ 1\n}\n",
    );
    let helper = root.join("src/helper.fab");
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn value() → signed {\n    return 1\n}\n";
    write(&helper, source);
    let cache = temp.path().join("cache");
    let (status, cold) = run(&entry, &home, &cache);
    assert!(status.success(), "cold: {cold}");
    assert_eq!(cold["cache_status"], "miss");
    assert!(cold["cache_baseline_digest"].as_str().is_some());
    assert_eq!(cold["frontend_analyses"], 2);
    let (status, warm) = run(&entry, &home, &cache);
    assert!(status.success(), "warm: {warm}");
    assert_eq!(warm["cache_status"], "hit");
    assert_eq!(warm["frontend_analyses"], 0);
    assert_eq!(warm["verdicts_reused"], false);
    write(&helper, &source.replace("return 1", "return 2"));
    let (status, changed) = run(&entry, &home, &cache);
    assert!(!status.success(), "changed: {changed}");
    assert_eq!(changed["cache_status"], "partial-hit");
    assert_eq!(changed["frontend_analyses"], 1);
    assert_eq!(changed["skipped_modules"], 1);
    assert_eq!(changed["verdicts_reused"], false);
}
