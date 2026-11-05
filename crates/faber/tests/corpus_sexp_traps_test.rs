//! Execute the intentional aborts with the full suite's generated sexp oracles.
//!
//! These proofs require Racket and are explicit so ordinary CLI tests do not
//! silently skip the runtime assertions on hosts without that toolchain.
//! Run them with `cargo test -p faber --test corpus_sexp_traps_test -- --ignored`.

#![cfg(feature = "mir-sexp")]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const TRAPS: &str = include_str!("fixtures/sexp-runtime-traps.txt");

fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root")
}

/// Stage only the selected generated cases, preserving their pins and goldens.
/// An isolated workspace also keeps the counterfactual recipe out of the suite.
fn trap_suite(cases: &[&str]) -> tempfile::TempDir {
    let root = repository();
    let full = root.join("corpus-suites/full");
    let original: toml::Table = toml::from_str(
        &fs::read_to_string(full.join("corpus.toml")).expect("read full suite recipe"),
    )
    .expect("parse full suite recipe");
    let mut config = toml::Table::new();
    for name in ["version", "cases_dir", "domains"] {
        config.insert(name.to_owned(), original[name].clone());
    }
    let mut roots = toml::Table::new();
    roots.insert(
        "corpus".to_owned(),
        toml::Value::String(root.join("corpus").join("reference").display().to_string()),
    );
    config.insert("roots".to_owned(), toml::Value::Table(roots));
    let mut targets = toml::Table::new();
    targets.insert("sexp".to_owned(), original["targets"]["sexp"].clone());
    config.insert("targets".to_owned(), toml::Value::Table(targets));

    let temp = tempfile::tempdir().expect("temporary trap suite");
    fs::write(
        temp.path().join("corpus.toml"),
        toml::to_string(&config).expect("serialize trap suite recipe"),
    )
    .expect("write trap suite recipe");
    for case in cases {
        let relative = case.strip_prefix("corpus/").expect("corpus case id");
        let from = full.join("cases/language").join(relative);
        let to = temp.path().join("cases/language").join(relative);
        fs::create_dir_all(&to).expect("create trap case directory");
        for entry in fs::read_dir(&from).expect("read generated trap case") {
            let entry = entry.expect("generated case file");
            assert!(entry.file_type().expect("case file type").is_file());
            fs::copy(entry.path(), to.join(entry.file_name())).expect("copy generated case file");
        }
    }
    temp
}

fn run(suite: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["corpus", "--target", "sexp"])
        .arg(suite)
        .output()
        .expect("run sexp corpus proof")
}

fn records(output: &Output) -> Vec<serde_json::Value> {
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|line| serde_json::from_str(line).expect("corpus JSON line"))
        .collect()
}

#[test]
#[ignore = "requires racket on PATH; executes the 19 sexp runtime trap oracles"]
fn corpus_sexp_runtime_traps_reach_run_oracles() {
    let cases: Vec<_> = TRAPS.lines().collect();
    let expected: BTreeSet<_> = cases.iter().copied().collect();
    assert_eq!(cases.len(), 19);
    assert_eq!(expected.len(), 19, "trap case ids must be unique");
    let suite = trap_suite(&cases);
    let output = run(suite.path());
    assert!(
        output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let rows = records(&output);
    let case_rows: Vec<_> = rows.iter().filter(|row| row["type"] == "case").collect();
    assert_eq!(case_rows.len(), 19);
    let observed: BTreeSet<_> = case_rows
        .iter()
        .map(|row| row["case"].as_str().expect("case id"))
        .collect();
    assert_eq!(observed, expected);
    for row in case_rows {
        assert_eq!(row["target"], "sexp", "{row}");
        assert_eq!(row["status"], "pass", "{row}");
        assert_eq!(row["phase"], "run", "{row}");
        assert!(
            row["exit"].as_i64().is_some_and(|exit| exit != 0),
            "the run must actually abort: {row}"
        );
        assert_eq!(row["command"]["argv"][0], "racket", "{row}");
    }
    let summary = rows.last().expect("corpus summary");
    assert_eq!(summary["type"], "summary");
    assert_eq!(summary["cases"], 19);
    assert_eq!(summary["passed"], 19);
    assert_eq!(summary["not_applicable"], 0);
    assert_eq!(summary["expected_failures"], 0);
    assert_eq!(summary["failed"], 0);
}

#[test]
#[ignore = "requires racket on PATH; proves the eager build fails before the run oracle"]
fn corpus_sexp_eager_build_rejects_runtime_trap() {
    let suite = trap_suite(&["corpus/existing-home/tabula/reads-map.fab"]);
    let path = suite.path().join("corpus.toml");
    let mut config: toml::Value =
        toml::from_str(&fs::read_to_string(&path).expect("read trap recipe"))
            .expect("parse trap recipe");
    config["targets"]["sexp"]["build"] = toml::Value::Array(
        ["racket", "-t", "{source}"]
            .into_iter()
            .map(|arg| toml::Value::String(arg.to_owned()))
            .collect(),
    );
    fs::write(
        path,
        toml::to_string(&config).expect("serialize eager recipe"),
    )
    .expect("write eager recipe");

    let output = run(suite.path());
    assert!(!output.status.success(), "the eager build must fail");
    let rows = records(&output);
    assert_eq!(rows.len(), 2, "{rows:?}");
    let row = &rows[0];
    assert_eq!(
        row["case"], "corpus/existing-home/tabula/reads-map.fab",
        "{row}"
    );
    assert_eq!(row["status"], "fail", "{row}");
    assert_eq!(row["phase"], "build", "{row}");
    let reason = row["reason"].as_str().expect("build failure reason");
    assert!(reason.contains("build failed:"), "{row}");
    assert!(reason.contains("tabula missing key"), "{row}");
    assert_eq!(rows[1]["type"], "summary");
    assert_eq!(rows[1]["passed"], 0);
    assert_eq!(rows[1]["failed"], 1);
}
