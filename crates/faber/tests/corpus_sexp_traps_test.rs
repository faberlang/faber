//! Execute the intentional aborts with their known sexp oracles.
//!
//! These proofs require Racket and are explicit so ordinary CLI tests do not
//! silently skip the runtime assertions on hosts without that toolchain.
//! Run them with `cargo test -p faber --test integration corpus_sexp_traps_test:: -- --ignored`.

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

/// Stage only the selected cases, as a reference suite of their own with their known
/// results, so a counterfactual recipe stays out of the real suite. The sexp lane uses the
/// harness default recipe unless `sexp_recipe` overrides it.
fn trap_suite(cases: &[&str], sexp_recipe: Option<&str>) -> tempfile::TempDir {
    let root = repository();
    let known: serde_json::Map<String, serde_json::Value> = serde_json::from_str(
        &fs::read_to_string(root.join("corpus/known-results.json")).expect("read known results"),
    )
    .expect("parse known results");
    let temp = tempfile::tempdir().expect("temporary trap suite");
    let mut staged = serde_json::Map::new();
    for case in cases {
        let to = temp.path().join(case);
        fs::create_dir_all(to.parent().expect("case parent")).expect("create trap case directory");
        fs::copy(root.join("corpus").join(case), &to).expect("copy trap case");
        staged.insert((*case).to_owned(), known[*case].clone());
    }
    fs::write(
        temp.path().join("known-results.json"),
        serde_json::to_string(&staged).expect("serialize staged known results"),
    )
    .expect("write staged known results");
    let mut manifest =
        "version = 1\ncases_dir = \".\"\nknown_results = \"../known-results.json\"\n".to_owned();
    if let Some(recipe) = sexp_recipe {
        manifest.push_str(recipe);
    }
    fs::write(temp.path().join("reference/corpus.toml"), manifest).expect("write trap suite");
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
    let expected: BTreeSet<_> = cases
        .iter()
        .map(|case| case.strip_prefix("reference/").expect("reference case"))
        .collect();
    assert_eq!(cases.len(), 19);
    assert_eq!(expected.len(), 19, "trap case ids must be unique");
    let suite = trap_suite(&cases, None);
    let output = run(&suite.path().join("reference"));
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
    let suite = trap_suite(
        &["reference/existing-home/tabula/reads-map.fab"],
        Some(
            "\n[targets.sexp]\nemit = \"sexp\"\nextension = \"rkt\"\n\
             build = [\"racket\", \"-t\", \"{source}\"]\nrun = [\"racket\", \"{source}\"]\n",
        ),
    );
    let output = run(&suite.path().join("reference"));
    assert!(!output.status.success(), "the eager build must fail");
    let rows = records(&output);
    assert_eq!(rows.len(), 2, "{rows:?}");
    let row = &rows[0];
    assert_eq!(row["case"], "existing-home/tabula/reads-map.fab", "{row}");
    assert_eq!(row["status"], "fail", "{row}");
    assert_eq!(row["phase"], "build", "{row}");
    let reason = row["reason"].as_str().expect("build failure reason");
    assert!(reason.contains("build failed:"), "{row}");
    assert!(reason.contains("tabula missing key"), "{row}");
    assert_eq!(rows[1]["type"], "summary");
    assert_eq!(rows[1]["passed"], 0);
    assert_eq!(rows[1]["failed"], 1);
}
