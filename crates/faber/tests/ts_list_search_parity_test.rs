//! Execute list-search optional results on TypeScript and compare with the runner.
//!
//! This is a focused runtime proof, not an emitted-text assertion. Node and
//! strict tsc are required; unavailable tools must fail rather than skip it.

#![cfg(all(feature = "hir-ts", feature = "runner"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const CASE: &str = "concept/reperta/methodi-reperta.fab";
const CASE_ID: &str = "corpus/concept/reperta/methodi-reperta.fab";

fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root")
}

/// Reuse the full suite's case, oracle and strict TypeScript recipe, but keep
/// generated artifacts private to this test instead of the shared full suite.
fn focused_suite(root: &Path) -> tempfile::TempDir {
    let full = root.join("corpus-suites/full");
    let original: toml::Table = toml::from_str(
        &fs::read_to_string(full.join("corpus.toml")).expect("read full suite recipe"),
    )
    .expect("parse full suite recipe");
    let mut config = toml::Table::new();
    for name in ["version", "cases_dir", "domains", "expectations"] {
        config.insert(name.to_owned(), original[name].clone());
    }
    let mut roots = toml::Table::new();
    roots.insert(
        "corpus".to_owned(),
        toml::Value::String(root.join("corpus").display().to_string()),
    );
    config.insert("roots".to_owned(), toml::Value::Table(roots));
    let mut recipe = original["targets"]["ts"].clone();
    recipe["runtime"] = toml::Value::String(root.join("runtime/typescript").display().to_string());
    let mut targets = toml::Table::new();
    targets.insert("ts".to_owned(), recipe);
    config.insert("targets".to_owned(), toml::Value::Table(targets));

    let temp = tempfile::tempdir().expect("temporary list-search suite");
    fs::write(
        temp.path().join("corpus.toml"),
        toml::to_string(&config).expect("serialize focused suite"),
    )
    .expect("write focused suite recipe");
    let relative = Path::new("cases/language").join(CASE);
    let from = full.join(&relative);
    let to = temp.path().join(relative);
    fs::create_dir_all(&to).expect("create focused case directory");
    fs::copy(from.join("case.toml"), to.join("case.toml")).expect("copy full suite case manifest");
    temp
}

fn output(command: &mut Command) -> Output {
    command
        .stdin(Stdio::null())
        .output()
        .expect("spawn list-search proof subprocess")
}

#[test]
fn ts_list_search_matches_runner_and_full_suite_stdout() {
    let root = repository();
    let runner = output(
        Command::new(env!("CARGO_BIN_EXE_faber"))
            .args(["run", "--device", "reference"])
            .arg(root.join("corpus").join("reference").join(CASE))
            .current_dir(&root),
    );
    assert!(runner.status.success(), "runner failed: {runner:?}");
    assert!(runner.stderr.is_empty(), "runner stderr: {runner:?}");

    let suite = focused_suite(&root);
    let corpus = output(
        Command::new(env!("CARGO_BIN_EXE_faber"))
            .args(["corpus", "--target", "ts", "--case", CASE_ID])
            .arg(suite.path())
            .current_dir(&root),
    );
    assert!(corpus.status.success(), "TS corpus failed: {corpus:?}");
    let rows: Vec<serde_json::Value> = std::str::from_utf8(&corpus.stdout)
        .expect("UTF-8 corpus output")
        .lines()
        .map(|line| serde_json::from_str(line).expect("corpus JSON line"))
        .collect();
    assert_eq!(rows.len(), 2, "one case and one summary: {rows:?}");
    let row = &rows[0];
    assert_eq!(row["type"], "case", "{row}");
    assert_eq!(row["case"], CASE_ID, "{row}");
    assert_eq!(row["target"], "ts", "{row}");
    assert_eq!(row["status"], "pass", "{row}");
    assert_eq!(row["phase"], "run", "{row}");
    assert_eq!(row["exit"], 0, "{row}");
    assert_eq!(row["build_command"]["argv"][0], "tsc", "{row}");
    assert_eq!(row["command"]["argv"][0], "node", "{row}");
    assert_eq!(rows[1]["type"], "summary", "{rows:?}");
    assert_eq!(rows[1]["cases"], 1, "{rows:?}");
    assert_eq!(rows[1]["passed"], 1, "{rows:?}");
    assert_eq!(rows[1]["failed"], 0, "{rows:?}");

    // Corpus rows record the replay command, not the program's stdout. Run
    // that same artifact to compare raw bytes, without corpus normalization.
    let argv = row["command"]["argv"].as_array().expect("TS replay argv");
    let argv: Vec<_> = argv
        .iter()
        .map(|arg| arg.as_str().expect("replay argument"))
        .collect();
    let ts = output(
        Command::new(argv[0])
            .args(&argv[1..])
            .current_dir(row["command"]["cwd"].as_str().expect("TS replay cwd")),
    );
    assert!(ts.status.success(), "TS execution failed: {ts:?}");
    assert!(ts.stderr.is_empty(), "TS stderr: {ts:?}");
    let expected = radix::module::driver::stream_section_text(
        &fs::read_to_string(root.join("corpus").join("reference").join(CASE))
            .expect("read corpus case"),
        radix::module::driver::SectionStream::Stdout,
    )
    .expect("the corpus case carries a +++ stdout section")
    .into_bytes();
    assert_eq!(runner.stdout, expected, "runner/full suite stdout");
    assert_eq!(ts.stdout, runner.stdout, "TS/runner stdout parity");
    eprintln!(
        "{CASE_ID}: runner and strict TS/Node match all {} stdout bytes",
        expected.len()
    );
}
