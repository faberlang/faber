//! End-to-end unified fixture contracts with the bundled emitters.
#![cfg(all(feature = "all-emitters", unix))]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_faber-full")
}

fn run(args: &[&str]) -> Output {
    Command::new(binary())
        .args(args)
        .output()
        .expect("run faber")
}

fn corpus(input: &Path, targets: &str) -> Vec<serde_json::Value> {
    let output = run(&[
        "corpus",
        input.to_str().unwrap(),
        "--unified",
        "--targets",
        targets,
    ]);
    let rows: Vec<_> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|line| serde_json::from_str(line).expect("JSON row"))
        .collect();
    assert!(
        !rows.is_empty(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    rows
}

fn row<'a>(rows: &'a [serde_json::Value], target: &str) -> &'a serde_json::Value {
    rows.iter()
        .find(|row| row["target"] == target)
        .unwrap_or_else(|| panic!("missing {target}: {rows:?}"))
}

#[test]
fn library_fallback_requires_validated_lower_and_preserves_oracles() {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/concept/generics/prae.fab");
    let c_only = corpus(&fixture, "c");
    assert_eq!(row(&c_only, "c")["status"], "pass", "{c_only:?}");
    assert_eq!(row(&c_only, "c")["phase"], "lower", "{c_only:?}");
    let targets = "isa,clif-jit,c,go";
    let combined = corpus(&fixture, targets);
    for target in targets.split(',') {
        assert_eq!(row(&combined, target)["status"], "pass", "{combined:?}");
    }

    let temp = tempfile::tempdir().unwrap();
    let mismatch = temp.path().join("mismatch.fab");
    let source = std::fs::read_to_string(&fixture).unwrap().replace(
        "[case.expect]\n",
        "[case.expect]\nstdout_contains = \"required output\"\n",
    );
    std::fs::write(&mismatch, source).unwrap();
    let mismatch_rows = corpus(&mismatch, "c");
    assert_eq!(
        row(&mismatch_rows, "c")["status"],
        "fail",
        "{mismatch_rows:?}"
    );

    // This declaration is accepted by analysis but MIR lowering rejects walking a stored
    // generator twice (the same contract is exercised by bound_generator_test).
    let invalid = temp.path().join("invalid-lower.fab");
    std::fs::write(
        &invalid,
        r#"+++ toml
locale = "en"
[case.expect]
check_only = true
+++ faber
fn marked(signed x) generator → signed {
    yield x
}
fn double_walk() {
    let _ values ← marked(3)
    for from values let n {}
    for from values let n {}
}
"#,
    )
    .unwrap();
    let path = invalid.to_str().unwrap();
    let checked = run(&["check", path]);
    assert!(
        checked.status.success(),
        "{}",
        String::from_utf8_lossy(&checked.stderr)
    );
    let lowered = run(&["check", "--lower", path]);
    assert!(
        !lowered.status.success(),
        "the negative fixture must fail MIR lowering"
    );
    let invalid_rows = corpus(&invalid, "clif-jit,c");
    for target in ["clif-jit", "c"] {
        assert_ne!(
            row(&invalid_rows, target)["status"],
            "pass",
            "{invalid_rows:?}"
        );
    }

    let trap = temp.path().join("trap.fab");
    std::fs::write(&trap, "+++ toml\nlocale = \"en\"\n[case.expect]\ncheck_only = true\n+++ faber\nmain { panic \"broken\" }\n").unwrap();
    let trap_rows = corpus(&trap, targets);
    for target in targets.split(',') {
        let result = row(&trap_rows, target);
        assert_eq!(result["status"], "fail", "{trap_rows:?}");
        assert_eq!(result["phase"], "run", "{trap_rows:?}");
    }
}
