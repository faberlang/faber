use super::{Command, PathBuf, records};

#[test]
fn unified_cli_runs_test_sections_and_checks_library() {
    let suite = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference");
    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .arg("corpus")
        .arg(&suite)
        .args(["--unified", "--targets", "clif-jit"])
        .args(["--case", "case/sections/test-only-file.fab"])
        .args(["--case", "case/sections/program-and-tests.fab"])
        .args(["--case", "concept/generics/prae.fab"])
        .output()
        .expect("run unified corpus");
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let rows = records(&output.stdout);
    for case in [
        "case/sections/test-only-file.fab",
        "case/sections/program-and-tests.fab",
    ] {
        let row = rows
            .iter()
            .find(|row| row["case"] == case && row["target"] == "clif-jit")
            .expect(case);
        assert_eq!(row["status"], "pass", "{row}");
        assert!(row["tests"]["passed"].as_u64().unwrap_or(0) > 0, "{row}");
        assert_eq!(row["tests"]["failed"], 0, "{row}");
    }
    let row = rows
        .iter()
        .find(|row| row["case"] == "concept/generics/prae.fab" && row["target"] == "clif-jit")
        .expect("library row");
    assert_eq!(row["status"], "pass", "{row}");
    assert_eq!(row["phase"], "lower", "{row}");
}
