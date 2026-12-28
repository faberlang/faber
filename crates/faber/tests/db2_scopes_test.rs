//! Execute the DB2 scope fixture against a fresh SQLite database.

#[test]
#[ignore = "toolchain test: spawns faber; run with scripta/toolchain-tests"]
fn db2_scopes_execute() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-cli/tests/fixtures/db2-scopes/main.fab");
    let scratch = tempfile::tempdir().expect("scratch directory");
    let database = scratch.path().join("scope.sqlite");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .arg("run")
        .arg(fixture)
        .arg("--")
        .arg(database)
        .output()
        .expect("run DB2 fixture");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "1\n1\n1\ntrue\nClosed\n1\nAdmission\nAdmission\nConstraint\n19\n1\n0\n1\n1\ntrue\n1\ntrue\nClosed\ntrue\nfalse\n"
    );
}
