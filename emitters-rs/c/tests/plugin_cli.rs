use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

fn invoke(args: &[&str], input: &str) -> std::process::Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_faber-emit-c"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn capabilities_report_hir_contract() {
    let out = invoke(&["capabilities"], "");
    assert!(out.status.success());
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["target"], "c");
    assert_eq!(v["schema_versions"]["hir"], radix_hir_fhir::SCHEMA_VERSION);
    assert_eq!(v["supports_package"], true);
    assert_eq!(v["supports_build"], true);
    assert_eq!(v["distinct_build_verb"], true);
    assert_eq!(v["host_float_widen"], true);
}

#[test]
fn malformed_hir_is_a_structured_refusal() {
    let out = invoke(&["emit"], "+++ sexp hir\n(bad)\n");
    assert_eq!(out.status.code(), Some(65));
    let v: serde_json::Value = serde_json::from_slice(&out.stderr).unwrap();
    assert_eq!(v["kind"], "refusal");
}

#[test]
fn c_edges_refuses_synthetic_console_import() {
    let out = invoke(&["emit"], include_str!("fixtures/c_edges.hir"));
    assert_eq!(out.status.code(), Some(2));
    let v: serde_json::Value = serde_json::from_slice(&out.stderr).unwrap();
    assert_eq!(v["kind"], "refusal");
}

#[test]
fn empty_program_matches_baseline_and_builds() {
    let input = include_str!("fixtures/empty.hir");
    let emit = invoke(&["emit"], input);
    assert!(
        emit.status.success(),
        "{}",
        String::from_utf8_lossy(&emit.stderr)
    );
    assert_eq!(
        String::from_utf8(emit.stdout).unwrap(),
        "int main(void) {\n    return 0;\n}\n"
    );
    let built = invoke(&["build"], input);
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("program");
    std::fs::write(&path, built.stdout).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let out = Command::new(path).output().unwrap();
    assert!(out.status.success());
    assert!(out.stdout.is_empty());
}

#[test]
fn arithmetic_matches_previous_emitter_and_runs() {
    let input = include_str!("fixtures/arithmetic.hir");
    let emit = invoke(&["emit"], input);
    assert!(
        emit.status.success(),
        "{}",
        String::from_utf8_lossy(&emit.stderr)
    );
    assert_eq!(emit.stdout, include_bytes!("fixtures/arithmetic.c"));
    let built = invoke(&["build"], input);
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("program");
    std::fs::write(&path, built.stdout).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    assert!(Command::new(path).status().unwrap().success());
}

#[test]
fn emit_json_wraps_c_source() {
    let out = invoke(&["emit", "--json"], include_str!("fixtures/empty.hir"));
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(value["target"], "c");
    assert_eq!(value["code"], "int main(void) {\n    return 0;\n}\n");
}

#[test]
fn multi_module_package_emits_builds_and_runs() {
    let pkg_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pkg_two_file");
    let pkg_str = pkg_dir.to_str().unwrap();

    let emit = Command::new(env!("CARGO_BIN_EXE_faber-emit-c"))
        .args(["emit", pkg_str])
        .output()
        .unwrap();
    assert!(
        emit.status.success(),
        "{}",
        String::from_utf8_lossy(&emit.stderr)
    );
    let code = String::from_utf8(emit.stdout).unwrap();
    assert!(code.contains("/* === main.c === */"), "{code}");
    assert!(code.contains("/* === math.c === */"), "{code}");

    let out_dir = tempfile::tempdir().unwrap();
    let binary = out_dir.path().join("twomod");
    let built = Command::new(env!("CARGO_BIN_EXE_faber-emit-c"))
        .args(["build", pkg_str, "-o", binary.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let run = Command::new(&binary).output().unwrap();
    assert!(
        run.status.success(),
        "package binary failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}
