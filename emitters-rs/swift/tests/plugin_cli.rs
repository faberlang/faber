use std::io::Write;
use std::process::{Command, Stdio};

fn invoke(command: &str, input: &str) -> std::process::Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_faber-emit-swift"))
        .arg(command)
        .arg("-")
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
fn capabilities_matches_schema() {
    let output = Command::new(env!("CARGO_BIN_EXE_faber-emit-swift"))
        .arg("capabilities")
        .output()
        .unwrap();
    let payload: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(output.status.success());
    assert_eq!(payload["target"], "swift");
    assert_eq!(payload["protocol_version"], 1);
    assert_eq!(payload["supports_package"], true);
    assert_eq!(payload["supports_build"], true);
    assert_eq!(payload["distinct_build_verb"], true);
    assert_eq!(payload["supports_emit_library"], true);
    assert_eq!(payload["host_float_widen"], false);
    assert_eq!(
        payload["schema_versions"]["hir"],
        radix_hir_fhir::SCHEMA_VERSION
    );
}

#[test]
fn emit_json_wraps_swift_source() {
    let input = include_str!("fixtures/record.hir");
    let mut child = Command::new(env!("CARGO_BIN_EXE_faber-emit-swift"))
        .args(["emit", "-", "--json"])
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
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let payload: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(payload["target"], "swift");
    assert!(
        payload["code"].as_str().unwrap().contains("struct Store")
            || payload["code"].as_str().unwrap().contains("class Store")
    );
}

#[test]
fn malformed_input_is_structured_refusal() {
    let output = invoke("emit", "+++ sexp hir\ninvalid\n");
    assert!(!output.status.success());
    let payload: serde_json::Value = serde_json::from_slice(&output.stderr).unwrap();
    assert_eq!(payload["kind"], "refusal");
}

#[test]
fn emits_and_builds_record_fixture() {
    let input = include_str!("fixtures/record.hir");
    let output = invoke("emit", input);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let code = String::from_utf8(output.stdout).unwrap();
    assert!(
        code.contains("struct Store") || code.contains("class Store"),
        "{code}"
    );
    let built = invoke("build", input);
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("program");
    std::fs::write(&program, built.stdout).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let run = Command::new(program).output().unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "2");
}

#[test]
fn package_nominal_fixture_builds_and_runs() {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/package-nominal");
    let output = Command::new(env!("CARGO_BIN_EXE_faber-emit-swift"))
        .arg("build")
        .arg(path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("program");
    std::fs::write(&program, output.stdout).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let run = Command::new(program).output().unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout), "6\nhi!\nc\nfalse\n");
}

#[test]
fn selective_clock_aliases_build_and_run() {
    let input = include_str!("fixtures/clock.hir");
    let emitted = invoke("emit", input);
    assert!(
        emitted.status.success(),
        "{}",
        String::from_utf8_lossy(&emitted.stderr)
    );
    let code = String::from_utf8(emitted.stdout).unwrap();
    assert!(code.contains("FaberClock.sleep(1)"));
    assert!(code.contains("FaberClock.sleepAsync(2)"));
    let built = invoke("build", input);
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("program");
    std::fs::write(&program, built.stdout).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let run = Command::new(program).output().unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn cli_default_operand_builds_and_runs() {
    let built = invoke("build", include_str!("fixtures/cli.hir"));
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("program");
    std::fs::write(&program, built.stdout).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let run = Command::new(program).output().unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(run.stdout, b"9\n");
}

#[test]
fn unsupported_carried_provider_refuses_explicitly() {
    let output = invoke("emit", include_str!("fixtures/provider.hir"));
    assert!(!output.status.success());
    let payload: serde_json::Value = serde_json::from_slice(&output.stderr).unwrap();
    assert_eq!(
        payload["issue"],
        "swift_carried_provider_unsupported_not_yet"
    );
    assert!(output.stdout.is_empty());
}

#[test]
fn arena_fixture_builds_and_runs() {
    let input = include_str!("fixtures/arena.hir");
    let emitted = invoke("emit", input);
    assert!(
        emitted.status.success(),
        "{}",
        String::from_utf8_lossy(&emitted.stderr)
    );
    let code = String::from_utf8(emitted.stdout).unwrap();
    assert!(code.contains("func sum_range"), "{code}");
    assert!(code.contains("func format_pair"), "{code}");
    let built = invoke("build", input);
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("program");
    std::fs::write(&program, built.stdout).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let run = Command::new(program).output().unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout), "sum=45\n");
}

#[test]
fn package_literal_emits_library_and_runs() {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/package-literal");
    let emitted = Command::new(env!("CARGO_BIN_EXE_faber-emit-swift"))
        .args(["emit"])
        .arg(&path)
        .arg("--library")
        .output()
        .unwrap();
    assert!(
        emitted.status.success(),
        "{}",
        String::from_utf8_lossy(&emitted.stderr)
    );
    let code = String::from_utf8(emitted.stdout).unwrap();
    assert!(code.contains("public enum Words"), "{code}");
    assert!(code.contains("public static let LABEL"), "{code}");
    assert!(code.contains("public static func plain()"), "{code}");
    assert!(code.contains("public static func templated("), "{code}");

    let built = Command::new(env!("CARGO_BIN_EXE_faber-emit-swift"))
        .arg("build")
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("program");
    std::fs::write(&program, built.stdout).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let run = Command::new(program).output().unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "const ½ x² …\nliteral ﬁ x² …\ntemplate 2 …\nentry … x²\n"
    );
}

#[test]
fn rejects_incompatible_schema_and_shape_hash() {
    let input = include_str!("fixtures/arena.hir");
    let schema = radix_hir_fhir::SCHEMA_VERSION;
    let wrong_schema = input.replacen(
        &format!("(header {schema} "),
        &format!("(header {} ", schema - 2),
        1,
    );
    assert_ne!(wrong_schema, input);
    let out_schema = invoke("emit", &wrong_schema);
    assert_eq!(out_schema.status.code(), Some(65));
    let payload: serde_json::Value = serde_json::from_slice(&out_schema.stderr).unwrap();
    assert_eq!(payload["kind"], "refusal");
    assert_eq!(payload["category"], "hir_codec");
    assert_eq!(payload["issue"], "swift_hir_codec_error");
    assert!(
        payload["message"]
            .as_str()
            .unwrap()
            .contains(&format!("expected {schema}")),
        "{payload}"
    );

    let hash = radix_hir_fhir::wire_shape_hash();
    let wrong_hash = input.replacen(
        &format!("(header {schema} {hash})"),
        &format!("(header {schema} {})", hash.wrapping_add(1)),
        1,
    );
    assert_ne!(wrong_hash, input);
    let out_hash = invoke("emit", &wrong_hash);
    assert_eq!(out_hash.status.code(), Some(65));
    let payload: serde_json::Value = serde_json::from_slice(&out_hash.stderr).unwrap();
    assert_eq!(payload["kind"], "refusal");
    assert_eq!(payload["category"], "hir_codec");
    assert!(
        payload["message"].as_str().unwrap().contains("wire shape"),
        "{payload}"
    );
}
