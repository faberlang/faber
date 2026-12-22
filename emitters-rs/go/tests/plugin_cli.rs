use std::{
    io::Write,
    process::{Command, Stdio},
};

fn invoke(verb: &str, input: &str) -> std::process::Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_faber-emit-go"))
        .arg(verb)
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
fn schema_169_matches_released_go_and_refuses_bad_hir() {
    let result = invoke("emit", include_str!("fixtures/regex.hir"));
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(result.stdout, include_bytes!("fixtures/regex-baseline.go"));
    let invalid = invoke("emit", "+++ sexp hir\n(not-hir)\n");
    assert!(!invalid.status.success());
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&invalid.stderr).unwrap()["kind"],
        "refusal"
    );
    let stale = include_str!("fixtures/regex.hir").replacen("(header 169 ", "(header 159 ", 1);
    let invalid_schema = invoke("emit", &stale);
    assert!(!invalid_schema.status.success());
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&invalid_schema.stderr).unwrap()["category"],
        "hir_codec"
    );
}

#[test]
fn build_stdout_produces_a_working_executable() {
    let result = invoke("build", include_str!("fixtures/regex.hir"));
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let dir = tempfile::tempdir().unwrap();
    let binary = dir.path().join("program");
    std::fs::write(&binary, result.stdout).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let run = Command::new(binary).output().unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(run.stdout.is_empty());
}

#[test]
fn console_sink_build_matches_baseline_and_corpus_output() {
    let input = include_str!("fixtures/match.hir");
    let emitted = invoke("emit", input);
    assert!(
        emitted.status.success(),
        "{}",
        String::from_utf8_lossy(&emitted.stderr)
    );
    assert_eq!(emitted.stdout, include_bytes!("fixtures/match-baseline.go"));
    let built = invoke("build", input);
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let dir = tempfile::tempdir().unwrap();
    let binary = dir.path().join("program");
    std::fs::write(&binary, built.stdout).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let run = Command::new(binary).output().unwrap();
    assert!(run.status.success());
    assert_eq!(run.stdout, b"1\n2\n1\n2\n");
}

#[test]
fn single_module_package_and_multi_module_refusal() {
    let dir = tempfile::tempdir().unwrap();
    let doc = include_str!("fixtures/regex.hir");
    let normalized = doc
        .lines()
        .map(|line| {
            if line.starts_with("+++ sexp hir ") {
                "+++ sexp hir"
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(dir.path().join("unit.fab"), normalized).unwrap();
    let manifest = serde_json::json!({"version":1,"manifest":null,"entry":"main.fab","device":null,"modules":[{"source":"main.fab","segments":[],"document":"unit.fab","imports":[],"providers":[]}]});
    std::fs::write(
        dir.path().join("package.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_faber-emit-go"))
        .arg("emit")
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, include_bytes!("fixtures/regex-baseline.go"));
    let binary = dir.path().join("program");
    let built = Command::new(env!("CARGO_BIN_EXE_faber-emit-go"))
        .arg("build")
        .arg(dir.path())
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    assert!(Command::new(&binary).status().unwrap().success());
    let mut invalid = manifest;
    invalid["modules"][0]["imports"] = serde_json::json!([{"binding":"x","source":"missing.fab"}]);
    std::fs::write(
        dir.path().join("package.json"),
        serde_json::to_vec(&invalid).unwrap(),
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_faber-emit-go"))
        .arg("emit")
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&output.stderr).unwrap()["kind"],
        "refusal"
    );
}

#[test]
fn cli_entry_matches_baseline_and_runs() {
    let input = include_str!("fixtures/cli.hir");
    let emitted = invoke("emit", input);
    assert!(
        emitted.status.success(),
        "{}",
        String::from_utf8_lossy(&emitted.stderr)
    );
    assert_eq!(emitted.stdout, include_bytes!("fixtures/cli-baseline.go"));
    let built = invoke("build", input);
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let dir = tempfile::tempdir().unwrap();
    let binary = dir.path().join("program");
    std::fs::write(&binary, built.stdout).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let run = Command::new(binary).output().unwrap();
    assert!(run.status.success());
    assert_eq!(run.stdout, b"cli root\n");
}

#[test]
fn single_module_package_can_build_console_cli() {
    let dir = tempfile::tempdir().unwrap();
    let normalized = include_str!("fixtures/cli.hir")
        .lines()
        .map(|line| {
            if line.starts_with("+++ sexp hir ") {
                "+++ sexp hir"
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(dir.path().join("unit.fab"), normalized).unwrap();
    let manifest = serde_json::json!({"version":1,"manifest":null,"entry":"main.fab","device":null,"modules":[{"source":"main.fab","segments":[],"document":"unit.fab","imports":[],"providers":[{"binding":"console","selective":false,"provider":"norma","module":["console"],"visibility":"private"}]}]});
    std::fs::write(
        dir.path().join("package.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    let binary = dir.path().join("program");
    let built = Command::new(env!("CARGO_BIN_EXE_faber-emit-go"))
        .arg("build")
        .arg(dir.path())
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let run = Command::new(binary).output().unwrap();
    assert!(run.status.success());
    assert_eq!(run.stdout, b"cli root\n");
}

#[test]
fn selective_console_writes_match_baseline_and_run() {
    let input = include_str!("fixtures/selective.hir");
    let emitted = invoke("emit", input);
    assert!(
        emitted.status.success(),
        "{}",
        String::from_utf8_lossy(&emitted.stderr)
    );
    assert_eq!(
        emitted.stdout,
        include_bytes!("fixtures/selective-baseline.go")
    );
    let built = invoke("build", input);
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let dir = tempfile::tempdir().unwrap();
    let binary = dir.path().join("program");
    std::fs::write(&binary, built.stdout).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let run = Command::new(binary).output().unwrap();
    assert!(run.status.success());
    assert_eq!(run.stdout, b"partial line\nhi\n");
}

#[test]
fn namespace_console_write_keeps_failable_propagation() {
    let input = include_str!("fixtures/namespace.hir");
    let emitted = invoke("emit", input);
    assert!(
        emitted.status.success(),
        "{}",
        String::from_utf8_lossy(&emitted.stderr)
    );
    assert_eq!(
        emitted.stdout,
        include_bytes!("fixtures/namespace-baseline.go")
    );
    assert!(
        String::from_utf8(emitted.stdout)
            .unwrap()
            .contains("TrapFailUnhandled(err.Error())")
    );
    let built = invoke("build", input);
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let dir = tempfile::tempdir().unwrap();
    let binary = dir.path().join("program");
    std::fs::write(&binary, built.stdout).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let run = Command::new(binary).output().unwrap();
    assert!(run.status.success());
    assert_eq!(run.stdout, b"0\n0.00000002\n1\n");
}

#[test]
fn capabilities_advertises_go_v1_package_and_build() {
    let output = Command::new(env!("CARGO_BIN_EXE_faber-emit-go"))
        .arg("capabilities")
        .output()
        .unwrap();
    assert!(output.status.success());
    let caps: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(caps["protocol_version"], 1);
    assert_eq!(caps["target"], "go");
    assert_eq!(caps["supports_package"], true);
    assert_eq!(caps["supports_build"], true);
    assert_eq!(caps["distinct_build_verb"], true);
    assert_eq!(
        caps["schema_versions"]["hir"],
        radix_hir_fhir::SCHEMA_VERSION
    );
}

#[test]
fn emit_json_wraps_go_source() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_faber-emit-go"))
        .args(["emit", "--json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(include_bytes!("fixtures/regex.hir"))
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let payload: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(payload["target"], "go");
    assert_eq!(
        payload["code"].as_str().unwrap(),
        include_str!("fixtures/regex-baseline.go")
    );
}

#[test]
fn multi_module_package_emits_builds_and_runs() {
    let pkg_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pkg_two_file");

    let emitted = Command::new(env!("CARGO_BIN_EXE_faber-emit-go"))
        .arg("emit")
        .arg(&pkg_dir)
        .output()
        .unwrap();
    assert!(
        emitted.status.success(),
        "emit failed: {}",
        String::from_utf8_lossy(&emitted.stderr)
    );
    let code = String::from_utf8(emitted.stdout).unwrap();
    assert!(code.contains("package main"), "{code}");
    assert!(code.contains("var helper = struct"), "{code}");

    let dir = tempfile::tempdir().unwrap();
    let binary = dir.path().join("pkg_bin");
    let built = Command::new(env!("CARGO_BIN_EXE_faber-emit-go"))
        .arg("build")
        .arg(&pkg_dir)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "build failed: {}",
        String::from_utf8_lossy(&built.stderr)
    );
    let run = Command::new(&binary).output().unwrap();
    assert!(
        run.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "hello, world");
}
