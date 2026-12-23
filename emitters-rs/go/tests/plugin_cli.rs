use std::io::Read;
use std::path::Path;
use std::process::Command;

use faber_emitter_api::{
    EmitterError, EmitterOptions, EmitterPayload, EmitterRequest, InProcessEmitter, OutputFormat,
};

fn read_gz(bytes: &[u8]) -> String {
    let mut out = String::new();
    flate2::read::GzDecoder::new(bytes)
        .read_to_string(&mut out)
        .expect("decompress gzip fixture");
    out
}

fn materialize_package_dir(src: &Path) -> tempfile::TempDir {
    let dst = tempfile::tempdir().expect("create temp package dir");
    for entry in std::fs::read_dir(src).expect("read fixture package dir") {
        let entry = entry.expect("read fixture entry");
        let name = entry.file_name();
        let path = entry.path();
        let name_str = name.to_string_lossy();
        if let Some(stem) = name_str.strip_suffix(".gz") {
            let compressed = std::fs::read(&path).expect("read compressed fixture");
            let mut bytes = Vec::new();
            flate2::read::GzDecoder::new(compressed.as_slice())
                .read_to_end(&mut bytes)
                .expect("decompress fixture file");
            std::fs::write(dst.path().join(stem), bytes).expect("write decompressed fixture");
        } else {
            std::fs::copy(&path, dst.path().join(&name)).expect("copy fixture file");
        }
    }
    dst
}

fn execute(req: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    faber_emit_go::PLUGIN.execute(req)
}

#[test]
fn schema_169_matches_released_go_and_refuses_bad_hir() {
    let result = execute(EmitterRequest::emit_document(include_str!(
        "fixtures/regex.hir"
    )))
    .unwrap();
    assert_eq!(result.bytes, include_bytes!("fixtures/regex-baseline.go"));
    let invalid = execute(EmitterRequest::emit_document("+++ sexp hir\n(not-hir)\n")).unwrap_err();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&invalid.to_stderr_bytes()).unwrap()["kind"],
        "refusal"
    );
    let stale = include_str!("fixtures/regex.hir").replacen("(header 169 ", "(header 159 ", 1);
    let invalid_schema = execute(EmitterRequest::emit_document(&stale)).unwrap_err();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&invalid_schema.to_stderr_bytes()).unwrap()["category"],
        "hir_codec"
    );
}

#[test]
fn build_stdout_produces_a_working_executable() {
    let result = execute(EmitterRequest::build_document(include_str!(
        "fixtures/regex.hir"
    )))
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let binary = dir.path().join("program");
    std::fs::write(&binary, result.bytes).unwrap();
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
    let input = read_gz(include_bytes!("fixtures/match.hir.gz"));
    let emitted = execute(EmitterRequest::emit_document(&input)).unwrap();
    assert_eq!(emitted.bytes, include_bytes!("fixtures/match-baseline.go"));
    let built = execute(EmitterRequest::build_document(&input)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let binary = dir.path().join("program");
    std::fs::write(&binary, built.bytes).unwrap();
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
    let output = execute(EmitterRequest::emit_package_dir(dir.path())).unwrap();
    assert_eq!(output.bytes, include_bytes!("fixtures/regex-baseline.go"));
    let binary = dir.path().join("program");
    let built = execute(EmitterRequest::build_package_dir(dir.path())).unwrap();
    std::fs::write(&binary, &built.bytes).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    assert!(Command::new(&binary).status().unwrap().success());
    let mut invalid = manifest;
    invalid["modules"][0]["imports"] = serde_json::json!([{"binding":"x","source":"missing.fab"}]);
    std::fs::write(
        dir.path().join("package.json"),
        serde_json::to_vec(&invalid).unwrap(),
    )
    .unwrap();
    let err = execute(EmitterRequest::emit_package_dir(dir.path())).unwrap_err();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&err.to_stderr_bytes()).unwrap()["kind"],
        "refusal"
    );
}

#[test]
fn cli_entry_matches_baseline_and_runs() {
    let input = read_gz(include_bytes!("fixtures/cli.hir.gz"));
    let emitted = execute(EmitterRequest::emit_document(&input)).unwrap();
    assert_eq!(emitted.bytes, include_bytes!("fixtures/cli-baseline.go"));
    let built = execute(EmitterRequest::build_document(&input)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let binary = dir.path().join("program");
    std::fs::write(&binary, built.bytes).unwrap();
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
    let normalized = read_gz(include_bytes!("fixtures/cli.hir.gz"))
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
    let built = execute(EmitterRequest::build_package_dir(dir.path())).unwrap();
    std::fs::write(&binary, &built.bytes).unwrap();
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
fn selective_console_writes_match_baseline_and_run() {
    let input = read_gz(include_bytes!("fixtures/selective.hir.gz"));
    let emitted = execute(EmitterRequest::emit_document(&input)).unwrap();
    assert_eq!(
        emitted.bytes,
        include_bytes!("fixtures/selective-baseline.go")
    );
    let built = execute(EmitterRequest::build_document(&input)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let binary = dir.path().join("program");
    std::fs::write(&binary, built.bytes).unwrap();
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
    let input = read_gz(include_bytes!("fixtures/namespace.hir.gz"));
    let emitted = execute(EmitterRequest::emit_document(&input)).unwrap();
    assert_eq!(
        emitted.bytes,
        include_bytes!("fixtures/namespace-baseline.go")
    );
    assert!(
        String::from_utf8(emitted.bytes)
            .unwrap()
            .contains("TrapFailUnhandled(err.Error())")
    );
    let built = execute(EmitterRequest::build_document(&input)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let binary = dir.path().join("program");
    std::fs::write(&binary, built.bytes).unwrap();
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
    let json = faber_emit_go::PLUGIN.capabilities_json().unwrap();
    let caps: serde_json::Value = serde_json::from_str(&json).unwrap();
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
    let output = execute(
        EmitterRequest::emit_document(include_str!("fixtures/regex.hir")).with_options(
            EmitterOptions {
                output_format: OutputFormat::Json,
                ..EmitterOptions::default()
            },
        ),
    )
    .unwrap();
    let payload: serde_json::Value = serde_json::from_slice(&output.bytes).unwrap();
    assert_eq!(payload["target"], "go");
    assert_eq!(
        payload["code"].as_str().unwrap(),
        include_str!("fixtures/regex-baseline.go")
    );
}

#[test]
fn multi_module_package_emits_builds_and_runs() {
    let pkg_tmp = materialize_package_dir(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pkg_two_file"),
    );
    let pkg_dir = pkg_tmp.path();

    let emitted = execute(EmitterRequest::emit_package_dir(pkg_dir)).unwrap();
    let code = String::from_utf8(emitted.bytes).unwrap();
    assert!(code.contains("package main"), "{code}");
    assert!(code.contains("var helper = struct"), "{code}");

    let dir = tempfile::tempdir().unwrap();
    let binary = dir.path().join("pkg_bin");
    let built = execute(EmitterRequest::build_package_dir(pkg_dir)).unwrap();
    std::fs::write(&binary, &built.bytes).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let run = Command::new(&binary).output().unwrap();
    assert!(
        run.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "hello, world");
}

#[test]
fn sealed_ir_matches_document_byte_for_byte() {
    assert!(faber_emit_go::PLUGIN.supports_sealed_ir());
    let doc = include_str!("fixtures/regex.hir");
    let (_, payload) = doc.split_once("+++ sexp hir").expect("hir fence");
    let (_, body) = payload.split_once('\n').expect("hir newline");
    let artifact = radix_hir_fhir::decode_sexp(body).expect("decode hir");
    let unit = radix_hir_fhir::loaded::reconstruct(artifact.clone()).expect("reconstruct");

    let doc_out = execute(EmitterRequest::emit_document(doc)).expect("document emit");
    let artifact_out =
        execute(EmitterRequest::emit_sealed_ir(&artifact)).expect("sealed artifact emit");
    let unit_out = execute(EmitterRequest::emit_sealed_ir(&unit)).expect("sealed unit emit");

    assert_eq!(artifact_out.bytes, doc_out.bytes);
    assert_eq!(unit_out.bytes, doc_out.bytes);

    let bad = execute(EmitterRequest::emit_sealed_ir(&42u32)).expect_err("wrong type");
    assert_eq!(bad.status(), 64);
}
