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
    faber_emit_swift::PLUGIN.execute(req)
}

#[test]
fn capabilities_matches_schema() {
    let json = faber_emit_swift::PLUGIN.capabilities_json().unwrap();
    let payload: serde_json::Value = serde_json::from_str(&json).unwrap();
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
    let input = read_gz(include_bytes!("fixtures/record.hir.gz"));
    let output = execute(
        EmitterRequest::emit_document(&input).with_options(EmitterOptions {
            output_format: OutputFormat::Json,
            ..EmitterOptions::default()
        }),
    )
    .unwrap();
    let payload: serde_json::Value = serde_json::from_slice(&output.bytes).unwrap();
    assert_eq!(payload["target"], "swift");
    assert!(
        payload["code"].as_str().unwrap().contains("struct Store")
            || payload["code"].as_str().unwrap().contains("class Store")
    );
}

#[test]
fn malformed_input_is_structured_refusal() {
    let err = execute(EmitterRequest::emit_document("+++ sexp hir\ninvalid\n")).unwrap_err();
    let payload: serde_json::Value = serde_json::from_slice(&err.to_stderr_bytes()).unwrap();
    assert_eq!(payload["kind"], "refusal");
}

#[test]
fn emits_and_builds_record_fixture() {
    let input = read_gz(include_bytes!("fixtures/record.hir.gz"));
    let output = execute(EmitterRequest::emit_document(&input)).unwrap();
    let code = String::from_utf8(output.bytes).unwrap();
    assert!(
        code.contains("struct Store") || code.contains("class Store"),
        "{code}"
    );
    let built = execute(EmitterRequest::build_document(&input)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("program");
    std::fs::write(&program, built.bytes).unwrap();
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
    let pkg_tmp = materialize_package_dir(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/package-nominal"),
    );
    let output = execute(EmitterRequest::build_package_dir(pkg_tmp.path())).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("program");
    std::fs::write(&program, output.bytes).unwrap();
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
    let emitted = execute(EmitterRequest::emit_document(input)).unwrap();
    let code = String::from_utf8(emitted.bytes).unwrap();
    assert!(code.contains("FaberClock.sleep(1)"));
    assert!(code.contains("FaberClock.sleepAsync(2)"));
    let built = execute(EmitterRequest::build_document(input)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("program");
    std::fs::write(&program, built.bytes).unwrap();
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
    let input = read_gz(include_bytes!("fixtures/cli.hir.gz"));
    let built = execute(EmitterRequest::build_document(&input)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("program");
    std::fs::write(&program, built.bytes).unwrap();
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
    let input = read_gz(include_bytes!("fixtures/provider.hir.gz"));
    let err = execute(EmitterRequest::emit_document(&input)).unwrap_err();
    let payload: serde_json::Value = serde_json::from_slice(&err.to_stderr_bytes()).unwrap();
    assert_eq!(
        payload["issue"],
        "swift_carried_provider_unsupported_not_yet"
    );
}

#[test]
fn arena_fixture_builds_and_runs() {
    let input = read_gz(include_bytes!("fixtures/arena.hir.gz"));
    let emitted = execute(EmitterRequest::emit_document(&input)).unwrap();
    let code = String::from_utf8(emitted.bytes).unwrap();
    assert!(code.contains("func sum_range"), "{code}");
    assert!(code.contains("func format_pair"), "{code}");
    let built = execute(EmitterRequest::build_document(&input)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("program");
    std::fs::write(&program, built.bytes).unwrap();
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
    let pkg_tmp = materialize_package_dir(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/package-literal"),
    );
    let path = pkg_tmp.path();
    let emitted = execute(
        EmitterRequest::emit_package_dir(path).with_options(EmitterOptions {
            library: true,
            ..EmitterOptions::default()
        }),
    )
    .unwrap();
    let code = String::from_utf8(emitted.bytes).unwrap();
    assert!(code.contains("public enum Words"), "{code}");
    assert!(code.contains("public static let LABEL"), "{code}");
    assert!(code.contains("public static func plain()"), "{code}");
    assert!(code.contains("public static func templated("), "{code}");

    let built = execute(EmitterRequest::build_package_dir(path)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let program = dir.path().join("program");
    std::fs::write(&program, built.bytes).unwrap();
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
    let input = read_gz(include_bytes!("fixtures/arena.hir.gz"));
    let schema = radix_hir_fhir::SCHEMA_VERSION;
    let wrong_schema = input.replacen(
        &format!("(header {schema} "),
        &format!("(header {} ", schema - 2),
        1,
    );
    assert_ne!(wrong_schema, input);
    let out_schema = execute(EmitterRequest::emit_document(&wrong_schema)).unwrap_err();
    assert_eq!(out_schema.status(), 65);
    let payload: serde_json::Value = serde_json::from_slice(&out_schema.to_stderr_bytes()).unwrap();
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
    let out_hash = execute(EmitterRequest::emit_document(&wrong_hash)).unwrap_err();
    assert_eq!(out_hash.status(), 65);
    let payload: serde_json::Value = serde_json::from_slice(&out_hash.to_stderr_bytes()).unwrap();
    assert_eq!(payload["kind"], "refusal");
    assert_eq!(payload["category"], "hir_codec");
    assert!(
        payload["message"].as_str().unwrap().contains("wire shape"),
        "{payload}"
    );
}

#[test]
fn sealed_ir_matches_document_byte_for_byte() {
    assert!(faber_emit_swift::PLUGIN.supports_sealed_ir());
    let doc = read_gz(include_bytes!("fixtures/arena.hir.gz"));
    let (_, payload) = doc.split_once("+++ sexp hir").expect("hir fence");
    let (_, body) = payload.split_once('\n').expect("hir newline");
    let artifact = radix_hir_fhir::decode_sexp(body).expect("decode hir");
    let unit = radix_hir_fhir::loaded::reconstruct(artifact.clone()).expect("reconstruct");

    let doc_out = execute(EmitterRequest::emit_document(&doc)).expect("document emit");
    let artifact_out =
        execute(EmitterRequest::emit_sealed_ir(&artifact)).expect("sealed artifact emit");
    let unit_out = execute(EmitterRequest::emit_sealed_ir(&unit)).expect("sealed unit emit");

    assert_eq!(artifact_out.bytes, doc_out.bytes);
    assert_eq!(unit_out.bytes, doc_out.bytes);

    let bad = execute(EmitterRequest::emit_sealed_ir(&42u32)).expect_err("wrong type");
    assert_eq!(bad.status(), 64);
}

#[test]
fn integer_operand_error_has_canonical_context() {
    let input = read_gz(include_bytes!("../../swift/tests/fixtures/cli.hir.gz"));
    let input = input
        .lines()
        .map(|line| {
            if line.starts_with("+++ sexp hir ") {
                "+++ sexp hir".to_owned()
            } else if line.trim_start().starts_with("(header 169 ") {
                format!(
                    "  (header {} {})",
                    radix_hir_fhir::SCHEMA_VERSION,
                    radix_hir_fhir::wire_shape_hash()
                )
            } else {
                line.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let emitted = execute(EmitterRequest::emit_document(&input)).unwrap();
    let code = String::from_utf8(emitted.bytes).unwrap();
    assert!(code.contains("invalid signatus value"), "{code}");
    assert!(
        code.contains(
            "faberCliParseInteger(__cli_positional[__cli_position], \"operand\", \"count\")"
        ),
        "{code}"
    );
}
