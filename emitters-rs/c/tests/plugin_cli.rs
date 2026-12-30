use std::io::Read;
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

fn execute(req: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    faber_emit_c::PLUGIN.execute(req)
}

#[test]
fn capabilities_report_hir_contract() {
    let json = faber_emit_c::PLUGIN.capabilities_json().unwrap();
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["target"], "c");
    assert_eq!(v["schema_versions"]["hir"], radix_hir_fhir::SCHEMA_VERSION);
    assert_eq!(v["supports_package"], true);
    assert_eq!(v["supports_build"], true);
    assert_eq!(v["distinct_build_verb"], true);
    assert_eq!(v["host_float_widen"], true);
    assert_eq!(v["test_emission"]["version"], 1);
    assert_eq!(v["test_emission"]["supported"], false);
}

#[test]
fn malformed_hir_is_a_structured_refusal() {
    let err = execute(EmitterRequest::emit_document("+++ sexp hir\n(bad)\n")).unwrap_err();
    assert_eq!(err.status(), 65);
    let v: serde_json::Value = serde_json::from_slice(&err.to_stderr_bytes()).unwrap();
    assert_eq!(v["kind"], "refusal");
}

#[test]
fn c_edges_refuses_synthetic_console_import() {
    let doc = read_gz(include_bytes!("fixtures/c_edges.hir.gz"));
    let err = execute(EmitterRequest::emit_document(&doc)).unwrap_err();
    assert_eq!(err.status(), 2);
    let v: serde_json::Value = serde_json::from_slice(&err.to_stderr_bytes()).unwrap();
    assert_eq!(v["kind"], "refusal");
}

#[test]
fn empty_program_matches_baseline_and_builds() {
    let input = include_str!("fixtures/empty.hir");
    let emit = execute(EmitterRequest::emit_document(input)).unwrap();
    assert_eq!(
        String::from_utf8(emit.bytes).unwrap(),
        "int main(void) {\n    return 0;\n}\n"
    );
    let built = execute(EmitterRequest::build_document(input)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("program");
    std::fs::write(&path, built.bytes).unwrap();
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
    let emit = execute(EmitterRequest::emit_document(input)).unwrap();
    assert_eq!(emit.bytes, include_bytes!("fixtures/arithmetic.c"));
    let built = execute(EmitterRequest::build_document(input)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("program");
    std::fs::write(&path, built.bytes).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    assert!(Command::new(path).status().unwrap().success());
}

#[test]
fn emit_json_wraps_c_source() {
    let out = execute(
        EmitterRequest::emit_document(include_str!("fixtures/empty.hir")).with_options(
            EmitterOptions {
                output_format: OutputFormat::Json,
                ..EmitterOptions::default()
            },
        ),
    )
    .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&out.bytes).unwrap();
    assert_eq!(value["target"], "c");
    assert_eq!(value["code"], "int main(void) {\n    return 0;\n}\n");
}

#[test]
fn multi_module_package_emits_builds_and_runs() {
    let pkg_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pkg_two_file");

    let emit = execute(EmitterRequest::emit_package_dir(&pkg_dir)).unwrap();
    let code = String::from_utf8(emit.bytes).unwrap();
    assert!(code.contains("/* === main.c === */"), "{code}");
    assert!(code.contains("/* === math.c === */"), "{code}");

    let out_dir = tempfile::tempdir().unwrap();
    let binary = out_dir.path().join("twomod");
    let built = execute(EmitterRequest::build_package_dir(&pkg_dir)).unwrap();
    std::fs::write(&binary, &built.bytes).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let run = Command::new(&binary).output().unwrap();
    assert!(
        run.status.success(),
        "package binary failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn sealed_ir_matches_document_byte_for_byte() {
    assert!(faber_emit_c::PLUGIN.supports_sealed_ir());
    let doc = include_str!("fixtures/arithmetic.hir");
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
    assert!(code.contains("' for operand 'count'"), "{code}");
}
