//! Library contract integration tests for the `faber-emit-rust` in-process emitter.

use faber_emitter_api::{
    EmitterError, EmitterInput, EmitterOptions, EmitterPayload, EmitterRequest, EmitterVerb,
    InProcessEmitter, OutputFormat,
};
use serde_json::Value;
use std::path::PathBuf;
use std::process::Command;

fn execute(req: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
    faber_emit_rust::PLUGIN.execute(req)
}

fn find_faber_bin() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("FABER") {
        let p = PathBuf::from(path);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home).join(".faber/bin/faber");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn prepare_hir(faber: &PathBuf, source: &str) -> String {
    let dir = tempfile::tempdir().expect("tempdir for hir input");
    let input = dir.path().join("case.fab");
    std::fs::write(&input, source).expect("write faber source");
    let output = Command::new(faber)
        .args(["emit", "--target", "hir"])
        .arg(&input)
        .output()
        .expect("run faber emit --target hir");
    assert!(
        output.status.success(),
        "faber emit --target hir failed ({}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("valid utf-8 HIR document")
}

#[test]
fn capabilities_reports_protocol_v1_and_hir_schema() {
    let json = faber_emit_rust::PLUGIN
        .capabilities_json()
        .expect("run capabilities");

    let payload: Value = serde_json::from_str(&json).expect("valid JSON");
    assert_eq!(payload["protocol_version"], 1);
    assert_eq!(payload["target"], "rust");
    #[cfg(windows)]
    assert_eq!(payload["output_extension"], "exe");
    #[cfg(not(windows))]
    assert_eq!(payload["output_extension"], "");
    assert_eq!(payload["supports_package"], true);
    assert_eq!(payload["package_omit_local_providers"], true);
    assert_eq!(payload["supports_build"], true);
    assert_eq!(payload["distinct_build_verb"], true);
    assert_eq!(payload["supports_emit_library"], true);
    assert_eq!(payload["library_output_extension"], "rlib");
    assert_eq!(payload["supports_run"], false);
    assert_eq!(payload["input_tiers"], serde_json::json!(["hir"]));
    assert_eq!(
        payload["schema_versions"]["hir"],
        serde_json::json!(radix_hir_fhir::SCHEMA_VERSION)
    );
}

#[test]
fn unsupported_verb_returns_usage_refusal() {
    let err = execute(EmitterRequest {
        verb: EmitterVerb::BuildFiles,
        input: EmitterInput::Document(""),
        options: EmitterOptions::default(),
    })
    .expect_err("expected usage refusal");
    assert_eq!(err.status(), 64);
    let refusal: Value =
        serde_json::from_slice(&err.to_stderr_bytes()).expect("JSON refusal on stderr");
    assert_eq!(refusal["kind"], "refusal");
    assert_eq!(refusal["category"], "usage");
    assert_eq!(refusal["target"], "rust");
}

#[test]
fn missing_hir_section_returns_data_error_refusal() {
    let err = execute(EmitterRequest::emit_document(
        "+++ toml\n\n+++ sexp mir\n(mir)\n",
    ))
    .expect_err("expected section refusal");
    assert_eq!(err.status(), 65);
    let refusal: Value =
        serde_json::from_slice(&err.to_stderr_bytes()).expect("JSON refusal on stderr");
    assert_eq!(refusal["kind"], "refusal");
    assert_eq!(refusal["category"], "section");
    assert_eq!(refusal["target"], "rust");
}

#[test]
fn malformed_sexp_returns_hir_codec_refusal() {
    let err = execute(EmitterRequest::emit_document(
        "+++ sexp hir\n(not-a-valid-hir\n",
    ))
    .expect_err("expected codec refusal");
    assert_eq!(err.status(), 65);
    let refusal: Value =
        serde_json::from_slice(&err.to_stderr_bytes()).expect("JSON refusal on stderr");
    assert_eq!(refusal["kind"], "refusal");
    assert_eq!(refusal["category"], "hir_codec");
    assert_eq!(refusal["target"], "rust");
}

#[test]
fn emit_document_library_and_json_roundtrip() {
    let Some(faber) = find_faber_bin() else {
        eprintln!("skipping live roundtrip: no `faber` binary found");
        return;
    };
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\nfn add(signed a, signed b) → signed {\n    return a + b\n}\nmain {\n    console.out ⇇ \"§\\n\"(add(2, 3))\n}\n";
    let hir = prepare_hir(&faber, source);

    // 1. Default emit includes `fn main()`
    let output = execute(EmitterRequest::emit_document(&hir)).expect("emit succeeds");
    let rust = String::from_utf8(output.bytes).expect("utf-8 rust");
    assert!(rust.contains("fn add("), "{rust}");
    assert!(rust.contains("fn main()"), "{rust}");

    // 2. `--library` emit omits `fn main()`
    let lib_output = execute(
        EmitterRequest::emit_document(&hir).with_options(EmitterOptions {
            library: true,
            ..EmitterOptions::default()
        }),
    )
    .expect("emit --library succeeds");
    let lib_rust = String::from_utf8(lib_output.bytes).expect("utf-8 library rust");
    assert!(lib_rust.contains("fn add("), "{lib_rust}");
    assert!(!lib_rust.contains("fn main()"), "{lib_rust}");

    // 3. JSON output format wraps code
    let json_output = execute(
        EmitterRequest::emit_document(&hir).with_options(EmitterOptions {
            output_format: OutputFormat::Json,
            ..EmitterOptions::default()
        }),
    )
    .expect("emit --json succeeds");
    let json: Value = serde_json::from_slice(&json_output.bytes).expect("valid json");
    assert_eq!(json["target"], "rust");
    assert!(
        json["code"]
            .as_str()
            .is_some_and(|code| code.contains("fn add(")),
        "{json}"
    );
}

#[test]
fn emit_empty_package_dir_returns_refusal() {
    let dir = tempfile::tempdir().expect("tempdir");
    let err = execute(EmitterRequest::emit_package_dir(dir.path()))
        .expect_err("expected refusal on empty dir");
    assert_eq!(err.status(), 65);
    let refusal: Value =
        serde_json::from_slice(&err.to_stderr_bytes()).expect("JSON refusal on stderr");
    assert_eq!(refusal["kind"], "refusal");
    assert_eq!(refusal["target"], "rust");
}

#[cfg(unix)]
#[test]
fn direct_build_writes_executable_and_runs() {
    use std::os::unix::fs::PermissionsExt;

    let Some(faber) = find_faber_bin() else {
        eprintln!("skipping direct build test: no `faber` binary found");
        return;
    };
    let source = r#"+++ toml
locale = "en"

+++ faber
import from "norma:console"
fn bound(signed x) → signed {
    console.err ⇇ "§\n"(x)
    return x
}
main {
    console.out ⇇ "§\n"(7 * 6)
    for reverse bound(1) ‥ bound(7) step bound(2) let i { console.out ⇇ "§\n"(i) }
    for range 5 … 1 let i { console.out ⇇ "§\n"(i) }
    for range 1 … 5 step 2 let i { console.out ⇇ "§\n"(i) }
    for reverse 2 … 2 let i { console.out ⇇ "§\n"(i) }
    for reverse 2 ‥ 2 let i { console.out ⇇ "§\n"(i) }
    console.out ⇇ "§\n"(reduce via sum reverse 1 ‥ 7 step 2)
    console.out ⇇ "§\n"(reduce via sum reverse 1 … 3)
    console.out ⇇ "§\n"(reduce via sum from 5 … 1)
}
"#;
    let hir = prepare_hir(&faber, source);
    let dir = tempfile::tempdir().expect("tempdir");
    let out_bin = dir.path().join("prog_bin");

    let payload = execute(EmitterRequest::build_document(&hir)).expect("direct build");
    assert!(payload.executable);
    std::fs::write(&out_bin, &payload.bytes).expect("write built binary");
    std::fs::set_permissions(&out_bin, std::fs::Permissions::from_mode(0o755))
        .expect("chmod built binary");

    let run_out = Command::new(&out_bin)
        .output()
        .expect("run directly built binary");
    assert!(run_out.status.success());
    assert_eq!(run_out.stdout, b"42\n6\n4\n2\n1\n3\n5\n2\n12\n6\n0\n");
    assert_eq!(run_out.stderr, b"1\n7\n2\n");
}

#[cfg(unix)]
#[test]
fn build_and_run_discarded_none_and_empty_list_bindings() {
    use std::os::unix::fs::PermissionsExt;

    let Some(faber) = find_faber_bin() else {
        eprintln!("skipping build regression test: no `faber` binary found");
        return;
    };

    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
                  import from \"norma:console\"\n\
                  main {\n\
                      mut signed ∪ none a ← null\n\
                      a ← null\n\
                      mut signed ∪ none b ← null\n\
                      b ← 1\n\
                      mut list<signed> xs ← []\n\
                      xs ← []\n\
                      mut string ∪ none s ← null\n\
                      s ← null\n\
                      let signed ∪ none ? ← null\n\
                      let _ ? ← null\n\
                      null\n\
                      let list<signed> ? ← []\n\
                      console.out ⇇ \"ok\\n\"\n\
                  }\n";
    let hir = prepare_hir(&faber, source);
    let dir = tempfile::tempdir().expect("tempdir for build test");
    let bin_path = dir.path().join("discarded_bin");

    let payload = execute(EmitterRequest::build_document(&hir)).expect("build discarded");
    std::fs::write(&bin_path, &payload.bytes).expect("write built binary");
    std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755))
        .expect("chmod built binary");

    let run = Command::new(&bin_path)
        .output()
        .expect("execute built binary");
    assert!(
        run.status.success(),
        "built binary failed ({}): {}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout), "ok\n");
}

#[test]
fn sealed_ir_matches_document_byte_for_byte() {
    assert!(faber_emit_rust::PLUGIN.supports_sealed_ir());
    let bad = execute(EmitterRequest::emit_sealed_ir(&42u32)).expect_err("wrong type");
    assert_eq!(bad.status(), 64);

    let Some(faber) = find_faber_bin() else {
        eprintln!("skipping sealed-IR parity test: no `faber` binary found");
        return;
    };
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\nfn add(signed a, signed b) → signed {\n    return a + b\n}\nmain {\n    console.out ⇇ \"§\\n\"(add(2, 3))\n}\n";
    let hir = prepare_hir(&faber, source);
    let (_, payload) = hir.split_once("+++ sexp hir").expect("hir fence");
    let (_, body) = payload.split_once('\n').expect("hir newline");
    let artifact = radix_hir_fhir::decode_sexp(body).expect("decode hir");
    let unit = radix_hir_fhir::loaded::reconstruct(artifact.clone()).expect("reconstruct");

    let doc_out = execute(EmitterRequest::emit_document(&hir)).expect("document emit");
    let artifact_out =
        execute(EmitterRequest::emit_sealed_ir(&artifact)).expect("sealed artifact emit");
    let unit_out = execute(EmitterRequest::emit_sealed_ir(&unit)).expect("sealed unit emit");

    assert_eq!(artifact_out.bytes, doc_out.bytes);
    assert_eq!(unit_out.bytes, doc_out.bytes);
}

#[path = "../../../emitters-gen/norma_fingerprint.rs"]
mod norma_fingerprint;

#[test]
fn norma_fingerprint_binds_checkout_and_payload() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let digest = norma_fingerprint::inputs(&root, false);
    assert_eq!(digest, faber_emit_rust::NORMA_INPUTS);
    let payload = "pub mod kir {\n}\n";
    let stamped = format!(
        "// faber-norma-v1 {digest} {}\n{payload}",
        handroll::sha256_hex(payload)
    );
    assert_eq!(norma_fingerprint::verify(&stamped, &digest), Ok(payload));
    for stale in [
        payload.to_owned(),
        stamped.replace("v1 ", "v0 "),
        format!("{stamped}// edited"),
    ] {
        assert!(norma_fingerprint::verify(&stale, &digest).is_err());
    }
    assert!(norma_fingerprint::verify(&stamped, &"0".repeat(64)).is_err());
}

#[test]
fn norma_fingerprint_tracks_sources_without_absolute_paths_or_timestamps() {
    use std::fs;
    let fixture = || {
        let dir = tempfile::tempdir().unwrap();
        for relative in norma_fingerprint::input_paths() {
            let path = dir.path().join(relative);
            if path.extension().is_some() || path.parent().unwrap().ends_with("scripta") {
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(path, "fixture").unwrap();
            } else {
                fs::create_dir_all(path).unwrap();
            }
        }
        dir
    };
    let left = fixture();
    let right = fixture();
    let root = left.path();
    let digest = || norma_fingerprint::inputs(root, false);
    let initial = digest();
    assert_eq!(initial, norma_fingerprint::inputs(right.path(), false));
    for relative in [
        "native/norma/src/kir.fab",
        "native/norma/locale/la/pack.toml",
        "emitters-rs/rust/src/lib.rs",
        "crates/radix-semantic/src/lib.rs",
    ] {
        let path = root.join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, "first").unwrap();
        let added = digest();
        assert_ne!(initial, added);
        fs::write(&path, "other").unwrap();
        assert_ne!(added, digest());
        fs::rename(&path, path.with_extension("renamed")).unwrap();
        let renamed = digest();
        fs::rename(path.with_extension("renamed"), &path).unwrap();
        assert_ne!(renamed, digest());
        fs::remove_file(path).unwrap();
        assert_eq!(initial, digest());
    }
    fs::write(root.join("native/norma/faber.toml"), "changed").unwrap();
    assert_ne!(initial, digest());
}
