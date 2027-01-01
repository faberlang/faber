//! End-to-end integration test for `faber-pass-synthesize` (`#4869`):
//! builds the pure-Faber pass binary, runs it through `faber-bare emit -p synthesize`,
//! feeds the host-validated HIR artifact into the unchanged Swift backend, typechecks
//! emitted Swift 6 when `swiftc` is present, and verifies host C1/E3 rejection paths.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use faber_cli::emitter_protocol::faber_emitter_api::{
    EmitterInput, EmitterOptions, EmitterRequest, EmitterVerb, InProcessEmitter as _, OutputFormat,
};
use radix_hir::{HirExpressionKind, HirItemKind, HirLiteral, HirStatementKind};
use radix_hir_fhir::artifact::EligibilityStatusWire;
use radix_hir_fhir::pass_result::{AdmittedPassDelta, PassStageContext, validate_pass_result_sexp};
use radix_hir_fhir::{SCHEMA_VERSION, decode_sexp, encode_sexp, wire_shape_hash};
use radix_types::{CLOSURE_LIFT_DEF_ID_BASE, USER_DEF_ID_BASE};

const FIXTURE_SOURCE: &str = "\
+++ toml
locale = \"en\"

+++ faber
@ public
fn seed() → signed {
    return 41
}
";

fn faber_bare() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_faber-bare"))
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/faber has workspace root")
        .to_path_buf()
}

fn extract_hir_section(doc: &str) -> &str {
    let mut seen_hir = false;
    let mut start = 0usize;
    let mut offset = 0usize;
    for line in doc.split_inclusive('\n') {
        let trimmed = line.trim();
        if trimmed == "+++ sexp hir" || trimmed.starts_with("+++ sexp hir ") {
            seen_hir = true;
            start = offset + line.len();
        } else if seen_hir && trimmed.starts_with("+++") {
            return &doc[start..offset];
        }
        offset += line.len();
    }
    assert!(seen_hir, "missing +++ sexp hir section:\n{doc}");
    &doc[start..]
}

fn bare_command(plugin_dir: &Path, home_dir: &Path) -> Command {
    let mut cmd = Command::new(faber_bare());
    cmd.env("HOME", home_dir)
        .env("FABER_BARE_PLUGIN_DIR", plugin_dir)
        .env("PATH", "/usr/bin:/bin")
        .env_remove("FABER_TOOLCHAIN_DIR")
        .env_remove("LIBRARY_HOME");
    cmd
}

fn shell_quote(path: &Path) -> String {
    let text = path.to_string_lossy();
    format!("'{}'", text.replace('\'', "'\\''"))
}

fn write_executable(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, body).expect("write executable");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod 0755");
    path
}

fn pass_caps_json(name: &str) -> String {
    let shape = wire_shape_hash();
    format!(
        r#"{{"protocol_version":1,"role":"pass","name":"{name}","description":"adversarial pass {name}","supports_package":false,"deterministic":true,"cacheable":false,"input":{{"tier":"hir","schema_version":{SCHEMA_VERSION},"shape_hash":"{shape}"}},"output":{{"tier":"hir","schema_version":{SCHEMA_VERSION},"shape_hash":"{shape}"}}}}"#
    )
}

fn install_counting_mock_swift_emitter(dir: &Path, emit_log: &Path) {
    let caps_path = dir.join("swift.emit.caps.json");
    let caps = format!(
        r#"{{"protocol_version":1,"target":"swift","description":"Counting mock Swift emitter","output_extension":"swift","supports_package":false,"supports_emit_library":true,"input_tiers":[{{"tier":"hir","schema_version":{SCHEMA_VERSION}}}]}}"#
    );
    fs::write(&caps_path, caps).expect("write swift mock caps");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  emit)\n    printf 'emit\\n' >> {}\n    printf '// mock swift\\n'\n    ;;\n  *)\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path),
        shell_quote(emit_log),
    );
    write_executable(dir, "faber-emit-swift", &script);
}

fn install_malformed_pass(dir: &Path, name: &str, malformed_hir: &str) {
    let caps_path = dir.join(format!("{name}.pass.caps.json"));
    let out_path = dir.join(format!("{name}.hir"));
    fs::write(&caps_path, pass_caps_json(name)).expect("write pass caps");
    fs::write(&out_path, malformed_hir).expect("write malformed HIR payload");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  transform)\n    cat >/dev/null\n    cat {}\n    ;;\n  *)\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path),
        shell_quote(&out_path),
    );
    write_executable(dir, &format!("faber-pass-{name}"), &script);
}

fn maybe_typecheck_swift_library(swift_code: &str, runtime_root: &Path, label: &str) {
    if Command::new("swiftc").arg("--version").output().is_err() {
        return;
    }

    let temp = tempfile::tempdir().expect("create swiftc temp dir");
    let swift_path = temp.path().join("Generated.swift");
    fs::write(&swift_path, swift_code).expect("write generated swift");

    let runtime_dir = temp.path().join("runtime");
    fs::create_dir_all(&runtime_dir).expect("create swift runtime dir");

    let mut rt_files = Vec::new();
    for entry in fs::read_dir(runtime_root).expect("read FaberRuntime dir") {
        let path = entry.expect("dir entry").path();
        if path.extension().is_some_and(|ext| ext == "swift") {
            rt_files.push(path);
        }
    }
    rt_files.sort();

    let mut rt_cmd = Command::new("swiftc");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    rt_cmd.args(["-target", "arm64-apple-macos15.0"]);
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    rt_cmd.args(["-target", "x86_64-apple-macos15.0"]);
    let rt_build = rt_cmd
        .args([
            "-swift-version",
            "6",
            "-parse-as-library",
            "-emit-module",
            "-emit-library",
            "-static",
            "-module-name",
            "FaberRuntime",
            "-emit-module-path",
        ])
        .arg(runtime_dir.join("FaberRuntime.swiftmodule"))
        .arg("-o")
        .arg(runtime_dir.join("libFaberRuntime.a"))
        .args(&rt_files)
        .output()
        .expect("compile FaberRuntime");
    assert!(
        rt_build.status.success(),
        "FaberRuntime compile failed for {label}:\n{}",
        String::from_utf8_lossy(&rt_build.stderr)
    );

    let mut check_cmd = Command::new("swiftc");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    check_cmd.args(["-target", "arm64-apple-macos15.0"]);
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    check_cmd.args(["-target", "x86_64-apple-macos15.0"]);
    let check = check_cmd
        .args(["-swift-version", "6", "-typecheck", "-I"])
        .arg(&runtime_dir)
        .arg(&swift_path)
        .output()
        .expect("run swiftc -typecheck");
    assert!(
        check.status.success(),
        "swiftc -typecheck failed for {label}:\n{}\n---\n{swift_code}",
        String::from_utf8_lossy(&check.stderr)
    );
}

#[test]
fn synthesize_pass_adds_private_helper_and_reaches_swift_backend() {
    let root = workspace_root();
    let library_home = root.join("native");
    let synth_pkg = root.join("native/passes/synthesize");
    let runtime_root = root.join("emitters-rs/swift/runtime/Sources/FaberRuntime");

    let temp = tempfile::tempdir().expect("create temp dir");
    let plugin_dir = temp.path().join("plugins");
    let home_dir = temp.path().join("home");
    let work_dir = temp.path().join("work");
    fs::create_dir_all(&plugin_dir).expect("create plugin dir");
    fs::create_dir_all(&home_dir).expect("create home dir");
    fs::create_dir_all(&work_dir).expect("create work dir");

    // 1. Build `faber-pass-synthesize` into the isolated temp plugin dir.
    let build_out = Command::new(faber_bare())
        .args(["build", "-t", "clif", "--library-home"])
        .arg(&library_home)
        .arg("--out-dir")
        .arg(&plugin_dir)
        .arg(&synth_pkg)
        .output()
        .expect("build faber-pass-synthesize");
    assert!(
        build_out.status.success(),
        "failed to build faber-pass-synthesize:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&build_out.stdout),
        String::from_utf8_lossy(&build_out.stderr)
    );
    assert!(
        plugin_dir.join("faber-pass-synthesize").is_file(),
        "expected faber-pass-synthesize binary in {}",
        plugin_dir.display()
    );

    // Confirm discovery via `faber-bare passes --json`.
    let passes_out = bare_command(&plugin_dir, &home_dir)
        .args(["passes", "--json"])
        .output()
        .expect("run faber-bare passes --json");
    assert!(
        passes_out.status.success(),
        "passes --json failed: {}",
        String::from_utf8_lossy(&passes_out.stderr)
    );
    let passes_json: serde_json::Value =
        serde_json::from_slice(&passes_out.stdout).expect("parse passes --json");
    let synth_entry = passes_json["passes"]
        .as_array()
        .expect("passes array")
        .iter()
        .find(|entry| entry["name"] == "synthesize")
        .expect("synthesize pass discovered");
    assert_eq!(synth_entry["available"], true);
    assert_eq!(synth_entry["protocol_version"], 1);
    assert_eq!(synth_entry["input"]["schema_version"], SCHEMA_VERSION);
    let expected_shape = wire_shape_hash().to_string();
    assert_eq!(synth_entry["input"]["shape_hash"], expected_shape);
    assert_eq!(synth_entry["output"]["shape_hash"], expected_shape);

    // 2. Emit zero-pass and `-p synthesize` HIR for the fixture.
    let fixture_path = work_dir.join("seed.fab");
    fs::write(&fixture_path, FIXTURE_SOURCE).expect("write seed.fab");

    let zero_hir_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-t", "hir"])
        .arg(&fixture_path)
        .output()
        .expect("emit zero-pass hir");
    assert!(
        zero_hir_out.status.success(),
        "zero-pass emit -t hir failed: {}",
        String::from_utf8_lossy(&zero_hir_out.stderr)
    );
    let zero_hir_doc = String::from_utf8(zero_hir_out.stdout).expect("UTF-8 zero HIR");

    let synth_hir_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "synthesize", "-t", "hir"])
        .arg(&fixture_path)
        .output()
        .expect("emit -p synthesize -t hir");
    assert!(
        synth_hir_out.status.success(),
        "-p synthesize -t hir failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&synth_hir_out.stdout),
        String::from_utf8_lossy(&synth_hir_out.stderr)
    );
    let synth_hir_doc = String::from_utf8(synth_hir_out.stdout).expect("UTF-8 synth HIR");

    // 3. Validate both HIR artifacts and inspect original + synthesized items.
    let prev_artifact = decode_sexp(extract_hir_section(&zero_hir_doc)).expect("decode zero HIR");
    let synth_artifact =
        decode_sexp(extract_hir_section(&synth_hir_doc)).expect("decode synth HIR");
    assert_eq!(prev_artifact.hir.items.len(), 1);
    assert_eq!(synth_artifact.hir.items.len(), 2);
    assert_eq!(synth_artifact.hir.items[0], prev_artifact.hir.items[0]);

    let synth_item = &synth_artifact.hir.items[1];
    assert!(synth_item.annotations.is_empty());
    assert!(
        synth_item.def_id.0 >= USER_DEF_ID_BASE && synth_item.def_id.0 < CLOSURE_LIFT_DEF_ID_BASE
    );
    assert_ne!(synth_item.def_id, prev_artifact.hir.items[0].def_id);
    assert_ne!(synth_item.id, prev_artifact.hir.items[0].id);

    let HirItemKind::Function(synth_fn) = &synth_item.kind else {
        panic!("expected synthesized function item");
    };
    assert_eq!(
        synth_artifact
            .interner
            .get(synth_fn.name.0 as usize)
            .map(String::as_str),
        Some("seed_synthesized")
    );
    assert!(synth_fn.params.is_empty());
    assert!(synth_fn.type_params.is_empty());
    let body = synth_fn.body.as_ref().expect("synthesized helper body");
    assert_eq!(body.statements.len(), 1);
    let HirStatementKind::Return(Some(expr)) = &body.statements[0].kind else {
        panic!("expected return expression");
    };
    assert!(matches!(
        expr.kind,
        HirExpressionKind::Literal(HirLiteral::Int(42))
    ));

    let stage = PassStageContext::for_stage(0, "synthesize", "external:synthesize");
    let validated = validate_pass_result_sexp(&prev_artifact, &synth_hir_doc, None, Some(&stage))
        .expect("E3 pass_result validation accepts synthesized HIR");
    assert!(matches!(
        validated.delta,
        AdmittedPassDelta::SynthesizedPrivateHelpers(ref helpers) if helpers.len() == 1
    ));

    // 4. Emit Swift `--library` via unchanged `faber-emit-swift` for zero-pass vs synthesized HIR.
    let lib_opts = EmitterOptions {
        library: true,
        output_format: OutputFormat::Default,
        ..EmitterOptions::default()
    };
    let zero_swift_payload = faber_emit_swift::PLUGIN
        .execute(EmitterRequest {
            verb: EmitterVerb::Emit,
            input: EmitterInput::Document(&zero_hir_doc),
            options: lib_opts.clone(),
        })
        .expect("zero-pass Swift emission succeeds");
    let zero_swift = String::from_utf8(zero_swift_payload.bytes).expect("UTF-8 zero Swift");

    let synth_swift_payload = faber_emit_swift::PLUGIN
        .execute(EmitterRequest {
            verb: EmitterVerb::Emit,
            input: EmitterInput::Document(&synth_hir_doc),
            options: lib_opts.clone(),
        })
        .expect("synthesized Swift emission succeeds");
    let synth_swift = String::from_utf8(synth_swift_payload.bytes).expect("UTF-8 synth Swift");

    let sealed_swift_payload = faber_emit_swift::PLUGIN
        .execute(EmitterRequest {
            verb: EmitterVerb::Emit,
            input: EmitterInput::SealedIr(&validated.artifact),
            options: lib_opts,
        })
        .expect("sealed-IR Swift emission succeeds");
    let sealed_swift = String::from_utf8(sealed_swift_payload.bytes).expect("UTF-8 sealed Swift");
    assert_eq!(synth_swift, sealed_swift);

    assert!(zero_swift.contains("func seed()"), "{zero_swift}");
    assert!(!zero_swift.contains("seed_synthesized"), "{zero_swift}");
    assert!(synth_swift.contains("func seed()"), "{synth_swift}");
    assert!(synth_swift.contains("return 41"), "{synth_swift}");
    assert!(
        synth_swift.contains("func seed_synthesized()"),
        "{synth_swift}"
    );
    assert!(synth_swift.contains("return 42"), "{synth_swift}");

    maybe_typecheck_swift_library(&zero_swift, &runtime_root, "zero-pass");
    maybe_typecheck_swift_library(&synth_swift, &runtime_root, "synthesized");

    // 5. Exercise host C1/E3 rejection BEFORE reaching Swift emission and preserve `-o <sentinel>`.
    let swift_emit_log = temp.path().join("swift_emit.count");
    install_counting_mock_swift_emitter(&plugin_dir, &swift_emit_log);

    let frame_hir = |artifact: &radix_hir_fhir::HirArtifact| -> String {
        let body = encode_sexp(artifact).expect("encode adversarial HIR");
        format!("+++ toml\nlocale = \"en\"\n\n+++ sexp hir\n{body}\n")
    };

    let mut reused_def_artifact = synth_artifact.clone();
    reused_def_artifact.hir.items[1].def_id = prev_artifact.hir.items[0].def_id;
    install_malformed_pass(
        &plugin_dir,
        "badreuseddef",
        &frame_hir(&reused_def_artifact),
    );

    let mut forged_export_artifact = synth_artifact.clone();
    assert!(!prev_artifact.hir.items[0].annotations.is_empty());
    forged_export_artifact.hir.items[1]
        .annotations
        .clone_from(&prev_artifact.hir.items[0].annotations);
    install_malformed_pass(
        &plugin_dir,
        "badexport",
        &frame_hir(&forged_export_artifact),
    );

    let mut forged_proof_artifact = synth_artifact.clone();
    let last_elig = forged_proof_artifact
        .kernel_eligibility
        .functions
        .last_mut()
        .expect("synthesized kernel_eligibility row");
    assert_eq!(last_elig.0, synth_item.def_id);
    last_elig.1.status = EligibilityStatusWire::Proven;
    install_malformed_pass(&plugin_dir, "badproof", &frame_hir(&forged_proof_artifact));

    let sentinel = temp.path().join("sentinel.swift");
    fs::write(&sentinel, "// SENTINEL_UNTOUCHED\n").expect("write sentinel");

    for bad_pass in ["badreuseddef", "badexport", "badproof"] {
        let rejected = bare_command(&plugin_dir, &home_dir)
            .args(["emit", "-p", bad_pass, "-t", "swift", "--library", "-o"])
            .arg(&sentinel)
            .arg(&fixture_path)
            .output()
            .expect("run malformed pass");
        assert!(
            !rejected.status.success(),
            "host C1/E3 validator must reject `{bad_pass}`"
        );
        assert_eq!(
            fs::read_to_string(&sentinel).expect("read sentinel"),
            "// SENTINEL_UNTOUCHED\n"
        );
    }

    assert!(
        !swift_emit_log.exists(),
        "counting Swift emitter must never be invoked when host C1/E3 validation rejects"
    );
}
