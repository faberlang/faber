use super::*;

#[test]
fn package_mir_artifact_runs_hello_world_without_rust_emit() {
    let dir = test_temp_dir("package-mir-artifact-hello");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
main {
  print "Salve, Munde!"
}
"#,
    )
    .expect("write entry");

    let artifact = build_mir_artifact_for_faber(&Config::default(), &entry, &[])
        .expect("build package MIR artifact");
    assert!(artifact.root.ends_with("target/faber-mir"));
    assert!(artifact.manifest_path.exists());
    assert!(!dir.join("target/faber/Cargo.toml").exists());

    let mut host = BufferHost::default();
    let result = run_mir_artifact_for_faber(&Config::default(), &artifact, &mut host);

    assert!(
        result.is_ok(),
        "expected package MIR artifact run success, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.args.clone()))
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["Salve, Munde!".to_owned()]);
    assert!(!dir.join("target/faber/Cargo.toml").exists());
}

#[test]
fn package_mir_artifact_manifest_declares_runtime_requirements() {
    let dir = test_temp_dir("package-mir-artifact-runtime-requirements");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:fs" fs

@ cli "tool"
@ operand string root
main args args {
  mut list<string> partes ← [args.root, "nested"]
  print fs.join(partes)
}
"#,
    )
    .expect("write entry");

    let artifact = build_mir_artifact_for_faber(
        &Config::default(),
        &entry,
        &[dir.to_string_lossy().into_owned()],
    )
    .expect("build package MIR artifact");
    let manifest = fs::read_to_string(&artifact.manifest_path).expect("read manifest");

    assert!(manifest.contains("[runtime]"), "manifest:\n{manifest}");
    for requirement in [
        "requirement = \"host:argv\"",
        "requirement = \"host:stdout\"",
    ] {
        assert!(
            manifest.contains(requirement),
            "missing {requirement} in manifest:\n{manifest}"
        );
    }
    // core-norma N2 (decision log 2026-10-12): "`solum:*` is not host-required
    // at plan time." `norma:fs` runs through the `faber-leaf` fs leaf, so the
    // retired provider-route requirements must not be declared.
    for retired in ["host:fs", "kernel:solum."] {
        assert!(
            !manifest.contains(retired),
            "retired fs provider requirement {retired} in manifest:\n{manifest}"
        );
    }
}

#[test]
fn package_mir_artifact_manifest_layout_is_deterministic() {
    let dir = test_temp_dir("package-mir-artifact-deterministic-manifest");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "./message" message

main {
  print message.text()
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("message.fab"),
        r#"
@ public
fn text() → string {
  return "stable"
}
"#,
    )
    .expect("write module");

    let first = build_mir_artifact_for_faber(&Config::default(), &entry, &[])
        .expect("first package MIR artifact build");
    let first_manifest = fs::read_to_string(&first.manifest_path).expect("read first manifest");
    let second = build_mir_artifact_for_faber(&Config::default(), &entry, &[])
        .expect("second package MIR artifact build");
    let second_manifest = fs::read_to_string(&second.manifest_path).expect("read second manifest");

    assert_eq!(first.manifest_path, dir.join("target/faber-mir/image.toml"));
    assert_eq!(first.manifest_path, second.manifest_path);
    assert_eq!(first_manifest, second_manifest);
    assert_eq!(
        first_manifest,
        r#"version = 12
target = "scena"
entry = "main.fab"
entry_function = "run_entry"

[runtime]
requirement = "host:stdout"

[sources]
file = "main.fab"
file = "message.fab"
"#
    );
}

#[test]
fn package_mir_artifact_harness_hello_world() {
    artifact_harness_run_test("hello-world", |_case| {
        let dir = test_temp_dir("artifact-harness-hello");
        let input = dir.join("main.fab");
        fs::write(&input, "main { print \"Salve, Munde!\" }").expect("write hello");
        ArtifactHarnessCaseInner {
            _dir: dir,
            name: "hello-world",
            input,
            argumenta: Vec::new(),
            expected_stdout: vec!["Salve, Munde!".to_owned()],
        }
    });
}

#[test]
fn package_mir_artifact_harness_multifile() {
    artifact_harness_run_test("multi-file", |_case| {
        let dir = test_temp_dir("artifact-harness-multifile");
        let input = dir.join("main.fab");
        fs::write(
            &input,
            r#"
import from "./message" message

main {
  print message.text()
}
"#,
        )
        .expect("write entry");
        fs::write(
            dir.join("message.fab"),
            r#"
@ public
fn text() → string {
  return "multi"
}
"#,
        )
        .expect("write module");
        ArtifactHarnessCaseInner {
            _dir: dir,
            name: "multi-file",
            input,
            argumenta: Vec::new(),
            expected_stdout: vec!["multi".to_owned()],
        }
    });
}

#[test]
fn package_mir_artifact_harness_cli_argv() {
    artifact_harness_run_test("cli-argv", |_case| {
        let dir = test_temp_dir("artifact-harness-cli");
        let input = dir.join("main.fab");
        fs::write(
            &input,
            r#"
@ cli "tool"
@ operand string name
main args args {
  print args.name
}
"#,
        )
        .expect("write cli");
        ArtifactHarnessCaseInner {
            _dir: dir,
            name: "cli-argv",
            input,
            argumenta: vec!["Ian".to_owned()],
            expected_stdout: vec!["Ian".to_owned()],
        }
    });
}

#[test]
fn package_mir_artifact_harness_coreutils_touch() {
    artifact_harness_run_test("coreutils-touch", |_case| {
        let dir = test_temp_dir("artifact-harness-coreutils-touch");
        let src = dir.join("src");
        fs::create_dir_all(&src).expect("create touch src");
        fs::write(
            dir.join("faber.toml"),
            r#"
[package]
name = "touch-artifact-floor"

[locale]
locale = "la"

[paths]
source = "src"
entry = "main.fab"
"#,
        )
        .expect("write manifest");
        fs::write(
            src.join("main.fab"),
            r#"+++
locale = "la"
+++
importa ex "norma:fs" solum
importa ex "norma:fault" fault

functio tange_paths(lista<textus> paths) → vacuum ⇥ fault.IoFault {
    itera ex paths sit path {
        solum.tange(path)
    }
}

@ cli "touch"
@ descriptio "GNU coreutils touch create-file parity exemplum"
@ operandus ceteri textus paths
incipit argumenta args {
    tange_paths(args.paths)
}
"#,
        )
        .expect("write touch source");
        let input = dir.to_path_buf();
        let touched = dir.join("created.txt");
        ArtifactHarnessCaseInner {
            _dir: dir,
            name: "coreutils-touch",
            input,
            argumenta: vec![touched.to_string_lossy().into_owned()],
            expected_stdout: Vec::new(),
        }
    });
}

struct ArtifactHarnessCaseInner {
    _dir: TestDir,
    name: &'static str,
    input: PathBuf,
    argumenta: Vec<String>,
    expected_stdout: Vec<String>,
}

fn artifact_harness_run_test(
    _case_name: &'static str,
    setup: impl FnOnce(&'static str) -> ArtifactHarnessCaseInner,
) {
    let case = setup(_case_name);
    let config = Config::default();
    let artifact = build_mir_artifact_for_faber(&config, &case.input, &case.argumenta)
        .unwrap_or_else(|diagnostics| {
            panic!(
                "{} build-or-link failed: {:?}",
                case.name,
                diagnostics
                    .iter()
                    .map(|diag| diag.diagnostic_id)
                    .collect::<Vec<_>>()
            )
        });
    assert!(
        artifact.manifest_path.exists(),
        "{} manifest path missing: {}",
        case.name,
        artifact.manifest_path.display()
    );
    let mut host = BufferHost::with_argumenta(case.argumenta.clone());
    run_mir_artifact_for_faber(&config, &artifact, &mut host).unwrap_or_else(|diagnostics| {
        panic!(
            "{} run failed: {:?}",
            case.name,
            diagnostics
                .iter()
                .map(|diag| diag.diagnostic_id)
                .collect::<Vec<_>>()
        )
    });
    assert_eq!(
        host.stdout_lines, case.expected_stdout,
        "{} output mismatch",
        case.name
    );
    if case.name == "coreutils-touch" {
        let touched = case.input.join("created.txt");
        assert!(
            touched.is_file(),
            "coreutils-touch did not create {}",
            touched.display()
        );
    }
}

#[test]
fn package_mir_artifact_rejects_malformed_manifest() {
    let dir = test_temp_dir("package-mir-artifact-bad-manifest");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
main {
  print "must not run"
}
"#,
    )
    .expect("write entry");

    let artifact = build_mir_artifact_for_faber(&Config::default(), &entry, &[])
        .expect("build package MIR artifact");
    fs::write(&artifact.manifest_path, "version = 999\n").expect("corrupt manifest");

    let mut host = BufferHost::default();
    let diagnostics = run_mir_artifact_for_faber(&Config::default(), &artifact, &mut host)
        .expect_err("malformed package MIR artifact should fail closed");

    assert!(diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(
                diag,
                "issue",
                "package_mir_artifact_manifest_metadata_missing",
            )
    }));
    let manifest_file = artifact.manifest_path.to_string_lossy();
    assert!(
        diagnostics
            .iter()
            .any(|diag| diag.phase == DiagnosticPhase::Tool && diag.file == manifest_file.as_ref())
    );
    assert_eq!(host.stdout_lines, [] as [String; 0]);
}

#[test]
fn package_build_scena_target_writes_artifact_without_rust_emit() {
    let dir = test_temp_dir("package-build-scena");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
main {
  print "Salve, Munde!"
}
"#,
    )
    .expect("write entry");

    let config = Config::default().with_target(Target::MirScena);
    let artifact =
        build_mir_artifact_for_faber(&config, &entry, &[]).expect("build scena package artifact");

    assert_eq!(
        artifact.manifest_path,
        dir.join("target/faber-mir/image.toml")
    );
    assert!(artifact.manifest_path.exists());
    assert!(!dir.join("target/faber/Cargo.toml").exists());
}

#[test]
fn package_fmir_text_image_runs_after_source_is_removed() {
    let dir = test_temp_dir("package-fmir-text-source-independent");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
main {
  print "Salve, Munde!"
}
"#,
    )
    .expect("write entry");

    let image = build_fmir_text_image_for_faber(
        &Config::default().with_target(Target::MirFmir),
        &entry,
        &[],
    )
    .expect("build fmir-text image");
    let image_text = fs::read_to_string(&image.image_path).expect("read fmir text");

    assert_eq!(
        image.image_path,
        dir.join("target/faber-mir/image.fmir.txt")
    );
    assert!(
        image_text.contains("target = \"fmir-text\""),
        "image:\n{image_text}"
    );
    assert!(image_text.contains("[program]"), "image:\n{image_text}");
    assert!(
        !image_text.contains("source_text"),
        "image must not embed Faber source:\n{image_text}"
    );
    assert!(!dir.join("target/faber/Cargo.toml").exists());

    fs::remove_file(&entry).expect("remove source after image build");

    let mut host = BufferHost::default();
    run_fmir_text_image_for_faber(&image, &mut host).expect("run fmir-text image without source");

    assert_eq!(host.stdout_lines, vec!["Salve, Munde!".to_owned()]);
    assert!(!dir.join("target/faber/Cargo.toml").exists());
}

#[test]
fn package_fmir_text_image_multifile_is_deterministic_and_source_independent() {
    let dir = test_temp_dir("package-fmir-text-multifile");
    let entry = dir.join("main.fab");
    let module = dir.join("message.fab");
    fs::write(
        &entry,
        r#"
import from "./message" message

main {
  print message.text()
}
"#,
    )
    .expect("write entry");
    fs::write(
        &module,
        r#"
@ public
fn text() → string {
  return "multi"
}
"#,
    )
    .expect("write module");

    let config = Config::default().with_target(Target::MirFmir);
    let first =
        build_fmir_text_image_for_faber(&config, &entry, &[]).expect("first fmir-text build");
    let first_image = fs::read_to_string(&first.image_path).expect("read first image");
    let second =
        build_fmir_text_image_for_faber(&config, &entry, &[]).expect("second fmir-text build");
    let second_image = fs::read_to_string(&second.image_path).expect("read second image");

    assert_eq!(first.image_path, second.image_path);
    assert_eq!(first_image, second_image);
    assert!(
        first_image.contains("\"main.fab\""),
        "image:\n{first_image}"
    );
    assert!(
        first_image.contains("\"message.fab\""),
        "image:\n{first_image}"
    );

    fs::write(&module, "fn text() → string { return \"changed\" }").expect("mutate module");
    fs::write(&entry, "main { print \"changed\" }").expect("mutate entry");

    let mut host = BufferHost::default();
    run_fmir_text_image_for_faber(&first, &mut host).expect("run fmir-text image after mutation");

    assert_eq!(host.stdout_lines, vec!["multi".to_owned()]);
}

#[test]
fn package_fmir_text_image_records_source_hashes() {
    let dir = test_temp_dir("package-fmir-text-source-hashes");
    let entry = dir.join("main.fab");
    let module = dir.join("message.fab");
    fs::write(
        &entry,
        r#"
import from "./message" message

main {
  print message.text()
}
"#,
    )
    .expect("write entry");
    fs::write(
        &module,
        r#"
@ public
fn text() → string {
  return "multi"
}
"#,
    )
    .expect("write module");

    let image = build_fmir_text_image_for_faber(
        &Config::default().with_target(Target::MirFmir),
        &entry,
        &[],
    )
    .expect("build fmir-text image");
    let image_text = fs::read_to_string(&image.image_path).expect("read image");

    assert!(
        image_text.contains("[[sources.source]]"),
        "image:\n{image_text}"
    );
    assert_eq!(
        image_text.matches("hash = \"fnv64:").count(),
        2,
        "image:\n{image_text}"
    );
}

#[test]
fn package_mir_artifacts_preserve_quoted_source_paths() {
    let dir = test_temp_dir("package-mir-quoted-source");
    let entry = dir.join("main\"quoted.fab");
    fs::write(&entry, "main { print \"quoted\" }").expect("write quoted entry");

    let config = Config::default().with_target(Target::MirFmir);
    let artifact = build_mir_artifact_for_faber(&config, &entry, &[]).expect("build manifest");
    let manifest_text = fs::read_to_string(&artifact.manifest_path).expect("read manifest");
    let manifest: toml::Value = toml::from_str(&manifest_text).expect("parse manifest");
    assert_eq!(
        manifest
            .get("entry")
            .and_then(toml::Value::as_str)
            .expect("manifest entry"),
        "main\"quoted.fab"
    );

    let image = build_fmir_text_image_for_faber(&config, &entry, &[]).expect("build fmir-text");
    let image_text = fs::read_to_string(&image.image_path).expect("read image");
    let image: toml::Value = toml::from_str(&image_text).expect("parse image");
    let source_file = image
        .get("sources")
        .and_then(|sources| sources.get("source"))
        .and_then(toml::Value::as_array)
        .and_then(|sources| sources.first())
        .and_then(|source| source.get("file"))
        .and_then(toml::Value::as_str)
        .expect("first source file");
    assert_eq!(source_file, "main\"quoted.fab");
}

#[test]
fn package_fmir_text_image_rejects_bad_version_without_source_fallback() {
    let dir = test_temp_dir("package-fmir-text-bad-version");
    let entry = dir.join("main.fab");
    fs::write(&entry, "main { print \"must not run\" }").expect("write entry");

    let image = build_fmir_text_image_for_faber(
        &Config::default().with_target(Target::MirFmir),
        &entry,
        &[],
    )
    .expect("build fmir-text image");
    let mut image_text = fs::read_to_string(&image.image_path).expect("read image");
    image_text = rewrite_text_image_version(&image_text, 999);
    fs::write(&image.image_path, image_text).expect("write corrupt image");
    fs::remove_file(&entry).expect("remove source after corrupting image");

    let mut host = BufferHost::default();
    let diagnostics = run_fmir_text_image_for_faber(&image, &mut host)
        .expect_err("bad version should fail closed");

    assert!(diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "fmir_text_image_version_unsupported")
            && diagnostic_has_arg(diag, "actual", "999")
            && diagnostic_has_arg(diag, "expected", "12")
    }));
    assert_eq!(host.stdout_lines, [] as [String; 0]);
}

#[test]
fn package_fmir_text_image_rejects_unknown_records_without_source_fallback() {
    let dir = test_temp_dir("package-fmir-text-unknown-record");
    let entry = dir.join("main.fab");
    fs::write(&entry, "main { print \"must not run\" }").expect("write entry");

    let image = build_fmir_text_image_for_faber(
        &Config::default().with_target(Target::MirFmir),
        &entry,
        &[],
    )
    .expect("build fmir-text image");
    let mut image_text = fs::read_to_string(&image.image_path).expect("read image");
    image_text.push_str("\nunsupported = true\n");
    fs::write(&image.image_path, image_text).expect("write image with unknown record");
    fs::remove_file(&entry).expect("remove source after corrupting image");

    let mut host = BufferHost::default();
    let diagnostics = run_fmir_text_image_for_faber(&image, &mut host)
        .expect_err("unknown fmir-text records should fail closed");

    assert!(diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "fmir_text_image_parse_failed")
    }));
    assert_eq!(host.stdout_lines, [] as [String; 0]);
}

#[test]
fn package_fmir_text_image_rejects_unknown_runtime_requirement_without_source_fallback() {
    let dir = test_temp_dir("package-fmir-text-unknown-runtime-requirement");
    let entry = dir.join("main.fab");
    fs::write(&entry, "main { print \"must not run\" }").expect("write entry");

    let image = build_fmir_text_image_for_faber(
        &Config::default().with_target(Target::MirFmir),
        &entry,
        &[],
    )
    .expect("build fmir-text image");
    let image_text = fs::read_to_string(&image.image_path).expect("read image");
    let image_text = image_text.replacen(
        r#"requirement = ["host:stdout"]"#,
        r#"requirement = ["host:teleport"]"#,
        1,
    );
    assert!(
        image_text.contains(r#"requirement = ["host:teleport"]"#),
        "runtime requirement replacement must affect image:\n{image_text}"
    );
    fs::write(&image.image_path, image_text).expect("write corrupt runtime requirement");
    fs::remove_file(&entry).expect("remove source after corrupting image");

    let mut host = BufferHost::default();
    let diagnostics = run_fmir_text_image_for_faber(&image, &mut host)
        .expect_err("unknown fmir-text runtime requirement should fail closed");

    assert!(diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "fmir_runtime_requirement_unsupported")
            && diagnostic_has_arg(diag, "format", "fmir-text")
            && diagnostic_has_arg(diag, "requirement", "host:teleport")
    }));
    assert_eq!(host.stdout_lines, [] as [String; 0]);
}

#[test]
fn package_fmir_text_image_rejects_bad_type_metadata_without_source_fallback() {
    let dir = test_temp_dir("package-fmir-text-bad-type-metadata");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ operand string name
main args args {
  print args.name
}
"#,
    )
    .expect("write entry");

    let image = build_fmir_text_image_for_faber(
        &Config::default().with_target(Target::MirFmir),
        &entry,
        &["Ian".to_owned()],
    )
    .expect("build fmir-text image");
    let image_text = fs::read_to_string(&image.image_path).expect("read image");
    let image_text = image_text.replacen(r#"{ Primitive = "Textus" }"#, r"{ Struct = 999999 }", 1);
    fs::write(&image.image_path, image_text).expect("write corrupt type metadata");
    fs::remove_file(&entry).expect("remove source after image build");

    let mut host = BufferHost::default();
    let diagnostics = run_fmir_text_image_for_faber(&image, &mut host)
        .expect_err("bad type metadata should fail closed");

    assert!(diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "fmir_image_type_metadata_invalid")
            && diagnostic_has_arg(diag, "format", "fmir-text")
    }));
    assert_eq!(host.stdout_lines, [] as [String; 0]);
}

#[test]
fn package_fmir_text_image_cli_operand_uses_runtime_argument_after_source_is_removed() {
    let dir = test_temp_dir("package-fmir-text-cli-runtime-operand");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ operand string name
main args args {
  print args.name
}
"#,
    )
    .expect("write entry");

    let image = build_fmir_text_image_for_faber(
        &Config::default().with_target(Target::MirFmir),
        &entry,
        &[],
    )
    .expect("build fmir-text image");
    let image_text = fs::read_to_string(&image.image_path).expect("read image");
    assert!(
        !image_text.contains("runtime-value"),
        "image must not bake runtime argv:\n{image_text}"
    );
    fs::remove_file(&entry).expect("remove source after image build");

    let mut host = BufferHost::with_argumenta(vec!["runtime-value".to_owned()]);
    run_fmir_text_image_for_faber(&image, &mut host).expect("run CLI fmir-text image");

    assert_eq!(host.stdout_lines, vec!["runtime-value".to_owned()]);
}

#[test]
fn package_fmir_text_image_cli_rest_text_operand_uses_runtime_arguments() {
    let dir = test_temp_dir("package-fmir-text-cli-rest-operand");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ operand rest string files
main args args {
  let list<string> files ← args.files
  print files.length()
}
"#,
    )
    .expect("write entry");

    let image = build_fmir_text_image_for_faber(
        &Config::default().with_target(Target::MirFmir),
        &entry,
        &[],
    )
    .expect("build fmir-text image");
    let image_text = fs::read_to_string(&image.image_path).expect("read image");
    assert!(
        !image_text.contains("alpha"),
        "image must not bake runtime rest argv:\n{image_text}"
    );
    fs::remove_file(&entry).expect("remove source after image build");

    let mut host = BufferHost::with_argumenta(vec!["alpha".to_owned(), "beta".to_owned()]);
    run_fmir_text_image_for_faber(&image, &mut host).expect("run rest CLI fmir-text image");

    assert_eq!(host.stdout_lines, vec!["2".to_owned()]);
}

#[test]
fn package_fmir_image_cli_operand_uses_runtime_argument_after_source_is_removed() {
    let dir = test_temp_dir("package-fmir-cli-runtime-operand");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ operand string name
main args args {
  print args.name
}
"#,
    )
    .expect("write entry");

    let image = build_fmir_image_for_faber(
        &Config::default().with_target(Target::MirFmirBinary),
        &entry,
        &[],
    )
    .expect("build fmir image");
    let image_bytes = fs::read(&image.image_path).expect("read image");
    assert_eq!(image.image_path, dir.join("target/faber-mir/image.fmir"));
    assert!(
        !bytes_contain(&image_bytes, b"runtime-value"),
        "image must not bake runtime argv"
    );
    fs::remove_file(&entry).expect("remove source after image build");

    let mut host = BufferHost::with_argumenta(vec!["runtime-value".to_owned()]);
    run_fmir_image_for_faber(&image, &mut host).expect("run CLI fmir image");

    assert_eq!(host.stdout_lines, vec!["runtime-value".to_owned()]);
}

#[test]
fn package_fmir_image_cli_rest_text_operand_uses_runtime_arguments() {
    let dir = test_temp_dir("package-fmir-cli-rest-operand");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ operand rest string files
main args args {
  let list<string> files ← args.files
  print files.length()
}
"#,
    )
    .expect("write entry");

    let image = build_fmir_image_for_faber(
        &Config::default().with_target(Target::MirFmirBinary),
        &entry,
        &[],
    )
    .expect("build fmir image");
    let image_bytes = fs::read(&image.image_path).expect("read image");
    assert!(
        !bytes_contain(&image_bytes, b"alpha"),
        "image must not bake runtime rest argv"
    );
    fs::remove_file(&entry).expect("remove source after image build");

    let mut host = BufferHost::with_argumenta(vec!["alpha".to_owned(), "beta".to_owned()]);
    run_fmir_image_for_faber(&image, &mut host).expect("run rest CLI fmir image");

    assert_eq!(host.stdout_lines, vec!["2".to_owned()]);
}

#[test]
fn package_fmir_built_image_cli_rest_text_operand_executes() {
    let dir = test_temp_dir("package-fmir-built-cli-rest-operand");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ operand rest string files
main args args {
  let list<string> files ← args.files
  print files.length()
}
"#,
    )
    .expect("write entry");

    let mut host = BufferHost::with_argumenta(vec![
        "alpha".to_owned(),
        "beta".to_owned(),
        "gamma".to_owned(),
    ]);
    run_fmir_built_image_for_faber(
        &Config::default().with_target(Target::MirFmirBinary),
        &entry,
        radix::program::mir::DeviceSelection::Auto,
        &mut host,
    )
    .expect("run source-built rest CLI fmir image");

    assert_eq!(host.stdout_lines, vec!["3".to_owned()]);
}

#[test]
fn package_fmir_text_image_preserves_fixed_cli_exit_code() {
    let dir = test_temp_dir("package-fmir-text-fixed-exit");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
main args args exit 7 {
  print "done"
}
"#,
    )
    .expect("write entry");

    let image = build_fmir_text_image_for_faber(
        &Config::default().with_target(Target::MirFmir),
        &entry,
        &[],
    )
    .expect("build fmir-text image");
    let image_text = fs::read_to_string(&image.image_path).expect("read image");
    assert!(
        image_text.contains("exit_code = 7"),
        "image must serialize fixed exit code:\n{image_text}"
    );
    fs::remove_file(&entry).expect("remove source after image build");

    let mut host = ExitRecordingHost::default();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_fmir_text_image_for_faber(&image, &mut host).expect("run fmir-text image");
    }))
    .expect_err("fixed CLI exit should call host.exit");

    assert_eq!(
        panic.downcast_ref::<ExitPanic>().map(|panic| panic.0),
        Some(7)
    );
    assert_eq!(host.buffer.stdout_lines, vec!["done".to_owned()]);
}

#[test]
fn package_fmir_image_preserves_fixed_cli_exit_code() {
    let dir = test_temp_dir("package-fmir-fixed-exit");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
main args args exit 7 {
  print "done"
}
"#,
    )
    .expect("write entry");

    let image = build_fmir_image_for_faber(
        &Config::default().with_target(Target::MirFmirBinary),
        &entry,
        &[],
    )
    .expect("build fmir image");
    let bytes = fs::read(&image.image_path).expect("read image");
    let summary = fmir_image_test_summary(&bytes, &image.image_path).expect("summarize fmir image");
    assert_eq!(summary.exit_code, Some(7));
    fs::remove_file(&entry).expect("remove source after image build");

    let mut host = ExitRecordingHost::default();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_fmir_image_for_faber(&image, &mut host).expect("run fmir image");
    }))
    .expect_err("fixed CLI exit should call host.exit");

    assert_eq!(
        panic.downcast_ref::<ExitPanic>().map(|panic| panic.0),
        Some(7)
    );
    assert_eq!(host.buffer.stdout_lines, vec!["done".to_owned()]);
}

#[test]
fn package_fmir_image_matches_text_image_core_facts() {
    let dir = test_temp_dir("package-fmir-binary-text-parity");
    let entry = dir.join("main.fab");
    let module = dir.join("message.fab");
    fs::write(
        &entry,
        r#"
import from "./message" message

@ cli "tool"
@ operand string name
main args args {
  print message.text(args.name)
}
"#,
    )
    .expect("write entry");
    fs::write(
        &module,
        r#"
@ public
fn text(string name) → string {
  return "Salve, §!"(name)
}
"#,
    )
    .expect("write module");

    let config = Config::default().with_target(Target::MirFmir);
    let text_image =
        build_fmir_text_image_for_faber(&config, &entry, &[]).expect("build fmir-text image");
    let binary_image = build_fmir_image_for_faber(
        &Config::default().with_target(Target::MirFmirBinary),
        &entry,
        &[],
    )
    .expect("build fmir image");
    let text = fs::read_to_string(&text_image.image_path).expect("read text image");
    let bytes = fs::read(&binary_image.image_path).expect("read binary image");

    let text_summary =
        fmir_text_image_test_summary(&text, &text_image.image_path).expect("summarize text image");
    let binary_summary =
        fmir_image_test_summary(&bytes, &binary_image.image_path).expect("summarize binary image");

    assert_eq!(text_summary, binary_summary);
    assert_eq!(text_summary.toolchain_version, env!("CARGO_PKG_VERSION"));
}

#[test]
fn package_fmir_image_rejects_bad_version_without_source_fallback() {
    let dir = test_temp_dir("package-fmir-bad-version");
    let entry = dir.join("main.fab");
    fs::write(&entry, "main { print \"must not run\" }").expect("write entry");

    let image = build_fmir_image_for_faber(
        &Config::default().with_target(Target::MirFmirBinary),
        &entry,
        &[],
    )
    .expect("build fmir image");
    let mut image_bytes = fs::read(&image.image_path).expect("read image");
    rewrite_binary_image_version(&mut image_bytes, 99);
    fs::write(&image.image_path, image_bytes).expect("write corrupt image");
    fs::remove_file(&entry).expect("remove source after corrupting image");

    let mut host = BufferHost::default();
    let diagnostics = run_fmir_image_for_faber(&image, &mut host)
        .expect_err("bad fmir version should fail closed");

    assert!(diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "fmir_image_version_unsupported")
            && diagnostic_has_arg(diag, "actual", "99")
            && diagnostic_has_arg(diag, "expected", "12")
    }));
    assert_eq!(host.stdout_lines, [] as [String; 0]);
}

fn bytes_contain(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

#[test]
fn package_mir_cli_root_text_operand_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-operand");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ operand string name
main args args {
  print args.name
}
"#,
    )
    .expect("write entry");

    let mut host = BufferHost::with_argumenta(vec!["Ian".to_owned()]);
    let result = run_mir_for_faber(&Config::default(), &entry, &mut host);

    assert!(
        result.is_ok(),
        "expected CLI operand package MIR success, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.args.clone()))
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["Ian".to_owned()]);
}

#[test]
fn package_mir_manifest_cli_root_text_operand_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-manifest-cli-operand");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "manifest-cli-operand"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(
        src.join("main.fab"),
        r#"
@ cli "tool"
@ operand string name
main args args {
  print args.name
}
"#,
    )
    .expect("write entry");

    let mut host = BufferHost::with_argumenta(vec!["Ian".to_owned()]);
    let result = run_mir_for_faber(&Config::default(), &dir, &mut host);

    assert!(
        result.is_ok(),
        "expected manifest CLI operand package MIR success, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.args.clone()))
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["Ian".to_owned()]);
}

#[test]
fn package_mir_callback_receives_validated_norma_program() {
    let dir = test_temp_dir("package-mir-callback");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:fs" fs
import from "norma:toml" toml

main {
  fs.write_file("/tmp/faber-package-mir-callback.txt", "salve")
}
"#,
    )
    .expect("write entry");

    let reached = with_lowered_package_mir(&Config::default(), &entry, |lowered| {
        assert_ne!(
            lowered.validated.program().functions,
            [] as [radix::module::mir::MirFunction; 0]
        );
        assert!(
            lowered
                .validated
                .validation()
                .interner
                .as_interner()
                .is_some()
        );
        true
    })
    .expect("package MIR callback should receive linked Norma program");

    assert!(reached);
}

#[test]
fn package_mir_cli_root_text_operand_preserves_literal_backslashes() {
    let dir = test_temp_dir("package-mir-cli-operand-escape");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ operand string name
main args args {
  print args.name
}
"#,
    )
    .expect("write entry");

    let mut host = BufferHost::with_argumenta(vec![r"line\nraw".to_owned()]);
    let result = run_mir_for_faber(&Config::default(), &entry, &mut host);

    assert!(
        result.is_ok(),
        "expected CLI operand package MIR success, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec![r"line\nraw".to_owned()]);
}

#[test]
fn package_mir_cli_root_integer_operand_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-numerus-operand");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ operand int count
main args args {
  print args.count
}
"#,
    )
    .expect("write entry");

    for value in ["7", "-7"] {
        let mut host = BufferHost::with_argumenta(vec![value.to_owned()]);
        let result = run_mir_for_faber(&Config::default(), &entry, &mut host);

        assert!(
            result.is_ok(),
            "expected CLI numerus operand package MIR success for {value}, got {:?}",
            result
                .err()
                .unwrap_or_default()
                .iter()
                .map(|diag| diag.diagnostic_id)
                .collect::<Vec<_>>()
        );
        assert_eq!(host.stdout_lines, vec![value.to_owned()]);
    }
}

#[test]
fn package_mir_cli_root_integer_operand_rejects_non_numeric() {
    let dir = test_temp_dir("package-mir-cli-numerus-non-numeric");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ operand int count
main args args {
  print args.count
}
"#,
    )
    .expect("write entry");

    let mut host = BufferHost::with_argumenta(vec!["not-a-number".to_owned()]);
    let diagnostics = run_mir_for_faber(&Config::default(), &entry, &mut host)
        .expect_err("non-numeric CLI operand should fail");

    assert_eq!(host.stdout_lines, [] as [String; 0]);
    assert!(
        diagnostics
            .iter()
            .any(|diag| diagnostic_has_id(diag, DiagnosticId::PackageMirCliSurfaceUnsupported)),
        "expected CLI argument parsing diagnostic for non-numeric input, got {:?}",
        diagnostics
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.args.clone()))
            .collect::<Vec<_>>()
    );
}

#[test]
fn package_mir_cli_root_rest_text_operand_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-rest-text-operand");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ operand string input
@ operand rest string files
main args args {
  print args.input
  let list<string> files ← args.files
  print files.length()
}
"#,
    )
    .expect("write entry");

    let mut host = BufferHost::with_argumenta(vec![
        "seed".to_owned(),
        "alpha".to_owned(),
        "beta".to_owned(),
    ]);
    let result = run_mir_for_faber(&Config::default(), &entry, &mut host);

    assert!(
        result.is_ok(),
        "expected CLI rest text operand package MIR success, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["seed".to_owned(), "2".to_owned()]);
}

#[test]
fn package_mir_cli_root_list_integer_operand_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-lista-numerus-operand");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ operand list<int> counts
main args args {
  let list<int> counts ← args.counts
  print counts.length()
}
"#,
    )
    .expect("write entry");

    let mut host = BufferHost::with_argumenta(vec!["3".to_owned(), "5".to_owned(), "8".to_owned()]);
    let result = run_mir_for_faber(&Config::default(), &entry, &mut host);

    assert!(
        result.is_ok(),
        "expected CLI lista numerus operand package MIR success, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["3".to_owned()]);
}

#[test]
fn package_mir_cli_root_bytes_operand_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-octeti-operand");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ operand list<b8> raw
main args args {
  let list<b8> raw ← args.raw
  print raw.length()
}
"#,
    )
    .expect("write entry");

    let mut host = BufferHost::with_argumenta(vec!["Az".to_owned()]);
    let result = run_mir_for_faber(&Config::default(), &entry, &mut host);

    assert!(
        result.is_ok(),
        "expected CLI octeti operand package MIR success, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["2".to_owned()]);
}

#[test]
fn package_mir_cli_root_flag_option_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-flag-option");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ option verbose short "v" long "verbose" type bool
main args args {
  print args.verbose
}
"#,
    )
    .expect("write entry");

    for (argumenta, expected) in [
        (vec!["--verbose".to_owned()], "true"),
        (vec!["--verbose=false".to_owned()], "true"),
        (vec!["-v".to_owned()], "true"),
        (Vec::new(), "false"),
    ] {
        let mut host = BufferHost::with_argumenta(argumenta.clone());
        let result = run_mir_for_faber(&Config::default(), &entry, &mut host);

        assert!(
            result.is_ok(),
            "expected CLI flag option package MIR success for {argumenta:?}, got {:?}",
            result
                .err()
                .unwrap_or_default()
                .iter()
                .map(|diag| diag.diagnostic_id)
                .collect::<Vec<_>>()
        );
        assert_eq!(host.stdout_lines, vec![expected.to_owned()]);
    }
}

#[test]
fn package_mir_cli_root_defaulted_text_option_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-defaulted-text-option");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ option name short "n" long "name" type string coalesce "worker"
main args args {
  print args.name
}
"#,
    )
    .expect("write entry");

    for (argumenta, expected) in [
        (Vec::new(), "worker"),
        (vec!["--name".to_owned(), "Ian".to_owned()], "Ian"),
        (vec!["--name=Alba".to_owned()], "Alba"),
        (vec!["-n".to_owned(), "Nia".to_owned()], "Nia"),
    ] {
        let mut host = BufferHost::with_argumenta(argumenta.clone());
        let result = run_mir_for_faber(&Config::default(), &entry, &mut host);

        assert!(
            result.is_ok(),
            "expected CLI defaulted text option package MIR success for {argumenta:?}, got {:?}",
            result
                .err()
                .unwrap_or_default()
                .iter()
                .map(|diag| diag.diagnostic_id)
                .collect::<Vec<_>>()
        );
        assert_eq!(host.stdout_lines, vec![expected.to_owned()]);
    }
}

#[test]
fn package_mir_cli_root_optional_text_option_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-optional-text-option");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ option name long "name" type string
main args args {
  print args.name coalesce "worker"
}
"#,
    )
    .expect("write entry");

    for (argumenta, expected) in [
        (Vec::new(), "worker"),
        (vec!["--name=Ian".to_owned()], "Ian"),
    ] {
        let mut host = BufferHost::with_argumenta(argumenta.clone());
        let result = run_mir_for_faber(&Config::default(), &entry, &mut host);

        assert!(
            result.is_ok(),
            "expected CLI optional text option package MIR success for {argumenta:?}, got {:?}",
            result
                .err()
                .unwrap_or_default()
                .iter()
                .map(|diag| diag.diagnostic_id)
                .collect::<Vec<_>>()
        );
        assert_eq!(host.stdout_lines, vec![expected.to_owned()]);
    }
}

#[test]
fn package_mir_cli_root_defaulted_integer_option_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-defaulted-numerus-option");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ option count long "count" type int coalesce 2
main args args {
  print args.count
}
"#,
    )
    .expect("write entry");

    for (argumenta, expected) in [
        (Vec::new(), "2"),
        (vec!["--count=3".to_owned()], "3"),
        (vec!["--count".to_owned(), "-7".to_owned()], "-7"),
    ] {
        let mut host = BufferHost::with_argumenta(argumenta.clone());
        let result = run_mir_for_faber(&Config::default(), &entry, &mut host);

        assert!(
            result.is_ok(),
            "expected CLI defaulted numerus option package MIR success for {argumenta:?}, got {:?}",
            result
                .err()
                .unwrap_or_default()
                .iter()
                .map(|diag| diag.diagnostic_id)
                .collect::<Vec<_>>()
        );
        assert_eq!(host.stdout_lines, vec![expected.to_owned()]);
    }
}

#[test]
fn package_mir_cli_root_global_flag_option_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-global-flag-option");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ option verbose long "verbose" type bool global
main args args {
  print args.verbose
}
"#,
    )
    .expect("write entry");

    for (argumenta, expected) in [
        (Vec::new(), "false"),
        (vec!["--verbose".to_owned()], "true"),
    ] {
        let mut host = BufferHost::with_argumenta(argumenta.clone());
        let result = run_mir_for_faber(&Config::default(), &entry, &mut host);

        assert!(
            result.is_ok(),
            "expected CLI global flag option package MIR success for {argumenta:?}, got {:?}",
            result
                .err()
                .unwrap_or_default()
                .iter()
                .map(|diag| diag.diagnostic_id)
                .collect::<Vec<_>>()
        );
        assert_eq!(host.stdout_lines, vec![expected.to_owned()]);
    }
}

#[test]
fn package_mir_cli_root_defaulted_integer_operand_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-defaulted-numerus-operand");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ operand int count coalesce 9
main args args {
  print args.count
}
"#,
    )
    .expect("write entry");

    for (argumenta, expected) in [(Vec::new(), "9"), (vec!["7".to_owned()], "7")] {
        let mut host = BufferHost::with_argumenta(argumenta.clone());
        let result = run_mir_for_faber(&Config::default(), &entry, &mut host);

        assert!(
            result.is_ok(),
            "expected CLI defaulted numerus operand package MIR success for {argumenta:?}, got {:?}",
            result
                .err()
                .unwrap_or_default()
                .iter()
                .map(|diag| diag.diagnostic_id)
                .collect::<Vec<_>>()
        );
        assert_eq!(host.stdout_lines, vec![expected.to_owned()]);
    }
}

#[test]
fn package_mir_cli_rejects_unparsed_arguments_for_root_entry() {
    let dir = test_temp_dir("package-mir-cli-extra-arg");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
main args args {
  print "cli root"
}
"#,
    )
    .expect("write entry");

    let mut host = BufferHost::with_argumenta(vec!["unexpected".to_owned()]);
    let diagnostics = run_mir_for_faber(&Config::default(), &entry, &mut host)
        .expect_err("extra CLI arguments should not be ignored");

    assert_eq!(host.stdout_lines, [] as [String; 0]);
    assert!(
        diagnostics.iter().any(|diag| {
            diagnostic_has_id(diag, DiagnosticId::PackageFeatureNotYet)
                && diagnostic_has_arg(diag, "issue", "package_mir_cli_surface_unsupported_not_yet")
                && diagnostic_has_arg(diag, "surface", "CLI argument parsing")
        }),
        "expected CLI argument parsing diagnostic, got {:?}",
        diagnostics
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.args.clone()))
            .collect::<Vec<_>>()
    );
}

#[test]
fn package_mir_cli_rejects_missing_required_operand() {
    let dir = test_temp_dir("package-mir-cli-missing-operand");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ operand string name
main args args {
  print args.name
}
"#,
    )
    .expect("write entry");

    let mut host = BufferHost::default();
    let diagnostics = run_mir_for_faber(&Config::default(), &entry, &mut host)
        .expect_err("missing required CLI operand should fail");

    assert_eq!(host.stdout_lines, [] as [String; 0]);
    assert!(
        diagnostics
            .iter()
            .any(|diag| diagnostic_has_id(diag, DiagnosticId::PackageMirCliSurfaceUnsupported)),
        "expected CLI argument diagnostic for missing operand, got {:?}",
        diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn package_mir_cli_root_fixed_exit_runs_through_host_exit() {
    let dir = test_temp_dir("package-mir-cli-fixed-exit");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
main args args exit 7 {
  print "done"
}
"#,
    )
    .expect("write entry");

    let mut host = ExitRecordingHost::default();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = run_mir_for_faber(&Config::default(), &entry, &mut host);
    }))
    .expect_err("fixed CLI exit should call host.exit");

    assert_eq!(
        panic.downcast_ref::<ExitPanic>().map(|panic| panic.0),
        Some(7)
    );
    assert_eq!(host.buffer.stdout_lines, vec!["done".to_owned()]);
}

#[test]
fn package_mir_cli_dynamic_exit_field_runs_through_host_exit() {
    let dir = test_temp_dir("package-mir-cli-dynamic-exit");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ operand int code
main args args exit args.code {
  print "done"
}
"#,
    )
    .expect("write entry");

    let mut host = ExitRecordingHost::with_argumenta(vec!["7".to_owned()]);
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = run_mir_for_faber(&Config::default(), &entry, &mut host);
    }))
    .expect_err("dynamic CLI exit should call host.exit");

    assert_eq!(
        panic.downcast_ref::<ExitPanic>().map(|panic| panic.0),
        Some(7)
    );
    assert_eq!(host.buffer.stdout_lines, vec!["done".to_owned()]);
}

#[test]
fn package_mir_cli_rejects_unsupported_option_default() {
    let dir = test_temp_dir("package-mir-cli-unsupported-option-default");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
@ cli "tool"
@ option count long "count" type int coalesce "bad"
main args args {
  print args.count
}
"#,
    )
    .expect("write entry");

    let mut host = BufferHost::default();
    let diagnostics = run_mir_for_faber(&Config::default(), &entry, &mut host)
        .expect_err("type-incompatible CLI option defaults should remain unsupported");

    assert_eq!(host.stdout_lines, [] as [String; 0]);
    assert!(
        diagnostics.iter().any(|diag| {
            diagnostic_has_id(diag, DiagnosticId::PackageFeatureNotYet)
                && diagnostic_has_arg(diag, "issue", "package_mir_cli_surface_unsupported_not_yet")
                && diagnostic_has_arg(
                    diag,
                    "surface",
                    "CLI options beyond root boolean flags and scalar values",
                )
        }),
        "expected unsupported option default diagnostic, got {:?}",
        diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn package_mir_cli_mounted_command_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-mounted");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ command "run"
fn run() args args {
  print "running"
}
"#,
    )
    .expect("write jobs");

    let mut host = BufferHost::with_argumenta(vec!["jobs".to_owned(), "run".to_owned()]);
    let result = run_mir_for_faber(&Config::default(), &dir, &mut host);

    assert!(
        result.is_ok(),
        "expected mounted CLI package MIR success, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["running".to_owned()]);
}

#[test]
fn package_mir_cli_mounted_text_operand_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-mounted-operand");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ command "run"
@ operand string name
fn run() args args {
  print args.name
}
"#,
    )
    .expect("write jobs");

    let mut host =
        BufferHost::with_argumenta(vec!["jobs".to_owned(), "run".to_owned(), "Ian".to_owned()]);
    let result = run_mir_for_faber(&Config::default(), &dir, &mut host);

    assert!(
        result.is_ok(),
        "expected mounted CLI operand package MIR success, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["Ian".to_owned()]);
}

#[test]
fn package_mir_cli_mounted_integer_operand_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-mounted-numerus-operand");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ command "run"
@ operand int count
fn run() args args {
  print args.count
}
"#,
    )
    .expect("write jobs");

    let mut host =
        BufferHost::with_argumenta(vec!["jobs".to_owned(), "run".to_owned(), "7".to_owned()]);
    let result = run_mir_for_faber(&Config::default(), &dir, &mut host);

    assert!(
        result.is_ok(),
        "expected mounted CLI numerus operand package MIR success, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["7".to_owned()]);
}

#[test]
fn package_mir_cli_mounted_rest_integer_operand_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-mounted-rest-numerus-operand");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ command "sum"
@ operand rest int counts
fn sum() args args {
  let list<int> counts ← args.counts
  print counts.length()
}
"#,
    )
    .expect("write jobs");

    let mut host = BufferHost::with_argumenta(vec![
        "jobs".to_owned(),
        "sum".to_owned(),
        "3".to_owned(),
        "5".to_owned(),
        "8".to_owned(),
    ]);
    let result = run_mir_for_faber(&Config::default(), &dir, &mut host);

    assert!(
        result.is_ok(),
        "expected mounted CLI rest numerus operand package MIR success, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["3".to_owned()]);
}

#[test]
fn package_mir_cli_mounted_defaulted_text_operand_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-mounted-defaulted-operand");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ command "run"
@ operand string name coalesce "worker"
fn run() args args {
  print args.name
}
"#,
    )
    .expect("write jobs");

    for (argumenta, expected) in [
        (vec!["jobs".to_owned(), "run".to_owned()], "worker"),
        (
            vec!["jobs".to_owned(), "run".to_owned(), "Ian".to_owned()],
            "Ian",
        ),
    ] {
        let mut host = BufferHost::with_argumenta(argumenta.clone());
        let result = run_mir_for_faber(&Config::default(), &dir, &mut host);

        assert!(
            result.is_ok(),
            "expected mounted CLI defaulted operand package MIR success for {argumenta:?}, got {:?}",
            result
                .err()
                .unwrap_or_default()
                .iter()
                .map(|diag| diag.diagnostic_id)
                .collect::<Vec<_>>()
        );
        assert_eq!(host.stdout_lines, vec![expected.to_owned()]);
    }
}

#[test]
fn package_mir_cli_mounted_flag_option_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-mounted-flag-option");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ command "run"
@ option verbose short "v" long "verbose" type bool
fn run() args args {
  print args.verbose
}
"#,
    )
    .expect("write jobs");

    for (argumenta, expected) in [
        (vec!["jobs".to_owned(), "run".to_owned()], "false"),
        (
            vec!["jobs".to_owned(), "run".to_owned(), "--verbose".to_owned()],
            "true",
        ),
        (
            vec!["jobs".to_owned(), "run".to_owned(), "-v".to_owned()],
            "true",
        ),
    ] {
        let mut host = BufferHost::with_argumenta(argumenta.clone());
        let result = run_mir_for_faber(&Config::default(), &dir, &mut host);

        assert!(
            result.is_ok(),
            "expected mounted CLI flag option package MIR success for {argumenta:?}, got {:?}",
            result
                .err()
                .unwrap_or_default()
                .iter()
                .map(|diag| diag.diagnostic_id)
                .collect::<Vec<_>>()
        );
        assert_eq!(host.stdout_lines, vec![expected.to_owned()]);
    }
}

#[test]
fn package_mir_cli_mounted_defaulted_text_option_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-mounted-defaulted-option");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ command "run"
@ option name short "n" long "name" type string coalesce "worker"
fn run() args args {
  print args.name
}
"#,
    )
    .expect("write jobs");

    for (argumenta, expected) in [
        (vec!["jobs".to_owned(), "run".to_owned()], "worker"),
        (
            vec!["jobs".to_owned(), "run".to_owned(), "--name=Ian".to_owned()],
            "Ian",
        ),
        (
            vec![
                "jobs".to_owned(),
                "run".to_owned(),
                "-n".to_owned(),
                "Nia".to_owned(),
            ],
            "Nia",
        ),
    ] {
        let mut host = BufferHost::with_argumenta(argumenta.clone());
        let result = run_mir_for_faber(&Config::default(), &dir, &mut host);

        assert!(
            result.is_ok(),
            "expected mounted CLI defaulted option package MIR success for {argumenta:?}, got {:?}",
            result
                .err()
                .unwrap_or_default()
                .iter()
                .map(|diag| diag.diagnostic_id)
                .collect::<Vec<_>>()
        );
        assert_eq!(host.stdout_lines, vec![expected.to_owned()]);
    }
}

#[test]
fn package_mir_cli_mounted_optional_text_option_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-mounted-optional-option");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ command "run"
@ option name long "name" type string
fn run() args args {
  print args.name coalesce "worker"
}
"#,
    )
    .expect("write jobs");

    for (argumenta, expected) in [
        (vec!["jobs".to_owned(), "run".to_owned()], "worker"),
        (
            vec!["jobs".to_owned(), "run".to_owned(), "--name=Ian".to_owned()],
            "Ian",
        ),
    ] {
        let mut host = BufferHost::with_argumenta(argumenta.clone());
        let result = run_mir_for_faber(&Config::default(), &dir, &mut host);

        assert!(
            result.is_ok(),
            "expected mounted CLI optional option package MIR success for {argumenta:?}, got {:?}",
            result
                .err()
                .unwrap_or_default()
                .iter()
                .map(|diag| diag.diagnostic_id)
                .collect::<Vec<_>>()
        );
        assert_eq!(host.stdout_lines, vec![expected.to_owned()]);
    }
}

#[test]
fn package_mir_cli_mounted_global_flag_option_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-mounted-global-flag-option");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ option verbose long "verbose" type bool global
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ command "run"
fn run() args args {
  print args.verbose
}
"#,
    )
    .expect("write jobs");

    for (argumenta, expected) in [
        (vec!["jobs".to_owned(), "run".to_owned()], "false"),
        (
            vec!["--verbose".to_owned(), "jobs".to_owned(), "run".to_owned()],
            "true",
        ),
    ] {
        let mut host = BufferHost::with_argumenta(argumenta.clone());
        let result = run_mir_for_faber(&Config::default(), &dir, &mut host);

        assert!(
            result.is_ok(),
            "expected mounted CLI global flag option package MIR success for {argumenta:?}, got {:?}",
            result
                .err()
                .unwrap_or_default()
                .iter()
                .map(|diag| diag.diagnostic_id)
                .collect::<Vec<_>>()
        );
        assert_eq!(host.stdout_lines, vec![expected.to_owned()]);
    }
}

#[test]
fn package_mir_cli_mounted_global_defaulted_text_option_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-mounted-global-defaulted-option");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ option name long "name" type string coalesce "worker" global
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ command "run"
fn run() args args {
  print args.name
}
"#,
    )
    .expect("write jobs");

    for (argumenta, expected) in [
        (vec!["jobs".to_owned(), "run".to_owned()], "worker"),
        (
            vec!["--name=Ian".to_owned(), "jobs".to_owned(), "run".to_owned()],
            "Ian",
        ),
    ] {
        let mut host = BufferHost::with_argumenta(argumenta.clone());
        let result = run_mir_for_faber(&Config::default(), &dir, &mut host);

        assert!(
            result.is_ok(),
            "expected mounted CLI global defaulted option package MIR success for {argumenta:?}, got {:?}",
            result
                .err()
                .unwrap_or_default()
                .iter()
                .map(|diag| diag.diagnostic_id)
                .collect::<Vec<_>>()
        );
        assert_eq!(host.stdout_lines, vec![expected.to_owned()]);
    }
}

#[test]
fn package_mir_cli_mounted_global_optional_text_option_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-mounted-global-optional-option");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ option name long "name" type string global
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ command "run"
fn run() args args {
  print args.name coalesce "worker"
}
"#,
    )
    .expect("write jobs");

    for (argumenta, expected) in [
        (vec!["jobs".to_owned(), "run".to_owned()], "worker"),
        (
            vec!["--name=Ian".to_owned(), "jobs".to_owned(), "run".to_owned()],
            "Ian",
        ),
    ] {
        let mut host = BufferHost::with_argumenta(argumenta.clone());
        let result = run_mir_for_faber(&Config::default(), &dir, &mut host);

        assert!(
            result.is_ok(),
            "expected mounted CLI global optional option package MIR success for {argumenta:?}, got {:?}",
            result
                .err()
                .unwrap_or_default()
                .iter()
                .map(|diag| diag.diagnostic_id)
                .collect::<Vec<_>>()
        );
        assert_eq!(host.stdout_lines, vec![expected.to_owned()]);
    }
}

#[test]
fn package_mir_cli_mounted_global_text_operand_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-mounted-global-operand");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ operand string tenant global
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ command "run"
@ operand string name
fn run() args args {
  print "§:§"(args.tenant, args.name)
}
"#,
    )
    .expect("write jobs");

    let mut host = BufferHost::with_argumenta(vec![
        "jobs".to_owned(),
        "run".to_owned(),
        "acme".to_owned(),
        "Ian".to_owned(),
    ]);
    let result = run_mir_for_faber(&Config::default(), &dir, &mut host);

    assert!(
        result.is_ok(),
        "expected mounted CLI global operand package MIR success, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["acme:Ian".to_owned()]);
}

#[test]
fn package_mir_cli_mounted_alias_text_operand_executes_without_rust_emit() {
    let dir = test_temp_dir("package-mir-cli-mounted-alias");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ command "run"
@ alias "start"
@ operand string name
fn run() args args {
  print args.name
}
"#,
    )
    .expect("write jobs");

    let mut host = BufferHost::with_argumenta(vec![
        "jobs".to_owned(),
        "start".to_owned(),
        "Ian".to_owned(),
    ]);
    let result = run_mir_for_faber(&Config::default(), &dir, &mut host);

    assert!(
        result.is_ok(),
        "expected mounted CLI alias package MIR success, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["Ian".to_owned()]);
}

#[test]
fn package_mir_manifest_imports_shared_text_helper_outside_source_root() {
    let fixture = coreutils_like_package("package-mir-shared-outside-source");
    fs::write(
        fixture.src.join("main.fab"),
        r#"
import from "§gnu/format" gnu_format

@ cli "echo"
@ operand string word
main args args {
  print gnu_format.identity(args.word)
}
"#,
    )
    .expect("write entry");
    fs::write(
        fixture.common.join("format.fab"),
        r"
@ public
fn identity(string word) → string {
  return word
}
",
    )
    .expect("write shared helper");

    let mut host = BufferHost::with_argumenta(vec!["salve".to_owned()]);
    let result = run_mir_for_faber(&Config::default(), &fixture.package, &mut host);

    assert!(
        result.is_ok(),
        "expected shared helper outside source root to run, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["salve".to_owned()]);
}

#[test]
fn package_mir_manifest_shared_rest_operand_joiner_executes() {
    let fixture = coreutils_like_package("package-mir-shared-rest-joiner");
    fs::write(
        fixture.src.join("main.fab"),
        r#"
import from "§gnu/format" gnu_format

@ cli "echo"
@ operand rest string words
main args args {
  print gnu_format.inter_spatia(args.words)
}
"#,
    )
    .expect("write entry");
    fs::write(
        fixture.common.join("format.fab"),
        r#"
@ public
fn inter_spatia(list<string> verba) → string {
  if verba.length() ≡ 0 then return ""
  mut string linea ← verba[0]
  mut int i ← 1
  for ∞ until i ≽ verba.length() {
    linea ← linea + " " + verba[i]
    i ← i + 1
  }
  return linea
}
"#,
    )
    .expect("write shared formatter");

    let mut host = BufferHost::with_argumenta(vec!["salve".to_owned(), "munde".to_owned()]);
    let result = run_mir_for_faber(&Config::default(), &fixture.package, &mut host);

    assert!(
        result.is_ok(),
        "expected shared rest-operand formatter to run, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["salve munde".to_owned()]);
}

#[test]
fn package_mir_manifest_shared_import_chain_outside_source_root_executes() {
    let fixture = coreutils_like_package("package-mir-shared-import-chain");
    fs::write(
        fixture.src.join("main.fab"),
        r#"
import from "§gnu/stdio" gnu_stdio

@ cli "echo"
@ operand string word
main args args {
  gnu_stdio.scribe_identity(args.word)
}
"#,
    )
    .expect("write entry");
    fs::write(
        fixture.common.join("stdio.fab"),
        r#"
import from "./format" format

@ public
fn scribe_identity(string word) → void {
  print format.identity(word)
}
"#,
    )
    .expect("write shared stdio");
    fs::write(
        fixture.common.join("format.fab"),
        r"
@ public
fn identity(string word) → string {
  return word
}
",
    )
    .expect("write shared format");

    let mut host = BufferHost::with_argumenta(vec!["salve".to_owned()]);
    let result = run_mir_for_faber(&Config::default(), &fixture.package, &mut host);

    assert!(
        result.is_ok(),
        "expected shared import chain to run, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["salve".to_owned()]);
}

#[test]
fn package_mir_manifest_shared_import_cycle_reports_cycle() {
    let fixture = coreutils_like_package("package-mir-shared-import-cycle");
    fs::write(
        fixture.src.join("main.fab"),
        r#"
import from "§gnu/a" a

main {
  print a.value()
}
"#,
    )
    .expect("write entry");
    fs::write(
        fixture.common.join("a.fab"),
        r#"
import from "./b" b

fn value() → int {
  return b.value()
}
"#,
    )
    .expect("write shared a");
    fs::write(
        fixture.common.join("b.fab"),
        r#"
import from "./a" a

fn value() → int {
  return a.value()
}
"#,
    )
    .expect("write shared b");

    let mut host = BufferHost::default();
    let diagnostics = run_mir_for_faber(&Config::default(), &fixture.package, &mut host)
        .expect_err("shared import cycle should fail package analysis");

    assert_eq!(host.stdout_lines, [] as [String; 0]);
    assert!(
        diagnostics.iter().any(|diag| {
            diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
                && diagnostic_has_arg(diag, "issue", "package_import_cycle")
        }),
        "expected shared import cycle diagnostic, got {:?}",
        diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn package_mir_manifest_shared_private_export_reports_namespace_diagnostic() {
    let fixture = coreutils_like_package("package-mir-shared-private-export");
    fs::write(
        fixture.src.join("main.fab"),
        r#"
import from "§gnu/format" gnu_format

main {
  print gnu_format.hidden("salve")
}
"#,
    )
    .expect("write entry");
    fs::write(
        fixture.common.join("format.fab"),
        r"
@ private
fn hidden(string word) → string {
  return word
}

fn identity(string word) → string {
  return word
}
",
    )
    .expect("write shared format");

    let mut host = BufferHost::default();
    let diagnostics = run_mir_for_faber(&Config::default(), &fixture.package, &mut host)
        .expect_err("private shared export should fail package analysis");

    assert_eq!(host.stdout_lines, [] as [String; 0]);
    assert!(
        diagnostics.iter().any(|diag| {
            diagnostic_has_id(diag, DiagnosticId::ImportModulePrivate)
                && diagnostic_has_arg(diag, "name", "hidden")
        }),
        "expected private shared export diagnostic, got {:?}",
        diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn package_mir_linking_reports_unmarked_namespace_member_as_module_private() {
    // D5.1: an unmarked top-level declaration is module-private on the
    // package path too — one export-visibility resolver for both paths.
    let dir = test_temp_dir("package-mir-unmarked-namespace");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "./auxilium" Aux

main {
  print Aux.occultum()
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("auxilium.fab"),
        r"
fn occultum() → int {
  return 1
}

@ public
fn publicum() → int {
  return 2
}
",
    )
    .expect("write auxilium");

    let mut host = BufferHost::default();
    let diagnostics = run_mir_for_faber(&Config::default(), &entry, &mut host)
        .expect_err("unmarked namespace member access should fail package analysis");

    assert_eq!(host.stdout_lines, [] as [String; 0]);
    assert!(
        diagnostics.iter().any(|diag| {
            diagnostic_has_id(diag, DiagnosticId::ImportModulePrivate)
                && diagnostic_has_arg(diag, "name", "occultum")
        }),
        "expected module-private diagnostic for unmarked member, got {:?}",
        diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn package_mir_linking_reports_private_namespace_diagnostic() {
    let dir = test_temp_dir("package-mir-private-namespace");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "./auxilium" Aux

main {
  print Aux.secretum()
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("auxilium.fab"),
        r"
@ private
fn secretum() → int {
  return 1
}

fn publicum() → int {
  return 2
}
",
    )
    .expect("write auxilium");

    let mut host = BufferHost::default();
    let diagnostics = run_mir_for_faber(&Config::default(), &entry, &mut host)
        .expect_err("private namespace access should fail package analysis");

    assert_eq!(host.stdout_lines, [] as [String; 0]);
    assert!(
        diagnostics.iter().any(|diag| {
            diagnostic_has_id(diag, DiagnosticId::ImportModulePrivate)
                && diagnostic_has_arg(diag, "name", "secretum")
        }),
        "expected private export diagnostic, got {:?}",
        diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn package_mir_linking_reports_nested_namespace_call_as_unsupported() {
    let dir = test_temp_dir("package-mir-nested-namespace");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "./auxilium" Aux

main {
  print Aux.mathesis.dupla(4)
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("auxilium.fab"),
        r"
fn dupla(int n) → int {
  return n * 2
}
",
    )
    .expect("write auxilium");

    let mut host = BufferHost::default();
    let diagnostics = run_mir_for_faber(&Config::default(), &entry, &mut host)
        .expect_err("nested namespace calls should be explicitly unsupported");

    assert_eq!(host.stdout_lines, [] as [String; 0]);
    assert!(
        diagnostics.iter().any(|diag| {
            diagnostic_has_id(diag, DiagnosticId::NamespaceMissingExport)
                && diagnostic_has_arg(diag, "member", "mathesis.dupla")
        }),
        "expected nested namespace diagnostic, got {:?}",
        diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

// ---------------------------------------------------------------------------
// R0 red artifact contract: FMIR text/binary artifact version
//
// FMIR version 12 is the clean-break schema for eligibility, mode identity,
// compiled device-function provenance, and word-origin division routes.
// ---------------------------------------------------------------------------

fn rewrite_text_image_version(text: &str, version: u32) -> String {
    assert!(
        text.contains("version = 12"),
        "image text has no version 12 line:\n{text}"
    );
    text.replacen("version = 12", &format!("version = {version}"), 1)
}

fn rewrite_binary_image_version(bytes: &mut [u8], version: u8) {
    assert_eq!(
        bytes.first(),
        Some(&12),
        "binary image must start with artifact version 12"
    );
    bytes[0] = version;
}

#[test]
fn package_fmir_text_image_is_artifact_version_12() {
    let dir = test_temp_dir("package-fmir-text-v12");
    let entry = dir.join("main.fab");
    fs::write(&entry, "main { print \"v7\" }").expect("write entry");

    let image = build_fmir_text_image_for_faber(
        &Config::default().with_target(Target::MirFmir),
        &entry,
        &[],
    )
    .expect("build fmir-text image");
    let image_text = fs::read_to_string(&image.image_path).expect("read image");

    assert!(
        image_text.contains("version = 12"),
        "fmir-text image must declare artifact version 12:\n{image_text}"
    );
}

#[test]
fn package_fmir_image_is_artifact_version_12() {
    let dir = test_temp_dir("package-fmir-v12");
    let entry = dir.join("main.fab");
    fs::write(&entry, "main { print \"v7\" }").expect("write entry");

    let image = build_fmir_image_for_faber(
        &Config::default().with_target(Target::MirFmirBinary),
        &entry,
        &[],
    )
    .expect("build fmir image");
    let bytes = fs::read(&image.image_path).expect("read image");
    let summary = fmir_image_test_summary(&bytes, &image.image_path).expect("summarize fmir image");

    assert_eq!(
        summary.version, 12,
        "fmir image must declare artifact version 12"
    );
}

#[test]
fn package_fmir_text_image_rejects_version_2_images() {
    let dir = test_temp_dir("package-fmir-text-v2-reject");
    let entry = dir.join("main.fab");
    fs::write(&entry, "main { print \"must not run\" }").expect("write entry");

    let image = build_fmir_text_image_for_faber(
        &Config::default().with_target(Target::MirFmir),
        &entry,
        &[],
    )
    .expect("build fmir-text image");
    let image_text = fs::read_to_string(&image.image_path).expect("read image");
    fs::write(
        &image.image_path,
        rewrite_text_image_version(&image_text, 2),
    )
    .expect("write version-2 image");
    fs::remove_file(&entry).expect("remove source after rewriting image");

    let mut host = BufferHost::default();
    let diagnostics = run_fmir_text_image_for_faber(&image, &mut host)
        .expect_err("version-2 fmir-text images must fail closed under the version-12 schema");

    assert!(diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "fmir_text_image_version_unsupported")
            && diagnostic_has_arg(diag, "actual", "2")
            && diagnostic_has_arg(diag, "expected", "12")
    }));
    assert_eq!(host.stdout_lines, [] as [String; 0]);
}

#[test]
fn package_fmir_text_image_rejects_future_versions() {
    let dir = test_temp_dir("package-fmir-text-future-reject");
    let entry = dir.join("main.fab");
    fs::write(&entry, "main { print \"must not run\" }").expect("write entry");

    let image = build_fmir_text_image_for_faber(
        &Config::default().with_target(Target::MirFmir),
        &entry,
        &[],
    )
    .expect("build fmir-text image");
    let image_text = fs::read_to_string(&image.image_path).expect("read image");
    fs::write(
        &image.image_path,
        rewrite_text_image_version(&image_text, 999),
    )
    .expect("write future-version image");
    fs::remove_file(&entry).expect("remove source after rewriting image");

    let mut host = BufferHost::default();
    let diagnostics = run_fmir_text_image_for_faber(&image, &mut host)
        .expect_err("future fmir-text versions must fail closed");

    assert!(diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "fmir_text_image_version_unsupported")
            && diagnostic_has_arg(diag, "actual", "999")
            && diagnostic_has_arg(diag, "expected", "12")
    }));
    assert_eq!(host.stdout_lines, [] as [String; 0]);
}

#[test]
fn package_fmir_image_rejects_version_2_images() {
    let dir = test_temp_dir("package-fmir-v2-reject");
    let entry = dir.join("main.fab");
    fs::write(&entry, "main { print \"must not run\" }").expect("write entry");

    let image = build_fmir_image_for_faber(
        &Config::default().with_target(Target::MirFmirBinary),
        &entry,
        &[],
    )
    .expect("build fmir image");
    let mut image_bytes = fs::read(&image.image_path).expect("read image");
    rewrite_binary_image_version(&mut image_bytes, 2);
    fs::write(&image.image_path, image_bytes).expect("write version-2 image");
    fs::remove_file(&entry).expect("remove source after rewriting image");

    let mut host = BufferHost::default();
    let diagnostics = run_fmir_image_for_faber(&image, &mut host)
        .expect_err("version-2 fmir images must fail closed under the version-12 schema");

    assert!(diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "fmir_image_version_unsupported")
            && diagnostic_has_arg(diag, "actual", "2")
            && diagnostic_has_arg(diag, "expected", "12")
    }));
    assert_eq!(host.stdout_lines, [] as [String; 0]);
}

#[test]
fn package_fmir_image_rejects_future_versions() {
    let dir = test_temp_dir("package-fmir-future-reject");
    let entry = dir.join("main.fab");
    fs::write(&entry, "main { print \"must not run\" }").expect("write entry");

    let image = build_fmir_image_for_faber(
        &Config::default().with_target(Target::MirFmirBinary),
        &entry,
        &[],
    )
    .expect("build fmir image");
    let mut image_bytes = fs::read(&image.image_path).expect("read image");
    rewrite_binary_image_version(&mut image_bytes, 99);
    fs::write(&image.image_path, image_bytes).expect("write future-version image");
    fs::remove_file(&entry).expect("remove source after rewriting image");

    let mut host = BufferHost::default();
    let diagnostics = run_fmir_image_for_faber(&image, &mut host)
        .expect_err("future fmir versions must fail closed");

    assert!(diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "fmir_image_version_unsupported")
            && diagnostic_has_arg(diag, "actual", "99")
            && diagnostic_has_arg(diag, "expected", "12")
    }));
    assert_eq!(host.stdout_lines, [] as [String; 0]);
}

#[test]
fn package_fmir_text_image_round_trips_upper_half_u64_constants() {
    // R0 red carrier proof at the artifact boundary: an unsigned 64-bit
    // constant above i64::MAX must survive image build, source removal, and
    // image execution with its exact value. Fails until R1 (literal carrier)
    // and R2 (`MirConstant::UInt` + version 3) land.
    let dir = test_temp_dir("package-fmir-text-u64-constants");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r"
main {
  let u64 max ← 18446744073709551615
  let u64 sha ← 9223372036854775808
  print max
  print sha
}
",
    )
    .expect("write entry");

    let image = build_fmir_text_image_for_faber(
        &Config::default().with_target(Target::MirFmir),
        &entry,
        &[],
    )
    .expect("build fmir-text image with upper-half u64 constants");
    fs::remove_file(&entry).expect("remove source after image build");

    let mut host = BufferHost::default();
    run_fmir_text_image_for_faber(&image, &mut host).expect("run fmir-text image without source");

    assert_eq!(
        host.stdout_lines,
        vec![
            "18446744073709551615".to_owned(),
            "9223372036854775808".to_owned()
        ]
    );
}

#[test]
fn package_fmir_image_round_trips_upper_half_u64_constants() {
    let dir = test_temp_dir("package-fmir-u64-constants");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r"
main {
  let u64 max ← 18446744073709551615
  let u64 sha ← 9223372036854775808
  print max
  print sha
}
",
    )
    .expect("write entry");

    let image = build_fmir_image_for_faber(
        &Config::default().with_target(Target::MirFmirBinary),
        &entry,
        &[],
    )
    .expect("build fmir image with upper-half u64 constants");
    fs::remove_file(&entry).expect("remove source after image build");

    let mut host = BufferHost::default();
    run_fmir_image_for_faber(&image, &mut host).expect("run fmir image without source");

    assert_eq!(
        host.stdout_lines,
        vec![
            "18446744073709551615".to_owned(),
            "9223372036854775808".to_owned()
        ]
    );
}

#[test]
fn library_interface_exports_backward_companion() {
    // SEM004: `@ radix backward` companions of a `@ public` function share
    // its export tier (D5.1), so they must appear in the library file
    // interface so consumers can call them across `importa` boundaries
    // without a mirrored annotation. Covers both the parse-level export-name
    // collection (program_export_names via package analysis) and the
    // analyzed-program extractor (companion signature snapshot).
    let dir = test_temp_dir("gradus-companion-export");
    fs::create_dir_all(dir.join("src")).expect("create source");
    fs::write(
        dir.join("faber.toml"),
        r#"[package]
name = "testgrad"
version = "0.1.0"
edition = "balbus"

[library]
provider = "testgrad"

[paths]
source = "src"

[build]
kind = "lib"
target = "fmir"
targets = ["fmir"]
"#,
    )
    .expect("write manifest");
    fs::write(
        dir.join("src/gradient.fab"),
        r#"fn nil() → void {
    pass
}

@ public
@ radix lane "air"
@ radix backward "loss_backward"
fn simple_loss(
    tensor<f32, [2,2]> x,
    tensor<f32, [2,2]> w
) → f32 {
    let tensor<f32, [2,2]> product ← x ⊙ w
    return product.mean()
}
"#,
    )
    .expect("write module");

    let config = Config {
        target: radix::module::codegen::Target::MirClif,
        ..Config::default()
    };
    let package = analyze_with_faber_seams(&config, &dir).expect("analyze library package");
    assert!(
        !package
            .diagnostics
            .iter()
            .any(radix::module::Diagnostic::is_error),
        "expected no analysis errors, got {:?}",
        package
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );

    let gradient = package
        .nodes
        .values()
        .find(|unit| unit.module_segments == vec!["gradient".to_owned()])
        .expect("gradient unit");

    assert!(
        gradient.export_names.contains(&"loss_backward".to_owned()),
        "expected companion name in export_names, got {:?}",
        gradient.export_names
    );

    let interface = radix::program::file_interface::extract_file_interface_with_identity(
        &gradient.analysis,
        &gradient.export_names,
        "gradient",
        None,
    )
    .expect("extract file interface");

    let export = interface
        .exports
        .get("loss_backward")
        .expect("companion export present in interface");
    let FileExportKind::Function(callable) = &export.kind else {
        panic!(
            "expected function export for companion, got {:?}",
            export.kind
        );
    };
    // Companion ABI: (tensor x, tensor w, vacuum residual, f32 upstream) → tuple.
    assert_eq!(
        callable.params.len(),
        4,
        "companion params: {:?}",
        callable.params
    );
    assert!(
        matches!(
            callable.ret.as_ref(),
            radix::module::file_interface::InterfaceTypeSnapshot::Tuple(_)
        ),
        "companion return should snapshot as a tuple, got {:?}",
        callable.ret
    );
}

#[cfg(feature = "device")]
#[test]
fn package_mir_runs_library_imported_companion_end_to_end() {
    // SEM004 + LIB-MIR seam: a consumer importing `testgrad:gradient` calls
    // the library's exported `@ radix backward` companion across the import
    // boundary with no mirrored annotation, and the fmir run executes it.
    let dir = test_temp_dir("package-mir-gradus-seam");
    let lib_root = dir.join("lib");
    fs::create_dir_all(lib_root.join("testgrad/src")).expect("create library");
    fs::write(
        lib_root.join("testgrad/faber.toml"),
        r#"[package]
name = "testgrad"
version = "0.1.0"
edition = "balbus"

[library]
provider = "testgrad"

[paths]
source = "src"

[build]
kind = "lib"
target = "fmir"
targets = ["fmir"]
[reader]
locale = "la"
"#,
    )
    .expect("write library manifest");
    fs::write(
        lib_root.join("testgrad/src/gradient.fab"),
        r#"+++
locale = "la"
+++
@ publica
functio nil() → vacuum {
    tacet
}

@ publica
@ radix lane "air"
@ radix backward "loss_backward"
functio simple_loss(
    tensor<f32, [2,2]> x,
    tensor<f32, [2,2]> w
) → f32 {
    sit tensor<f32, [2,2]> product ← x ⊙ w
    redde product.mean()
}
"#,
    )
    .expect("write library module");

    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "testgrad:gradient" gradient

main {
    let list<f32> data ← [1.0, 2.0, 3.0, 4.0]
    let tensor<f32, [2,2]> x ← data ↦ tensor<f32, [2,2]>
    let tensor<f32, [2,2]> w ← data ↦ tensor<f32, [2,2]>
    let f32 loss ← gradient.simple_loss(x, w)
    print loss
    let f32 upstream ← 1.0
    let _ grads ← gradient.loss_backward(x, w, gradient.nil(), upstream)
    let [?, gw] ← grads
    print gw
}
"#,
    )
    .expect("write entry");

    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif)
        .with_library_home(lib_root);
    let mut host = BufferHost::default();
    let result = run_mir_for_faber(&config, &entry, &mut host);

    assert!(
        result.is_ok(),
        "library-imported companion should execute, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.args.clone()))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        host.stdout_lines,
        vec!["7.5".to_owned(), "[0.25, 0.5, 0.75, 1.0]".to_owned()]
    );
}

#[test]
fn package_mir_linking_fails_closed_on_unresolvable_companion() {
    // codex-gap S1 U4 s1-companion-fail-closed: a declared `@ radix backward`
    // companion with no resolvable symbol in the library analysis fails
    // closed at link time with the stable `package_mir_companion_unresolved`
    // identity instead of silently skipping the companion (which previously
    // surfaced as an unstable runner-internal `missing MIR function` error).
    // The primal here has no tensor parameter, so radix's reverse-AD snapshot
    // pass skips it and no companion function is ever generated. The call
    // follows the companion ABI (every primal param, then residual, then
    // upstream) so it typechecks and the failure lands exactly at the link
    // gate below.
    let dir = test_temp_dir("package-mir-companion-unresolved");
    let lib_root = dir.join("lib");
    fs::create_dir_all(lib_root.join("testgrad/src")).expect("create library");
    fs::write(
        lib_root.join("testgrad/faber.toml"),
        r#"[package]
name = "testgrad"
version = "0.1.0"
edition = "balbus"

[library]
provider = "testgrad"

[paths]
source = "src"

[build]
kind = "lib"
target = "fmir"
targets = ["fmir"]
[reader]
locale = "la"
"#,
    )
    .expect("write library manifest");
    fs::write(
        lib_root.join("testgrad/src/gradient.fab"),
        r#"+++
locale = "la"
+++
@ publica
functio nil() → vacuum {
    tacet
}

@ publica
@ radix lane "air"
@ radix backward "ghost"
functio simple_add(i32 a, i32 b) → numerus {
    redde a + b
}
"#,
    )
    .expect("write library module");

    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "testgrad:gradient" gradient

main {
    let _ g ← gradient.ghost(1, 2, gradient.nil(), 5)
    print "companion-ran"
}
"#,
    )
    .expect("write entry");

    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif)
        .with_library_home(lib_root);
    let mut host = BufferHost::default();
    let diagnostics = run_mir_for_faber(&config, &entry, &mut host)
        .expect_err("unresolvable companion should fail closed at link time");

    assert_eq!(host.stdout_lines, [] as [String; 0]);
    assert!(
        diagnostics.iter().any(|diag| {
            diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
                && diagnostic_has_arg(diag, "issue", "package_mir_companion_unresolved")
                && diagnostic_has_arg(diag, "companion", "ghost")
                && diagnostic_has_arg(diag, "import", "testgrad:gradient")
        }),
        "expected package_mir_companion_unresolved diagnostic, got {:?}",
        diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[cfg(feature = "device")]
#[test]
fn package_mir_runs_library_imported_companion_with_sub_companion() {
    // LIB-MIR blocker regression: a library primal that calls an unannotated
    // AIR-lane function generates an auto-named `__backward_callee_N`
    // sub-companion interned only into the lowered interner. The library
    // lowering must remap symbols from the post-lowering interner (no
    // out-of-bounds panic) and give the sub-companion a synthetic source.
    let dir = test_temp_dir("package-mir-gradus-subcompanion");
    let lib_root = dir.join("lib");
    fs::create_dir_all(lib_root.join("testgrad/src")).expect("create library");
    fs::write(
        lib_root.join("testgrad/faber.toml"),
        r#"[package]
name = "testgrad"
version = "0.1.0"
edition = "balbus"

[library]
provider = "testgrad"

[paths]
source = "src"

[build]
kind = "lib"
target = "fmir"
targets = ["fmir"]
[reader]
locale = "la"
"#,
    )
    .expect("write library manifest");
    fs::write(
        lib_root.join("testgrad/src/gradient.fab"),
        r#"+++
locale = "la"
+++
@ radix lane "air"
functio inner(tensor<f32, [2,2]> a, tensor<f32, [2,2]> b) → tensor<f32, [2,2]> {
    redde a + b
}

@ publica
functio nil() → vacuum {
    tacet
}

@ publica
@ radix lane "air"
@ radix backward "loss_backward"
functio simple_loss(
    tensor<f32, [2,2]> x,
    tensor<f32, [2,2]> w
) → f32 {
    sit tensor<f32, [2,2]> product ← x ⊙ inner(x, w)
    redde product.mean()
}
"#,
    )
    .expect("write library module");

    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "testgrad:gradient" gradient

main {
    let list<f32> data ← [1.0, 2.0, 3.0, 4.0]
    let tensor<f32, [2,2]> x ← data ↦ tensor<f32, [2,2]>
    let tensor<f32, [2,2]> w ← data ↦ tensor<f32, [2,2]>
    let f32 loss ← gradient.simple_loss(x, w)
    print loss
    let f32 upstream ← 1.0
    let _ grads ← gradient.loss_backward(x, w, gradient.nil(), upstream)
    let [?, gw] ← grads
    print gw
}
"#,
    )
    .expect("write entry");

    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif)
        .with_library_home(lib_root);
    let mut host = BufferHost::default();
    let result = run_mir_for_faber(&config, &entry, &mut host);

    assert!(
        result.is_ok(),
        "library-imported companion with sub-companion should execute, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.args.clone()))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        host.stdout_lines,
        vec!["15.0".to_owned(), "[0.25, 0.5, 0.75, 1.0]".to_owned()]
    );
}

#[cfg(feature = "device")]
#[test]
fn package_mir_runs_local_helper_backward_through_all_fmir_images() {
    // GT01/E06: a backward-annotated function calling an unannotated local AIR
    // helper generates an auto-named `__backward_callee_N` companion. Its name
    // must survive the validated-context interner into every FMIR image format
    // (source-built, text, binary), and the saved local-helper package must
    // print the same numerical outputs as the inline model.
    let dir = test_temp_dir("package-mir-local-helper");
    fs::create_dir_all(dir.join("src")).expect("create source");
    fs::write(
        dir.join("faber.toml"),
        r#"[package]
name = "local-helper"
version = "0.1.0"
edition = "balbus"
[paths]
source = "src"
entry = "main.fab"
[build]
target = "fmir"
kind = "bin"
"#,
    )
    .expect("write manifest");
    fs::write(
        dir.join("src/main.fab"),
        r#"+++
locale = "en"
+++
fn nil() → void { pass }

@ radix { lane = "air" }
@ radix backward "user_linear_backward"
fn user_linear(tensor<f32, [2, 2]> x, tensor<f32, [2, 3]> w, tensor<f32, [3]> b, tensor<f32, [2, 3]> target) → f32 {
    let _ y ← project_layer(x, w, b)
    let _ r ← y - target
    return (r ⊙ r).mean()
}

main {
    let list<f32> x_data ← [1.0, 2.0, 3.0, 4.0]
    let tensor<f32, [2, 2]> x ← x_data ↦ tensor<f32, [2, 2]>
    let list<f32> w_data ← [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    let tensor<f32, [2, 3]> w ← w_data ↦ tensor<f32, [2, 3]>
    let list<f32> b_data ← [0.1, -0.2, 0.3]
    let tensor<f32, [3]> b ← b_data ↦ tensor<f32, [3]>
    let list<f32> target_data ← [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    let tensor<f32, [2, 3]> target ← target_data ↦ tensor<f32, [2, 3]>
    print user_linear(x, w, b, target)
    let _ gs ← user_linear_backward(x, w, b, target, nil(), 1.0)
    print gs[1] ↦ list<f32>
    print gs[2] ↦ list<f32>
}

@ radix { lane = "air" }
fn project_layer(tensor<f32, [2, 2]> x, tensor<f32, [2, 3]> w, tensor<f32, [3]> b) → tensor<f32, [2, 3]> {
    return (x ⋅ w).added_bias(b)
}
"#,
    )
    .expect("write entry");
    let entry = dir.join("src/main.fab");

    let expected = vec![
        "3.426667".to_owned(),
        "[2.0, 1.7333333, 3.866667, 2.6666667, 2.5333333, 5.333334]".to_owned(),
        "[0.6666667, 0.8, 1.4666668]".to_owned(),
    ];

    // 1. Source-built image execution.
    let config = Config::default().with_target(Target::MirClif);
    let mut host = BufferHost::default();
    let result = run_mir_for_faber(&config, &entry, &mut host);
    assert!(
        result.is_ok(),
        "local-helper backward package should execute from source, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.args.clone()))
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, expected);

    // 2. fmir-text image round-trip.
    let image = build_fmir_text_image_for_faber(
        &Config::default().with_target(Target::MirClif),
        &entry,
        &[],
    )
    .expect("build fmir-text image");
    let mut host = BufferHost::default();
    let result = run_fmir_text_image_for_faber(&image, &mut host);
    assert!(
        result.is_ok(),
        "local-helper backward package should execute from a fmir-text image, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.args.clone()))
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, expected);

    // 3. Binary artifact round-trip.
    let artifact = build_mir_artifact_for_faber(&Config::default(), &entry, &[])
        .expect("build package MIR artifact");
    let mut host = BufferHost::default();
    let result = run_mir_artifact_for_faber(&Config::default(), &artifact, &mut host);
    assert!(
        result.is_ok(),
        "local-helper backward package should execute from a binary image, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.args.clone()))
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, expected);
}

#[cfg(feature = "device")]
fn write_en_library_package(lib_root: &Path, name: &str, module: &str, source: &str) {
    let pkg_root = lib_root.join(name);
    fs::create_dir_all(pkg_root.join("src")).expect("create library src");
    fs::write(
        pkg_root.join("faber.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
             [library]\nprovider = \"{name}\"\n\n\
             [paths]\nsource = \"src\"\n\n\
             [build]\nkind = \"lib\"\ntarget = \"fmir\"\ntargets = [\"fmir\"]\n\n\
             [reader]\nlocale = \"en\"\n"
        ),
    )
    .expect("write library manifest");
    fs::write(pkg_root.join("src").join(format!("{module}.fab")), source)
        .expect("write library module");
}

#[cfg(feature = "device")]
fn write_en_bin_package(app_root: &Path, name: &str, source: &str) -> std::path::PathBuf {
    fs::create_dir_all(app_root.join("src")).expect("create bin src");
    fs::write(
        app_root.join("faber.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
             [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n\
             [build]\ntarget = \"fmir\"\nkind = \"bin\"\n\n\
             [reader]\nlocale = \"en\"\n"
        ),
    )
    .expect("write bin manifest");
    let entry = app_root.join("src/main.fab");
    fs::write(&entry, source).expect("write bin entry");
    entry
}

#[cfg(feature = "device")]
fn run_mir_ok(config: &Config, entry: &Path, label: &str) -> Vec<String> {
    let mut host = BufferHost::default();
    let result = run_mir_for_faber(config, entry, &mut host);
    assert!(
        result.is_ok(),
        "{label} should execute, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| (diag.diagnostic_id, &diag.args))
            .collect::<Vec<_>>()
    );
    host.stdout_lines
}

#[cfg(feature = "device")]
#[test]
fn package_mir_runs_cross_package_ad_with_linear_and_gelu_end_to_end() {
    let dir = test_temp_dir("package-mir-cross-pkg-linear-gelu");
    let lib_root = dir.join("libhome");
    write_en_library_package(
        &lib_root,
        "layers",
        "nn",
        r#"+++
locale = "en"
+++
@ public
@ radix { lane = "air" }
fn linear(tensor<f32, [2, 2]> x, tensor<f32, [2, 3]> w, tensor<f32, [3]> b) → tensor<f32, [2, 3]> {
    return (x ⋅ w).added_bias(b)
}

@ public
@ radix { lane = "air" }
fn gelu_layer(tensor<f32, [2, 3]> h) → tensor<f32, [2, 3]> {
    return h.gelu()
}
"#,
    );

    let entry = write_en_bin_package(
        &dir.join("app"),
        "cross-pkg-ad",
        r#"+++
locale = "en"
+++
import from "layers:nn" nn

fn nil() → void { pass }

@ radix { lane = "air" }
@ radix backward "user_mlp_backward"
fn user_mlp(tensor<f32, [2, 2]> x, tensor<f32, [2, 3]> w, tensor<f32, [3]> b, tensor<f32, [2, 3]> target) → f32 {
    let _ h ← nn.linear(x, w, b)
    let _ act ← nn.gelu_layer(h)
    let _ diff ← act - target
    return (diff ⊙ diff).mean()
}

main {
    let list<f32> x_data ← [1.0, 2.0, 3.0, 4.0]
    let list<f32> w_data ← [0.5, -0.5, 1.0, 0.25, 0.5, -0.25]
    let list<f32> b_data ← [0.1, 0.2, 0.3]
    let list<f32> t_data ← [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    let tensor<f32, [2, 2]> x ← x_data ↦ tensor<f32, [2, 2]>
    let tensor<f32, [2, 3]> w ← w_data ↦ tensor<f32, [2, 3]>
    let tensor<f32, [3]> b ← b_data ↦ tensor<f32, [3]>
    let tensor<f32, [2, 3]> target ← t_data ↦ tensor<f32, [2, 3]>
    print user_mlp(x, w, b, target)
    let _ gs ← user_mlp_backward(x, w, b, target, nil(), 1.0)
    print gs[0] ↦ list<f32>
    print gs[1] ↦ list<f32>
    print gs[2] ↦ list<f32>
}
"#,
    );

    // Inline oracle in the same package to prove exact parity with the cross-package AD companion.
    let inline_entry = write_en_bin_package(
        &dir.join("inline_oracle"),
        "inline-mlp-oracle",
        r#"+++
locale = "en"
+++
fn nil() → void { pass }

@ radix { lane = "air" }
@ radix backward "user_mlp_backward"
fn user_mlp(tensor<f32, [2, 2]> x, tensor<f32, [2, 3]> w, tensor<f32, [3]> b, tensor<f32, [2, 3]> target) → f32 {
    let _ h ← (x ⋅ w).added_bias(b)
    let _ act ← h.gelu()
    let _ diff ← act - target
    return (diff ⊙ diff).mean()
}

main {
    let list<f32> x_data ← [1.0, 2.0, 3.0, 4.0]
    let list<f32> w_data ← [0.5, -0.5, 1.0, 0.25, 0.5, -0.25]
    let list<f32> b_data ← [0.1, 0.2, 0.3]
    let list<f32> t_data ← [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    let tensor<f32, [2, 2]> x ← x_data ↦ tensor<f32, [2, 2]>
    let tensor<f32, [2, 3]> w ← w_data ↦ tensor<f32, [2, 3]>
    let tensor<f32, [3]> b ← b_data ↦ tensor<f32, [3]>
    let tensor<f32, [2, 3]> target ← t_data ↦ tensor<f32, [2, 3]>
    print user_mlp(x, w, b, target)
    let _ gs ← user_mlp_backward(x, w, b, target, nil(), 1.0)
    print gs[0] ↦ list<f32>
    print gs[1] ↦ list<f32>
    print gs[2] ↦ list<f32>
}
"#,
    );

    let expected = run_mir_ok(
        &Config::default().with_target(Target::MirClif),
        &inline_entry,
        "inline MLP oracle",
    );
    assert_eq!(expected.len(), 4);

    // 1. Source-built image execution.
    let cross_cfg = Config::default()
        .with_target(Target::MirClif)
        .with_library_home(lib_root);
    let actual = run_mir_ok(&cross_cfg, &entry, "cross-package MLP source run");
    assert_eq!(actual, expected);

    // 2. fmir-text image round-trip.
    let text_cfg = Config::default()
        .with_target(Target::MirFmir)
        .with_library_home(cross_cfg.library_home.clone().expect("libhome"));
    let image = build_fmir_text_image_for_faber(&text_cfg, &entry, &[])
        .expect("build cross-package fmir-text image");
    let mut host = BufferHost::default();
    run_fmir_text_image_for_faber(&image, &mut host).expect("run cross-package fmir-text image");
    assert_eq!(host.stdout_lines, expected);

    // 3. Binary artifact round-trip.
    let artifact = build_mir_artifact_for_faber(&cross_cfg, &entry, &[])
        .expect("build cross-pkg MIR artifact");
    let mut host = BufferHost::default();
    run_mir_artifact_for_faber(&cross_cfg, &artifact, &mut host)
        .expect("run cross-package MIR binary artifact");
    assert_eq!(host.stdout_lines, expected);
}

#[cfg(feature = "device")]
#[test]
fn package_mir_runs_cross_package_generic_ad_at_two_sizes() {
    let dir = test_temp_dir("package-mir-cross-pkg-generic-two-sizes");
    let lib_root = dir.join("libhome");
    write_en_library_package(
        &lib_root,
        "layers",
        "nn",
        r#"+++
locale = "en"
+++
@ public
@ radix { lane = "air" }
fn linear<size M, size K, size N>(tensor<f32, [M, K]> x, tensor<f32, [K, N]> w, tensor<f32, [N]> b) → tensor<f32, [M, N]> {
    return (x ⋅ w).added_bias(b)
}
"#,
    );

    let entry = write_en_bin_package(
        &dir.join("app"),
        "cross-pkg-generic-two",
        r#"+++
locale = "en"
+++
import from "layers:nn" nn

fn nil() → void { pass }

@ radix { lane = "air" }
@ radix backward "generic_loss_backward"
fn generic_loss<size M, size K, size N>(tensor<f32, [M, K]> x, tensor<f32, [K, N]> w, tensor<f32, [N]> b, tensor<f32, [M, N]> target) → f32 {
    let _ diff ← nn.linear(x, w, b) - target
    return (diff ⊙ diff).mean()
}

main {
    # Case A: [2, 2] ⋅ [2, 3] + [3]
    let list<f32> x1d ← [1.0, 2.0, 3.0, 4.0]
    let list<f32> w1d ← [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    let list<f32> b1d ← [0.1, -0.2, 0.3]
    let list<f32> t1d ← [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    let tensor<f32, [2, 2]> x1 ← x1d ↦ tensor<f32, [2, 2]>
    let tensor<f32, [2, 3]> w1 ← w1d ↦ tensor<f32, [2, 3]>
    let tensor<f32, [3]> b1 ← b1d ↦ tensor<f32, [3]>
    let tensor<f32, [2, 3]> t1 ← t1d ↦ tensor<f32, [2, 3]>
    print generic_loss(x1, w1, b1, t1)
    let _ g1 ← generic_loss_backward(x1, w1, b1, t1, nil(), 1.0)
    print g1[1] ↦ list<f32>
    print g1[2] ↦ list<f32>

    # Case B: [3, 2] ⋅ [2, 4] + [4]
    let list<f32> x2d ← [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    let list<f32> w2d ← [1.0, 2.0, 0.0, -1.0, 0.5, 1.0, 1.5, 2.0]
    let list<f32> b2d ← [0.5, 0.0, -0.5, 1.0]
    let list<f32> t2d ← [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    let tensor<f32, [3, 2]> x2 ← x2d ↦ tensor<f32, [3, 2]>
    let tensor<f32, [2, 4]> w2 ← w2d ↦ tensor<f32, [2, 4]>
    let tensor<f32, [4]> b2 ← b2d ↦ tensor<f32, [4]>
    let tensor<f32, [3, 4]> t2 ← t2d ↦ tensor<f32, [3, 4]>
    print generic_loss(x2, w2, b2, t2)
    let _ g2 ← generic_loss_backward(x2, w2, b2, t2, nil(), 1.0)
    print g2[1] ↦ list<f32>
    print g2[2] ↦ list<f32>
}
"#,
    );

    let inline_entry = write_en_bin_package(
        &dir.join("inline_oracle"),
        "inline-generic-two",
        r#"+++
locale = "en"
+++
fn nil() → void { pass }

@ radix { lane = "air" }
@ radix backward "generic_loss_backward"
fn generic_loss<size M, size K, size N>(tensor<f32, [M, K]> x, tensor<f32, [K, N]> w, tensor<f32, [N]> b, tensor<f32, [M, N]> target) → f32 {
    let _ diff ← (x ⋅ w).added_bias(b) - target
    return (diff ⊙ diff).mean()
}

main {
    let list<f32> x1d ← [1.0, 2.0, 3.0, 4.0]
    let list<f32> w1d ← [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    let list<f32> b1d ← [0.1, -0.2, 0.3]
    let list<f32> t1d ← [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    let tensor<f32, [2, 2]> x1 ← x1d ↦ tensor<f32, [2, 2]>
    let tensor<f32, [2, 3]> w1 ← w1d ↦ tensor<f32, [2, 3]>
    let tensor<f32, [3]> b1 ← b1d ↦ tensor<f32, [3]>
    let tensor<f32, [2, 3]> t1 ← t1d ↦ tensor<f32, [2, 3]>
    print generic_loss(x1, w1, b1, t1)
    let _ g1 ← generic_loss_backward(x1, w1, b1, t1, nil(), 1.0)
    print g1[1] ↦ list<f32>
    print g1[2] ↦ list<f32>

    let list<f32> x2d ← [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    let list<f32> w2d ← [1.0, 2.0, 0.0, -1.0, 0.5, 1.0, 1.5, 2.0]
    let list<f32> b2d ← [0.5, 0.0, -0.5, 1.0]
    let list<f32> t2d ← [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    let tensor<f32, [3, 2]> x2 ← x2d ↦ tensor<f32, [3, 2]>
    let tensor<f32, [2, 4]> w2 ← w2d ↦ tensor<f32, [2, 4]>
    let tensor<f32, [4]> b2 ← b2d ↦ tensor<f32, [4]>
    let tensor<f32, [3, 4]> t2 ← t2d ↦ tensor<f32, [3, 4]>
    print generic_loss(x2, w2, b2, t2)
    let _ g2 ← generic_loss_backward(x2, w2, b2, t2, nil(), 1.0)
    print g2[1] ↦ list<f32>
    print g2[2] ↦ list<f32>
}
"#,
    );

    let expected = run_mir_ok(
        &Config::default().with_target(Target::MirClif),
        &inline_entry,
        "inline generic two-size oracle",
    );
    assert_eq!(expected.len(), 6);
    assert_eq!(expected[0], "3.426667");

    let cross_cfg = Config::default()
        .with_target(Target::MirClif)
        .with_library_home(lib_root);
    let actual = run_mir_ok(&cross_cfg, &entry, "cross-package generic two-size AD");
    assert_eq!(actual, expected);
}

#[cfg(feature = "device")]
#[test]
fn package_mir_runs_transitive_cross_package_ad_with_private_helper_and_collision_avoidance() {
    let dir = test_temp_dir("package-mir-transitive-private-collision");
    let lib_root = dir.join("libhome");
    write_en_library_package(
        &lib_root,
        "act",
        "ops",
        r#"+++
locale = "en"
+++
fn nil() → void { pass }

@ public
@ radix { lane = "air" }
fn gelu_op(tensor<f32, [2, 3]> h) → tensor<f32, [2, 3]> {
    return h.gelu()
}

@ public
@ radix { lane = "air" }
@ radix backward "step_backward"
fn act_loss(tensor<f32, [2, 3]> h) → f32 {
    return (h ⊙ h).mean()
}
"#,
    );
    write_en_library_package(
        &lib_root,
        "layers",
        "nn",
        r#"+++
locale = "en"
+++
import from "act:ops" ops

fn nil() → void { pass }

@ radix { lane = "air" }
fn add_bias_priv(tensor<f32, [2, 3]> h, tensor<f32, [3]> b) → tensor<f32, [2, 3]> {
    return h.added_bias(b)
}

@ public
@ radix { lane = "air" }
fn block(tensor<f32, [2, 2]> x, tensor<f32, [2, 3]> w, tensor<f32, [3]> b) → tensor<f32, [2, 3]> {
    let _ h ← add_bias_priv(x ⋅ w, b)
    return ops.gelu_op(h)
}

@ public
@ radix { lane = "air" }
@ radix backward "step_backward"
fn layer_loss(tensor<f32, [2, 3]> h) → f32 {
    return (h ⊙ h).mean()
}
"#,
    );

    let entry = write_en_bin_package(
        &dir.join("app"),
        "transitive-cross-ad",
        r#"+++
locale = "en"
+++
import from "layers:nn" nn

fn nil() → void { pass }

@ radix { lane = "air" }
fn scale_diff(tensor<f32, [2, 3]> y, tensor<f32, [2, 3]> target) → f32 {
    let _ diff ← y - target
    return (diff ⊙ diff).mean()
}

@ radix { lane = "air" }
@ radix backward "step_backward"
fn app_loss(tensor<f32, [2, 2]> x, tensor<f32, [2, 3]> w, tensor<f32, [3]> b, tensor<f32, [2, 3]> target) → f32 {
    let _ y ← nn.block(x, w, b)
    return scale_diff(y, target)
}

main {
    let list<f32> xd ← [1.0, 2.0, 3.0, 4.0]
    let list<f32> wd ← [0.5, -0.5, 1.0, 0.25, 0.5, -0.25]
    let list<f32> bd ← [0.1, 0.2, 0.3]
    let list<f32> td ← [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    let tensor<f32, [2, 2]> x ← xd ↦ tensor<f32, [2, 2]>
    let tensor<f32, [2, 3]> w ← wd ↦ tensor<f32, [2, 3]>
    let tensor<f32, [3]> b ← bd ↦ tensor<f32, [3]>
    let tensor<f32, [2, 3]> t ← td ↦ tensor<f32, [2, 3]>
    print app_loss(x, w, b, t)
    let _ gs ← step_backward(x, w, b, t, nil(), 1.0)
    print gs[1] ↦ list<f32>
    print gs[2] ↦ list<f32>
}
"#,
    );

    let inline_entry = write_en_bin_package(
        &dir.join("inline_oracle"),
        "inline-transitive-oracle",
        r#"+++
locale = "en"
+++
fn nil() → void { pass }

@ radix { lane = "air" }
@ radix backward "step_backward"
fn app_loss(tensor<f32, [2, 2]> x, tensor<f32, [2, 3]> w, tensor<f32, [3]> b, tensor<f32, [2, 3]> target) → f32 {
    let _ y ← (x ⋅ w).added_bias(b).gelu()
    let _ diff ← y - target
    return (diff ⊙ diff).mean()
}

main {
    let list<f32> xd ← [1.0, 2.0, 3.0, 4.0]
    let list<f32> wd ← [0.5, -0.5, 1.0, 0.25, 0.5, -0.25]
    let list<f32> bd ← [0.1, 0.2, 0.3]
    let list<f32> td ← [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    let tensor<f32, [2, 2]> x ← xd ↦ tensor<f32, [2, 2]>
    let tensor<f32, [2, 3]> w ← wd ↦ tensor<f32, [2, 3]>
    let tensor<f32, [3]> b ← bd ↦ tensor<f32, [3]>
    let tensor<f32, [2, 3]> t ← td ↦ tensor<f32, [2, 3]>
    print app_loss(x, w, b, t)
    let _ gs ← step_backward(x, w, b, t, nil(), 1.0)
    print gs[1] ↦ list<f32>
    print gs[2] ↦ list<f32>
}
"#,
    );

    let expected = run_mir_ok(
        &Config::default().with_target(Target::MirClif),
        &inline_entry,
        "inline transitive oracle",
    );
    let cross_cfg = Config::default()
        .with_target(Target::MirClif)
        .with_library_home(lib_root);
    let actual = run_mir_ok(&cross_cfg, &entry, "transitive cross-package AD");
    assert_eq!(actual, expected);
}

#[cfg(feature = "device")]
#[test]
fn package_mir_runs_two_instances_of_generic_backward_kernel() {
    let dir = test_temp_dir("package-mir-generic-kernel-two-sizes");
    let entry = write_en_bin_package(
        &dir.join("app"),
        "generic-kernel-two-sizes",
        r#"+++
locale = "en"
+++
@ radix { lane = "air" }
@ radix backward "loss_backward"
@ public
kernel loss<size M, size K, size N>(tensor<f32, [M, K]> x, tensor<f32, [K, N]> w, tensor<f32, [M, N]> b) → f32 {
    let _ h ← x ⋅ w
    let _ hb ← h + b
    return hb.mean()
}

fn nil() → void { pass }

main {
    # Instance 1: 4x4 (matches corpus/product/kernel-generic-backward)
    let list<f32> d4 ← [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]
    let tensor<f32, [4, 4]> x4 ← d4 ↦ tensor<f32, [4, 4]>
    let tensor<f32, [4, 4]> b4 ← d4 ↦ tensor<f32, [4, 4]>
    print loss(x4, x4, b4)
    let _ g4 ← loss_backward(x4, x4, b4, nil(), 1.0)
    let [gx4, gw4, gb4] ← g4
    print gx4[[0, 0]] coalesce 0.0
    print gw4[[1, 2]] coalesce 0.0
    print gb4[[3, 3]] coalesce 0.0

    # Instance 2: 2x8 ⋅ 8x4 (8 output elements, exact 1/8 = 0.125)
    let list<f32> x28d ← [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    let list<f32> w84d ← [1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0, 0.0]
    let list<f32> b24d ← [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0]
    let tensor<f32, [2, 8]> x28 ← x28d ↦ tensor<f32, [2, 8]>
    let tensor<f32, [8, 4]> w84 ← w84d ↦ tensor<f32, [8, 4]>
    let tensor<f32, [2, 4]> b24 ← b24d ↦ tensor<f32, [2, 4]>
    print loss(x28, w84, b24)
    let _ g24 ← loss_backward(x28, w84, b24, nil(), 1.0)
    let [gx28, gw84, gb24] ← g24
    print gx28[[0, 0]] coalesce 0.0
    print gw84[[1, 2]] coalesce 0.0
    print gb24[[1, 3]] coalesce 0.0
}
"#,
    );

    let mut host = BufferHost::default();
    let run = crate::package::mir::run_package_on_cpu_device_session(
        &Config::default(),
        &entry,
        crate::package::mir::CpuDeviceShape::default(),
        &mut host,
        false,
    )
    .unwrap_or_else(|failure| {
        panic!(
            "two-instance generic kernel backward CPU device run failed: {:?}",
            failure
                .diagnostics
                .iter()
                .map(|diag| (diag.diagnostic_id, &diag.args))
                .collect::<Vec<_>>()
        )
    })
    .expect("two-instance generic kernel backward should execute on CPU device");
    let _ = run;
    let lines = host.stdout_lines;
    // For [2, 8]⋅[8, 4] + [2, 4]:
    // row 0 of x*w = [8, 0, 16, 0], + b = [8, 1, 18, 3] -> sum 30
    // row 1 of x*w = [16, 0, 32, 0], + b = [16, 1, 34, 3] -> sum 54
    // total sum = 84, mean = 84 / 8 = 10.5
    // d(mean)/dx[0,0] = (1/8) * sum_n w[0,n] = (1/8) * 3 = 0.375
    // d(mean)/dw[1,2] = (1/8) * sum_m x[m,1] = (1/8) * (1 + 2) = 0.375
    // d(mean)/db[1,3] = 1/8 = 0.125
    assert_eq!(
        lines,
        vec![
            "27.5".to_owned(),
            "0.625".to_owned(),
            "0.5".to_owned(),
            "0.0625".to_owned(),
            "10.5".to_owned(),
            "0.375".to_owned(),
            "0.375".to_owned(),
            "0.125".to_owned(),
        ]
    );
}

#[cfg(feature = "device")]
#[test]
fn package_mir_runs_corpus_product_cross_package_ad() {
    let case_root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/cross-package-ad");
    let entry = case_root.join("src/main.fab");
    let main_text = fs::read_to_string(&entry).expect("read cross-package-ad main.fab");
    let (_, stdout_block) = main_text
        .split_once("+++ text stdout\n")
        .expect("cross-package-ad main.fab has +++ text stdout section");
    let expected: Vec<String> = stdout_block
        .lines()
        .map(str::trim_end)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect();
    let config = Config::default()
        .with_target(Target::MirClif)
        .with_library_home(case_root.join("libhome"));
    let actual = run_mir_ok(&config, &entry, "corpus/product/cross-package-ad");
    assert_eq!(actual, expected);
}

#[cfg(feature = "device")]
fn whole_local_tuple_fields(
    fields: &[&radix::module::mir::MirOperand],
) -> Option<Vec<radix::module::mir::MirLocalId>> {
    fields
        .iter()
        .map(|field| {
            let radix::module::mir::MirOperand::Place(place) = field else {
                return None;
            };
            if !place.projections.is_empty() {
                return None;
            }
            let radix::module::mir::MirPlaceBase::Local(local) = place.base else {
                return None;
            };
            Some(local)
        })
        .collect()
}

#[cfg(feature = "device")]
#[test]
fn whole_local_tuple_fields_rejects_projected_and_nonlocal_operands() {
    use radix::module::mir::{MirLocalId, MirOperand, MirPlace, MirProjection, MirTempId};

    let local = MirLocalId(7);
    let whole = MirOperand::Place(MirPlace::local(local));
    let mut projected_place = MirPlace::local(local);
    projected_place
        .projections
        .push(MirProjection::VectorLane(0));
    let projected = MirOperand::Place(projected_place);
    assert_eq!(whole_local_tuple_fields(&[&whole]), Some(vec![local]));
    assert_eq!(whole_local_tuple_fields(&[&whole, &projected]), None);
    assert_eq!(
        whole_local_tuple_fields(&[&whole, &MirOperand::Place(MirPlace::temp(MirTempId(0)))]),
        None
    );
}

#[cfg(feature = "device")]
#[test]
fn probe_generic_backward_companion_provenance() {
    let dir = test_temp_dir("probe-generic-backward-companions");
    let entry = write_en_bin_package(
        &dir.join("app"),
        "probe-generic-two-sizes",
        r#"+++
locale = "en"
+++
@ radix { lane = "air" }
@ radix backward "loss_backward"
@ public
kernel loss<size M, size K, size N>(tensor<f32, [M, K]> x, tensor<f32, [K, N]> w, tensor<f32, [M, N]> b) → f32 {
    let _ h ← x ⋅ w
    let _ hb ← h + b
    return hb.mean()
}

fn nil() → void { pass }

main {
    let list<f32> d4 ← [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]
    let tensor<f32, [4, 4]> x4 ← d4 ↦ tensor<f32, [4, 4]>
    let tensor<f32, [4, 4]> b4 ← d4 ↦ tensor<f32, [4, 4]>
    print loss(x4, x4, b4)
    let _ g4 ← loss_backward(x4, x4, b4, nil(), 1.0)
    let [gx4, gw4, gb4] ← g4
    print gx4[[0, 0]] coalesce 0.0

    let list<f32> x28d ← [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    let list<f32> w84d ← [1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0, 0.0]
    let list<f32> b24d ← [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0]
    let tensor<f32, [2, 8]> x28 ← x28d ↦ tensor<f32, [2, 8]>
    let tensor<f32, [8, 4]> w84 ← w84d ↦ tensor<f32, [8, 4]>
    let tensor<f32, [2, 4]> b24 ← b24d ↦ tensor<f32, [2, 4]>
    print loss(x28, w84, b24)
    let _ g24 ← loss_backward(x28, w84, b24, nil(), 1.0)
    let [gx28, gw84, gb24] ← g24
    print gx28[[0, 0]] coalesce 0.0
}
"#,
    );
    let mut host = BufferHost::default();
    let outcome = radix::program::mir::with_interpreted_bound_package_mir(
        &Config::default(),
        &entry,
        &mut host,
        &mir::faber_mir_seams(),
        |lowered, validated, _exit, _host| {
            // Both size specializations must reach the probe as companion rows: one
            // primal-to-companion relation per instantiated call site (4x4x4 and 2x8x4).
            let companions: Vec<_> = lowered.companions.iter().collect();
            assert_eq!(
                companions.len(),
                2,
                "expected both generic-backward companion instances (4x4x4 and 2x8x4), found {}",
                companions.len()
            );
            // Per-instance output element counts (primary then extras); pinned below so a
            // collapsed or missing specialization fails the probe instead of passing silently.
            let mut instance_output_counts: Vec<Vec<u64>> = Vec::new();
            for companion in companions {
                eprintln!(
                    "ENTRY primal={:?} companion={:?} device_resident={} selected_inputs={:?}",
                    companion.primal,
                    companion.companion,
                    companion.device_resident,
                    companion
                        .selected_inputs
                        .iter()
                        .map(|input| (input.position, input.ty, input.gradient_slot))
                        .collect::<Vec<_>>()
                );
                let matches: Vec<_> = validated
                    .program()
                    .functions
                    .iter()
                    .filter(|function| function.source == Some(companion.companion))
                    .collect();
                assert_eq!(
                    matches.len(),
                    1,
                    "companion {:?} must match exactly one MIR function, found {}",
                    companion.companion,
                    matches.len()
                );
                for function in matches {
                    eprintln!(
                        "FN id={:?} name={:?} blocks={} params={:?} ret={:?}",
                        function.id,
                        function.name,
                        function.blocks.len(),
                        function.params.iter().map(|p| p.local).collect::<Vec<_>>(),
                        function.return_ty
                    );
                    for (block_index, block) in function.blocks.iter().enumerate() {
                        for statement in &block.statements {
                            eprintln!("  b{block_index} {:?}", statement.kind);
                        }
                        eprintln!("  b{block_index} TERM {:?}", block.terminator.kind);
                    }
                    // Mirror the image's result-row lookup: the return operand must name
                    // a locally constructed tuple whose fields are whole locals.
                    let return_tuple_fields: Option<Vec<radix::module::mir::MirLocalId>> =
                        function.blocks.first().and_then(|block| {
                            let radix::module::mir::MirTerminatorKind::Return(Some(operand)) =
                                &block.terminator.kind
                            else {
                                return None;
                            };
                            let returned = match operand {
                                radix::module::mir::MirOperand::Temp(temp) => {
                                    radix::module::mir::MirPlace::temp(*temp)
                                }
                                radix::module::mir::MirOperand::Place(place)
                                    if place.projections.is_empty() =>
                                {
                                    place.clone()
                                }
                                _ => return None,
                            };
                            block.statements.iter().find_map(|statement| {
                                let radix::module::mir::MirStatementKind::Construct {
                                    destination,
                                    aggregate,
                                } = &statement.kind
                                else {
                                    return None;
                                };
                                if destination != &returned {
                                    return None;
                                }
                                whole_local_tuple_fields(&aggregate.fields.operands())
                            })
                        });
                    let fields = return_tuple_fields.unwrap_or_else(|| {
                        panic!(
                            "companion {:?} function {:?}: return operand must name a locally \
                             constructed tuple whose fields are whole locals",
                            companion.companion, function.id
                        )
                    });
                    assert_eq!(
                        fields.len(),
                        3,
                        "companion {:?} function {:?}: returned tuple must carry the three \
                         gradient fields",
                        companion.companion,
                        function.id
                    );
                    let signature =
                        radix_mir::abi::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
                            function,
                            validated.validation(),
                            &lowered.interner,
                        );
                    let signature = signature.unwrap_or_else(|refusal| {
                        panic!(
                            "companion {:?} function {:?}: kernel signature refused: {:?}",
                            companion.companion, function.id, refusal
                        )
                    });
                    // Size-generic provenance: the ABI output chain (primary then
                    // extras) must be exactly the returned tuple's field locals in
                    // source order, per instance, so the dispatcher's result row
                    // resolves to the buffers the companion's units wrote.
                    let chain: Vec<Option<radix_mir::MirLocalId>> =
                        std::iter::once(signature.output.source_local)
                            .chain(
                                signature
                                    .extra_outputs
                                    .iter()
                                    .map(|resource| resource.source_local),
                            )
                            .collect();
                    let fields: Vec<Option<radix_mir::MirLocalId>> =
                        fields.iter().map(|local| Some(*local)).collect();
                    assert_eq!(
                        chain, fields,
                        "companion {:?} function {:?}: ABI output chain must trace to the returned tuple fields",
                        companion.companion, function.id
                    );
                    instance_output_counts.push(
                        std::iter::once(signature.output.element_count)
                            .chain(
                                signature
                                    .extra_outputs
                                    .iter()
                                    .map(|resource| resource.element_count),
                            )
                            .collect(),
                    );
                    eprintln!(
                        "SIG output(source_local={:?} binding={} count={}) extra={:?}",
                        signature.output.source_local,
                        signature.output.binding,
                        signature.output.element_count,
                        signature
                            .extra_outputs
                            .iter()
                            .map(|resource| (
                                resource.binding,
                                resource.source_local,
                                resource.element_count
                            ))
                            .collect::<Vec<_>>()
                    )
                }
            }
            // Both expected instances, distinguished by their specialized output sizes:
            // the 4x4x4 instance emits 16/16/16 elements and the 2x8x4 instance 16/32/8.
            let mut expected_output_counts = vec![vec![16, 16, 16], vec![16, 32, 8]];
            let mut actual_output_counts = instance_output_counts.clone();
            expected_output_counts.sort();
            actual_output_counts.sort();
            assert_eq!(
                actual_output_counts, expected_output_counts,
                "both size specializations (4x4x4 and 2x8x4) must be traced"
            );
            Ok(())
        },
    );
    outcome.expect("probe package prepared");

    // Device-image facts per kernel unit.
    let mut host = BufferHost::default();
    let outcome = radix::program::mir::with_interpreted_bound_package_mir(
        &Config::default(),
        &entry,
        &mut host,
        &mir::faber_mir_seams(),
        |lowered, _validated, _exit, _host| {
            let (image, omissions, _timing) = crate::package::device::device_image_for_lowered(
                lowered,
                crate::package::device::DeviceImageBackend::Cpu,
                None,
            )
            .expect("device image builds");
            for (function, unit) in &image.kernels {
                eprintln!(
                    "UNIT fn={:?} entry={:?} plan={:?}",
                    function, unit.entry, unit.plan
                );
                for resource in &unit.resources {
                    eprintln!(
                        "  RES binding={:?} access={:?} buffer-id={:?} name={:?} role={:?} version-shape={:?}",
                        resource.binding,
                        resource.access,
                        resource.buffer.id,
                        resource.buffer.name,
                        resource.buffer.role,
                        resource.version.shape
                    );
                }
            }
            eprintln!("OMISSIONS {:?}", omissions);
            eprintln!("RESULT_BUFFERS {:?}", image.result_buffers);
            eprintln!("PARAM_BUFFERS {:?}", image.param_buffers);
            eprintln!("EXTENTS {:?}", image.extents);
            eprintln!("SOURCE_ROWS {:?}", image.resource_sources);
            eprintln!("REFUSED {:?}", image.refused);
            Ok(())
        },
    );
    outcome.expect("probe image built");
}

/// A computed prefix, a transpose and a pointwise tail reach the FMIR text
/// image's device section as the three staged kernels and launches the run
/// route builds, rather than one fused transpose plan.
#[cfg(feature = "device")]
#[test]
fn package_fmir_text_image_carries_three_staged_transpose_kernels() {
    let dir = test_temp_dir("package-fmir-staged-transpose");
    let source_dir = dir.join("src");
    fs::create_dir_all(&source_dir).expect("src dir");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "staged-transpose"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
target = "fmir"
kind = "bin"

[device]
device = "auto"

[device.inputs]
a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
b = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
"#,
    )
    .expect("write manifest");
    fs::write(
        source_dir.join("main.fab"),
        r#"
@ public
kernel staged(tensor<f32, [2, 3]> a, tensor<f32, [2, 3]> b, mut tensor<f32, [3, 2]> o) → void {
    let _ t ← a ⊙ b
    let _ f ← t.transpose()
    o ⇇ f ⊙ f
}
main {
    let list<f32> av ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let list<f32> bv ← [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    let tensor<f32, [2, 3]> a ← av ↦ tensor<f32, [2, 3]>
    let tensor<f32, [2, 3]> b ← bv ↦ tensor<f32, [2, 3]>
    mut tensor<f32, [3, 2]> o ← tf32[3, 2] {}
    staged(a, b, mut o)
    print o[[0, 0]]
}
"#,
    )
    .expect("write entry");
    let entry = source_dir.join("main.fab");

    let image = build_fmir_text_image_for_faber(
        &Config::default().with_target(Target::MirFmir),
        &entry,
        &[],
    )
    .expect("build fmir-text image");
    let text = fs::read_to_string(&image.image_path).expect("read fmir text");
    let decoded = radix_mir_fmir::decode_text_image(&text, env!("CARGO_PKG_VERSION"))
        .expect("decode fmir-text image");
    let device = decoded.device.expect("the device payload is carried");
    assert_eq!(
        device.device_program.program.kernels.len(),
        3,
        "prefix, transpose and tail are three kernels"
    );
    assert_eq!(
        device.device_program.program.launches.len(),
        3,
        "each stage is one launch"
    );
}
