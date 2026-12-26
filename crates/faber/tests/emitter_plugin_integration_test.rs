// Exercise mock emitter protocol integration in public builds.
//! External emitter protocol exercised through the product CLI and real IR preparation.
#![cfg(all(unix, feature = "hir-fhir", feature = "run", feature = "device"))]

use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

fn schema_fixture(text: &str) -> String {
    text.replace(
        "HIR_SCHEMA_FIXTURE",
        &radix_hir_fhir::SCHEMA_VERSION.to_string(),
    )
    .replace(
        "AIR_SCHEMA_FIXTURE",
        &radix::module::air::sexp::SCHEMA_VERSION.to_string(),
    )
    .replace(
        "PACKAGE_MIR_SCHEMA_FIXTURE",
        &radix_mir::sexp::serde_codec::ARENA_SCHEMA_VERSION.to_string(),
    )
    .replace(
        "MIR_SCHEMA_FIXTURE",
        &radix_mir::sexp::SCHEMA_VERSION.to_string(),
    )
    .replace(
        "LIR_SCHEMA_FIXTURE",
        &radix_lir::sexp::SCHEMA_VERSION.to_string(),
    )
    .replace(
        "KIR_SCHEMA_FIXTURE",
        &radix_kir::program_codec::SCHEMA_VERSION.to_string(),
    )
}

fn plugin(dir: &Path, name: &str, tiers: &str, extra: &str) {
    let descriptor =
        format!(r#"{{"protocol_version":1,"target":"{name}","input_tiers":[{tiers}]{extra}}}"#);
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{descriptor}'\nelse\n  cat\nfi\n"
    );
    let path = dir.join(format!("faber-emit-{name}"));
    std::fs::write(&path, script).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

fn command(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber-bare"));
    // Isolate discovery from the operator's installed plugins while retaining POSIX tools.
    let paths = [dir, Path::new("/usr/bin"), Path::new("/bin")];
    command.env("FABER_BARE_PLUGIN_DIR", dir);
    command.env("HOME", dir);
    command.env("PATH", std::env::join_paths(paths).unwrap());
    command
}

// Listing executes every discovered emitter. Restrict PATH to fixtures; their capability
// handlers need only shell builtins, unlike their emit handlers.
fn targets_command(dir: &Path) -> Command {
    let mut command = command(dir);
    command.env("PATH", dir).arg("targets");
    command
}

#[test]
fn real_pipeline_prepares_single_and_hybrid_tiers() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/product/kernel-scale-add/src/main.fab");
    // Host `console.out` calls in that corpus do not lower to MIR places.
    // AIR and hybrid AIR stay on the corpus; MIR uses a program the lowerer accepts.
    let mir_source = dir.path().join("mir-host.fab");
    std::fs::write(
        &mir_source,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain { let signed x ← 1 + 2 }\n",
    )
    .unwrap();
    for (name, tiers, extra, expected, source) in [
        (
            "mockair",
            &schema_fixture(r#"{"tier":"air","schema_version":AIR_SCHEMA_FIXTURE}"#),
            "",
            vec!["air"],
            fixture.as_path(),
        ),
        (
            "mockhirair",
            &schema_fixture(
                r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE},{"tier":"air","schema_version":AIR_SCHEMA_FIXTURE}"#,
            ),
            "",
            vec!["hir", "air"],
            fixture.as_path(),
        ),
        (
            "mockhir",
            &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
            "",
            vec!["hir"],
            fixture.as_path(),
        ),
        (
            "mockmir",
            &schema_fixture(r#"{"tier":"mir","schema_version":MIR_SCHEMA_FIXTURE}"#),
            "",
            vec!["mir"],
            mir_source.as_path(),
        ),
        (
            "mockarena",
            &schema_fixture(
                r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE},{"tier":"mir","schema_version":PACKAGE_MIR_SCHEMA_FIXTURE}"#,
            ),
            "",
            vec!["hir", "mir"],
            mir_source.as_path(),
        ),
        (
            "mockkir",
            &schema_fixture(r#"{"tier":"kir","schema_version":KIR_SCHEMA_FIXTURE}"#),
            r#", "kir_target":"metal""#,
            vec!["kir"],
            fixture.as_path(),
        ),
        (
            "mockhybrid",
            &schema_fixture(
                r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE},{"tier":"kir","schema_version":KIR_SCHEMA_FIXTURE}"#,
            ),
            r#", "kir_target":"metal""#,
            vec!["hir", "kir"],
            fixture.as_path(),
        ),
    ] {
        plugin(dir.path(), name, tiers, extra);
        let output = command(dir.path())
            .args(["emit", "--target", name])
            .arg(source)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        for tier in ["hir", "air", "mir", "kir"] {
            assert_eq!(
                text.contains(&format!("+++ sexp {tier}\n")),
                expected.contains(&tier),
                "{name}: {text}"
            );
        }
        // The plugin must receive decodable payloads, not merely the requested markers.
        let document = radix::module::driver::split_frontmatter(&text).expect("valid bundled .fab");
        if let Some(section) = document.hir_section() {
            radix_hir_fhir::decode_sexp(section.content).expect("valid HIR payload");
        }
        if expected.contains(&"air") {
            let section = document.air_section().expect("required AIR payload");
            radix::module::air::sexp::decode_document_validated(
                section.content,
                &mut radix::lexer::Interner::new(),
            )
            .expect("valid AIR payload");
        }
        if let Some(section) = document.mir_section() {
            if name == "mockarena" {
                radix_mir::sexp::serde_codec::decode_self_contained(section.content)
                    .expect("valid self-contained MIR payload");
            } else {
                radix_mir::sexp::serde_codec::decode_document(section.content)
                    .expect("valid MIR payload");
            }
        }
        if let Some(section) = document.kir_section() {
            let programs = radix_kir::program_codec::decode_programs(section.content)
                .expect("valid KIR payload");
            assert!(!programs.is_empty());
        }
    }
    let output = targets_command(dir.path()).output().unwrap();
    assert!(output.status.success());
    let rows = String::from_utf8(output.stdout).unwrap();
    for name in ["mockhir", "mockmir", "mockarena", "mockkir", "mockhybrid"] {
        assert!(
            rows.lines()
                .any(|line| line.starts_with(&format!("{name} available=yes")))
        );
    }
}

#[test]
fn canonical_mir_is_byte_identical_across_consumers_and_refuses_legacy_edge_guard_omission() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("range.fab");
    std::fs::write(
        &source,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain { mut signed s ← 0\nfor range 0 … 4 let i { s ← s + i } }\n",
    )
    .unwrap();

    // Direct canonical MIR emission.
    let direct = command(dir.path())
        .args(["emit", "--target", "mir"])
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        direct.status.success(),
        "{}",
        String::from_utf8_lossy(&direct.stderr)
    );
    let direct_text = String::from_utf8(direct.stdout).unwrap();
    let direct_split = radix::module::driver::split_frontmatter(&direct_text).unwrap();
    let direct_mir_section = direct_split.mir_section().unwrap().content;
    let direct_mir = radix_mir::sexp::serde_codec::decode_document(direct_mir_section).unwrap();
    let direct_dump = radix::module::mir::dump_program(&direct_mir);
    assert!(
        direct_dump.contains("9223372036854775807"),
        "canonical MIR must guard default i64 range edges: {direct_dump}"
    );
    assert!(!direct_text.contains("omit_mir_edge_guard"));
    assert!(!direct_text.contains("range_guard_i64_edges"));

    // Distinct MIR consumers (`basic`, `evm`) receive byte-identical canonical schema-2 MIR.
    for name in ["basic", "evm"] {
        plugin(
            dir.path(),
            name,
            &schema_fixture(
                r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE},{"tier":"mir","schema_version":MIR_SCHEMA_FIXTURE}"#,
            ),
            "",
        );
        let output = command(dir.path())
            .args(["emit", "--target", name])
            .arg(&source)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        let split = radix::module::driver::split_frontmatter(&text).unwrap();
        radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).expect("neutral HIR");
        let consumer_mir_section = split.mir_section().unwrap().content;
        assert_eq!(
            consumer_mir_section, direct_mir_section,
            "consumer `{name}` must receive byte-identical canonical MIR"
        );
    }

    // `sexp` requires self-contained arena MIR and receives byte-identical bytes to direct arena emit.
    let direct_arena = command(dir.path())
        .args(["emit", "--target", "mir", "--internal-mir-arena"])
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        direct_arena.status.success(),
        "{}",
        String::from_utf8_lossy(&direct_arena.stderr)
    );
    let direct_arena_text = String::from_utf8(direct_arena.stdout).unwrap();
    let direct_arena_split = radix::module::driver::split_frontmatter(&direct_arena_text).unwrap();
    let direct_arena_mir_section = direct_arena_split.mir_section().unwrap().content;
    let direct_arena_mir =
        radix_mir::sexp::serde_codec::decode_self_contained(direct_arena_mir_section).unwrap();
    assert!(
        radix::module::mir::dump_program(direct_arena_mir.program())
            .contains("9223372036854775807"),
        "canonical arena MIR must guard default i64 range edges"
    );
    let sexp_descriptor = schema_fixture(
        r#"{"protocol_version":1,"target":"sexp","output_extension":"rkt","supports_package":true,"supports_build":true,"input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE},{"tier":"mir","schema_version":PACKAGE_MIR_SCHEMA_FIXTURE}]}"#,
    );
    let sexp_bin = dir.path().join("faber-emit-sexp");
    std::fs::write(
        &sexp_bin,
        format!(
            "#!/bin/sh\nif [ \"$1\" = capabilities ]; then printf '%s\\n' '{sexp_descriptor}'; else cat; fi\n"
        ),
    )
    .unwrap();
    std::fs::set_permissions(&sexp_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    use std::io::Write;
    let source_bytes = std::fs::read(&source).unwrap();
    let mut sexp_child = command(dir.path())
        .args(["emit", "--target", "sexp", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    sexp_child
        .stdin
        .take()
        .unwrap()
        .write_all(&source_bytes)
        .unwrap();
    let sexp_output = sexp_child.wait_with_output().unwrap();
    assert!(
        sexp_output.status.success(),
        "sexp: {}",
        String::from_utf8_lossy(&sexp_output.stderr)
    );
    let sexp_text = String::from_utf8(sexp_output.stdout).unwrap();
    let sexp_split = radix::module::driver::split_frontmatter(&sexp_text).unwrap();
    radix_hir_fhir::decode_sexp(sexp_split.hir_section().unwrap().content).expect("neutral HIR");
    assert_eq!(
        sexp_split.mir_section().unwrap().content,
        direct_arena_mir_section,
        "consumer `sexp` must receive byte-identical canonical arena MIR"
    );

    // Legacy plugin requesting `mir_options: { range_guard_i64_edges: false }` must fail closed
    // before opening plugin stdin (exit 70, empty stdout, named refusal on stderr).
    let stdin_marker = dir.path().join("legacy-stdin-opened");
    let legacy_descriptor = schema_fixture(
        r#"{"protocol_version":1,"target":"legacyomit","input_tiers":[{"tier":"mir","schema_version":MIR_SCHEMA_FIXTURE}],"mir_options":{"range_guard_i64_edges":false}}"#,
    );
    let legacy_script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then printf '%s\\n' '{legacy_descriptor}'; else echo opened > '{}'; cat >/dev/null; fi\n",
        stdin_marker.display()
    );
    let legacy_bin = dir.path().join("faber-emit-legacyomit");
    std::fs::write(&legacy_bin, legacy_script).unwrap();
    std::fs::set_permissions(&legacy_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let output = command(dir.path())
        .args(["emit", "--target", "legacyomit"])
        .arg(&source)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(70));
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("range_guard_i64_edges: false"), "{stderr}");
    assert!(
        !stdin_marker.exists(),
        "plugin stdin must not be opened when legacy mir_options is refused"
    );

    plugin(
        dir.path(),
        "unknownprofile",
        &schema_fixture(r#"{"tier":"mir","schema_version":MIR_SCHEMA_FIXTURE}"#),
        r#", "mir_options":{"unknown":false}"#,
    );
    let output = command(dir.path())
        .args(["emit", "--target", "unknownprofile"])
        .arg(&source)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(70));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("unknown"));
    plugin(
        dir.path(),
        "duplicateprofile",
        &schema_fixture(r#"{"tier":"mir","schema_version":MIR_SCHEMA_FIXTURE}"#),
        r#", "mir_options":{"range_guard_i64_edges":true,"range_guard_i64_edges":false}"#,
    );
    let output = command(dir.path())
        .args(["emit", "--target", "duplicateprofile"])
        .arg(&source)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(70));
    assert!(output.stdout.is_empty());
}

#[test]
fn stdin_and_options_are_handled_by_normal_emit_parser() {
    use std::io::Write;
    use std::process::Stdio;
    let dir = tempfile::tempdir().unwrap();
    plugin(
        dir.path(),
        "stdinmock",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        "",
    );
    let mut child = command(dir.path())
        .args(["emit", "--target=stdinmock", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n")
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("+++ sexp hir\n"));

    let output = command(dir.path())
        .args(["emit", "--target", "stdinmock", "--locale", "en", "-"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(64));
    assert!(String::from_utf8_lossy(&output.stderr).contains("--locale"));
}

#[test]
fn old_rust_emitter_reports_upgrade() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = dir.path().join("input.fab");
    std::fs::write(
        &fixture,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n",
    )
    .unwrap();
    plugin(
        dir.path(),
        "rust",
        r#"{"tier":"hir","schema_version":158}"#,
        "",
    );
    let output = command(dir.path())
        .args(["emit", "--target", "rust"])
        .arg(&fixture)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains("schema version 158"), "{error}");
    assert!(
        error.contains(&format!("HIR schema {}", radix_hir_fhir::SCHEMA_VERSION)),
        "{error}"
    );
    assert!(error.contains("upgrade `faber-emit-rust`"), "{error}");
    assert!(
        error.contains("faber library update faber-emit-rust"),
        "{error}"
    );
}

#[test]
fn unsupported_schema_and_plugin_refusal_fail_closed() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = dir.path().join("input.fab");
    std::fs::write(
        &fixture,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n",
    )
    .unwrap();
    plugin(
        dir.path(),
        "badversion",
        r#"{"tier":"hir","schema_version":99}"#,
        "",
    );
    let output = command(dir.path())
        .args(["emit", "--target", "badversion"])
        .arg(&fixture)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(70));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("schema version"));
    plugin(
        dir.path(),
        "badair",
        r#"{"tier":"air","schema_version":99}"#,
        "",
    );
    let output = command(dir.path())
        .args(["emit", "--target", "badair"])
        .arg(&fixture)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(70));
    assert!(output.stdout.is_empty());
    let air_stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        air_stderr.contains("air") && air_stderr.contains("schema version"),
        "{air_stderr}"
    );
    plugin(
        dir.path(),
        "badlir",
        r#"{"tier":"lir","schema_version":99}"#,
        "",
    );
    let output = command(dir.path())
        .args(["emit", "--target", "badlir"])
        .arg(&fixture)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(70));
    assert!(output.stdout.is_empty());
    let lir_stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        lir_stderr.contains("lir")
            && lir_stderr.contains("schema version")
            && lir_stderr.contains(&format!(
                "this faber emits {}",
                radix_lir::sexp::SCHEMA_VERSION
            )),
        "{lir_stderr}"
    );
    let bad_protocol = dir.path().join("faber-emit-badprotocol");
    std::fs::write(&bad_protocol, &schema_fixture("#!/bin/sh\necho '{\"protocol_version\":2,\"target\":\"badprotocol\",\"input_tiers\":[{\"tier\":\"hir\",\"schema_version\":HIR_SCHEMA_FIXTURE}]}'\n")).unwrap();
    std::fs::set_permissions(&bad_protocol, std::fs::Permissions::from_mode(0o755)).unwrap();
    let output = command(dir.path())
        .args(["emit", "--target", "badprotocol"])
        .arg(&fixture)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(70));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("protocol version"));
    let duplicate_schema = dir.path().join("faber-emit-dupschema");
    std::fs::write(&duplicate_schema, &schema_fixture("#!/bin/sh\necho '{\"protocol_version\":1,\"target\":\"dupschema\",\"input_tiers\":[\"hir\"],\"schema_versions\":{\"hir\":99,\"hir\":HIR_SCHEMA_FIXTURE}}'\n")).unwrap();
    std::fs::set_permissions(&duplicate_schema, std::fs::Permissions::from_mode(0o755)).unwrap();
    let output = command(dir.path())
        .args(["emit", "--target", "dupschema"])
        .arg(&fixture)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(70));
    assert!(output.stdout.is_empty());
    let path = dir.path().join("faber-emit-refuses");
    std::fs::write(&path, &schema_fixture("#!/bin/sh\nif [ \"$1\" = capabilities ]; then echo '{\"protocol_version\":1,\"target\":\"refuses\",\"input_tiers\":[{\"tier\":\"hir\",\"schema_version\":HIR_SCHEMA_FIXTURE}]}'; else echo '{\"kind\":\"refusal\",\"category\":\"E_PLUGIN\",\"message\":\"no output\",\"file\":\"input.fab\",\"span\":{\"start\":1,\"end\":2}}' >&2; exit 1; fi\n")).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    let output = command(dir.path())
        .args(["emit", "--target", "refuses"])
        .arg(fixture)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(70));
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("E_PLUGIN") && stderr.contains("no output") && stderr.contains("input.fab"),
        "{stderr}"
    );
}

#[test]
fn targets_use_dispatch_precedence_and_do_not_advertise_unwired_routes() {
    let root = tempfile::tempdir().unwrap();
    let home = root.path().join("home");
    let home_emitters = home.join(".faber/emitters");
    let path = root.path().join("path");
    std::fs::create_dir_all(&home_emitters).unwrap();
    std::fs::create_dir_all(&path).unwrap();
    let tiers = &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#);
    plugin(
        &home_emitters,
        "precedence",
        tiers,
        r#", "description":"home-wins", "output_extension":"out", "supports_build":true, "supports_run":true, "supports_package":true"#,
    );
    plugin(
        &path,
        "precedence",
        tiers,
        r#", "description":"path-loses""#,
    );
    plugin(&path, "pathonly", tiers, "");
    let output = targets_command(&path).env("HOME", home).output().unwrap();
    assert!(output.status.success());
    let table = String::from_utf8(output.stdout).unwrap();
    let rows: Vec<_> = table
        .lines()
        .filter(|line| line.starts_with("precedence "))
        .collect();
    assert_eq!(rows.len(), 1);
    assert!(rows[0].contains("home-wins") && !rows[0].contains("path-loses"));
    assert!(rows[0].contains("build=yes run=no package=yes"));
    assert!(
        table
            .lines()
            .any(|line| line.starts_with("pathonly available=yes"))
    );
}

#[test]
fn successful_stderr_and_refusal_are_not_lost() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = dir.path().join("warning.fab");
    std::fs::write(
        &fixture,
        "main {\n    let signed unused ← 1\n    print 2\n}\n",
    )
    .unwrap();
    let path = dir.path().join("faber-emit-diagnosticmock");
    let caps = &schema_fixture(
        r#"{"protocol_version":1,"target":"diagnosticmock","input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
    );
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then echo '{caps}'; else cat >/dev/null; echo 'plugin warning' >&2; echo artifact; fi\n"
    );
    std::fs::write(&path, script).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    let output = command(dir.path())
        .args(["emit", "--target", "diagnosticmock"])
        .arg(&fixture)
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("plugin warning"), "{stderr}");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: verify preparation diagnostics reach the CLI stderr stream.
    assert!(
        stderr.contains("W0014"),
        "preparation warning missing: {stderr}"
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("artifact"));

    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then echo '{caps}'; else cat >/dev/null; echo '{{\"kind\":\"refusal\",\"category\":\"E_PLUGIN\",\"message\":\"refused despite success\"}}' >&2; echo artifact; fi\n"
    );
    std::fs::write(&path, script).unwrap();
    let destination = dir.path().join("output");
    std::fs::write(&destination, "previous artifact").unwrap();
    let output = command(dir.path())
        .args(["emit", "--target", "diagnosticmock", "-o"])
        .arg(&destination)
        .arg(&fixture)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(70));
    assert!(String::from_utf8_lossy(&output.stderr).contains("refused despite success"));
    assert_eq!(
        std::fs::read_to_string(&destination).unwrap(),
        "previous artifact"
    );
    assert!(output.stdout.is_empty());

    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then echo '{caps}'; else cat >/dev/null; echo '{{\"kind\":\"refusal\",\"message\":\"missing category\"}}' >&2; echo artifact; fi\n"
    );
    std::fs::write(&path, script).unwrap();
    let output = command(dir.path())
        .args(["emit", "--target", "diagnosticmock", "-o"])
        .arg(&destination)
        .arg(&fixture)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(70));
    assert!(String::from_utf8_lossy(&output.stderr).contains("malformed plugin refusal"));
    assert_eq!(
        std::fs::read_to_string(&destination).unwrap(),
        "previous artifact"
    );

    for record in [
        r#"{"category":"E_PLUGIN","message":""}"#,
        r#"{"category":"E_PLUGIN","message":"missing kind"}"#,
        r#"{"kind":42,"category":"E_PLUGIN","message":"wrong kind"}"#,
        r#"{"kind":"","category":"E_PLUGIN","message":""}"#,
    ] {
        let script = format!(
            "#!/bin/sh\nif [ \"$1\" = capabilities ]; then echo '{caps}'; else cat >/dev/null; echo '{record}' >&2; echo artifact; fi\n"
        );
        std::fs::write(&path, script).unwrap();
        let output = command(dir.path())
            .args(["emit", "--target", "diagnosticmock", "-o"])
            .arg(&destination)
            .arg(&fixture)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(70));
        assert!(String::from_utf8_lossy(&output.stderr).contains("malformed plugin refusal"));
        assert_eq!(
            std::fs::read_to_string(&destination).unwrap(),
            "previous artifact"
        );
    }
}

#[test]
fn external_dispatch_preserves_exit_classes() {
    let dir = tempfile::tempdir().unwrap();
    plugin(
        dir.path(),
        "statusmock",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        "",
    );
    let home = dir.path().join("home");
    let missing = dir.path().join("missing.fab");
    let invoke = |target: &str, input: &Path| {
        command(dir.path())
            .env("HOME", &home)
            .args(["emit", "--target", target])
            .arg(input)
            .output()
            .unwrap()
    };
    let output = invoke("statusmock", &missing);
    assert_eq!(
        output.status.code(),
        Some(66),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let output = command(dir.path())
        .env("HOME", &home)
        .env("PATH", dir.path())
        .args(["emit", "--target", "nonexistent-emitter-8811"])
        .arg(&missing)
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(69),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let invalid = dir.path().join("invalid.fab");
    std::fs::write(&invalid, "main {\n    print undefined_name\n}\n").unwrap();
    let output = invoke("statusmock", &invalid);
    assert_eq!(
        output.status.code(),
        Some(65),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let valid = dir.path().join("valid.fab");
    std::fs::write(&valid, "main { print 2 }\n").unwrap();
    let output = command(dir.path())
        .env("HOME", &home)
        .args(["emit", "--target", "statusmock", "-o"])
        .arg(dir.path())
        .arg(valid)
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(73),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn plugin_failure_exit_classes_reach_the_cli() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("valid.fab");
    let artifact = dir.path().join("artifact");
    std::fs::write(&input, "main { print 2 }\n").unwrap();
    let path = dir.path().join("faber-emit-exitmock");
    for (exit, expected, refusal) in [
        ("64", 64, true),
        ("65", 65, true),
        ("66", 66, true),
        ("69", 69, true),
        ("70", 70, true),
        ("73", 73, true),
        ("78", 78, true),
        ("7", 70, true),
        ("0", 70, true),
        ("65", 65, false),
        ("signal", 70, true),
    ] {
        let diagnostic = if refusal {
            "echo '{\"kind\":\"refusal\",\"category\":\"E_PLUGIN\",\"message\":\"refused\"}' >&2;"
        } else {
            "echo ordinary-error >&2;"
        };
        let terminate = if exit == "signal" {
            "kill -TERM $$".to_owned()
        } else {
            format!("exit {exit}")
        };
        let hir_schema = radix_hir_fhir::SCHEMA_VERSION;
        let script = format!(
            "#!/bin/sh\nif [ \"$1\" = capabilities ]; then echo '{{\"protocol_version\":1,\"target\":\"exitmock\",\"input_tiers\":[{{\"tier\":\"hir\",\"schema_version\":{hir_schema}}}]}}'; else cat >/dev/null; {diagnostic} echo unwanted-artifact; {terminate}; fi\n"
        );
        std::fs::write(&path, script).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::write(&artifact, "previous artifact").unwrap();
        let output = command(dir.path())
            .args(["emit", "--target", "exitmock", "-o"])
            .arg(&artifact)
            .arg(&input)
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(expected),
            "exit={exit}, refusal={refusal}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            std::fs::read_to_string(&artifact).unwrap(),
            "previous artifact"
        );
    }
}

#[test]
fn capabilities_failure_exit_classes_reach_the_cli() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("valid.fab");
    std::fs::write(&input, "main { print 2 }\n").unwrap();
    let path = dir.path().join("faber-emit-capstatus");
    for (exit, expected) in [(65, 65), (66, 66), (69, 69), (73, 73), (7, 70), (0, 70)] {
        let script = format!(
            "#!/bin/sh\necho '{{\"kind\":\"refusal\",\"category\":\"E_PLUGIN\",\"message\":\"cannot negotiate\"}}' >&2\nexit {exit}\n"
        );
        std::fs::write(&path, script).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        let output = command(dir.path())
            .args(["emit", "--target", "capstatus"])
            .arg(&input)
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(expected),
            "exit={exit}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.stdout.is_empty());
    }
}

#[test]
fn capabilities_stderr_and_zero_exit_refusal_are_preserved() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = dir.path().join("input.fab");
    std::fs::write(&fixture, "main { print 2 }\n").unwrap();
    let path = dir.path().join("faber-emit-capstderr");
    let caps = &schema_fixture(
        r#"{"protocol_version":1,"target":"capstderr","input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#,
    );
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then echo 'capability warning' >&2; echo '{caps}'; else cat; fi\n"
    );
    std::fs::write(&path, script).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    let output = command(dir.path())
        .args(["emit", "--target", "capstderr"])
        .arg(&fixture)
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("capability warning"));
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then echo '{{\"kind\":\"refusal\",\"category\":\"E_PLUGIN\",\"message\":\"cannot negotiate\"}}' >&2; echo '{caps}'; else echo artifact; fi\n"
    );
    std::fs::write(&path, script).unwrap();
    let output = command(dir.path())
        .args(["emit", "--target", "capstderr"])
        .arg(&fixture)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(70));
    assert!(String::from_utf8_lossy(&output.stderr).contains("cannot negotiate"));
    assert!(output.stdout.is_empty());
}

#[test]
fn external_preparation_forwards_library_home() {
    let work = tempfile::tempdir().unwrap();
    let home = work.path().join("vendor");
    let provider = home.join("pluginfixture8811");
    let consumer = work.path().join("consumer");
    std::fs::create_dir_all(provider.join("src")).unwrap();
    std::fs::create_dir_all(consumer.join("src")).unwrap();
    std::fs::write(provider.join("faber.toml"), "[package]\nname = \"pluginfixture8811\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"pluginfixture8811\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n").unwrap();
    std::fs::write(
        provider.join("src/gradient.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn marker() → signed { return 1 }\n",
    )
    .unwrap();
    std::fs::write(
        consumer.join("faber.toml"),
        "[package]\nname = \"consumer\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    let fixture = consumer.join("src/main.fab");
    std::fs::write(
        &fixture,
        "import from \"pluginfixture8811:gradient\" gradient\n\nmain { print gradient.marker() }\n",
    )
    .unwrap();
    plugin(
        work.path(),
        "libhome",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        "",
    );
    let missing = command(work.path())
        .args(["emit", "--target", "libhome"])
        .arg(&fixture)
        .output()
        .unwrap();
    assert!(
        !missing.status.success(),
        "provider unexpectedly resolved without the flag"
    );
    let output = command(work.path())
        .args(["emit", "--target", "libhome", "--library-home"])
        .arg(&home)
        .arg(&fixture)
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document = String::from_utf8(output.stdout).unwrap();
    let split = radix::module::driver::split_frontmatter(&document).unwrap();
    radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content)
        .expect("provider-bearing HIR");
}

#[test]
fn negotiated_host_float_widen_reaches_hir_only() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("float.fab");
    std::fs::write(&source, "+++ toml\nlocale = \"en\"\n\n+++ faber\nfn chain(f32 a, f32 b) → f32 { return (a + b) - a }\nmain {}\n").unwrap();
    for (name, widen) in [("neutralfloat", false), ("widefloat", true)] {
        plugin(
            dir.path(),
            name,
            &schema_fixture(
                r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE},{"tier":"mir","schema_version":MIR_SCHEMA_FIXTURE}"#,
            ),
            &format!(r#", "host_float_widen":{widen}"#),
        );
    }
    let emit = |name| {
        let output = command(dir.path())
            .args(["emit", "--target", name])
            .arg(&source)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    };
    let neutral = emit("neutralfloat");
    let wide = emit("widefloat");
    let decode = |text: &str| {
        let doc = radix::module::driver::split_frontmatter(text).unwrap();
        let unit = radix_hir_fhir::decode_sexp(doc.hir_section().unwrap().content).unwrap();
        let mir = doc.mir_section().unwrap().content.to_owned();
        (format!("{:?}", unit.hir), mir)
    };
    let (neutral_hir, neutral_mir) = decode(&neutral);
    let (wide_hir, wide_mir) = decode(&wide);
    assert!(!neutral_hir.contains("Conversion"));
    assert!(wide_hir.contains("Conversion"));
    assert_eq!(
        neutral_mir, wide_mir,
        "HIR profile must not alter MIR preparation"
    );
}

#[test]
fn external_build_negotiates_and_writes_the_real_pipeline_artifact() {
    let dir = tempfile::tempdir().unwrap();
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/product/kernel-scale-add/src/main.fab");
    let script = dir.path().join("faber-emit-mockbuild");
    std::fs::write(&script, &schema_fixture(r##"#!/bin/sh
if [ "$1" = capabilities ]; then
  printf '%s\n' '{"protocol_version":1,"target":"mockbuild","supports_build":true,"output_extension":"out","input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}'
else
  cat > "$PLUGIN_CAPTURE"
  printf '#!/bin/sh\nprintf "built artifact\\n"\n'
fi
"##)).unwrap();
    std::fs::set_permissions(script, std::fs::Permissions::from_mode(0o755)).unwrap();
    let capture = dir.path().join("received.fab");
    let output = command(dir.path())
        .env("PLUGIN_CAPTURE", &capture)
        .args(["build", "--target", "mockbuild", "--out-dir"])
        .arg(dir.path())
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("main.out"));
    let artifact_path = dir.path().join("main.out");
    assert_ne!(
        std::fs::metadata(&artifact_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o100,
        0
    );
    let artifact = Command::new(artifact_path).output().unwrap();
    assert!(artifact.status.success());
    assert_eq!(artifact.stdout, b"built artifact\n");
    let received = std::fs::read_to_string(&capture).unwrap();
    let document = radix::module::driver::split_frontmatter(&received).unwrap();
    radix_hir_fhir::decode_sexp(document.hir_section().unwrap().content).unwrap();

    let dotted_source = dir.path().join("foo.bar.fab");
    std::fs::copy(&source, &dotted_source).unwrap();
    let other_artifact = dir.path().join("foo.out");
    std::fs::write(&other_artifact, "keep existing artifact").unwrap();
    let dotted_build = command(dir.path())
        .env("PLUGIN_CAPTURE", &capture)
        .args(["build", "--target", "mockbuild", "--out-dir"])
        .arg(dir.path())
        .arg(&dotted_source)
        .output()
        .unwrap();
    assert!(
        dotted_build.status.success(),
        "{}",
        String::from_utf8_lossy(&dotted_build.stderr)
    );
    assert!(dir.path().join("foo.bar.out").is_file());
    assert_eq!(
        std::fs::read_to_string(other_artifact).unwrap(),
        "keep existing artifact"
    );

    plugin(
        dir.path(),
        "nobuild",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        "",
    );
    let denied = command(dir.path())
        .args(["build", "--target", "nobuild", "--out-dir"])
        .arg(dir.path())
        .arg(&source)
        .output()
        .unwrap();
    assert_eq!(denied.status.code(), Some(69));
    assert!(String::from_utf8_lossy(&denied.stderr).contains("does not support build"));

    let missing = command(dir.path())
        .args(["build", "--target", "not-installed-8811", "--out-dir"])
        .arg(dir.path())
        .arg(&source)
        .output()
        .unwrap();
    assert_eq!(missing.status.code(), Some(69));

    let refusal = dir.path().join("faber-emit-refusebuild");
    std::fs::write(&refusal, &schema_fixture(r##"#!/bin/sh
if [ "$1" = capabilities ]; then
  printf '%s\n' '{"protocol_version":1,"target":"refusebuild","supports_build":true,"output_extension":"denied","input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}'
else
  cat >/dev/null
  printf '%s\n' '{"kind":"refusal","category":"E_PLUGIN","message":"no artifact"}' >&2
  printf 'bad artifact'
fi
"##)).unwrap();
    std::fs::set_permissions(refusal, std::fs::Permissions::from_mode(0o755)).unwrap();
    let refused = command(dir.path())
        .args(["build", "--target", "refusebuild", "--out-dir"])
        .arg(dir.path())
        .arg(&source)
        .output()
        .unwrap();
    assert_eq!(refused.status.code(), Some(70));
    assert!(String::from_utf8_lossy(&refused.stderr).contains("E_PLUGIN"));
    assert!(!dir.path().join("main.denied").exists());
}

#[test]
fn external_kir_package_emit_and_build_use_the_real_package_pipeline() {
    let dir = tempfile::tempdir().unwrap();
    let package =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/kernel-scale-add");
    plugin(
        dir.path(),
        "pkgkir",
        &schema_fixture(r#"{"tier":"kir","schema_version":KIR_SCHEMA_FIXTURE}"#),
        r#", "kir_target":"metal", "supports_package":true, "supports_build":true, "output_extension":"out""#,
    );
    let targets = targets_command(dir.path()).output().unwrap();
    assert!(targets.status.success());
    assert!(
        String::from_utf8_lossy(&targets.stdout)
            .lines()
            .any(|line| line.starts_with("pkgkir available=yes")
                && line.contains("build=yes run=no package=yes"))
    );
    let emitted = command(dir.path())
        .args(["emit", "--target", "pkgkir", "--package"])
        .arg(&package)
        .output()
        .unwrap();
    assert!(
        emitted.status.success(),
        "{}",
        String::from_utf8_lossy(&emitted.stderr)
    );
    let text = String::from_utf8(emitted.stdout).unwrap();
    let doc = radix::module::driver::split_frontmatter(&text).unwrap();
    assert!(
        !radix_kir::program_codec::decode_programs(doc.kir_section().unwrap().content)
            .unwrap()
            .is_empty()
    );
    let built = command(dir.path())
        .args(["build", "--target", "pkgkir", "--out-dir"])
        .arg(dir.path())
        .arg(&package)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let text = std::fs::read_to_string(dir.path().join("kernel-scale-add.out")).unwrap();
    let doc = radix::module::driver::split_frontmatter(&text).unwrap();
    assert!(
        !radix_kir::program_codec::decode_programs(doc.kir_section().unwrap().content)
            .unwrap()
            .is_empty()
    );

    plugin(
        dir.path(),
        "pkghir",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        r#", "supports_build":true, "output_extension":"out""#,
    );
    let denied = command(dir.path())
        .args(["build", "--target", "pkghir", "--out-dir"])
        .arg(dir.path())
        .arg(&package)
        .output()
        .unwrap();
    assert_eq!(denied.status.code(), Some(69));
    assert!(String::from_utf8_lossy(&denied.stderr).contains("does not support packages"));
}

#[test]
fn targets_list_a_plugin_whose_capabilities_fail_as_unavailable() {
    let dir = tempfile::tempdir().unwrap();
    let broken = dir.path().join("faber-emit-broken");
    // An installed emitter whose `capabilities` call fails stays visible as an unavailable
    // row carrying its discovery path, beside the usable plugins in the same table.
    std::fs::write(&broken, "#!/bin/sh\necho 'broken plugin' >&2\nexit 3\n").unwrap();
    std::fs::set_permissions(&broken, std::fs::Permissions::from_mode(0o755)).unwrap();
    plugin(
        dir.path(),
        "working",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        r#", "description":"usable", "output_extension":"out", "supports_build":true, "supports_run":true"#,
    );
    let output = targets_command(dir.path()).output().unwrap();
    assert_eq!(output.status.code(), Some(0));
    let table = String::from_utf8(output.stdout).unwrap();
    let row = table
        .lines()
        .find(|line| line.starts_with("broken "))
        .unwrap_or_else(|| panic!("no `broken` row:\n{table}"));
    assert!(
        row.starts_with(
            "broken available=no check=no build=no run=no package=no leaves=- note=external plugin unavailable: "
        ),
        "{row}"
    );
    assert!(
        row.contains(&format!("plugin={}", broken.display())),
        "{row}"
    );
    assert!(
        table
            .lines()
            .any(|line| line.starts_with("working available=yes")
                && line.contains("build=yes run=no package=no")
                && line.contains("declares_build=yes declares_run=yes declares_package=no")),
        "{table}"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("broken plugin"),
        "plugin stderr is kept on the listing route"
    );
}

#[cfg(feature = "lir")]
#[test]
fn real_pipeline_prepares_lir_tier_through_fixture_plugin() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("scalar.fab");
    std::fs::write(
        &source,
        "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio id(i64 a) → i64 {\n    redde a\n}\n",
    )
    .unwrap();
    plugin(
        dir.path(),
        "mocklir",
        &schema_fixture(r#"{"tier":"lir","schema_version":LIR_SCHEMA_FIXTURE}"#),
        "",
    );
    let output = command(dir.path())
        .args(["emit", "--target", "mocklir"])
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "mocklir: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.starts_with("+++ toml\n"), "{text}");
    assert!(text.contains("+++ sexp lir\n"), "{text}");
    let document = radix::module::driver::split_frontmatter(&text).expect("valid bundled .fab");
    let lir_section = document.lir_section().expect("lir section");
    let program = radix_lir::sexp::decode(lir_section.content).expect("valid LIR payload");
    radix_lir::validate(&program).expect("validate LIR payload");
    assert!(
        program
            .functions
            .iter()
            .any(|func| func.name.contains("id"))
    );

    let targets_out = targets_command(dir.path()).output().unwrap();
    assert!(targets_out.status.success());
    let rows = String::from_utf8(targets_out.stdout).unwrap();
    assert!(
        rows.lines()
            .any(|line| line.starts_with("mocklir available=yes")
                && line.contains("input_tiers=lir")),
        "{rows}"
    );

    let json_out = targets_command(dir.path()).arg("--json").output().unwrap();
    assert!(json_out.status.success());
    let parsed: serde_json::Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(
        parsed["schema_versions"]["lir"],
        radix_lir::sexp::SCHEMA_VERSION
    );
}

#[cfg(not(feature = "lir"))]
#[test]
fn lir_plugin_is_unavailable_and_omitted_from_capabilities_without_lir_feature() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("scalar.fab");
    std::fs::write(
        &source,
        "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio saluta() {}\n",
    )
    .unwrap();
    plugin(
        dir.path(),
        "mocklir",
        &schema_fixture(r#"{"tier":"lir","schema_version":LIR_SCHEMA_FIXTURE}"#),
        "",
    );
    let output = command(dir.path())
        .args(["emit", "--target", "mocklir"])
        .arg(&source)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(69));
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("external lir tier preparation is unavailable")
    );
    let targets_out = targets_command(dir.path()).output().unwrap();
    assert!(targets_out.status.success());
    let rows = String::from_utf8(targets_out.stdout).unwrap();
    assert!(
        rows.lines().any(
            |line| line.starts_with("mocklir available=no") && line.contains("input_tiers=lir")
        ),
        "{rows}"
    );
    let json_out = targets_command(dir.path()).arg("--json").output().unwrap();
    assert!(json_out.status.success());
    let parsed: serde_json::Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert!(parsed["schema_versions"].get("lir").is_none());
}

#[path = "emitter_package_integration_test.rs"]
mod package_tests;

#[test]
fn external_preflight_fails_closed_on_package_only_analysis_error() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("main.fab");
    let program = "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio value(inf x) → inf { redde x }\nfixum signatus N = praefixum {\n    si 1 ≡ 1 { mori \"limes excessus\" }\n    redde 1\n}\n";
    std::fs::write(&source, program).unwrap();
    let config = faber_cli::package::product_locale_base()
        .with_target(radix::module::codegen::Target::HirFhir);
    let diagnostics = radix::program::analyze::analyze_package(
        &config,
        &source,
        &faber_cli::package::faber_analysis_seams(),
    )
    .err()
    .expect("package analysis must reject the deferred failing constant");
    assert!(
        diagnostics.iter().any(|d| d.code == Some("E1653")),
        "{diagnostics:?}"
    );
    radix::services::emit_portable_hir_document(&config, source.to_str().unwrap(), program)
        .expect("single-file HIR preparation preserves the unevaluated constant");
    let prepared = command(dir.path())
        .args(["emit", "--target", "hir"])
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        !prepared.status.success(),
        "canonical `emit --target hir` must evaluate praefixum uniformly and reject E1653"
    );
    let prepared_stderr = String::from_utf8_lossy(&prepared.stderr);
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: the CLI exposes diagnostic identity through stderr.
    assert!(
        prepared_stderr.contains("error[E1653]"),
        "{prepared_stderr}"
    );
    let marker = dir.path().join("invoked");
    let plugin_path = dir.path().join("faber-emit-preflightmock");
    std::fs::write(
        &plugin_path,
        format!(
            "#!/bin/sh\necho invoked > '{}'\nif [ \"$1\" = capabilities ]; then echo '{}'; else echo artifact; fi\n",
            marker.display(),
            schema_fixture(r#"{"protocol_version":1,"target":"preflightmock","input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}]}"#),
        ),
    )
    .unwrap();
    std::fs::set_permissions(&plugin_path, std::fs::Permissions::from_mode(0o755)).unwrap();
    let output = dir.path().join("output");
    std::fs::write(&output, "keep").unwrap();
    let result = command(dir.path())
        .args(["emit", "--target", "preflightmock", "-o"])
        .arg(&output)
        .arg(&source)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert_eq!(
        result.status.code(),
        Some(faber_cli::exit_status::DATA_ERROR)
    );
    let stderr = String::from_utf8_lossy(&result.stderr);
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: the CLI exposes diagnostic identity through stderr.
    assert!(stderr.contains("error[E1653]"), "{stderr}");
    assert!(!marker.exists(), "plugin capabilities must not be invoked");
    assert_eq!(std::fs::read(&output).unwrap(), b"keep");
}

#[test]
fn canonical_hir_matches_across_targets_and_evaluates_comptime_uniformly() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("uniform.fab");
    std::fs::write(
        &source,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nconst signed ANSWER = comptime { return 2 + 3 }\nfn chain(f32 a, f32 b) → f32 { return (a + b) - a }\nmain { print ANSWER }\n",
    )
    .unwrap();
    for (name, extra) in [
        ("rust", ""),
        (
            "python",
            r#", "output_extension":"py","supports_package":true,"supports_build":true,"package_files_v1":true,"distinct_build_verb":true"#,
        ),
        ("ts", ""),
        ("wasm", ""),
    ] {
        plugin(
            dir.path(),
            name,
            &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
            extra,
        );
    }
    plugin(
        dir.path(),
        "legacywiden",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        r#", "host_float_widen":true"#,
    );
    let emit_hir_section = |target: &str| {
        let output = command(dir.path())
            .args(["emit", "--target", target])
            .arg(&source)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{target}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        let split = radix::module::driver::split_frontmatter(&text).unwrap();
        split.hir_section().unwrap().content.to_owned()
    };

    let baseline = emit_hir_section("hir");
    let baseline_artifact = radix_hir_fhir::decode_sexp(&baseline).unwrap();
    let baseline_const = baseline_artifact
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix::module::hir::HirItemKind::Constant(konst) => Some(konst),
            _ => None,
        })
        .expect("ANSWER constant must be present");
    assert!(
        matches!(
            baseline_const.value.kind,
            radix::module::hir::HirExpressionKind::Literal(radix::module::hir::HirLiteral::Int(5))
        ),
        "canonical HIR must evaluate comptime initializers: {:?}",
        baseline_const.value.kind
    );
    let baseline_dbg = format!("{:?}", baseline_artifact.hir);
    assert!(
        !baseline_dbg.contains("Conversion"),
        "canonical HIR must remain unwidened: {baseline_dbg}"
    );
    for target in ["rust", "python", "ts", "wasm"] {
        let payload = emit_hir_section(target);
        assert_eq!(
            payload, baseline,
            "canonical HIR bytes for `{target}` must match `hir`"
        );
    }
    let widened_payload = emit_hir_section("legacywiden");
    let widened_artifact = radix_hir_fhir::decode_sexp(&widened_payload).unwrap();
    let widened_const = widened_artifact
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix::module::hir::HirItemKind::Constant(konst) => Some(konst),
            _ => None,
        })
        .expect("ANSWER constant must be present");
    assert!(
        matches!(
            widened_const.value.kind,
            radix::module::hir::HirExpressionKind::Literal(radix::module::hir::HirLiteral::Int(5))
        ),
        "legacy widened consumer must still receive evaluated comptime initializers: {:?}",
        widened_const.value.kind
    );
    let widened_dbg = format!("{:?}", widened_artifact.hir);
    assert!(
        widened_dbg.contains("Conversion"),
        "legacy host_float_widen consumer must receive post-decode widened HIR"
    );
}

#[test]
fn canonical_hir_package_matches_across_targets_and_evaluates_comptime_uniformly() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let src = pkg.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"uniform\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .unwrap();
    std::fs::write(
        src.join("helper.fab"),
        "@ public\nfn value() → signed { return 7 }\n",
    )
    .unwrap();
    std::fs::write(
        src.join("main.fab"),
        "import from \"norma:console\"\nimport from \"./helper\"\nconst signed ANSWER = comptime { return helper.value() + 5 }\nfn chain(f32 a, f32 b) → f32 { return (a + b) - a }\nmain { console.out ⇇ \"§\\n\"(ANSWER) }\n",
    )
    .unwrap();
    let dump_root = dir.path().join("dumps");
    std::fs::create_dir_all(&dump_root).unwrap();
    for (name, extra) in [
        ("rust", r#", "supports_package":true"#),
        (
            "python",
            r#", "output_extension":"py","supports_package":true,"supports_build":true,"package_files_v1":true,"distinct_build_verb":true"#,
        ),
        ("ts", r#", "supports_package":true"#),
        ("wasm", r#", "supports_package":true"#),
        (
            "legacywiden",
            r#", "supports_package":true,"host_float_widen":true"#,
        ),
    ] {
        let dump_dir = dump_root.join(name);
        std::fs::create_dir_all(&dump_dir).unwrap();
        let plugin_path = dir.path().join(format!("faber-emit-{name}"));
        let caps = schema_fixture(&format!(
            r#"{{"protocol_version":1,"target":"{name}","input_tiers":[{{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}}]{extra}}}"#
        ));
        std::fs::write(
            &plugin_path,
            format!(
                "#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  echo '{caps}'\nelse\n  cp \"$2\"/*.fab '{}'/\n  echo ok\nfi\n",
                dump_dir.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&plugin_path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let run_target = |target: &str| {
        let output = command(dir.path())
            .args(["emit", "--target", target, "--package"])
            .arg(&pkg)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{target}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let dump_dir = dump_root.join(target);
        let mut docs = std::collections::BTreeMap::new();
        for entry in std::fs::read_dir(&dump_dir).unwrap() {
            let path = entry.unwrap().path();
            let text = std::fs::read_to_string(&path).unwrap();
            let split = radix::module::driver::split_frontmatter(&text).unwrap();
            let payload = split.hir_section().unwrap().content.to_owned();
            docs.insert(path.file_name().unwrap().to_owned(), payload);
        }
        docs
    };
    let rust_docs = run_target("rust");
    assert!(!rust_docs.is_empty());
    let chain_has_conversion = |payload: &str| {
        let loaded = radix_hir_fhir::loaded::load_sexp(payload).unwrap();
        loaded.artifact.hir.items.iter().find_map(|item| {
            let radix::module::hir::HirItemKind::Function(func) = &item.kind else {
                return None;
            };
            (loaded.interner.resolve(func.name) == "chain")
                .then(|| format!("{func:?}").contains("Conversion"))
        })
    };
    let mut saw_evaluated = false;
    let mut saw_chain = false;
    for payload in rust_docs.values() {
        let artifact = radix_hir_fhir::decode_sexp(payload).unwrap();
        if let Some(widened) = chain_has_conversion(payload) {
            assert!(!widened, "canonical package HIR must not widen `chain`");
            saw_chain = true;
        }
        for item in &artifact.hir.items {
            if let radix::module::hir::HirItemKind::Constant(konst) = &item.kind {
                assert!(
                    matches!(
                        konst.value.kind,
                        radix::module::hir::HirExpressionKind::Literal(
                            radix::module::hir::HirLiteral::Int(12)
                        )
                    ),
                    "expected evaluated cross-module comptime constant 12, got {:?}",
                    konst.value.kind
                );
                saw_evaluated = true;
            }
        }
    }
    assert!(saw_chain, "must locate `chain` function in package HIR");
    assert!(saw_evaluated, "must locate ANSWER constant in package HIR");
    for target in ["python", "ts", "wasm"] {
        assert_eq!(
            run_target(target),
            rust_docs,
            "canonical package HIR for `{target}` must be byte-identical to `rust`"
        );
    }
    let widened_docs = run_target("legacywiden");
    let saw_widened_chain = widened_docs
        .values()
        .any(|payload| chain_has_conversion(payload) == Some(true));
    assert!(
        saw_widened_chain,
        "legacy host_float_widen package consumer must receive post-decode widened `chain`"
    );
}
