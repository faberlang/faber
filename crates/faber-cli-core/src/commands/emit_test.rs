//! ST2-2.10 tests: the single-file emit route retries once through the
//! package analysis when a `comptime` initializer reached an import
//! (`praefixum_import_unavailable`), and on nothing else.
//!
//! Assertions are on structured identities (`code` / `issue` / args) and on
//! emitted program text, never on diagnostic prose.

use std::path::Path;

use radix::module::codegen::{OutputMode, Target};
use radix::module::diagnostics::DiagnosticId;
use radix::module::locale::LocalePack;
use radix::services::{DiagnosticMode, EmitCommand};

use super::emit;

const CONSTS: &str = "+++\nlocale = \"en\"\n+++\n\n@ public\nconst signed BASE = 5\n\n@ public\nfn seven() \u{2192} int { return 7 }\n";

const CONSTS_PRINTING: &str = "+++\nlocale = \"en\"\n+++\n\n@ public\nfn shout() \u{2192} int {\n    print 1\n    return 7\n}\n";

#[test]
fn typescript_emit_names_test_only_input_refusal() {
    let dir = tempfile::tempdir().expect("temp dir");
    let input = fixture(
        dir.path(),
        "test-only.fab",
        "+++ faber test\ntest \"only\" { assert true }\n",
    );
    let command = emit_command(&input, Target::HirTypeScript);
    let diagnostic = emit::typescript_test_only_source_diagnostic(&command)
        .expect("test-only TypeScript input is refused");
    assert_eq!(diagnostic.diagnostic_id, Some(DiagnosticId::TestOnlySource));
}

const FORBIDDEN_CONSUMER: &str = "+++\nlocale = \"en\"\n+++\n\nimport from \"./consts\" consts\n\nconst signed G = comptime {\n    return consts.shout()\n}\n\nmain {\n    print G\n}\n";

const UNDEFINED_NAME: &str = "+++\nlocale = \"en\"\n+++\n\nmain {\n    print nomen_inexistens\n}\n";

fn emit_command(input: &Path, target: Target) -> EmitCommand {
    EmitCommand {
        input: vec![input.display().to_string()],
        package: false,
        target,
        reflection: false,
        output: None,
        diagnostic_mode: DiagnosticMode::Normal,
        diagnostics_locale_pack: None,
        locale: None,
        diagnostics_locale: None,
        output_mode: OutputMode::Application,
        module_name: None,
    }
}

/// The reader pack `cmd_emit_with_locale` would resolve for the command.
fn code_pack(command: &EmitCommand) -> Option<LocalePack> {
    faber_cli::package::locale_pack_for_emit_with_diagnostic(
        &command.input,
        command.locale.as_deref(),
    )
    .expect("locale pack resolves for a file input")
}

/// The single-file result `cmd_emit_with_locale` computes before its retry.
fn single_file_result(command: &EmitCommand, pack: Option<&LocalePack>) -> radix::CompileResult {
    radix::services::compile_cli_input_with_locale_pack(
        &command.input,
        command.package,
        command.target,
        pack,
        command.output_mode,
        command.module_name.as_deref(),
        None,
    )
}

fn diagnostic_ids(result: &radix::CompileResult) -> Vec<Option<DiagnosticId>> {
    result
        .diagnostics
        .iter()
        .map(|diagnostic| diagnostic.diagnostic_id)
        .collect()
}

fn fixture(dir: &Path, name: &str, source: &str) -> std::path::PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, source).expect("write fixture");
    path
}

#[test]
fn emit_retry_skips_package_analysis_for_unrelated_error() {
    let dir = tempfile::tempdir().expect("temp dir");
    let bad = fixture(dir.path(), "bad.fab", UNDEFINED_NAME);

    let command = emit_command(&bad, Target::HirTypeScript);
    let pack = code_pack(&command);
    let single = single_file_result(&command, pack.as_ref());
    assert!(single.output.is_none());
    let expected = diagnostic_ids(&single);
    assert!(
        !expected.is_empty(),
        "expected single-file diagnostics from the undefined name"
    );

    emit::reset_package_analysis_entries();
    let retried = emit::retry_single_file_via_package_analysis(
        emit::PackageAnalysisRetry::from(&command),
        pack.as_ref(),
        single,
    );
    assert_eq!(
        emit::package_analysis_entries(),
        0,
        "an unrelated diagnostic must not enter the package analysis"
    );
    assert!(retried.output.is_none());
    assert_eq!(
        diagnostic_ids(&retried),
        expected,
        "the unrelated error is reported once, untouched by the retry"
    );
}

#[test]
fn emit_retry_reports_forbidden_effect_once() {
    let dir = tempfile::tempdir().expect("temp dir");
    fixture(dir.path(), "consts.fab", CONSTS_PRINTING);
    let consumer = fixture(dir.path(), "c.fab", FORBIDDEN_CONSUMER);

    let command = emit_command(&consumer, Target::HirTypeScript);
    let pack = code_pack(&command);
    let single = single_file_result(&command, pack.as_ref());
    assert!(single.output.is_none());
    assert!(
        diagnostic_ids(&single).contains(&Some(DiagnosticId::ComptimeImportUnavailable)),
        "expected the single-file import refusal, got {:?}",
        diagnostic_ids(&single)
    );

    emit::reset_package_analysis_entries();
    let retried = emit::retry_single_file_via_package_analysis(
        emit::PackageAnalysisRetry::from(&command),
        pack.as_ref(),
        single,
    );
    assert_eq!(
        emit::package_analysis_entries(),
        1,
        "the retry runs exactly once"
    );
    assert!(retried.output.is_none());
    let forbidden = retried
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::ComptimeForbidden))
        .count();
    assert_eq!(
        forbidden,
        1,
        "expected one forbidden-effect diagnostic: {:?}",
        diagnostic_ids(&retried)
    );
}

#[test]
fn package_analysis_config_leaves_file_locale_declarations_in_charge() {
    let dir = tempfile::tempdir().expect("temp dir");
    let input = fixture(dir.path(), "c.fab", CONSTS);
    let command = emit_command(&input, Target::HirTypeScript);
    let pack = code_pack(&command).unwrap_or_else(radix::module::locale::latin_locale_pack);

    let config =
        emit::package_analysis_config(emit::PackageAnalysisRetry::from(&command), Some(&pack));
    assert!(
        !config.locale_pack_explicit,
        "the retry config must leave each file's frontmatter locale in charge"
    );
    assert!(
        config.locale_pack.is_some(),
        "the retry config still carries the resolved pack as the fallback"
    );
    assert!(
        emit::package_analysis_config(emit::PackageAnalysisRetry::from(&command), None)
            .locale_pack
            .is_none(),
        "without a pack there is no reader pack to carry"
    );
}

#[test]
fn library_root_of_interface_finds_the_manifest_directory() {
    let dir = tempfile::tempdir().expect("temp dir");
    let root = dir.path().join("provider");
    let source = root.join("src");
    std::fs::create_dir_all(&source).expect("create source dir");
    std::fs::write(root.join("faber.toml"), "[package]\n").expect("write manifest");
    let interface = source.join("x.fab");
    std::fs::write(&interface, "").expect("write interface");

    assert_eq!(
        emit::library_root_of_interface(&interface),
        Some(root),
        "the manifest directory is the library package root"
    );
}

#[test]
fn merge_library_target_bindings_on_no_roots_is_empty() {
    let (bindings, diagnostics) =
        emit::merge_library_target_bindings(&std::collections::BTreeSet::new(), "wgsl-text");
    assert!(bindings.functions.is_empty(), "no roots bind no functions");
    assert!(bindings.types.is_empty(), "no roots bind no types");
    assert!(diagnostics.is_empty(), "no roots load no diagnostics");
}

#[test]
fn stablehlo_build_is_refused_before_writing() {
    use clap::Parser;
    use std::process::Command;

    const CHILD: &str = "FABER_STABLEHLO_BUILD_CHILD";
    if let Some(mode) = std::env::var_os(CHILD) {
        let root = std::path::PathBuf::from(std::env::var_os("FABER_STABLEHLO_ROOT").unwrap());
        let mut args = vec!["faber".to_string(), "build".to_string()];
        if mode != "manifest" {
            args.extend(["--target".into(), mode.to_string_lossy().into_owned()]);
            if std::env::var_os("FABER_STABLEHLO_NO_PACKAGE").is_some() {
                args.push("--no-package".into());
            }
            args.push(root.join("input.fab").display().to_string());
        } else {
            args.push(root.join("pkg").display().to_string());
        }
        args.extend(["--out-dir".into(), root.join("out").display().to_string()]);
        let cli = crate::cli::Cli::try_parse_from(args).unwrap();
        super::dispatch(cli.command.unwrap());
        panic!("build unexpectedly returned");
    }

    let dir = tempfile::tempdir().unwrap();
    let source = "+++\nlocale = \"la\"\n+++\n@ faber lane \"air\"\nfunctio f(tf32[2] x) → tf32[2] { redde x + x }\n";
    fixture(dir.path(), "input.fab", source);
    std::fs::create_dir(dir.path().join("out")).unwrap();
    std::fs::create_dir(dir.path().join("pkg")).unwrap();
    fixture(&dir.path().join("pkg"), "main.fab", source);
    fixture(
        &dir.path().join("pkg"),
        "faber.toml",
        "[package]\nname = \"p\"\n[paths]\nentry = \"main.fab\"\n[build]\ntarget = \"stablehlo\"\n",
    );
    for (mode, no_package) in [
        ("stablehlo", false),
        ("tpu", false),
        ("xla", false),
        ("stablehlo", true),
        ("manifest", false),
    ] {
        let mut child = Command::new(std::env::current_exe().unwrap());
        child
            .args([
                "--nocapture",
                "--exact",
                "commands::emit_test::stablehlo_build_is_refused_before_writing",
            ])
            .env(CHILD, mode)
            .env("FABER_STABLEHLO_ROOT", dir.path());
        if no_package {
            child.env("FABER_STABLEHLO_NO_PACKAGE", "1");
        }
        let output = child.output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(64), "{mode}: {stderr}");
        assert!(
            stderr.contains("faber emit --target stablehlo"),
            "{mode}: {stderr}"
        );
        assert_eq!(
            std::fs::read_dir(dir.path().join("out")).unwrap().count(),
            0
        );
        assert_eq!(
            std::fs::read_dir(dir.path().join("pkg")).unwrap().count(),
            2
        );
    }
}
