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

const CONSTS: &str = "+++\nlocale = \"en\"\n+++\n\n@ public\nconst int BASE = 5\n\n@ public\nfn seven() \u{2192} int { return 7 }\n";

const CONSTS_PRINTING: &str = "+++\nlocale = \"en\"\n+++\n\n@ public\nfn shout() \u{2192} int {\n    print 1\n    return 7\n}\n";

#[cfg(feature = "hir-ts")]
const COMPTIME_CONSUMER: &str = "+++\nlocale = \"en\"\n+++\n\nimport from \"./consts\" consts\n\nconst int G = comptime {\n    return consts.seven()\n}\n\nmain {\n    print G\n}\n";

#[cfg(feature = "hir-ts")]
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

const FORBIDDEN_CONSUMER: &str = "+++\nlocale = \"en\"\n+++\n\nimport from \"./consts\" consts\n\nconst int G = comptime {\n    return consts.shout()\n}\n\nmain {\n    print G\n}\n";

#[cfg(all(
    feature = "hir-ts",
    feature = "hir-go",
    feature = "hir-python",
    feature = "mir-wasm"
))]
const PLAIN_CONSUMER: &str = "+++\nlocale = \"en\"\n+++\n\nimport from \"./consts\" consts\n\nconst int D = consts.BASE * 2\n\nmain {\n    print D\n}\n";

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

#[cfg(all(
    feature = "hir-rust",
    feature = "hir-fhir",
    feature = "mir-metal",
    feature = "mir-wasm"
))]
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn single_file_emit_outputs_are_pinned_for_direct_targets() {
    use std::process::Command;

    const SCALE: &str = "+++\nlocale = \"en\"\n+++\n\n@ public\nkernel scale(f32 value) → f32 {\n    return value * 2.0\n}\n\nmain {\n    print 7\n}\n";
    const INCREMENT: &str = "+++\nlocale = \"en\"\n+++\n\n@ public\nkernel increment(f32 value) → f32 {\n    return value + 1.0\n}\n\nmain {\n    print 9\n}\n";
    let fixtures = [
        (
            "scale.fab",
            SCALE,
            [
                (
                    "rust",
                    "d5e1b023daa3ef87bffd21b65dc185dd802ddf3dfbd86cc9192d9573fd6fc796",
                ),
                (
                    "fhir",
                    "4c697240aa62fb7906933aaa266f764e92116184729342ca9513d7403060160f",
                ),
                (
                    "metal-text",
                    "9050f57fcde6163bd8c8825e76249bd29a9333c764c3978dbfc74ff2257a7b70",
                ),
                (
                    "wasm-text",
                    "2956878dd4c5b69e85cd59af03ba924e955ac3780d9116375504bf27dd367117",
                ),
            ],
        ),
        (
            "increment.fab",
            INCREMENT,
            [
                (
                    "rust",
                    "92d389f08a4e8ca46f216c4abe72bd02e68272f1b87651ed35fd19f2c2f565f4",
                ),
                (
                    "fhir",
                    "d8cd0e9700951e794741f4185f86c5318f9fd53852f40d72b7c6038f974c0eca",
                ),
                (
                    "metal-text",
                    "9e822dff8bf84a325c57df2d149de088e6bf0bc5e8b4884679822372fdcb2ba0",
                ),
                (
                    "wasm-text",
                    "df6d4b618a9775a4535f9fe6c923fb225d8456b3580b6980fc10f07a52f79c32",
                ),
            ],
        ),
    ];
    let dir = tempfile::tempdir().expect("temporary source directory");
    let binary = super::format_test::faber_binary();

    for (filename, source, goldens) in fixtures {
        let input = dir.path().join(filename);
        std::fs::write(&input, source).expect("write source fixture");
        for (target, expected_digest) in goldens {
            let output_path = dir.path().join(format!(
                "{}-{target}.out",
                input.file_stem().unwrap().to_string_lossy()
            ));
            let output = Command::new(&binary)
                .args(["emit", "--target", target, "--output"])
                .arg(&output_path)
                .arg(&input)
                .output()
                .expect("run faber emit");
            assert!(
                output.status.success(),
                "faber emit --target {target} failed for {}: {}",
                input.display(),
                String::from_utf8_lossy(&output.stderr)
            );
            let bytes = std::fs::read(&output_path).expect("read emitted artifact");
            assert_eq!(
                handroll::sha256_hex(&bytes),
                expected_digest,
                "single-file faber emit output drifted for {target} on {}",
                input.display()
            );
        }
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

#[cfg(all(feature = "hir-ts", feature = "hir-go"))]
#[test]
fn emit_retry_folds_imported_comptime_for_ts_and_go() {
    let dir = tempfile::tempdir().expect("temp dir");
    fixture(dir.path(), "consts.fab", CONSTS);
    let consumer = fixture(dir.path(), "c.fab", COMPTIME_CONSUMER);

    for target in [Target::HirTypeScript, Target::HirGo] {
        let command = emit_command(&consumer, target);
        let pack = code_pack(&command);
        let single = single_file_result(&command, pack.as_ref());
        assert!(
            single.output.is_none(),
            "{target}: expected the single-file refusal"
        );
        assert!(
            diagnostic_ids(&single).contains(&Some(DiagnosticId::ComptimeImportUnavailable)),
            "{target}: expected the structured import refusal, got {:?}",
            diagnostic_ids(&single)
        );

        let retried = emit::retry_single_file_via_package_analysis(
            emit::PackageAnalysisRetry::from(&command),
            pack.as_ref(),
            single,
        );
        let retry_ids = diagnostic_ids(&retried);
        let output = retried
            .output
            .unwrap_or_else(|| panic!("{target}: retry emitted nothing: {retry_ids:?}"));
        let code = radix::services::output_code(output);
        assert!(
            code.contains('7'),
            "{target}: folded constant missing from output:\n{code}"
        );
        assert!(
            !code.contains("seven()"),
            "{target}: output still calls seven:\n{code}"
        );
    }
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

#[cfg(all(
    feature = "hir-ts",
    feature = "hir-go",
    feature = "hir-python",
    feature = "mir-wasm"
))]
#[test]
fn emit_retry_matches_single_file_output_for_plain_imports() {
    let dir = tempfile::tempdir().expect("temp dir");
    fixture(dir.path(), "consts.fab", CONSTS);
    let plain = fixture(dir.path(), "a.fab", PLAIN_CONSUMER);

    for target in [
        Target::HirTypeScript,
        Target::HirGo,
        Target::HirPython,
        Target::MirWasm,
    ] {
        for locale in [None, Some("la")] {
            for output_mode in [OutputMode::Application, OutputMode::Library] {
                for module_name in [None, Some("paritas")] {
                    let mut command = emit_command(&plain, target);
                    command.locale = locale.map(str::to_owned);
                    command.output_mode = output_mode;
                    command.module_name = module_name.map(str::to_owned);
                    let pack = code_pack(&command);

                    let single = single_file_result(&command, pack.as_ref());
                    let single_ids = diagnostic_ids(&single);
                    let single_code = single.output.map(radix::services::output_code);
                    let package = emit::emit_through_package_analysis(
                        emit::PackageAnalysisRetry::from(&command),
                        pack.as_ref(),
                        &plain,
                    );
                    let package_ids = diagnostic_ids(&package);
                    let package_code = package.output.map(radix::services::output_code);

                    let context = format!(
                        "{target} locale={locale:?} mode={output_mode:?} module={module_name:?}"
                    );
                    match (single_code, package_code) {
                        (Some(single_code), Some(package_code)) => {
                            assert_eq!(single_code, package_code, "parity for {context}");
                        }
                        (None, None) => {
                            assert_eq!(single_ids, package_ids, "refusal parity for {context}");
                        }
                        (single_code, package_code) => {
                            panic!(
                                "parity shape mismatch for {context}: single={:?} package={:?}",
                                single_code.is_some(),
                                package_code.is_some()
                            );
                        }
                    }
                }
            }
        }
    }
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

#[cfg(feature = "hir-ts")]
#[test]
fn package_analysis_bindings_skip_non_wgsl_targets() {
    let dir = tempfile::tempdir().expect("temp dir");
    fixture(dir.path(), "consts.fab", CONSTS);
    let consumer = fixture(dir.path(), "c.fab", COMPTIME_CONSUMER);

    let command = emit_command(&consumer, Target::HirTypeScript);
    let pack = code_pack(&command);
    let single = single_file_result(&command, pack.as_ref());
    assert!(
        single.output.is_none(),
        "expected the single-file refusal before the retry"
    );

    let retried = emit::retry_single_file_via_package_analysis(
        emit::PackageAnalysisRetry::from(&command),
        pack.as_ref(),
        single,
    );
    assert!(
        retried.output.is_some(),
        "a non-WGSL target must keep emitting through the retry: {:?}",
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
    let (bindings, diagnostics) = emit::merge_library_target_bindings(
        &std::collections::BTreeSet::new(),
        &Target::MirWgsl.to_string(),
    );
    assert!(bindings.functions.is_empty(), "no roots bind no functions");
    assert!(bindings.types.is_empty(), "no roots bind no types");
    assert!(diagnostics.is_empty(), "no roots load no diagnostics");
}

// ── single-file emit honours a declared frontmatter locale on an install ──
//
// The emit lane's compile entries used to mint their config without any pack
// source for the frontmatter locale: an installed binary (no workspace
// `locale/` tree) failed to resolve `+++ locale = "…" +++` and read the
// source as English. The lane now hands the compile its locale base — the
// embedded reader packs — and these tests model the install by clearing the
// discovered root from that exact base.

/// The emit lane's locale base with no discoverable workspace root: the
/// installed-binary condition, where only the embedded packs remain.
fn installed_locale_base() -> radix::module::driver::Config {
    let mut base = emit::emit_locale_base();
    base.locale_root = None;
    base
}

const LA_HADAMARD: &str = "+++\nlocale = \"la\"\n+++\n\n@ nucleum\n@ publica\nfunctio hadamard(tf32[256] sinistra, tf32[256] dextera) → tf32[256] {\n    redde sinistra ⊙ dextera\n}\n";

#[cfg(feature = "mir-wgsl")]
#[test]
fn emit_wgsl_route_honours_frontmatter_locale_without_pack_root() {
    let dir = tempfile::tempdir().expect("temp dir");
    let entry = fixture(dir.path(), "main.fab", LA_HADAMARD);
    let command = emit_command(&entry, Target::MirWgsl);
    let pack = code_pack(&command);
    let resolve = |_roots: &std::collections::BTreeSet<std::path::PathBuf>| {
        radix::module::driver::TargetBindings::default()
    };

    let result = radix::services::compile_cli_input_with_library_bindings(
        &command.input,
        command.package,
        command.target,
        pack.as_ref(),
        command.output_mode,
        command.module_name.as_deref(),
        &resolve,
        Some(&installed_locale_base()),
    );

    assert!(
        result.success(),
        "the WGSL route must read the declared Latin locale, diagnostics: {:?}",
        result.diagnostics
    );
    let code = radix::services::output_code(result.output.expect("wgsl-text output"));
    assert!(
        code.contains("hadamard"),
        "the emitted WGSL must name the Latin kernel:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_host_worker_direct_emit_preserves_selected_policy() {
    let dir = tempfile::tempdir().expect("temp dir");
    let input = fixture(
        dir.path(),
        "lanes.fab",
        "+++\nlocale = \"la\"\n+++\n@ nucleum\n@ publica\nfunctio lane_host(varia tensor<f32, [4]> out, de tensor<f32, [4]> src) → vacuum {\n    itera ex src apud [i] filum lane sit value {\n        out[i] ← value\n    }\n}\n",
    );
    let command = emit_command(&input, Target::HirRust);
    let base = emit::emit_locale_base();
    for no_package in [false, true] {
        for (threads, expected, forbidden) in [
            (Some(1), "= 1usize; let ", "available_parallelism()"),
            (None, "available_parallelism()", "= 1usize; let "),
        ] {
            let result =
                emit::compile_regular_single_file_emit(&command, threads, None, &base, no_package);
            let Some(radix::Output::Rust(output)) = result.output else {
                panic!("expected Rust output: {:?}", result.diagnostics);
            };
            assert!(
                output.code.contains(expected),
                "missing {expected}: {}",
                output.code
            );
            assert!(
                !output.code.contains(forbidden),
                "unexpected {forbidden}: {}",
                output.code
            );
        }
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_host_worker_package_analysis_retry_preserves_policy() {
    use radix::module::driver::HostWorkerCount;
    let dir = tempfile::tempdir().expect("temp dir");
    fixture(dir.path(), "consts.fab", CONSTS);
    let consumer = fixture(
        dir.path(),
        "consumer.fab",
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./consts\" consts\n\nconst int G = comptime {\n    return consts.seven()\n}\n\nmain {\n    print G\n}\n",
    );
    let lane = fixture(
        dir.path(),
        "lanes.fab",
        "+++\nlocale = \"la\"\n+++\n@ nucleum\n@ publica\nfunctio lane_host(varia tensor<f32, [4]> out, de tensor<f32, [4]> src) → vacuum {\n    itera ex src apud [i] filum lane sit value {\n        out[i] ← value\n    }\n}\n",
    );
    let source_command = emit_command(&consumer, Target::HirRust);
    let pack = code_pack(&source_command);
    let lane_command = emit_command(&lane, Target::HirRust);
    for (policy, expected, forbidden) in [
        (
            Some(HostWorkerCount::Fixed(
                std::num::NonZeroU32::new(1).unwrap(),
            )),
            "= 1usize; let ",
            "available_parallelism()",
        ),
        (None, "available_parallelism()", "= 1usize; let "),
    ] {
        let refused = single_file_result(&source_command, pack.as_ref());
        assert!(diagnostic_ids(&refused).contains(&Some(DiagnosticId::ComptimeImportUnavailable)));
        let retry = emit::PackageAnalysisRetry {
            host_worker_count: policy,
            ..emit::PackageAnalysisRetry::from(&lane_command)
        };
        let result = emit::retry_single_file_via_package_analysis(retry, None, refused);
        let Some(radix::Output::Rust(output)) = result.output else {
            panic!("expected Rust output: {:?}", result.diagnostics);
        };
        assert!(
            output.code.contains(expected),
            "missing policy: {}",
            output.code
        );
        assert!(
            !output.code.contains(forbidden),
            "wrong policy: {}",
            output.code
        );
    }
}

#[cfg(feature = "air-stablehlo")]
#[test]
fn stablehlo_emit_route_is_deterministic() {
    let dir = tempfile::tempdir().unwrap();
    let sources = [
        "functio dense(tf32[2, 3] x, tf32[3, 4] w) → tf32[2, 4] { sit tf32[2, 4] z ← x ⋅ w\n redde z.softmax(axis 1) }",
        "functio norm(tf32[2, 8] x, tf32[8] gamma) → tf32[2, 8] { redde x.rms_norm(axis 1, 1e-5, gamma) }",
        "@ faber backward \"loss_backward\"\nfunctio loss(tf32[5] x, tf32[5] y) → tf32[5] { redde x + y }",
        "functio step(tf32[4, 4] grid, tensor<i32, [4]> north, tensor<i32, [4]> south, tensor<i32, [4]> west, tensor<i32, [4]> east) → tf32[4, 4] {\n sit tf32[4, 4] n ← grid.gather(axis 0, north)\n sit tf32[4, 4] s ← grid.gather(axis 0, south)\n sit tf32[4, 4] w ← grid.gather(axis 1, west)\n sit tf32[4, 4] e ← grid.gather(axis 1, east)\n redde n + s + w + e\n}",
    ];
    for (index, source) in sources.iter().enumerate() {
        let text = format!("+++\nlocale = \"la\"\n+++\n@ faber lane \"air\"\n{source}\n");
        let entry = fixture(dir.path(), &format!("case{index}.fab"), &text);
        let command = emit_command(&entry, Target::AirStableHlo);
        let pack = code_pack(&command);
        let run = || {
            let result = single_file_result(&command, pack.as_ref());
            assert!(result.success());
            radix::services::output_code(result.output.unwrap())
        };
        let output = run();
        assert_eq!(output, run());
        assert!(output.contains("stablehlo"));
        if index == 2 {
            assert!(output.contains("loss_backward"));
        }
    }
    assert_eq!(
        radix::services::target_extension(Target::AirStableHlo),
        "mlir"
    );
}

#[cfg(feature = "air-stablehlo")]
#[test]
fn stablehlo_emit_refuses_host_program() {
    let dir = tempfile::tempdir().unwrap();
    for (name, source, issue) in [
        (
            "host.fab",
            "+++\nlocale = \"la\"\n+++\nincipit { sit numerus x ← 2 }\n",
            "stablehlo_host_entry_unsupported_not_yet",
        ),
        (
            "generic.fab",
            "+++\nlocale = \"la\"\n+++\nfunctio identity<T>(T x) → T { redde x }\n@ faber lane \"air\"\nfunctio f(tf32[2] x) → tf32[2] { redde x + x }\n",
            "stablehlo_host_function_unsupported_not_yet",
        ),
    ] {
        let entry = fixture(dir.path(), name, source);
        let command = emit_command(&entry, Target::AirStableHlo);
        let pack = code_pack(&command);
        let result = single_file_result(&command, pack.as_ref());
        assert!(result.output.is_none());
        assert!(result.diagnostics.iter().any(|d| {
            d.args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == issue)
        }));
    }
}

#[cfg(feature = "air-stablehlo")]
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
    let input = fixture(dir.path(), "input.fab", source);
    let emit = emit_command(&input, Target::AirStableHlo);
    let pack = code_pack(&emit);
    let result = single_file_result(&emit, pack.as_ref());
    assert!(
        result.success(),
        "fixture must emit: {:?}",
        result.diagnostics
    );
    assert!(radix::services::output_code(result.output.unwrap()).contains("stablehlo"));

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
