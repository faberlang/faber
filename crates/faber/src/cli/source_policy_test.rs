use crate::cli::{Cli, Command};
use clap::Parser;
use radix::module::diagnostics::{DiagnosticArg, DiagnosticId};
use std::path::{Path, PathBuf};

fn parsed_command(argv: &[&str]) -> Command {
    Cli::try_parse_from(argv)
        .unwrap_or_else(|error| panic!("parse {}: {error}", argv.join(" ")))
        .command
        .expect("subcommand")
}

#[test]
fn source_policy_flags_are_shared_and_default_to_manifest_policy() {
    let commands = [
        vec!["faber", "check", "main.fab"],
        vec!["faber", "build", "main.fab"],
        vec!["faber", "run", "main.fab"],
        vec!["faber", "test", "main.fab"],
        vec!["faber", "emit", "main.fab"],
        vec!["faber", "doc", "main.fab"],
        vec!["faber", "cost", "main.fab"],
    ];
    for argv in commands {
        let parsed = Cli::try_parse_from(argv.clone())
            .unwrap_or_else(|error| panic!("parse {}: {error}", argv.join(" ")));
        let (source, diagnostics) = match parsed.command.expect("subcommand") {
            Command::Check(args) => (args.source, args.diagnostics),
            Command::Build(args) => (args.source, args.diagnostics),
            Command::Run(args) => (args.source, args.diagnostics),
            Command::Test(args) => (args.source, args.diagnostics),
            Command::Emit(args) => (args.source, args.diagnostics),
            Command::Doc(args) => (args.source, args.diagnostics),
            Command::Cost(args) => (args.source, args.diagnostics),
            other => panic!("unexpected command {other:?}"),
        };
        assert_eq!(source.locale, None, "{} preserves reader defaults", argv[1]);
        assert_eq!(
            diagnostics.diagnostics_locale, None,
            "{} preserves diagnostic defaults",
            argv[1]
        );

        let parsed = Cli::try_parse_from([
            argv[0],
            argv[1],
            "--locale",
            "la",
            "--diagnostics-locale",
            "th-TH",
            argv[2],
        ])
        .unwrap_or_else(|error| panic!("parse shared policy for {}: {error}", argv[1]));
        let (source, diagnostics) = match parsed.command.expect("subcommand") {
            Command::Check(args) => (args.source, args.diagnostics),
            Command::Build(args) => (args.source, args.diagnostics),
            Command::Run(args) => (args.source, args.diagnostics),
            Command::Test(args) => (args.source, args.diagnostics),
            Command::Emit(args) => (args.source, args.diagnostics),
            Command::Doc(args) => (args.source, args.diagnostics),
            Command::Cost(args) => (args.source, args.diagnostics),
            other => panic!("unexpected command {other:?}"),
        };
        assert_eq!(source.locale.as_deref(), Some("la"));
        assert_eq!(diagnostics.diagnostics_locale.as_deref(), Some("th-TH"));
    }
}

#[test]
fn source_policy_library_home_routes_cover_explicit_manifest_and_multiple_inputs() {
    let explicit_routes: Vec<(Vec<&str>, PathBuf)> = vec![
        (
            vec![
                "faber",
                "doc",
                "--library-home",
                "/explicit",
                "pkg/main.fab",
            ],
            PathBuf::from("pkg/main.fab"),
        ),
        (
            vec![
                "faber",
                "cost",
                "--library-home",
                "/explicit",
                "pkg/main.fab",
                "pkg/other.fab",
            ],
            PathBuf::from("pkg/main.fab"),
        ),
        (
            vec![
                "faber",
                "corpus",
                "pkg/main.fab",
                "--library-home",
                "/explicit",
            ],
            PathBuf::from("pkg/main.fab"),
        ),
        (
            vec![
                "faber",
                "perf",
                "pkg/main.fab",
                "--library-home",
                "/explicit",
            ],
            PathBuf::from("pkg/main.fab"),
        ),
        (
            vec![
                "faber",
                "convert",
                "--to",
                "en",
                "--library-home",
                "/explicit",
                "a.fab",
                "b.fab",
            ],
            PathBuf::from("a.fab"),
        ),
    ];
    for (argv, expected_probe) in explicit_routes {
        let command = parsed_command(&argv);
        let (flag, probe) = command.library_home_inputs();
        assert_eq!(flag.as_deref(), Some(Path::new("/explicit")), "{command:?}");
        assert_eq!(
            probe.as_deref(),
            Some(expected_probe.as_path()),
            "{command:?}"
        );
    }

    let manifest = tempfile::tempdir().expect("manifest package");
    let home = manifest.path().join("providers");
    std::fs::create_dir_all(manifest.path().join("src")).expect("source root");
    std::fs::write(
        manifest.path().join("faber.toml"),
        format!("[paths]\nlibrary_home = {:?}\n", home),
    )
    .expect("write manifest");
    let input = manifest.path().join("src/main.fab");
    let other = manifest.path().join("src/other.fab");
    let directory = manifest.path().to_str().expect("manifest path utf8");
    let input_text = input.to_str().expect("input path utf8");
    let other_text = other.to_str().expect("second path utf8");
    let manifest_routes = [
        vec!["faber".to_owned(), "doc".to_owned(), input_text.to_owned()],
        vec![
            "faber".to_owned(),
            "cost".to_owned(),
            input_text.to_owned(),
            other_text.to_owned(),
        ],
        vec![
            "faber".to_owned(),
            "corpus".to_owned(),
            input_text.to_owned(),
        ],
        vec!["faber".to_owned(), "perf".to_owned(), directory.to_owned()],
        vec![
            "faber".to_owned(),
            "convert".to_owned(),
            "--to".to_owned(),
            "en".to_owned(),
            input_text.to_owned(),
            other_text.to_owned(),
        ],
    ];
    for argv in manifest_routes {
        let command = Cli::try_parse_from(argv.clone())
            .unwrap_or_else(|error| panic!("parse {}: {error}", argv.join(" ")))
            .command
            .expect("subcommand");
        let (flag, probe) = command.library_home_inputs();
        assert_eq!(flag, None, "manifest fallback remains active: {command:?}");
        let expected_probe = if argv.get(1).is_some_and(|name| name == "perf") {
            manifest.path()
        } else {
            input.as_path()
        };
        assert_eq!(probe.as_deref(), Some(expected_probe), "{command:?}");
    }

    // Convert is a multi-input command: every path remains available to its per-input resolver,
    // while the initial ambient probe is the first one.
    let Command::Convert(args) = parsed_command(&[
        "faber",
        "convert",
        "--to",
        "en",
        "--library-home",
        "/explicit",
        "a.fab",
        "b.fab",
    ]) else {
        panic!("expected convert")
    };
    assert_eq!(args.paths, [PathBuf::from("a.fab"), PathBuf::from("b.fab")]);
    assert_eq!(
        args.library.library_home.as_deref(),
        Some(Path::new("/explicit"))
    );
}

struct LibraryHomeReset;

impl Drop for LibraryHomeReset {
    fn drop(&mut self) {
        radix::program::set_configured_library_home(None);
        radix::program::set_norma_fallback_library_home(None);
    }
}

#[test]
fn source_policy_explicit_and_manifest_home_precedence_is_applied_per_input() {
    let _reset = LibraryHomeReset;
    let manifest = tempfile::tempdir().expect("manifest package");
    let manifest_home = manifest.path().join("manifest-home");
    std::fs::write(
        manifest.path().join("faber.toml"),
        format!("[paths]\nlibrary_home = {:?}\n", manifest_home),
    )
    .expect("write manifest");
    let first = manifest.path().join("first.fab");
    let second = manifest.path().join("second.fab");
    let explicit = manifest.path().join("explicit-home");
    for input in [&first, &second] {
        faber_cli::library::reconfigure_library_home_for_input_with_override(
            Some(&explicit),
            input,
            false,
        );
        assert_eq!(
            radix::program::configured_library_home_setting(),
            Some(explicit.clone()),
            "the explicit override wins for every input"
        );
    }
    faber_cli::library::reconfigure_library_home_for_input_with_override(None, &first, false);
    assert_eq!(
        radix::program::configured_library_home_setting(),
        Some(manifest_home),
        "the nearest manifest home applies when the explicit override is absent"
    );

    let root = tempfile::tempdir().expect("packages");
    let first = root.path().join("first");
    let second = root.path().join("second");
    let no_home = root.path().join("no-home");
    for directory in [&first, &second, &no_home] {
        std::fs::create_dir_all(directory).expect("package directory");
    }
    for directory in [&first, &second] {
        std::fs::write(
            directory.join("faber.toml"),
            "[paths]\nlibrary_home = 'providers'\n",
        )
        .expect("manifest");
    }
    // A nearest manifest without a home must not retain the preceding input's home.
    std::fs::write(no_home.join("faber.toml"), "[paths]\n").expect("empty paths");
    let explicit = root.path().join("override");
    for directory in [&first, &second] {
        let input = directory.join("main.fab");
        faber_cli::library::reconfigure_library_home_for_input_with_override(None, &input, true);
        assert_eq!(
            radix::program::configured_library_home_setting(),
            Some(directory.join("providers"))
        );
        faber_cli::library::reconfigure_library_home_for_input_with_override(
            Some(&explicit),
            &input,
            true,
        );
        assert_eq!(
            radix::program::configured_library_home_setting(),
            Some(explicit.clone())
        );
        assert!(radix::program::norma_fallback_library_home_setting().is_some());
    }
    faber_cli::library::reconfigure_library_home_for_input_with_override(
        None,
        &no_home.join("main.fab"),
        true,
    );
    let embedded =
        radix::program::norma_fallback_library_home_setting().expect("embedded fallback");
    assert_eq!(
        radix::program::configured_library_home_setting(),
        Some(embedded)
    );
}

#[test]
fn source_policy_convert_preserves_from_locale() {
    let command = parsed_command(&[
        "faber",
        "convert",
        "--to",
        "en",
        "--from",
        "la",
        "source.fab",
    ]);
    let Command::Convert(args) = command else {
        panic!("expected convert")
    };
    assert_eq!(args.from.as_deref(), Some("la"));
}

#[test]
fn source_policy_air_inspection_accepts_home() {
    let argv = vec![
        "faber",
        "debug",
        "air",
        "main.fab",
        "--library-home",
        "/explicit",
    ];
    let command = parsed_command(&argv);
    let Command::Debug(args) = &command else {
        panic!("unexpected command {command:?}");
    };
    let crate::cli::DebugCommand::Air(args) = &args.command else {
        panic!("unexpected debug command {:?}", args.command);
    };
    assert_eq!(
        args.library.library_home.as_deref(),
        Some(Path::new("/explicit"))
    );
    assert_eq!(args.input.input, ["main.fab"]);
    assert_eq!(
        command.library_home_inputs(),
        (
            Some(PathBuf::from("/explicit")),
            Some(PathBuf::from("main.fab"))
        )
    );
}

#[test]
fn source_policy_mir_inspection_accepts_home() {
    let argv = vec![
        "faber",
        "debug",
        "mir",
        "main.fab",
        "--library-home",
        "/explicit",
    ];
    let command = parsed_command(&argv);
    let Command::Debug(args) = &command else {
        panic!("unexpected command {command:?}");
    };
    let crate::cli::DebugCommand::Mir(args) = &args.command else {
        panic!("unexpected debug command {:?}", args.command);
    };
    assert_eq!(
        args.library.library_home.as_deref(),
        Some(Path::new("/explicit"))
    );
    assert_eq!(args.input.input, ["main.fab"]);
    assert_eq!(
        command.library_home_inputs(),
        (
            Some(PathBuf::from("/explicit")),
            Some(PathBuf::from("main.fab"))
        )
    );
}

#[test]
fn diagnostics_policy_is_shared_across_all_eleven_commands() {
    let cases: Vec<Vec<&str>> = vec![
        vec!["faber", "check", "main.fab"],
        vec!["faber", "build", "main.fab"],
        vec!["faber", "run", "main.fab"],
        vec!["faber", "test", "main.fab"],
        vec!["faber", "emit", "main.fab"],
        vec!["faber", "format", "main.fab"],
        vec!["faber", "convert", "--to", "en", "main.fab"],
        vec!["faber", "doc", "main.fab"],
        vec!["faber", "cost", "main.fab"],
        vec!["faber", "library", "check", "norma"],
        vec!["faber", "library", "verify", "."],
    ];
    for base in cases {
        let mut argv = base.clone();
        argv.extend([
            "--no-diagnostics",
            "--diagnostics-locale",
            "la",
            "--deny-warnings",
            "--deny",
            "W0028",
        ]);
        let command = parsed_command(&argv);
        let diag = match command {
            Command::Check(a) => a.diagnostics,
            Command::Build(a) => a.diagnostics,
            Command::Run(a) => a.diagnostics,
            Command::Test(a) => a.diagnostics,
            Command::Emit(a) => a.diagnostics,
            Command::Format(a) => a.diagnostics,
            Command::Convert(a) => a.diagnostics,
            Command::Doc(a) => a.diagnostics,
            Command::Cost(a) => a.diagnostics,
            Command::Library(crate::cli::LibraryArgs {
                command: crate::cli::LibraryCommand::Check(a),
            }) => a.diagnostics,
            Command::Library(crate::cli::LibraryArgs {
                command: crate::cli::LibraryCommand::Verify(a),
            }) => a.diagnostics,
            other => panic!("unexpected command {other:?}"),
        };
        assert!(diag.no_diagnostics, "{base:?}");
        assert_eq!(diag.diagnostics_locale.as_deref(), Some("la"), "{base:?}");
        assert!(diag.deny_warnings, "{base:?}");
        assert_eq!(diag.deny, vec!["W0028".to_owned()], "{base:?}");
        assert_eq!(
            diag.diagnostic_mode(),
            radix::services::DiagnosticMode::Normal
        );
        let policy = diag.diagnostic_policy();
        assert!(policy.deny_warnings);
        assert_eq!(
            policy.rules,
            vec![radix::module::driver::DiagnosticRule::deny("W0028")]
        );
    }
}

#[test]
fn diagnostics_args_parse_allow_warn_deny_and_deny_deprecated() {
    let cli = Cli::try_parse_from([
        "faber",
        "check",
        "--deny-warnings",
        "--deny-deprecated",
        "--allow",
        "style",
        "--warn",
        "deprecated",
        "--deny",
        "perf",
        "--allow",
        "W0064",
        "app.fab",
    ])
    .expect("diagnostics args must parse");
    let Command::Check(args) = cli.command.expect("check command") else {
        panic!("expected check command");
    };
    assert!(args.diagnostics.deny_warnings);
    assert!(args.diagnostics.deny_deprecated);
    assert_eq!(args.diagnostics.allow, vec!["style", "W0064"]);
    assert_eq!(args.diagnostics.warn, vec!["deprecated"]);
    assert_eq!(args.diagnostics.deny, vec!["perf"]);

    let policy = args.diagnostics.diagnostic_policy();
    assert!(policy.deny_warnings);
    assert!(policy.deny_deprecated);
    // Specific code rule (`W0064`) is sorted after group rules (`style`, `deprecated`, `perf`).
    assert_eq!(
        policy.rules.last(),
        Some(&radix::module::driver::DiagnosticRule::allow("W0064"))
    );
}

#[test]
fn faber_manifest_validates_diagnostics_and_resolves_cli_override() {
    let dir = tempfile::tempdir().expect("tempdir");
    let manifest_path = dir.path().join("faber.toml");
    std::fs::write(
        &manifest_path,
        r#"
[package]
name = "diag-pkg"

[paths]
entry = "src/main.fab"

[diagnostics]
deprecated = "warn"
perf = "deny"
W0033 = "allow"
"#,
    )
    .expect("write manifest");

    let manifest = faber_cli::package::read_manifest(&manifest_path).expect("read manifest");
    radix::program::manifest::validate_diagnostics_table(&manifest.diagnostics, &manifest_path)
        .expect("valid [diagnostics] table should pass manifest validation");

    let cli_policy = radix::module::driver::DiagnosticPolicy::default().with_allow("perf");
    let effective = faber_cli::package::resolve_diagnostic_policy(&cli_policy, dir.path())
        .expect("valid manifest [diagnostics] resolves");
    let perf_diag = radix::module::diagnostics::Diagnostic::warning("kernel index")
        .with_code(radix::module::diagnostics::DiagnosticId::UnprovenKernelIndex.code());
    let dep_diag = radix::module::diagnostics::Diagnostic::new(
        radix::module::diagnostics::Severity::Info,
        "deprecated",
    )
    .with_code(radix::module::diagnostics::DiagnosticId::ImportBindingRetired.code());
    assert_eq!(
        effective.resolve_severity(&perf_diag),
        None,
        "CLI --allow perf must override manifest perf = deny"
    );
    assert_eq!(
        effective.resolve_severity(&dep_diag),
        Some(radix::module::diagnostics::Severity::Warning),
        "manifest deprecated = warn must promote Info deprecation to Warning"
    );

    // Unknown selector in product manifest fails closed in both resolver and doc command.
    std::fs::create_dir_all(dir.path().join("src")).expect("create src");
    let entry_file = dir.path().join("src/main.fab");
    std::fs::write(&entry_file, "main {}\n").expect("write entry");
    std::fs::write(
        &manifest_path,
        r#"
[package]
name = "diag-pkg"

[paths]
entry = "src/main.fab"

[diagnostics]
"WARN001:unused_variable" = "allow"
"#,
    )
    .expect("write invalid manifest");
    let err = faber_cli::package::resolve_diagnostic_policy(&cli_policy, dir.path())
        .expect_err("legacy :issue slug must fail closed in resolve_diagnostic_policy");
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::PackageBuildFailed));
    assert!(err.args.contains(&DiagnosticArg::new(
        "issue",
        "package_diagnostic_selector_unknown"
    )));

    let doc_err = crate::commands::doc::document_input_with_config(
        &entry_file,
        &faber_cli::package::product_locale_base(),
    )
    .expect_err("doc must fail closed when enclosing manifest has invalid [diagnostics]");
    assert!(
        doc_err.iter().any(|diag| {
            diag.diagnostic_id == Some(DiagnosticId::PackageBuildFailed)
                && diag.args.contains(&DiagnosticArg::new(
                    "issue",
                    "package_diagnostic_selector_unknown",
                ))
        }),
        "expected PackageBuildFailed (package_diagnostic_selector_unknown) from doc, got: {doc_err:?}"
    );
}

#[cfg(feature = "hir-faber")]
#[test]
fn format_and_convert_resolve_package_manifest_diagnostics() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(dir.path().join("src")).expect("create src");
    let manifest_path = dir.path().join("faber.toml");
    std::fs::write(
        &manifest_path,
        r#"
[package]
name = "fmt-diag"

[paths]
entry = "main.fab"

[diagnostics]
W0010 = "deny"
"#,
    )
    .expect("write manifest");

    let fmt_file = dir.path().join("src/main.fab");
    let source = "main {\n    let signed unused ← 1\n}\n";
    std::fs::write(&fmt_file, source).expect("write source");

    // Package manifest `[diagnostics] W0010 = "deny"` refuses formatting even with default CLI policy.
    let status = crate::commands::format::format_single_doc_with_pack(
        &fmt_file,
        source,
        None,
        radix::services::DiagnosticMode::Normal,
        None,
        &radix::module::driver::DiagnosticPolicy::default(),
        false,
    )
    .expect_err("manifest W0010 = deny must refuse formatting");
    assert_eq!(status, faber_cli::exit_status::DATA_ERROR);

    // Explicit CLI `--allow W0010` overrides the manifest deny rule during format.
    let cli_allow = radix::module::driver::DiagnosticPolicy::default().with_allow("W0010");
    assert!(
        crate::commands::format::format_single_doc_with_pack(
            &fmt_file,
            source,
            None,
            radix::services::DiagnosticMode::Normal,
            None,
            &cli_allow,
            false,
        )
        .is_ok(),
        "CLI --allow W0010 must override manifest deny rule during format"
    );

    // Package manifest `[diagnostics] W0010 = "deny"` also governs conversion, and CLI `--allow W0010` overrides it.
    assert!(
        crate::commands::format::convert_single_doc_with_pack(
            &fmt_file,
            "la",
            Some("en"),
            source,
            radix::services::DiagnosticMode::Normal,
            None,
            &radix::module::driver::DiagnosticPolicy::default(),
            false,
        )
        .is_err(),
        "manifest W0010 = deny must refuse conversion"
    );
    assert!(
        crate::commands::format::convert_single_doc_with_pack(
            &fmt_file,
            "la",
            Some("en"),
            source,
            radix::services::DiagnosticMode::Normal,
            None,
            &cli_allow,
            false,
        )
        .is_ok(),
        "CLI --allow W0010 must override manifest deny rule during convert"
    );

    // Invalid [diagnostics] entry fails closed with CONFIG status during format.
    std::fs::write(
        &manifest_path,
        r#"
[package]
name = "fmt-diag"

[paths]
entry = "main.fab"

[diagnostics]
"no-such-group" = "deny"
"#,
    )
    .expect("write invalid manifest");
    let bad_status = crate::commands::format::format_single_doc_with_pack(
        &fmt_file,
        source,
        None,
        radix::services::DiagnosticMode::Normal,
        None,
        &radix::module::driver::DiagnosticPolicy::default(),
        false,
    )
    .expect_err("invalid manifest [diagnostics] must fail closed during format");
    assert_eq!(bad_status, faber_cli::exit_status::CONFIG);
}

#[test]
fn diagnostics_policy_promotes_warnings_in_doc_and_format() {
    let dir = tempfile::tempdir().expect("tempdir");
    let doc_file = dir.path().join("warn_doc.fab");
    let long_b64 = "A".repeat(80);
    let doc_source = format!(
        "const i64 x = 1\n\n+++ base64 stdin sha256:5dcc1b5872dd9ff1c234501f1fefda01f664164e1583c3e1bb3dbea47588ab31\n{long_b64}\n"
    );
    std::fs::write(&doc_file, &doc_source).expect("write doc source");

    let base = faber_cli::package::product_locale_base();
    let (files, warnings) =
        crate::commands::doc::document_input_with_config(&doc_file, &base).expect("doc warns only");
    assert_eq!(files.len(), 1);
    assert!(
        warnings
            .iter()
            .any(|d| !d.is_error() && d.diagnostic_id == Some(DiagnosticId::Base64LineTooLong)),
        "doc should preserve non-fatal Base64LineTooLong warnings under default policy"
    );

    let denied_by_code = base.with_diagnostic_policy(
        radix::module::driver::DiagnosticPolicy::default().with_deny("W0005"),
    );
    let err = crate::commands::doc::document_input_with_config(&doc_file, &denied_by_code)
        .expect_err("doc must fail when --deny W0005 promotes section warning");
    assert!(
        err.iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::Base64LineTooLong))
    );

    #[cfg(feature = "hir-faber")]
    {
        let fmt_file = dir.path().join("warn_fmt.fab");
        let fmt_source = "+++ unknown extra\nfoo = 1\n+++\n\npublic func main() {\n    return\n}\n";
        std::fs::write(&fmt_file, fmt_source).expect("write fmt source");
        let allow_policy = radix::module::driver::DiagnosticPolicy::default();
        assert!(
            crate::commands::format::format_single_doc_with_pack(
                &fmt_file,
                fmt_source,
                None,
                radix::services::DiagnosticMode::Normal,
                None,
                &allow_policy,
                false,
            )
            .is_ok(),
            "format should succeed with section warnings under default diagnostic policy"
        );
        let deny_policy = radix::module::driver::DiagnosticPolicy::deny_warnings();
        let status = crate::commands::format::format_single_doc_with_pack(
            &fmt_file,
            fmt_source,
            None,
            radix::services::DiagnosticMode::Normal,
            None,
            &deny_policy,
            false,
        )
        .expect_err("format must refuse before writing when --deny-warnings promotes warnings");
        assert_eq!(status, faber_cli::exit_status::DATA_ERROR);
    }
}

#[test]
fn kernel_policy_is_shared_and_applies_cli_and_manifest_defaults() {
    for sub in ["check", "build", "run", "test", "emit"] {
        let default_cmd = parsed_command(&["faber", sub, "main.fab"]);
        let default_kernel = match default_cmd {
            Command::Check(a) => a.kernel,
            Command::Build(a) => a.kernel,
            Command::Run(a) => a.kernel,
            Command::Test(a) => a.kernel,
            Command::Emit(a) => a.kernel,
            other => panic!("unexpected command {other:?}"),
        };
        assert_eq!(default_kernel.device_mode, crate::cli::DeviceMode::Explicit);
        assert!(!default_kernel.safe);
        assert!(!default_kernel.deterministic);

        let explicit_cmd = parsed_command(&[
            "faber",
            sub,
            "--device-mode",
            "eligible",
            "--safe",
            "--deterministic",
            "main.fab",
        ]);
        let explicit_kernel = match explicit_cmd {
            Command::Check(a) => a.kernel,
            Command::Build(a) => a.kernel,
            Command::Run(a) => a.kernel,
            Command::Test(a) => a.kernel,
            Command::Emit(a) => a.kernel,
            other => panic!("unexpected command {other:?}"),
        };
        assert_eq!(
            explicit_kernel.device_mode,
            crate::cli::DeviceMode::Eligible
        );
        assert!(explicit_kernel.safe);
        assert!(explicit_kernel.deterministic);

        let applied = explicit_kernel
            .apply_to_config(radix::module::driver::Config::default(), Path::new("."));
        assert_eq!(
            applied.device_mode,
            radix::module::driver::DeviceMode::Eligible
        );
        assert!(applied.deny_kernel_tiers);
        assert!(applied.deterministic_kernels);
    }

    // Manifest `[device]` safe/deterministic defaults apply when CLI flags are false.
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"demo\"\n[device]\nsafe = true\ndeterministic = true\n",
    )
    .expect("write manifest");
    let default_kernel = crate::cli::KernelPolicyArgs::default();
    let applied =
        default_kernel.apply_to_config(radix::module::driver::Config::default(), dir.path());
    assert!(applied.deny_kernel_tiers);
    assert!(applied.deterministic_kernels);
}

#[test]
fn package_policy_switches_are_mutually_exclusive_and_cost_package_is_removed() {
    for sub in ["check", "build", "run", "test", "emit"] {
        let default_cmd = parsed_command(&["faber", sub, "main.fab"]);
        let default_routing = match default_cmd {
            Command::Check(a) => a.routing,
            Command::Build(a) => a.routing,
            Command::Run(a) => a.routing,
            Command::Test(a) => a.routing,
            Command::Emit(a) => a.routing,
            other => panic!("unexpected command {other:?}"),
        };
        assert!(
            !default_routing.package && !default_routing.no_package,
            "{sub}"
        );

        let pkg_cmd = parsed_command(&["faber", sub, "--package", "main.fab"]);
        let pkg_routing = match pkg_cmd {
            Command::Check(a) => a.routing,
            Command::Build(a) => a.routing,
            Command::Run(a) => a.routing,
            Command::Test(a) => a.routing,
            Command::Emit(a) => a.routing,
            other => panic!("unexpected command {other:?}"),
        };
        assert!(pkg_routing.package && !pkg_routing.no_package, "{sub}");

        let no_pkg_cmd = parsed_command(&["faber", sub, "--no-package", "main.fab"]);
        let no_pkg_routing = match no_pkg_cmd {
            Command::Check(a) => a.routing,
            Command::Build(a) => a.routing,
            Command::Run(a) => a.routing,
            Command::Test(a) => a.routing,
            Command::Emit(a) => a.routing,
            other => panic!("unexpected command {other:?}"),
        };
        assert!(
            !no_pkg_routing.package && no_pkg_routing.no_package,
            "{sub}"
        );

        assert!(
            Cli::try_parse_from(["faber", sub, "--package", "--no-package", "main.fab"]).is_err(),
            "{sub} must reject --package and --no-package together"
        );
    }

    assert!(
        Cli::try_parse_from(["faber", "cost", "--package", "."]).is_err(),
        "dead `cost --package` flag must be rejected"
    );
}

#[test]
fn test_partitions_validates_positive_values_and_cpu_only_device() {
    let parsed = parsed_command(&["faber", "test", "--device", "cpu", "--partitions", "3", "."]);
    let Command::Test(args) = parsed else {
        panic!("expected test command");
    };
    assert_eq!(args.partitions, Some(3));

    assert!(
        Cli::try_parse_from(["faber", "test", "--device", "cpu", "--partitions", "0", "."])
            .is_err(),
        "zero partitions must be rejected"
    );

    #[cfg(feature = "run")]
    {
        assert!(
            crate::commands::test::partition_selection_refusal(
                Some(2),
                radix::program::mir::DeviceSelection::Cpu
            )
            .is_none()
        );
        assert!(
            crate::commands::test::partition_selection_refusal(
                Some(2),
                radix::program::mir::DeviceSelection::Auto
            )
            .is_some()
        );
        assert!(
            crate::commands::test::partition_selection_refusal(
                None,
                radix::program::mir::DeviceSelection::Auto
            )
            .is_none()
        );
    }
}

#[test]
fn check_edition_flag_parses_named_editions_and_rejects_unknown() {
    use radix::diagnostics::Edition;

    let Command::Check(default_args) = parsed_command(&["faber", "check", "main.fab"]) else {
        panic!("expected check command");
    };
    assert_eq!(default_args.edition, None);
    assert_eq!(
        crate::commands::resolve_cli_edition(default_args.edition.as_deref()).expect("none"),
        None
    );

    let Command::Check(balbus_args) =
        parsed_command(&["faber", "check", "--edition", "balbus", "main.fab"])
    else {
        panic!("expected check command");
    };
    assert_eq!(balbus_args.edition.as_deref(), Some("balbus"));
    assert_eq!(
        crate::commands::resolve_cli_edition(balbus_args.edition.as_deref()).expect("balbus"),
        Some(Edition::Balbus)
    );

    let Command::Check(hyginus_args) =
        parsed_command(&["faber", "check", "--edition", "hyginus", "main.fab"])
    else {
        panic!("expected check command");
    };
    assert_eq!(hyginus_args.edition.as_deref(), Some("hyginus"));
    assert_eq!(
        crate::commands::resolve_cli_edition(hyginus_args.edition.as_deref()).expect("hyginus"),
        Some(Edition::Hyginus)
    );

    // Unknown or empty CLI `--edition` values parse through clap and report a structured
    // PKG001 (`package_edition_unsupported`) diagnostic via `resolve_cli_edition`.
    let Command::Check(bad_args) =
        parsed_command(&["faber", "check", "--edition", "2026", "main.fab"])
    else {
        panic!("expected check command");
    };
    assert_eq!(bad_args.edition.as_deref(), Some("2026"));
    for (raw, expected) in [("2026", "2026"), ("", ""), ("unknown", "unknown")] {
        let diag = crate::commands::resolve_cli_edition(Some(raw))
            .expect_err("unsupported --edition must return a structured diagnostic");
        assert_eq!(
            diag.diagnostic_id,
            Some(DiagnosticId::PackageEditionUnsupported)
        );
        assert!(
            diag.args
                .iter()
                .any(|arg| arg.name == "edition" && arg.value == expected),
            "missing edition arg for '{raw}': {:?}",
            diag.args
        );
        assert!(
            diag.args
                .iter()
                .any(|arg| arg.name == "accepted" && arg.value == Edition::accepted_names()),
            "missing accepted arg for '{raw}': {:?}",
            diag.args
        );
    }
}
